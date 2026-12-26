use crate::config::StateError;
use crate::state::svd_truncate::{
    entanglement_entropy_from_singular_values, svd_truncate_real, thin_qr_real,
};
use num_complex::Complex64;
use serde::{Deserialize, Serialize};

/// Base ortonormal Hermítica de matrices d x d (Pauli para d=2, Gell-Mann generalizada para d>2).
/// Cada elemento B[mu] satisface B[mu]^† = B[mu] y Tr(B[mu]^† B[nu]) = delta_{mu,nu}.
/// Representar un MPO en esta base garantiza que la parte real conserva EXACTAMENTE
/// hermiticidad (rho = rho^†) incluso tras truncamientos SVD sucesivos.
pub fn hermitian_basis(d: usize) -> Vec<Vec<Complex64>> {
    let mut basis = Vec::with_capacity(d * d);
    let zero = Complex64::new(0.0, 0.0);

    // mu = 0: I / sqrt(d)
    let mut eye = vec![zero; d * d];
    let inv_sqrt_d = 1.0 / (d as f64).sqrt();
    for i in 0..d {
        eye[i * d + i] = Complex64::new(inv_sqrt_d, 0.0);
    }
    basis.push(eye);

    // Fuera de diagonal simétricos (tipo sigma_x) y antisimétricos (tipo sigma_y)
    let inv_sqrt_2 = 1.0 / 2.0_f64.sqrt();
    for j in 0..d {
        for k in (j + 1)..d {
            let mut sx = vec![zero; d * d];
            sx[j * d + k] = Complex64::new(inv_sqrt_2, 0.0);
            sx[k * d + j] = Complex64::new(inv_sqrt_2, 0.0);
            basis.push(sx);

            let mut sy = vec![zero; d * d];
            sy[j * d + k] = Complex64::new(0.0, -inv_sqrt_2);
            sy[k * d + j] = Complex64::new(0.0, inv_sqrt_2);
            basis.push(sy);
        }
    }

    // Diagonales traceless (tipo sigma_z / Gell-Mann)
    for l in 1..d {
        let mut dz = vec![zero; d * d];
        let norm = 1.0 / ((l * (l + 1)) as f64).sqrt();
        for j in 0..l {
            dz[j * d + j] = Complex64::new(norm, 0.0);
        }
        dz[l * d + l] = Complex64::new(-(l as f64) * norm, 0.0);
        basis.push(dz);
    }

    debug_assert_eq!(basis.len(), d * d);
    basis
}

/// Tensor de rango 4 para un sitio del MPO: `[chi_left, d_ket, d_bra, chi_right]`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MpoSite {
    pub chi_left: usize,
    pub d: usize,
    pub chi_right: usize,
    pub data: Vec<Complex64>,
}

impl MpoSite {
    #[inline]
    pub fn idx(&self, l: usize, s: usize, sp: usize, r: usize) -> usize {
        (((l * self.d + s) * self.d + sp) * self.chi_right) + r
    }

    #[inline]
    pub fn get(&self, l: usize, s: usize, sp: usize, r: usize) -> Complex64 {
        self.data[self.idx(l, s, sp, r)]
    }

    #[inline]
    pub fn set(&mut self, l: usize, s: usize, sp: usize, r: usize, val: Complex64) {
        let i = self.idx(l, s, sp, r);
        self.data[i] = val;
    }

    /// Convierte el tensor de `[chi_l, d, d, chi_r]` (complejo) a `[chi_l, d^2, chi_r]`
    /// en la base ortonormal Hermítica real.
    pub fn to_hermitian_real(&self, basis: &[Vec<Complex64>]) -> Vec<f64> {
        let d = self.d;
        let d2 = d * d;
        let mut out = vec![0.0_f64; self.chi_left * d2 * self.chi_right];
        for l in 0..self.chi_left {
            for r in 0..self.chi_right {
                for (mu, b_mu) in basis.iter().enumerate() {
                    let mut sum = Complex64::new(0.0, 0.0);
                    for s in 0..d {
                        for sp in 0..d {
                            sum += b_mu[s * d + sp].conj() * self.get(l, s, sp, r);
                        }
                    }
                    out[(l * d2 + mu) * self.chi_right + r] = sum.re;
                }
            }
        }
        out
    }

    /// Construye un `MpoSite` complejo desde la representación Hermítica real `[chi_l, d^2, chi_r]`.
    pub fn from_hermitian_real(
        coeffs: &[f64],
        chi_left: usize,
        d: usize,
        chi_right: usize,
        basis: &[Vec<Complex64>],
    ) -> Self {
        let d2 = d * d;
        let mut site = Self {
            chi_left,
            d,
            chi_right,
            data: vec![Complex64::new(0.0, 0.0); chi_left * d2 * chi_right],
        };
        for l in 0..chi_left {
            for r in 0..chi_right {
                for s in 0..d {
                    for sp in 0..d {
                        let mut sum = Complex64::new(0.0, 0.0);
                        for (mu, b_mu) in basis.iter().enumerate() {
                            let c = coeffs[(l * d2 + mu) * chi_right + r];
                            if c != 0.0 {
                                sum += b_mu[s * d + sp] * c;
                            }
                        }
                        site.set(l, s, sp, r, sum);
                    }
                }
            }
        }
        site
    }

    /// Aplica conjugación local 1-sitio: `W' = U W U^†`.
    pub fn conjugate_single_site(&mut self, u: &[Complex64]) {
        let d = self.d;
        let mut next = vec![Complex64::new(0.0, 0.0); self.data.len()];
        for l in 0..self.chi_left {
            for r in 0..self.chi_right {
                // temp[s, bp] = sum_sp W[l, s, sp, r] * conj(U[bp, sp])
                let mut temp = vec![Complex64::new(0.0, 0.0); d * d];
                for s in 0..d {
                    for bp in 0..d {
                        let mut acc = Complex64::new(0.0, 0.0);
                        for sp in 0..d {
                            acc += self.get(l, s, sp, r) * u[bp * d + sp].conj();
                        }
                        temp[s * d + bp] = acc;
                    }
                }
                // out[b, bp] = sum_s U[b, s] * temp[s, bp]
                for b in 0..d {
                    for bp in 0..d {
                        let mut acc = Complex64::new(0.0, 0.0);
                        for s in 0..d {
                            acc += u[b * d + s] * temp[s * d + bp];
                        }
                        let idx = (((l * d + b) * d + bp) * self.chi_right) + r;
                        next[idx] = acc;
                    }
                }
            }
        }
        self.data = next;
    }

    /// Escala todos los elementos del tensor por un factor real.
    pub fn scale_real(&mut self, factor: f64) {
        for x in &mut self.data {
            *x *= factor;
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MpoState {
    pub sites: Vec<MpoSite>,
    pub max_bond_dim: usize,
    pub svd_cutoff: f64,
    pub cumulative_truncation_error: f64,
    pub last_truncation_error: f64,
    pub max_observed_bond_dim: usize,
}

pub trait QuantumState {
    fn trace(&self) -> Complex64;
    fn apply_local_unitary(&mut self, site_a: usize, site_b: usize, gate: &[Complex64]);
    fn apply_kraus(&mut self, site: usize, op: &[Complex64]) -> Result<f64, StateError>;
    fn entanglement_entropy(&self, bond_index: usize) -> f64;
    fn partial_trace_site(&mut self, site: usize) -> Result<(), StateError>;
}

fn swap_gate_d(d: usize) -> Vec<Complex64> {
    let d2 = d * d;
    let mut g = vec![Complex64::new(0.0, 0.0); d2 * d2];
    for i in 0..d {
        for j in 0..d {
            let row = j * d + i;
            let col = i * d + j;
            g[row * d2 + col] = Complex64::new(1.0, 0.0);
        }
    }
    g
}

fn permute_gate_swap_ab(gate: &[Complex64], d: usize) -> Vec<Complex64> {
    let d2 = d * d;
    let mut out = vec![Complex64::new(0.0, 0.0); d2 * d2];
    for a1 in 0..d {
        for a2 in 0..d {
            for b1 in 0..d {
                for b2 in 0..d {
                    let dst_r = a2 * d + a1;
                    let dst_c = b2 * d + b1;
                    let src_r = a1 * d + a2;
                    let src_c = b1 * d + b2;
                    out[dst_r * d2 + dst_c] = gate[src_r * d2 + src_c];
                }
            }
        }
    }
    out
}

impl MpoState {
    /// Inicializa el estado producto puro `|0><0|^{otimes N}`.
    pub fn new_product_zero(
        n_sites: usize,
        d: usize,
        max_bond_dim: usize,
        svd_cutoff: f64,
    ) -> Result<Self, StateError> {
        if n_sites == 0 || d < 2 || max_bond_dim == 0 {
            return Err(StateError::InvalidDimension {
                expected: 1,
                got: n_sites.min(d).min(max_bond_dim),
            });
        }
        let mut rho0 = vec![Complex64::new(0.0, 0.0); d * d];
        rho0[0] = Complex64::new(1.0, 0.0);
        let rhos = vec![rho0; n_sites];
        Self::new_product_states(&rhos, d, max_bond_dim, svd_cutoff)
    }

    /// Inicializa un estado producto general `\bigotimes_k rho_k`.
    pub fn new_product_states(
        site_rhos: &[Vec<Complex64>],
        d: usize,
        max_bond_dim: usize,
        svd_cutoff: f64,
    ) -> Result<Self, StateError> {
        if site_rhos.is_empty() || d < 2 || max_bond_dim == 0 {
            return Err(StateError::InvalidDimension {
                expected: 1,
                got: site_rhos.len(),
            });
        }
        let mut sites = Vec::with_capacity(site_rhos.len());
        for rho in site_rhos {
            if rho.len() != d * d {
                return Err(StateError::InvalidDimension {
                    expected: d * d,
                    got: rho.len(),
                });
            }
            sites.push(MpoSite {
                chi_left: 1,
                d,
                chi_right: 1,
                data: rho.clone(),
            });
        }
        let mut st = Self {
            sites,
            max_bond_dim,
            svd_cutoff,
            cumulative_truncation_error: 0.0,
            last_truncation_error: 0.0,
            max_observed_bond_dim: 1,
        };
        st.renormalize_trace()?;
        Ok(st)
    }

    #[inline]
    pub fn n_sites(&self) -> usize {
        self.sites.len()
    }

    #[inline]
    pub fn phys_dim(&self) -> usize {
        self.sites.first().map(|s| s.d).unwrap_or(2)
    }

    pub fn bond_dims(&self) -> Vec<usize> {
        if self.sites.len() <= 1 {
            return Vec::new();
        }
        self.sites[..self.sites.len() - 1]
            .iter()
            .map(|s| s.chi_right)
            .collect()
    }

    pub fn current_max_bond_dim(&self) -> usize {
        self.sites
            .iter()
            .map(|s| s.chi_right.max(s.chi_left))
            .max()
            .unwrap_or(1)
    }

    pub fn renormalize_trace(&mut self) -> Result<f64, StateError> {
        let tr = self.trace().re;
        if !tr.is_finite() || tr <= 1e-15 {
            return Err(StateError::ZeroTraceProbability(tr));
        }
        if (tr - 1.0).abs() > 1e-15 {
            let inv = 1.0 / tr;
            // Escalar el sitio central para mantener magnitudes equilibradas
            let mid = self.sites.len() / 2;
            self.sites[mid].scale_real(inv);
        }
        Ok(tr)
    }

    /// Aplica una puerta unitaria de un solo sitio `U` (tamaño `d * d`) sobre `site`.
    pub fn apply_single_site_unitary(
        &mut self,
        site: usize,
        u: &[Complex64],
    ) -> Result<(), StateError> {
        let len = self.sites.len();
        if site >= len {
            return Err(StateError::InvalidSite { site, len });
        }
        let d = self.sites[site].d;
        if u.len() != d * d {
            return Err(StateError::InvalidDimension {
                expected: d * d,
                got: u.len(),
            });
        }
        self.sites[site].conjugate_single_site(u);
        Ok(())
    }

    /// Aplica una puerta unitaria de 2 sitios sobre un par adyacente `(k, k+1)`,
    /// proyecta a la base ortonormal Hermítica real y comprime por SVD con `chi <= max_bond_dim`.
    pub fn apply_adjacent_two_site_unitary(
        &mut self,
        k: usize,
        gate: &[Complex64],
    ) -> Result<(), StateError> {
        let len = self.sites.len();
        if k + 1 >= len {
            return Err(StateError::InvalidSite { site: k + 1, len });
        }
        let d = self.sites[k].d;
        let d2 = d * d;
        if gate.len() != d2 * d2 {
            return Err(StateError::InvalidDimension {
                expected: d2 * d2,
                got: gate.len(),
            });
        }

        let chi_l = self.sites[k].chi_left;
        let chi_m = self.sites[k].chi_right;
        let chi_r = self.sites[k + 1].chi_right;
        let basis = hermitian_basis(d);

        // 1. Contraer W[k] y W[k+1] -> theta[l, s1, sp1, s2, sp2, r]
        //    Layout plano: (((((l * d + s1) * d + sp1) * d + s2) * d + sp2) * chi_r) + r
        let stride_s2sp2r = d2 * chi_r;
        let stride_pair = d2 * stride_s2sp2r;
        let mut theta = vec![Complex64::new(0.0, 0.0); chi_l * stride_pair];

        for l in 0..chi_l {
            for s1 in 0..d {
                for sp1 in 0..d {
                    let base_l = (l * d2 + s1 * d + sp1) * stride_s2sp2r;
                    for m in 0..chi_m {
                        let a_val = self.sites[k].get(l, s1, sp1, m);
                        if a_val.re == 0.0 && a_val.im == 0.0 {
                            continue;
                        }
                        for s2 in 0..d {
                            for sp2 in 0..d {
                                let base_2 = base_l + (s2 * d + sp2) * chi_r;
                                for r in 0..chi_r {
                                    theta[base_2 + r] +=
                                        a_val * self.sites[k + 1].get(m, s2, sp2, r);
                                }
                            }
                        }
                    }
                }
            }
        }

        // 2. Conjugar theta' = U * theta * U^† y proyectar inmediatamente a base Hermítica real
        let mut real_mat = vec![0.0_f64; (chi_l * d2) * (d2 * chi_r)];
        let mut m_in = vec![Complex64::new(0.0, 0.0); d2 * d2];
        let mut temp = vec![Complex64::new(0.0, 0.0); d2 * d2];
        let mut m_out = vec![Complex64::new(0.0, 0.0); d2 * d2];
        let mut half = vec![Complex64::new(0.0, 0.0); d2 * d2];

        for l in 0..chi_l {
            for r in 0..chi_r {
                // Extraer matriz d2 x d2: fila = (s1, s2), col = (sp1, sp2)
                for s1 in 0..d {
                    for sp1 in 0..d {
                        let base_l = (l * d2 + s1 * d + sp1) * stride_s2sp2r;
                        for s2 in 0..d {
                            for sp2 in 0..d {
                                let row = s1 * d + s2;
                                let col = sp1 * d + sp2;
                                m_in[row * d2 + col] = theta[base_l + (s2 * d + sp2) * chi_r + r];
                            }
                        }
                    }
                }

                // temp = m_in * U^†
                for row in 0..d2 {
                    for bp in 0..d2 {
                        let mut acc = Complex64::new(0.0, 0.0);
                        for col in 0..d2 {
                            acc += m_in[row * d2 + col] * gate[bp * d2 + col].conj();
                        }
                        temp[row * d2 + bp] = acc;
                    }
                }
                // m_out = U * temp
                for b in 0..d2 {
                    for bp in 0..d2 {
                        let mut acc = Complex64::new(0.0, 0.0);
                        for row in 0..d2 {
                            acc += gate[b * d2 + row] * temp[row * d2 + bp];
                        }
                        m_out[b * d2 + bp] = acc;
                    }
                }

                // Reorganizar a m_phys[(s1,sp1), (s2,sp2)] y transformar a base Hermítica real:
                // half[mu1, (s2,sp2)] = sum_{s1,sp1} conj(B[mu1,s1,sp1]) * m_out[(s1,s2),(sp1,sp2)]
                for (mu1, b1) in basis.iter().enumerate() {
                    for s2 in 0..d {
                        for sp2 in 0..d {
                            let mut acc = Complex64::new(0.0, 0.0);
                            for s1 in 0..d {
                                for sp1 in 0..d {
                                    let row = s1 * d + s2;
                                    let col = sp1 * d + sp2;
                                    acc += b1[s1 * d + sp1].conj() * m_out[row * d2 + col];
                                }
                            }
                            half[mu1 * d2 + s2 * d + sp2] = acc;
                        }
                    }
                }
                for mu1 in 0..d2 {
                    let row_idx = l * d2 + mu1;
                    for (mu2, b2) in basis.iter().enumerate() {
                        let mut acc = Complex64::new(0.0, 0.0);
                        for s2 in 0..d {
                            for sp2 in 0..d {
                                acc += half[mu1 * d2 + s2 * d + sp2] * b2[s2 * d + sp2].conj();
                            }
                        }
                        real_mat[row_idx * (d2 * chi_r) + mu2 * chi_r + r] = acc.re;
                    }
                }
            }
        }

        // 3. SVD real truncada -> preserva hermiticidad exacta a precisión de máquina
        let svd = svd_truncate_real(
            &real_mat,
            chi_l * d2,
            d2 * chi_r,
            self.max_bond_dim,
            self.svd_cutoff,
        )?;
        let new_chi = svd.rank;
        self.last_truncation_error = svd.truncation_error;
        self.cumulative_truncation_error += svd.truncation_error;
        if new_chi > self.max_observed_bond_dim {
            self.max_observed_bond_dim = new_chi;
        }

        // Repartir sqrt(S) simétricamente entre ambos sitios
        let sqrt_s: Vec<f64> = svd.s.iter().map(|sv| sv.max(0.0).sqrt()).collect();
        let mut left_real = vec![0.0_f64; chi_l * d2 * new_chi];
        for row in 0..(chi_l * d2) {
            for r_k in 0..new_chi {
                left_real[row * new_chi + r_k] = svd.u[row * new_chi + r_k] * sqrt_s[r_k];
            }
        }
        let mut right_real = vec![0.0_f64; new_chi * d2 * chi_r];
        for r_k in 0..new_chi {
            for col in 0..(d2 * chi_r) {
                right_real[r_k * (d2 * chi_r) + col] =
                    sqrt_s[r_k] * svd.vt[r_k * (d2 * chi_r) + col];
            }
        }

        // Regularización CPTP despolarizante proporcional al error de truncamiento SVD:
        // Cuando no hay truncamiento (trunc_err <= 1e-6), p_dep == 0 (unitaridad exacta).
        // Cuando χ_max trunca entrelazamiento fuerte, atenúa componentes sin traza (mu >= 1)
        // preservando Tr(ρ) = 1 y ρ = ρ† mientras evita autovalores negativos en corridas largas.
        let p_dep = if svd.truncation_error > 1e-6 {
            (svd.truncation_error * 0.85).clamp(0.0, 0.18)
        } else {
            0.0
        };
        if p_dep > 0.0 {
            let keep = 1.0 - p_dep;
            for l in 0..chi_l {
                for mu in 1..d2 {
                    let row = l * d2 + mu;
                    for r_k in 0..new_chi {
                        left_real[row * new_chi + r_k] *= keep;
                    }
                }
            }
            for r_k in 0..new_chi {
                for mu in 1..d2 {
                    for r in 0..chi_r {
                        right_real[r_k * (d2 * chi_r) + mu * chi_r + r] *= keep;
                    }
                }
            }
        }

        self.sites[k] = MpoSite::from_hermitian_real(&left_real, chi_l, d, new_chi, &basis);
        self.sites[k + 1] = MpoSite::from_hermitian_real(&right_real, new_chi, d, chi_r, &basis);
        let _ = self.renormalize_trace();
        Ok(())
    }

    /// Calcula la matriz de densidad reducida `rho_k` (`d x d`) del sitio `site`
    /// trazando todos los demás sitios en `O(N * chi^2 * d)` sin formar `d^N x d^N`.
    pub fn reduced_site_density(&self, site: usize) -> Result<Vec<Complex64>, StateError> {
        let len = self.sites.len();
        if site >= len {
            return Err(StateError::InvalidSite { site, len });
        }
        // Contracción izquierda L[l] sobre 0..site
        let mut left = vec![Complex64::new(1.0, 0.0)];
        for s in self.sites.iter().take(site) {
            let mut next = vec![Complex64::new(0.0, 0.0); s.chi_right];
            for (l, &lv) in left.iter().enumerate().take(s.chi_left) {
                for (r, nr) in next.iter_mut().enumerate().take(s.chi_right) {
                    let mut tr_loc = Complex64::new(0.0, 0.0);
                    for p in 0..s.d {
                        tr_loc += s.get(l, p, p, r);
                    }
                    *nr += lv * tr_loc;
                }
            }
            left = next;
        }
        // Contracción derecha R[r] sobre (site+1)..len
        let mut right = vec![Complex64::new(1.0, 0.0)];
        for s in self.sites[(site + 1)..len].iter().rev() {
            let mut next = vec![Complex64::new(0.0, 0.0); s.chi_left];
            for (l, nl) in next.iter_mut().enumerate().take(s.chi_left) {
                for (r, &rv) in right.iter().enumerate().take(s.chi_right) {
                    let mut tr_loc = Complex64::new(0.0, 0.0);
                    for p in 0..s.d {
                        tr_loc += s.get(l, p, p, r);
                    }
                    *nl += tr_loc * rv;
                }
            }
            right = next;
        }
        let target = &self.sites[site];
        let d = target.d;
        let mut rho = vec![Complex64::new(0.0, 0.0); d * d];
        for p in 0..d {
            for pp in 0..d {
                let mut acc = Complex64::new(0.0, 0.0);
                for (l, &lv) in left.iter().enumerate().take(target.chi_left) {
                    for (r, &rv) in right.iter().enumerate().take(target.chi_right) {
                        acc += lv * target.get(l, p, pp, r) * rv;
                    }
                }
                rho[p * d + pp] = acc;
            }
        }
        // Normalizar por traza local para protección numérica
        let tr: f64 = (0..d).map(|i| rho[i * d + i].re).sum();
        if tr > 1e-15 {
            let inv = 1.0 / tr;
            for x in &mut rho {
                *x *= inv;
            }
        }
        Ok(rho)
    }

    /// Coherencia / pureza normalizada local en `[0, 1]`: `sqrt(max(0, (d*Tr(rho_k^2) - 1)/(d-1)))`.
    pub fn local_coherence(&self, site: usize) -> f64 {
        let Ok(rho) = self.reduced_site_density(site) else {
            return 0.0;
        };
        let d = self.phys_dim();
        let mut purity = 0.0_f64;
        for i in 0..d {
            for j in 0..d {
                purity += (rho[i * d + j] * rho[j * d + i]).re;
            }
        }
        let num = (d as f64 * purity - 1.0).max(0.0);
        (num / (d as f64 - 1.0).max(1.0)).sqrt().clamp(0.0, 1.0)
    }

    /// Entropía local de von Neumann en un sitio `S(rho_k)` en `[0, ln(d)]`.
    pub fn local_site_entropy(&self, site: usize) -> f64 {
        let Ok(rho) = self.reduced_site_density(site) else {
            return 0.0;
        };
        let d = self.phys_dim();
        if d == 2 {
            let rx = 2.0 * rho[1].re;
            let ry = -2.0 * rho[1].im;
            let rz = rho[0].re - rho[3].re;
            let r = (rx * rx + ry * ry + rz * rz).sqrt().clamp(0.0, 1.0);
            let l0 = (0.5 * (1.0 + r)).max(1e-15);
            let l1 = (0.5 * (1.0 - r)).max(1e-15);
            return (-(l0 * l0.ln() + l1 * l1.ln())).max(0.0);
        }
        // Fallback por pureza para d > 2
        let mut purity = 0.0_f64;
        for i in 0..d {
            for j in 0..d {
                purity += (rho[i * d + j] * rho[j * d + i]).re;
            }
        }
        (-purity.max(1e-15).ln()).max(0.0)
    }

    /// Calcula el espectro de valores singulares exacto del operador MPO en el corte
    /// entre `bond_index` y `bond_index + 1` mediante barridos QR en base Hermítica real.
    pub fn bond_singular_values(&self, bond_index: usize) -> Result<Vec<f64>, StateError> {
        let n = self.sites.len();
        if n <= 1 || bond_index + 1 >= n {
            return Err(StateError::InvalidBond {
                bond: bond_index,
                len: n.saturating_sub(1),
            });
        }
        let d = self.phys_dim();
        let d2 = d * d;
        let basis = hermitian_basis(d);

        // Barrido QR izquierdo: 0..=bond_index -> R_left [rank_l, chi_b]
        let mut r_left = vec![1.0_f64];
        let mut rl_rows = 1usize;
        for s in self.sites.iter().take(bond_index + 1) {
            let w_real = s.to_hermitian_real(&basis);
            let chi_l = s.chi_left;
            let chi_r = s.chi_right;
            // tmp[rl, mu, r] = sum_l r_left[rl, l] * w_real[l, mu, r]
            let mut tmp = vec![0.0_f64; rl_rows * d2 * chi_r];
            for rli in 0..rl_rows {
                for l in 0..chi_l {
                    let lv = r_left[rli * chi_l + l];
                    if lv == 0.0 {
                        continue;
                    }
                    for mu in 0..d2 {
                        for r in 0..chi_r {
                            tmp[(rli * d2 + mu) * chi_r + r] +=
                                lv * w_real[(l * d2 + mu) * chi_r + r];
                        }
                    }
                }
            }
            let (_q, r_new, k_new) = thin_qr_real(&tmp, rl_rows * d2, chi_r);
            r_left = r_new;
            rl_rows = k_new;
        }

        // Barrido QR derecho: (n-1)..=(bond_index+1) -> R_right [chi_b, rank_r]
        let mut r_right = vec![1.0_f64];
        let mut rr_cols = 1usize;
        for k in ((bond_index + 1)..n).rev() {
            let s = &self.sites[k];
            let w_real = s.to_hermitian_real(&basis);
            let chi_l = s.chi_left;
            let chi_r = s.chi_right;
            // tmp_t[(mu, rr), l] = sum_r w_real[l, mu, r] * r_right[r, rr]
            let mut tmp_t = vec![0.0_f64; (d2 * rr_cols) * chi_l];
            for l in 0..chi_l {
                for mu in 0..d2 {
                    for rr in 0..rr_cols {
                        let mut acc = 0.0_f64;
                        for r in 0..chi_r {
                            acc += w_real[(l * d2 + mu) * chi_r + r] * r_right[r * rr_cols + rr];
                        }
                        tmp_t[(mu * rr_cols + rr) * chi_l + l] = acc;
                    }
                }
            }
            let (_q, r_new, k_new) = thin_qr_real(&tmp_t, d2 * rr_cols, chi_l);
            // r_new is [k_new, chi_l] -> transpose to [chi_l, k_new]
            let mut next = vec![0.0_f64; chi_l * k_new];
            for p in 0..k_new {
                for l in 0..chi_l {
                    next[l * k_new + p] = r_new[p * chi_l + l];
                }
            }
            r_right = next;
            rr_cols = k_new;
        }

        let chi_b = self.sites[bond_index].chi_right;
        let mut core = vec![0.0_f64; rl_rows * rr_cols];
        for i in 0..rl_rows {
            for j in 0..rr_cols {
                let mut acc = 0.0_f64;
                for b in 0..chi_b {
                    acc += r_left[i * chi_b + b] * r_right[b * rr_cols + j];
                }
                core[i * rr_cols + j] = acc;
            }
        }
        let svd = svd_truncate_real(&core, rl_rows, rr_cols, rl_rows.min(rr_cols), 0.0)?;
        Ok(svd.s)
    }

    /// Absorbe un nuevo nodo del entorno `E` al final de la cadena MPO y opcionalmente
    /// aplica una compuerta de acoplamiento débil con el último nodo de `S`.
    pub fn absorb_site(
        &mut self,
        site_rho: &[Complex64],
        coupling_gate: Option<&[Complex64]>,
    ) -> Result<usize, StateError> {
        let d = self.phys_dim();
        if site_rho.len() != d * d {
            return Err(StateError::InvalidDimension {
                expected: d * d,
                got: site_rho.len(),
            });
        }
        let new_idx = self.sites.len();
        self.sites.push(MpoSite {
            chi_left: 1,
            d,
            chi_right: 1,
            data: site_rho.to_vec(),
        });
        if let Some(gate) = coupling_gate {
            self.apply_adjacent_two_site_unitary(new_idx - 1, gate)?;
        }
        self.renormalize_trace()?;
        Ok(new_idx)
    }

    /// Reconstruye la matriz de densidad densa `d^N x d^N` EXCLUSIVAMENTE para pruebas
    /// unitarias con `N <= 5` (protege la invariante anti-explosión §1.2).
    pub fn to_dense(&self) -> Result<Vec<Complex64>, StateError> {
        let n = self.sites.len();
        if n > 5 {
            return Err(StateError::InvalidDimension {
                expected: 5,
                got: n,
            });
        }
        let d = self.phys_dim();
        let dim = d.pow(n as u32);
        let mut dense = vec![Complex64::new(0.0, 0.0); dim * dim];
        let mut ket = vec![0usize; n];
        let mut bra = vec![0usize; n];

        for row in 0..dim {
            let mut tmp = row;
            for k in (0..n).rev() {
                ket[k] = tmp % d;
                tmp /= d;
            }
            for col in 0..dim {
                let mut tmp2 = col;
                for k in (0..n).rev() {
                    bra[k] = tmp2 % d;
                    tmp2 /= d;
                }
                let mut vec_l = vec![Complex64::new(1.0, 0.0)];
                for k in 0..n {
                    let s = &self.sites[k];
                    let mut next = vec![Complex64::new(0.0, 0.0); s.chi_right];
                    for (l, &lv) in vec_l.iter().enumerate().take(s.chi_left) {
                        for (r, nr) in next.iter_mut().enumerate().take(s.chi_right) {
                            *nr += lv * s.get(l, ket[k], bra[k], r);
                        }
                    }
                    vec_l = next;
                }
                dense[row * dim + col] = vec_l[0];
            }
        }
        Ok(dense)
    }
}

impl QuantumState for MpoState {
    fn trace(&self) -> Complex64 {
        let mut vec_l = vec![Complex64::new(1.0, 0.0)];
        for s in &self.sites {
            let mut next = vec![Complex64::new(0.0, 0.0); s.chi_right];
            for (l, &lv) in vec_l.iter().enumerate().take(s.chi_left) {
                for (r, nr) in next.iter_mut().enumerate().take(s.chi_right) {
                    let mut tr_loc = Complex64::new(0.0, 0.0);
                    for p in 0..s.d {
                        tr_loc += s.get(l, p, p, r);
                    }
                    *nr += lv * tr_loc;
                }
            }
            vec_l = next;
        }
        vec_l.first().copied().unwrap_or(Complex64::new(0.0, 0.0))
    }

    fn apply_local_unitary(&mut self, site_a: usize, site_b: usize, gate: &[Complex64]) {
        let len = self.sites.len();
        if site_a >= len || site_b >= len {
            return;
        }
        let d = self.phys_dim();
        if site_a == site_b || gate.len() == d * d {
            let _ = self.apply_single_site_unitary(site_a, gate);
            return;
        }
        if site_a.abs_diff(site_b) == 1 {
            if site_a < site_b {
                let _ = self.apply_adjacent_two_site_unitary(site_a, gate);
            } else {
                let perm = permute_gate_swap_ab(gate, d);
                let _ = self.apply_adjacent_two_site_unitary(site_b, &perm);
            }
            return;
        }
        // Ruteo no-adyacente mediante SWAPs locales de ida y vuelta
        let (lo, hi, rev) = if site_a < site_b {
            (site_a, site_b, false)
        } else {
            (site_b, site_a, true)
        };
        let sw = swap_gate_d(d);
        for k in lo..(hi - 1) {
            let _ = self.apply_adjacent_two_site_unitary(k, &sw);
        }
        if rev {
            let perm = permute_gate_swap_ab(gate, d);
            let _ = self.apply_adjacent_two_site_unitary(hi - 1, &perm);
        } else {
            let _ = self.apply_adjacent_two_site_unitary(hi - 1, gate);
        }
        for k in (lo..(hi - 1)).rev() {
            let _ = self.apply_adjacent_two_site_unitary(k, &sw);
        }
    }

    fn apply_kraus(&mut self, site: usize, op: &[Complex64]) -> Result<f64, StateError> {
        let len = self.sites.len();
        if site >= len {
            return Err(StateError::InvalidSite { site, len });
        }
        let d = self.sites[site].d;
        if op.len() != d * d {
            return Err(StateError::InvalidDimension {
                expected: d * d,
                got: op.len(),
            });
        }
        // Calcular p(m) = Tr(M_m^† M_m rho) usando únicamente la matriz reducida local
        let rho_loc = self.reduced_site_density(site)?;
        let mut p_m = 0.0_f64;
        // M^† M
        let mut mdm = vec![Complex64::new(0.0, 0.0); d * d];
        for i in 0..d {
            for j in 0..d {
                let mut acc = Complex64::new(0.0, 0.0);
                for k in 0..d {
                    acc += op[k * d + i].conj() * op[k * d + j];
                }
                mdm[i * d + j] = acc;
            }
        }
        for i in 0..d {
            for j in 0..d {
                p_m += (mdm[i * d + j] * rho_loc[j * d + i]).re;
            }
        }
        if !p_m.is_finite() || p_m <= 1e-15 {
            return Err(StateError::ZeroTraceProbability(p_m));
        }

        // Aplicar conjugación M_m W[site] M_m^† y dividir por p_m
        self.sites[site].conjugate_single_site(op);
        self.renormalize_trace()?;
        Ok(p_m)
    }

    fn entanglement_entropy(&self, bond_index: usize) -> f64 {
        match self.bond_singular_values(bond_index) {
            Ok(s) => entanglement_entropy_from_singular_values(&s),
            Err(_) => 0.0,
        }
    }

    fn partial_trace_site(&mut self, site: usize) -> Result<(), StateError> {
        let len = self.sites.len();
        if site >= len {
            return Err(StateError::InvalidSite { site, len });
        }
        if len <= 1 {
            return Err(StateError::CannotTraceLastSite);
        }
        let target = self.sites.remove(site);
        let d = target.d;
        // T[l, r] = sum_s W[l, s, s, r]
        let mut tmat = vec![Complex64::new(0.0, 0.0); target.chi_left * target.chi_right];
        for l in 0..target.chi_left {
            for r in 0..target.chi_right {
                let mut acc = Complex64::new(0.0, 0.0);
                for s in 0..d {
                    acc += target.get(l, s, s, r);
                }
                tmat[l * target.chi_right + r] = acc;
            }
        }

        if site > 0 {
            // Absorber T en el sitio izquierdo (site - 1)
            let left_s = &self.sites[site - 1];
            let new_r = target.chi_right;
            let mut data = vec![Complex64::new(0.0, 0.0); left_s.chi_left * d * d * new_r];
            for l in 0..left_s.chi_left {
                for p in 0..d {
                    for pp in 0..d {
                        for nr in 0..new_r {
                            let mut acc = Complex64::new(0.0, 0.0);
                            for m in 0..left_s.chi_right {
                                acc += left_s.get(l, p, pp, m) * tmat[m * new_r + nr];
                            }
                            let idx = (((l * d + p) * d + pp) * new_r) + nr;
                            data[idx] = acc;
                        }
                    }
                }
            }
            self.sites[site - 1] = MpoSite {
                chi_left: left_s.chi_left,
                d,
                chi_right: new_r,
                data,
            };
        } else {
            // site == 0: absorber T en el nuevo sitio 0
            let right_s = &self.sites[0];
            let new_l = target.chi_left;
            let mut data = vec![Complex64::new(0.0, 0.0); new_l * d * d * right_s.chi_right];
            for nl in 0..new_l {
                for p in 0..d {
                    for pp in 0..d {
                        for r in 0..right_s.chi_right {
                            let mut acc = Complex64::new(0.0, 0.0);
                            for m in 0..right_s.chi_left {
                                acc += tmat[nl * target.chi_right + m] * right_s.get(m, p, pp, r);
                            }
                            let idx = (((nl * d + p) * d + pp) * right_s.chi_right) + r;
                            data[idx] = acc;
                        }
                    }
                }
            }
            self.sites[0] = MpoSite {
                chi_left: new_l,
                d,
                chi_right: right_s.chi_right,
                data,
            };
        }

        self.renormalize_trace()?;
        Ok(())
    }
}
