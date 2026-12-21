//! Formalismo cuántico-informacional de Kraus / POVM, Medición Débil Retrospectiva
//! (Two-State Vector Weak Values / rastro térmico) y Arbitraje Metacognitivo
//! Zenón / Anti-Zenón (`ECHO-AST-3L-LIVE v6.0`).
//!
//! Ecuación exacta de actualización de estado interno sobre la matriz de densidad
//! `\rho \in \mathbb{C}^{K \times K}` (`K = K_MODULES = 6` módulos GWT):
//!
//! ```text
//!     \rho' = (M_m \rho M_m^\dagger) / Tr(M_m^\dagger M_m \rho)
//! ```
//!
//! Sin modificar ningún byte de los crates congelados (`trilayer_consciousness`,
//! `marcus_neurosymbolic`, `aura-engine/crates`) y sin dependencias externas nuevas.

#![allow(clippy::needless_range_loop)]

use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use trilayer_consciousness::layer1_gwt::K_MODULES;
use trilayer_consciousness::rng::sha256_f64_slice;

const DIM2: usize = 2 * K_MODULES;

/// Número complejo de doble precisión.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct C64 {
    pub re: f64,
    pub im: f64,
}

impl C64 {
    pub const ZERO: Self = Self { re: 0.0, im: 0.0 };
    pub const ONE: Self = Self { re: 1.0, im: 0.0 };

    #[inline]
    pub fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }

    #[inline]
    pub fn exp_i(theta: f64) -> Self {
        Self {
            re: theta.cos(),
            im: theta.sin(),
        }
    }

    #[inline]
    pub fn add(self, rhs: Self) -> Self {
        Self {
            re: self.re + rhs.re,
            im: self.im + rhs.im,
        }
    }

    #[inline]
    pub fn sub(self, rhs: Self) -> Self {
        Self {
            re: self.re - rhs.re,
            im: self.im - rhs.im,
        }
    }

    #[inline]
    pub fn mul(self, rhs: Self) -> Self {
        Self {
            re: self.re * rhs.re - self.im * rhs.im,
            im: self.re * rhs.im + self.im * rhs.re,
        }
    }

    #[inline]
    pub fn scale(self, s: f64) -> Self {
        Self {
            re: self.re * s,
            im: self.im * s,
        }
    }

    #[inline]
    pub fn div_real(self, d: f64) -> Self {
        Self {
            re: self.re / d,
            im: self.im / d,
        }
    }

    #[inline]
    pub fn conj(self) -> Self {
        Self {
            re: self.re,
            im: -self.im,
        }
    }

    #[inline]
    pub fn norm_sq(self) -> f64 {
        self.re * self.re + self.im * self.im
    }

    #[inline]
    pub fn norm(self) -> f64 {
        self.norm_sq().sqrt()
    }
}

/// Matriz compleja `K_MODULES × K_MODULES` (`6 × 6`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MatC {
    pub data: [[C64; K_MODULES]; K_MODULES],
}

impl Default for MatC {
    fn default() -> Self {
        Self::maximally_mixed()
    }
}

impl MatC {
    pub fn zero() -> Self {
        Self {
            data: [[C64::ZERO; K_MODULES]; K_MODULES],
        }
    }

    pub fn identity() -> Self {
        let mut m = Self::zero();
        for i in 0..K_MODULES {
            m.data[i][i] = C64::ONE;
        }
        m
    }

    pub fn maximally_mixed() -> Self {
        let mut m = Self::zero();
        let p = 1.0 / K_MODULES as f64;
        for i in 0..K_MODULES {
            m.data[i][i] = C64::new(p, 0.0);
        }
        m
    }

    #[allow(dead_code)]
    pub fn projector(k: usize) -> Self {
        let mut m = Self::zero();
        m.data[k % K_MODULES][k % K_MODULES] = C64::ONE;
        m
    }

    pub fn add(&self, rhs: &Self) -> Self {
        let mut out = Self::zero();
        for i in 0..K_MODULES {
            for j in 0..K_MODULES {
                out.data[i][j] = self.data[i][j].add(rhs.data[i][j]);
            }
        }
        out
    }

    pub fn sub(&self, rhs: &Self) -> Self {
        let mut out = Self::zero();
        for i in 0..K_MODULES {
            for j in 0..K_MODULES {
                out.data[i][j] = self.data[i][j].sub(rhs.data[i][j]);
            }
        }
        out
    }

    pub fn scale(&self, s: f64) -> Self {
        let mut out = Self::zero();
        for i in 0..K_MODULES {
            for j in 0..K_MODULES {
                out.data[i][j] = self.data[i][j].scale(s);
            }
        }
        out
    }

    pub fn dagger(&self) -> Self {
        let mut out = Self::zero();
        for i in 0..K_MODULES {
            for j in 0..K_MODULES {
                out.data[j][i] = self.data[i][j].conj();
            }
        }
        out
    }

    pub fn matmul(&self, rhs: &Self) -> Self {
        let mut out = Self::zero();
        for i in 0..K_MODULES {
            for j in 0..K_MODULES {
                let mut acc = C64::ZERO;
                for k in 0..K_MODULES {
                    acc = acc.add(self.data[i][k].mul(rhs.data[k][j]));
                }
                out.data[i][j] = acc;
            }
        }
        out
    }

    pub fn trace(&self) -> C64 {
        let mut acc = C64::ZERO;
        for i in 0..K_MODULES {
            acc = acc.add(self.data[i][i]);
        }
        acc
    }

    pub fn diag_real(&self) -> [f64; K_MODULES] {
        let mut d = [0.0; K_MODULES];
        for i in 0..K_MODULES {
            d[i] = self.data[i][i].re;
        }
        d
    }

    pub fn hermitize(&mut self) {
        for i in 0..K_MODULES {
            self.data[i][i] = C64::new(self.data[i][i].re, 0.0);
            for j in (i + 1)..K_MODULES {
                let avg = self.data[i][j].add(self.data[j][i].conj()).scale(0.5);
                self.data[i][j] = avg;
                self.data[j][i] = avg.conj();
            }
        }
    }

    pub fn frobenius_norm_diff(&self, other: &Self) -> f64 {
        let mut s = 0.0;
        for i in 0..K_MODULES {
            for j in 0..K_MODULES {
                s += self.data[i][j].sub(other.data[i][j]).norm_sq();
            }
        }
        s.sqrt()
    }

    pub fn hermiticity_error(&self) -> f64 {
        self.frobenius_norm_diff(&self.dagger())
    }

    pub fn trace_error(&self) -> f64 {
        let tr = self.trace();
        ((tr.re - 1.0).powi(2) + tr.im * tr.im).sqrt()
    }

    /// Embebe una matriz Hermitiana `A = R + iI` en `B = [[R, -I], [I, R]]` (real simétrica `12×12`)
    /// y diagonaliza exactamente mediante rotaciones de Jacobi.
    fn jacobi_real_embedding(&self) -> ([f64; DIM2], [[f64; DIM2]; DIM2]) {
        let mut a = [[0.0_f64; DIM2]; DIM2];
        let mut q = [[0.0_f64; DIM2]; DIM2];
        for i in 0..DIM2 {
            q[i][i] = 1.0;
        }
        let mut sym = self.clone();
        sym.hermitize();
        for i in 0..K_MODULES {
            for j in 0..K_MODULES {
                let re = sym.data[i][j].re;
                let im = sym.data[i][j].im;
                a[i][j] = re;
                a[i][j + K_MODULES] = -im;
                a[i + K_MODULES][j] = im;
                a[i + K_MODULES][j + K_MODULES] = re;
            }
        }

        for _sweep in 0..80 {
            let mut off_norm_sq = 0.0;
            for p in 0..DIM2 {
                for r in (p + 1)..DIM2 {
                    off_norm_sq += a[p][r] * a[p][r];
                }
            }
            if off_norm_sq.sqrt() < 1e-14 {
                break;
            }

            for p in 0..DIM2 {
                for r in (p + 1)..DIM2 {
                    let apq = a[p][r];
                    if apq.abs() < 1e-15 {
                        continue;
                    }
                    let app = a[p][p];
                    let arr = a[r][r];
                    let tau = (arr - app) / (2.0 * apq);
                    let t = if tau >= 0.0 {
                        1.0 / (tau + (1.0 + tau * tau).sqrt())
                    } else {
                        -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                    };
                    let c = 1.0 / (1.0 + t * t).sqrt();
                    let s = t * c;

                    a[p][p] = app - t * apq;
                    a[r][r] = arr + t * apq;
                    a[p][r] = 0.0;
                    a[r][p] = 0.0;

                    for k in 0..DIM2 {
                        if k != p && k != r {
                            let akp = a[k][p];
                            let akr = a[k][r];
                            let np = c * akp - s * akr;
                            let nr = s * akp + c * akr;
                            a[k][p] = np;
                            a[p][k] = np;
                            a[k][r] = nr;
                            a[r][k] = nr;
                        }
                        let qkp = q[k][p];
                        let qkr = q[k][r];
                        q[k][p] = c * qkp - s * qkr;
                        q[k][r] = s * qkp + c * qkr;
                    }
                }
            }
        }

        let mut eig = [0.0_f64; DIM2];
        for i in 0..DIM2 {
            eig[i] = a[i][i];
        }
        (eig, q)
    }

    /// Eigenvalores exactos de una matriz Hermitiana `K × K` (inmune a degeneraciones).
    pub fn hermitian_eigenvalues(&self) -> [f64; K_MODULES] {
        let (mut eig2, _) = self.jacobi_real_embedding();
        eig2.sort_by(|a, b| a.total_cmp(b));
        let mut out = [0.0_f64; K_MODULES];
        for j in 0..K_MODULES {
            out[j] = 0.5 * (eig2[2 * j] + eig2[2 * j + 1]);
        }
        out
    }

    /// Exponencial unitaria exacta `U(dt) = exp(-i H dt)` para cualquier `H = H^\dagger`.
    /// Usa `U = (C_R + S_I) + i (C_I - S_R)` sobre `B_H = Q Λ Q^T`, 100% estable ante degeneraciones.
    pub fn unitary_exp_minus_i_dt(h: &Self, dt: f64) -> Self {
        let (eig2, q) = h.jacobi_real_embedding();
        let mut cos_l = [0.0_f64; DIM2];
        let mut sin_l = [0.0_f64; DIM2];
        for k in 0..DIM2 {
            let ang = eig2[k] * dt;
            cos_l[k] = ang.cos();
            sin_l[k] = ang.sin();
        }
        let mut u = Self::zero();
        for r in 0..K_MODULES {
            for c in 0..K_MODULES {
                let mut c_r = 0.0;
                let mut c_i = 0.0;
                let mut s_r = 0.0;
                let mut s_i = 0.0;
                for k in 0..DIM2 {
                    let qc = q[c][k];
                    let qr = q[r][k];
                    let qrk = q[r + K_MODULES][k];
                    let ck = cos_l[k];
                    let sk = sin_l[k];
                    c_r += qr * ck * qc;
                    c_i += qrk * ck * qc;
                    s_r += qr * sk * qc;
                    s_i += qrk * sk * qc;
                }
                u.data[r][c] = C64::new(c_r + s_i, c_i - s_r);
            }
        }
        u
    }

    /// Aplica una función escalar real `f` a una matriz Hermitiana `A = Q Λ Q^T` usando
    /// el embedding real simétrico `12×12` de Jacobi (inmune a eigenvalores degenerados).
    pub fn hermitian_func<F: Fn(f64) -> f64>(&self, f: F) -> Self {
        let (eig2, q) = self.jacobi_real_embedding();
        let mut f_vals = [0.0_f64; DIM2];
        for k in 0..DIM2 {
            f_vals[k] = f(eig2[k]);
        }
        let mut out = Self::zero();
        for r in 0..K_MODULES {
            for c in 0..K_MODULES {
                let mut re = 0.0;
                let mut im = 0.0;
                for k in 0..DIM2 {
                    let qc = q[c][k];
                    let fk = f_vals[k];
                    re += q[r][k] * fk * qc;
                    im += q[r + K_MODULES][k] * fk * qc;
                }
                out.data[r][c] = C64::new(re, im);
            }
        }
        out.hermitize();
        out
    }

    /// Raíz cuadrada Hermitiana semidefinida positiva `A^{1/2}`.
    pub fn hermitian_sqrt(&self) -> Self {
        self.hermitian_func(|l| l.max(0.0).sqrt())
    }

    /// Raíz cuadrada inversa Hermitiana `A^{-1/2}` (con piso `1e-9` como `micelio_povm.py`).
    pub fn hermitian_inv_sqrt(&self) -> Self {
        self.hermitian_func(|l| 1.0 / l.max(1e-9).sqrt())
    }

    /// Proyecta a una matriz de densidad válida (Hermitiana, PSD, `Tr(rho) == 1`).
    pub fn sanitize_density_matrix(&self) -> Self {
        let mut h = self.clone();
        h.hermitize();
        let mut psd = h.hermitian_func(|l| l.max(0.0));
        let tr = psd.trace().re;
        if !tr.is_finite() || tr <= 1e-12 {
            return Self::maximally_mixed();
        }
        psd = psd.scale(1.0 / tr);
        psd.hermitize();
        psd
    }

    pub fn min_eigenvalue(&self) -> f64 {
        self.hermitian_eigenvalues()
            .into_iter()
            .fold(f64::INFINITY, f64::min)
    }

    pub fn von_neumann_entropy(&self) -> f64 {
        let eigs = self.hermitian_eigenvalues();
        let mut h = 0.0;
        for &l in &eigs {
            let lc = l.max(0.0);
            if lc > 1e-15 {
                h -= lc * lc.ln();
            }
        }
        h.max(0.0)
    }

    pub fn purity(&self) -> f64 {
        self.matmul(self).trace().re.clamp(0.0, 1.0 + 1e-9)
    }

    pub fn coherence_l1(&self) -> f64 {
        let mut s = 0.0;
        for i in 0..K_MODULES {
            for j in 0..K_MODULES {
                if i != j {
                    s += self.data[i][j].norm();
                }
            }
        }
        s
    }

    pub fn is_finite(&self) -> bool {
        for i in 0..K_MODULES {
            for j in 0..K_MODULES {
                if !self.data[i][j].re.is_finite() || !self.data[i][j].im.is_finite() {
                    return false;
                }
            }
        }
        true
    }
}

/// Distancia de traza exacta `D(a, b) = (1/2) \sum_j |\lambda_j(a - b)|`.
pub fn trace_distance(a: &MatC, b: &MatC) -> f64 {
    let mut diff = a.sub(b);
    diff.hermitize();
    let eigs = diff.hermitian_eigenvalues();
    0.5 * eigs.iter().map(|v| v.abs()).sum::<f64>()
}

/// Construye el operador de Kraus `M_m(eta)` asociado al efecto POVM continuo:
/// `E_m(eta) = eta * |m><m| + ((1 - eta) / K) * I_K`, `M_m = diag(e^{i \phi_k} sqrt(E_m[k,k]))`.
pub fn build_povm_kraus(outcome_m: usize, eta: f64, phases: &[f64; K_MODULES]) -> MatC {
    let e = eta.clamp(0.05, 0.999);
    let m_idx = outcome_m % K_MODULES;
    let base = (1.0 - e) / K_MODULES as f64;
    let mut op = MatC::zero();
    for k in 0..K_MODULES {
        let eff = if k == m_idx { e + base } else { base };
        let amp = eff.max(0.0).sqrt();
        op.data[k][k] = C64::exp_i(phases[k]).scale(amp);
    }
    op
}

/// Verifica completitud POVM: `||\sum_{m=0}^{K-1} M_m^\dagger M_m - I_K||_F`.
pub fn povm_completeness_error(eta: f64, phases: &[f64; K_MODULES]) -> f64 {
    let mut sum = MatC::zero();
    for m in 0..K_MODULES {
        let mk = build_povm_kraus(m, eta, phases);
        sum = sum.add(&mk.dagger().matmul(&mk));
    }
    sum.frobenius_norm_diff(&MatC::identity())
}

/// Actualización exacta de Kraus / Lüders:
///
/// `\rho' = (M_m \rho M_m^\dagger) / Tr(M_m^\dagger M_m \rho)`
///
/// Retorna `(rho_prime, prob_m, surprise_nags)`.
pub fn kraus_luders_update(rho: &MatC, m_op: &MatC) -> (MatC, f64, f64) {
    let m_dag = m_op.dagger();
    let e_op = m_dag.matmul(m_op);
    let p_m = e_op.matmul(rho).trace().re.max(1e-15);
    let num = m_op.matmul(rho).matmul(&m_dag);
    let mut rho_prime = num.scale(1.0 / p_m);
    rho_prime.hermitize();
    let tr = rho_prime.trace().re;
    if (tr - 1.0).abs() > 1e-13 && tr > 1e-15 {
        rho_prime = rho_prime.scale(1.0 / tr);
    }
    let surprise = -p_m.clamp(1e-15, 1.0).ln();
    (rho_prime, p_m.clamp(0.0, 1.0), surprise)
}

/// Régimen de arbitraje Zenón / Anti-Zenón controlado por `(\alpha, \beta, \gamma)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum ZenoRegime {
    ZenoHold,
    WeakSuperposition,
    AntiZenoExplore,
}

impl ZenoRegime {
    pub fn as_str(&self) -> &'static str {
        match self {
            ZenoRegime::ZenoHold => "ZENO_HOLD",
            ZenoRegime::WeakSuperposition => "WEAK_SUPERPOSITION",
            ZenoRegime::AntiZenoExplore => "ANTI_ZENO_EXPLORE",
        }
    }
}

/// Entrada por tick hacia el motor `KrausPovmEngine` desde `LivePersistentMind` + `metacog`.
#[derive(Clone, Debug)]
pub struct KrausStepInput {
    pub tick: usize,
    pub observed_module: usize,
    pub epistemic_uncertainty: [f64; K_MODULES],
    pub ior_penalties: [f64; K_MODULES],
    pub top_down_reorient: [f64; K_MODULES],
    pub top_down_inhibition: [f64; K_MODULES],
    pub kuramoto_coherence: f64,
    pub meta_p_correct: f64,
    pub meta_epistemic_uncertainty: f64,
    pub dual_head_js: f64,
    pub contradiction: f64,
    pub loop_detected: bool,
    pub lamp_strength_override: Option<f64>,
    pub zeno_dt_override: Option<f64>,
    pub shadow_kick_module: Option<(usize, f64)>,
}

/// Marco histórico para medición retrospectiva Two-State Vector (retardo `\Delta = 2` ticks).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TrailFrame {
    pub tick: usize,
    pub rho_post: MatC,
    pub step_op: MatC, // L_t = M_m(eta_t) * U_t
    pub observed_module: usize,
    pub eta: f64,
}

/// Salida diagnóstica completa de un tick Kraus / POVM + Medición Débil + Zenón.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct KrausStepReport {
    pub eta: f64,
    pub dt: f64,
    pub regime: ZenoRegime,
    pub alpha_zeno: f64,
    pub beta_weak: f64,
    pub gamma_ior: f64,
    pub prob_m: f64,
    pub kraus_surprise: f64,
    pub von_neumann_entropy: f64,
    pub purity: f64,
    pub coherence_l1: f64,
    pub coherence_preservation: f64,
    pub shadow_mass: f64,
    pub trace_excluded_flux: f64,
    pub backaction_trace_dist: f64,
    pub zeno_survival_prob: f64,
    pub thermal_trail: f64,
    pub retro_valid: bool,
    pub retro_shadow_shift: f64,
    pub retro_imag_norm: f64,
    pub retro_weak_values_re: [f64; K_MODULES],
    pub retro_weak_values_im: [f64; K_MODULES],
    pub anomalous_weak_value: bool,
    pub povm_completeness_err: f64,
    pub rho_diag: [f64; K_MODULES],
    pub recommended_ior_boost: f64,
    pub recommended_focus_module: usize,
    pub dwell_ticks: usize,
}

/// Motor persistente de densidad cuántico-informacional Kraus / POVM + Zenón / Anti-Zenón.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct KrausPovmEngine {
    pub rho: MatC,
    pub alpha_zeno: f64,
    pub beta_weak: f64,
    pub gamma_ior: f64,
    pub last_eta: f64,
    pub last_dt: f64,
    pub last_regime: ZenoRegime,
    pub last_thermal_trail: f64,
    pub last_retro_re: [f64; K_MODULES],
    pub last_retro_im: [f64; K_MODULES],
    pub last_anomalous: bool,
    pub last_povm_err: f64,
    pub dwell_ticks: usize,
    pub last_module: Option<usize>,
    pub total_steps: usize,
    pub trail: VecDeque<TrailFrame>,
}

impl Default for KrausPovmEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl KrausPovmEngine {
    pub fn new() -> Self {
        Self {
            rho: MatC::maximally_mixed(),
            alpha_zeno: 1.0 / 3.0,
            beta_weak: 1.0 / 3.0,
            gamma_ior: 1.0 / 3.0,
            last_eta: 0.45,
            last_dt: 0.45,
            last_regime: ZenoRegime::WeakSuperposition,
            last_thermal_trail: 0.0,
            last_retro_re: [1.0 / K_MODULES as f64; K_MODULES],
            last_retro_im: [0.0; K_MODULES],
            last_anomalous: false,
            last_povm_err: 0.0,
            dwell_ticks: 0,
            last_module: None,
            total_steps: 0,
            trail: VecDeque::with_capacity(4),
        }
    }

    /// Ejecuta un ciclo completo:
    /// 1. Arbitraje metacognitivo `(\alpha, \beta, \gamma)` -> fuerza `eta` e intervalo `dt`.
    /// 2. Evolución oscura unitaria `U(dt) = exp(-i H_t dt)` (sin destruir superposición paralela).
    /// 3. Actualización exacta de Kraus / POVM `\rho' = M_m \rho_pre M_m^\dagger / Tr(M_m^\dagger M_m \rho_pre)`.
    /// 4. Medición retrospectiva Two-State Vector (rastro térmico con retardo `\Delta = 2` ticks).
    pub fn step(&mut self, inp: &KrausStepInput) -> KrausStepReport {
        let m = inp.observed_module % K_MODULES;
        let prev_m = self.last_module.unwrap_or(m);
        if self.last_module == Some(m) {
            self.dwell_ticks = self.dwell_ticks.saturating_add(1);
        } else {
            self.dwell_ticks = 1;
        }
        self.last_module = Some(m);
        self.total_steps = self.total_steps.saturating_add(1);

        let meta_p = inp.meta_p_correct.clamp(0.0, 1.0);
        let meta_u = inp.meta_epistemic_uncertainty.clamp(0.0, 1.0);
        let dual_js = inp.dual_head_js.clamp(0.0, 1.0);
        let contra = inp.contradiction.clamp(0.0, 1.0);
        let kuramoto = inp.kuramoto_coherence.clamp(0.0, 1.0);
        let ior_m = inp.ior_penalties[m].clamp(0.0, 3.0);

        // 1. Arbitraje metacognitivo (\alpha, \beta, \gamma)
        let alpha_raw = (0.15 + 0.95 * meta_p * (1.0 - contra) * (1.0 - 0.6 * meta_u))
            * if inp.loop_detected { 0.25 } else { 1.0 };
        let beta_raw =
            0.15 + 0.85 * meta_u + 0.65 * dual_js + 0.35 * self.last_thermal_trail.min(1.0);
        let gamma_raw = 0.08
            + 0.30 * ior_m
            + 0.22 * (self.dwell_ticks.saturating_sub(1) as f64).min(4.0)
            + if inp.loop_detected { 0.95 } else { 0.0 }
            + 0.45 * contra;

        let abg_sum = (alpha_raw + beta_raw + gamma_raw).max(1e-12);
        let alpha_n = alpha_raw / abg_sum;
        let beta_n = beta_raw / abg_sum;
        let gamma_n = gamma_raw / abg_sum;

        let eta = inp
            .lamp_strength_override
            .unwrap_or(0.10 + 0.84 * alpha_n - 0.32 * beta_n - 0.32 * gamma_n)
            .clamp(0.08, 0.96);
        let dt = inp
            .zeno_dt_override
            .unwrap_or(0.12 + 0.85 * beta_n + 1.10 * gamma_n - 0.08 * alpha_n)
            .clamp(0.08, 1.55);

        let regime = if eta >= 0.65 {
            ZenoRegime::ZenoHold
        } else if eta <= 0.30 || gamma_n >= 0.42 {
            ZenoRegime::AntiZenoExplore
        } else {
            ZenoRegime::WeakSuperposition
        };

        // 2. Hamiltoniano cognitivo oscuro H_t (Hermitiano exacto)
        let mut h = MatC::zero();
        let inv_sqrt_k = 1.0 / (K_MODULES as f64).sqrt();
        for k in 0..K_MODULES {
            let diag = 0.35 * inp.top_down_inhibition[k] + 0.25 * inp.ior_penalties[k]
                - 0.40 * inp.top_down_reorient[k]
                - 0.30 * inp.epistemic_uncertainty[k];
            h.data[k][k] = C64::new(diag, 0.0);
        }
        for j in 0..K_MODULES {
            for k in (j + 1)..K_MODULES {
                let amp = (0.55 + 0.36 * kuramoto + 0.34 * gamma_n) * inv_sqrt_k;
                let theta = 0.45 * ((k - j) as f64)
                    + 0.60 * (inp.epistemic_uncertainty[k] - inp.epistemic_uncertainty[j]);
                let entry = C64::exp_i(theta).scale(amp);
                h.data[j][k] = entry;
                h.data[k][j] = entry.conj();
            }
        }

        // Perturbación coherente transitoria en módulo sombra (solo cuando se solicita en experimento)
        if let Some((k_s, kick_amp)) = inp.shadow_kick_module {
            let ks = k_s % K_MODULES;
            let amp = kick_amp.clamp(-2.5, 2.5);
            for j in 0..K_MODULES {
                if j != ks {
                    // Acoplamiento quiral fuerte hacia el módulo sombra para generar firma de interferencia
                    let phase = 1.15 + 0.35 * j as f64;
                    let delta = C64::exp_i(phase).scale(amp * inv_sqrt_k);
                    h.data[j][ks] = h.data[j][ks].add(delta);
                    h.data[ks][j] = h.data[j][ks].conj();
                }
            }
            h.hermitize();
        }

        let u_mat = MatC::unitary_exp_minus_i_dt(&h, dt);
        let mut rho_pre = u_mat.matmul(&self.rho).matmul(&u_mat.dagger());
        rho_pre.hermitize();

        let pre_diag = rho_pre.diag_real();
        let zeno_survival_prob = pre_diag[prev_m].clamp(0.0, 1.0);
        let shadow_mass = (1.0 - pre_diag[m]).clamp(0.0, 1.0);
        let coh_before = rho_pre.coherence_l1();

        // 3. Construcción POVM y actualización exacta Kraus / Lüders
        let mut phases = [0.0_f64; K_MODULES];
        for k in 0..K_MODULES {
            phases[k] = 0.20 * (inp.epistemic_uncertainty[k] - inp.ior_penalties[k]);
        }
        let povm_err = povm_completeness_error(eta, &phases);
        let m_op = build_povm_kraus(m, eta, &phases);
        let (rho_prime, prob_m, kraus_surprise) = kraus_luders_update(&rho_pre, &m_op);

        let trace_excluded_flux = (1.0 - prob_m).clamp(0.0, 1.0);
        let backaction_trace_dist = trace_distance(&rho_pre, &rho_prime);
        let coh_after = rho_prime.coherence_l1();
        let coherence_preservation = if coh_before > 1e-9 {
            (coh_after / coh_before).clamp(0.0, 2.0)
        } else {
            1.0
        };

        // 4. Medición retrospectiva Two-State Vector (retardo \Delta = 2 ticks)
        let step_op = m_op.matmul(&u_mat);
        if self.trail.len() >= 3 {
            self.trail.pop_front();
        }
        self.trail.push_back(TrailFrame {
            tick: inp.tick,
            rho_post: rho_prime.clone(),
            step_op,
            observed_module: m,
            eta,
        });

        let mut retro_valid = false;
        let mut retro_re = [0.0_f64; K_MODULES];
        let mut retro_im = [0.0_f64; K_MODULES];
        let mut retro_shadow_shift = 0.0;
        let mut retro_imag_norm = 0.0;
        let mut anomalous = false;

        if self.trail.len() == 3 {
            let old = &self.trail[0];
            let l1 = &self.trail[1].step_op;
            let l2 = &self.trail[2].step_op;
            let k_retro = l2.matmul(l1);
            let e_post = k_retro.dagger().matmul(&k_retro);
            let denom = e_post.matmul(&old.rho_post).trace().re;
            if denom > 1e-12 && denom.is_finite() {
                retro_valid = true;
                // Producto E_post * (\Pi_k * rho_post) solo usa fila k de rho_post y columna k de E_post
                let old_diag = old.rho_post.diag_real();
                for k in 0..K_MODULES {
                    let mut num = C64::ZERO;
                    for j in 0..K_MODULES {
                        num = num.add(e_post.data[j][k].mul(old.rho_post.data[k][j]));
                    }
                    let aw = num.div_real(denom);
                    retro_re[k] = aw.re;
                    retro_im[k] = aw.im;
                    if aw.re < -1e-4 || aw.re > 1.0 + 1e-4 {
                        anomalous = true;
                    }
                    if k != old.observed_module {
                        retro_shadow_shift += (aw.re - old_diag[k]).abs();
                    }
                    retro_imag_norm += aw.im.abs();
                }
            }
        } else {
            let d = rho_prime.diag_real();
            retro_re = d;
        }
        let thermal_trail = (retro_shadow_shift + retro_imag_norm).max(0.0);

        // Actualizar estado persistente
        self.rho = rho_prime;
        self.alpha_zeno = alpha_n;
        self.beta_weak = beta_n;
        self.gamma_ior = gamma_n;
        self.last_eta = eta;
        self.last_dt = dt;
        self.last_regime = regime;
        self.last_thermal_trail = thermal_trail;
        self.last_retro_re = retro_re;
        self.last_retro_im = retro_im;
        self.last_anomalous = anomalous;
        self.last_povm_err = povm_err;

        let rho_diag = self.rho.diag_real();
        let mut recommended_focus = 0usize;
        let mut best_d = f64::NEG_INFINITY;
        for (k, &dk) in rho_diag.iter().enumerate() {
            if dk > best_d {
                best_d = dk;
                recommended_focus = k;
            }
        }
        let recommended_ior_boost = if inp.loop_detected {
            0.95
        } else if regime == ZenoRegime::AntiZenoExplore && self.dwell_ticks >= 2 {
            (0.35 + 0.35 * gamma_n).min(0.85)
        } else {
            0.0
        };

        KrausStepReport {
            eta,
            dt,
            regime,
            alpha_zeno: alpha_n,
            beta_weak: beta_n,
            gamma_ior: gamma_n,
            prob_m,
            kraus_surprise,
            von_neumann_entropy: self.rho.von_neumann_entropy(),
            purity: self.rho.purity(),
            coherence_l1: self.rho.coherence_l1(),
            coherence_preservation,
            shadow_mass,
            trace_excluded_flux,
            backaction_trace_dist,
            zeno_survival_prob,
            thermal_trail,
            retro_valid,
            retro_shadow_shift,
            retro_imag_norm,
            retro_weak_values_re: retro_re,
            retro_weak_values_im: retro_im,
            anomalous_weak_value: anomalous,
            povm_completeness_err: povm_err,
            rho_diag,
            recommended_ior_boost,
            recommended_focus_module: recommended_focus,
            dwell_ticks: self.dwell_ticks,
        }
    }

    /// Relajación / decoherencia parcial en sueño desconectado hacia `I_K / K`,
    /// limpiando dwell y estela retrospectiva sin romper Hermiticidad, traza=1 ni PSD.
    pub fn sleep_decohere(&mut self, relax: f64) {
        let lam = relax.clamp(0.0, 1.0);
        let mm = MatC::maximally_mixed();
        self.rho = self.rho.scale(1.0 - lam).add(&mm.scale(lam));
        self.rho.hermitize();
        let tr = self.rho.trace().re;
        if tr > 1e-15 {
            self.rho = self.rho.scale(1.0 / tr);
        }
        self.dwell_ticks = 0;
        self.last_module = None;
        self.trail.clear();
        self.last_thermal_trail = 0.0;
        self.last_anomalous = false;
        self.last_retro_re = [1.0 / K_MODULES as f64; K_MODULES];
        self.last_retro_im = [0.0; K_MODULES];
    }

    /// Verifica todos los invariantes físicos de `\rho` y la completitud POVM.
    pub fn verify_invariants(&self) -> Result<(), String> {
        if !self.rho.is_finite() {
            return Err("rho contiene valores NaN o Inf".into());
        }
        let h_err = self.rho.hermiticity_error();
        if h_err > 1e-9 {
            return Err(format!("Hermiticidad violada: {h_err:.3e}"));
        }
        let tr_err = self.rho.trace_error();
        if tr_err > 1e-9 {
            return Err(format!("Traza != 1 violada: {tr_err:.3e}"));
        }
        let min_eig = self.rho.min_eigenvalue();
        if min_eig < -1e-9 {
            return Err(format!("Positividad PSD violada: min_eig={min_eig:.3e}"));
        }
        if self.last_povm_err > 1e-9 {
            return Err(format!(
                "Completitud POVM violada: err={:.3e}",
                self.last_povm_err
            ));
        }
        Ok(())
    }

    /// Hash criptográfico determinista SHA-256 (64 hex) sobre el estado completo Kraus/POVM.
    pub fn sha256_hash(&self) -> String {
        let mut buf: Vec<f64> = Vec::with_capacity(K_MODULES * K_MODULES * 2 + 128);
        for i in 0..K_MODULES {
            for j in 0..K_MODULES {
                buf.push(self.rho.data[i][j].re);
                buf.push(self.rho.data[i][j].im);
            }
        }
        buf.push(self.alpha_zeno);
        buf.push(self.beta_weak);
        buf.push(self.gamma_ior);
        buf.push(self.last_eta);
        buf.push(self.last_dt);
        buf.push(self.last_thermal_trail);
        buf.push(match self.last_regime {
            ZenoRegime::ZenoHold => 0.0,
            ZenoRegime::WeakSuperposition => 1.0,
            ZenoRegime::AntiZenoExplore => 2.0,
        });
        buf.push(self.last_anomalous as u8 as f64);
        buf.push(self.last_povm_err);
        buf.push(self.dwell_ticks as f64);
        buf.push(self.last_module.map_or(-1.0, |m| m as f64));
        buf.push(self.total_steps as f64);
        buf.extend_from_slice(&self.last_retro_re);
        buf.extend_from_slice(&self.last_retro_im);
        buf.push(self.trail.len() as f64);
        for f in &self.trail {
            buf.push(f.tick as f64);
            buf.push(f.observed_module as f64);
            buf.push(f.eta);
            for i in 0..K_MODULES {
                for j in 0..K_MODULES {
                    buf.push(f.rho_post.data[i][j].re);
                    buf.push(f.rho_post.data[i][j].im);
                    buf.push(f.step_op.data[i][j].re);
                    buf.push(f.step_op.data[i][j].im);
                }
            }
        }
        sha256_f64_slice(&buf)
    }

    pub fn status_json(&self) -> serde_json::Value {
        serde_json::json!({
            "rho_diag": self.rho.diag_real(),
            "eigenvalues": self.rho.hermitian_eigenvalues(),
            "min_eigenvalue": self.rho.min_eigenvalue(),
            "hermiticity_error": self.rho.hermiticity_error(),
            "trace_error": self.rho.trace_error(),
            "povm_completeness_error": self.last_povm_err,
            "von_neumann_entropy": self.rho.von_neumann_entropy(),
            "purity": self.rho.purity(),
            "coherence_l1": self.rho.coherence_l1(),
            "alpha_zeno": self.alpha_zeno,
            "beta_weak": self.beta_weak,
            "gamma_ior": self.gamma_ior,
            "last_eta": self.last_eta,
            "last_dt": self.last_dt,
            "last_regime": self.last_regime.as_str(),
            "last_thermal_trail": self.last_thermal_trail,
            "last_retro_weak_values_re": self.last_retro_re,
            "last_retro_weak_values_im": self.last_retro_im,
            "last_anomalous_weak_value": self.last_anomalous,
            "dwell_ticks": self.dwell_ticks,
            "total_steps": self.total_steps,
            "trail_len": self.trail.len(),
            "kraus_sha256": self.sha256_hash(),
        })
    }
}
