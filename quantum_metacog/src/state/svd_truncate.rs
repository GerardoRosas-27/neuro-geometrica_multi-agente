use crate::config::StateError;

#[derive(Debug, Clone)]
pub struct TruncatedSvdReal {
    pub u: Vec<f64>,  // [m, rank] row-major
    pub s: Vec<f64>,  // [rank] descending
    pub vt: Vec<f64>, // [rank, n] row-major
    pub m: usize,
    pub n: usize,
    pub rank: usize,
    pub truncation_error: f64,
}

fn transpose_row_major(a: &[f64], m: usize, n: usize) -> Vec<f64> {
    let mut out = vec![0.0; m * n];
    for r in 0..m {
        for c in 0..n {
            out[c * m + r] = a[r * n + c];
        }
    }
    out
}

/// SVD real mediante rotaciones de Jacobi unilaterales (Hestenes) sobre columnas.
/// No forma A^T A, por lo que preserva precisión cercana a epsilon de máquina incluso
/// en valores singulares pequeños.
type SvdFactors = (Vec<f64>, Vec<f64>, Vec<f64>);

fn svd_tall_jacobi(a: &[f64], m: usize, n: usize) -> Result<SvdFactors, StateError> {
    debug_assert!(m >= n);
    if a.iter().any(|x| !x.is_finite()) {
        return Err(StateError::NonFiniteNumerical("svd_tall_jacobi input"));
    }

    // Trabajamos con columnas contiguas: cols[j][i] = A[i, j]
    let mut w = vec![0.0_f64; n * m];
    let mut v = vec![0.0_f64; n * n];
    for j in 0..n {
        for i in 0..m {
            w[j * m + i] = a[i * n + j];
        }
        v[j * n + j] = 1.0;
    }

    let eps = 1e-14_f64;
    let max_sweeps = 120usize;
    let mut converged = n <= 1;

    for _sweep in 0..max_sweeps {
        let mut max_rel = 0.0_f64;
        for p in 0..n {
            for q in (p + 1)..n {
                let mut app = 0.0_f64;
                let mut aqq = 0.0_f64;
                let mut apq = 0.0_f64;
                let wp = &w[p * m..(p + 1) * m];
                let wq = &w[q * m..(q + 1) * m];
                for i in 0..m {
                    let x = wp[i];
                    let y = wq[i];
                    app += x * x;
                    aqq += y * y;
                    apq += x * y;
                }
                let denom = (app * aqq).sqrt();
                if denom <= 1e-30 {
                    continue;
                }
                let rel = apq.abs() / denom;
                if rel > max_rel {
                    max_rel = rel;
                }
                if rel <= eps {
                    continue;
                }

                let zeta = (aqq - app) / (2.0 * apq);
                let t = if zeta >= 0.0 {
                    1.0 / (zeta + (1.0 + zeta * zeta).sqrt())
                } else {
                    -1.0 / (-zeta + (1.0 + zeta * zeta).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = c * t;

                for i in 0..m {
                    let wp_i = w[p * m + i];
                    let wq_i = w[q * m + i];
                    w[p * m + i] = c * wp_i - s * wq_i;
                    w[q * m + i] = s * wp_i + c * wq_i;
                }
                for i in 0..n {
                    let vp_i = v[p * n + i];
                    let vq_i = v[q * n + i];
                    v[p * n + i] = c * vp_i - s * vq_i;
                    v[q * n + i] = s * vp_i + c * vq_i;
                }
            }
        }
        if max_rel <= eps {
            converged = true;
            break;
        }
    }

    if !converged {
        // Verificar tolerancia ligeramente relajada para evitar fallos en espectros degenerados
        let mut max_rel = 0.0_f64;
        for p in 0..n {
            for q in (p + 1)..n {
                let mut app = 0.0_f64;
                let mut aqq = 0.0_f64;
                let mut apq = 0.0_f64;
                for i in 0..m {
                    let x = w[p * m + i];
                    let y = w[q * m + i];
                    app += x * x;
                    aqq += y * y;
                    apq += x * y;
                }
                let denom = (app * aqq).sqrt();
                if denom > 1e-30 {
                    max_rel = max_rel.max(apq.abs() / denom);
                }
            }
        }
        if max_rel > 1e-9 {
            return Err(StateError::SvdConvergenceFailure);
        }
    }

    let mut sigmas: Vec<(f64, usize)> = Vec::with_capacity(n);
    for j in 0..n {
        let mut norm2 = 0.0_f64;
        for i in 0..m {
            let x = w[j * m + i];
            norm2 += x * x;
        }
        sigmas.push((norm2.sqrt(), j));
    }
    sigmas.sort_by(|a, b| b.0.total_cmp(&a.0));

    let mut u = vec![0.0_f64; m * n];
    let mut s = vec![0.0_f64; n];
    let mut vt = vec![0.0_f64; n * n];

    for (out_k, &(sigma, src_j)) in sigmas.iter().enumerate() {
        s[out_k] = sigma;
        if sigma > 1e-30 {
            let inv = 1.0 / sigma;
            for i in 0..m {
                u[i * n + out_k] = w[src_j * m + i] * inv;
            }
        }
        for i in 0..n {
            vt[out_k * n + i] = v[src_j * n + i];
        }
    }

    Ok((u, s, vt))
}

/// SVD truncada de una matriz real `a` de forma `[m, n]` (row-major).
/// Retiene hasta `max_rank` valores singulares mayores que `cutoff` (mínimo 1 si existe > 0).
pub fn svd_truncate_real(
    a: &[f64],
    m: usize,
    n: usize,
    max_rank: usize,
    cutoff: f64,
) -> Result<TruncatedSvdReal, StateError> {
    if a.len() != m * n {
        return Err(StateError::InvalidDimension {
            expected: m * n,
            got: a.len(),
        });
    }
    if m == 0 || n == 0 {
        return Err(StateError::InvalidDimension {
            expected: 1,
            got: 0,
        });
    }

    let (u_full, s_full, vt_full, k_full) = if m >= n {
        let (u, s, vt) = svd_tall_jacobi(a, m, n)?;
        (u, s, vt, n)
    } else {
        let at = transpose_row_major(a, m, n);
        let (ut, s, vt_t) = svd_tall_jacobi(&at, n, m)?;
        // A = (U_t * S * V_t^T)^T = V_t * S * U_t^T
        let u = transpose_row_major(&vt_t, m, m);
        let vt = transpose_row_major(&ut, n, m);
        (u, s, vt, m)
    };

    let cap = max_rank.max(1).min(k_full);
    let mut rank = s_full.iter().take(cap).filter(|&&sv| sv > cutoff).count();
    if rank == 0 {
        rank = 1;
    }

    let trunc_err2: f64 = s_full.iter().skip(rank).map(|sv| sv * sv).sum();
    let truncation_error = trunc_err2.sqrt();

    let mut u = vec![0.0_f64; m * rank];
    for r in 0..m {
        for k in 0..rank {
            u[r * rank + k] = u_full[r * k_full + k];
        }
    }
    let s = s_full[..rank].to_vec();
    let mut vt = vec![0.0_f64; rank * n];
    for k in 0..rank {
        for c in 0..n {
            vt[k * n + c] = vt_full[k * n + c];
        }
    }

    Ok(TruncatedSvdReal {
        u,
        s,
        vt,
        m,
        n,
        rank,
        truncation_error,
    })
}

/// Factorización QR económica real (A = Q * R) mediante Gram-Schmidt modificado con
/// reortogonalización. Devuelve `(q [m, k], r [k, n])` donde `k = min(m, n)`.
pub fn thin_qr_real(a: &[f64], m: usize, n: usize) -> (Vec<f64>, Vec<f64>, usize) {
    let k = m.min(n);
    let mut q_cols = vec![0.0_f64; k * m];
    let mut r = vec![0.0_f64; k * n];
    let mut q_rank = 0usize;

    for j in 0..n {
        let mut v = vec![0.0_f64; m];
        for i in 0..m {
            v[i] = a[i * n + j];
        }
        // Dos pasadas de MGS para estabilidad numérica
        for _pass in 0..2 {
            for p in 0..q_rank {
                let mut dot = 0.0_f64;
                let qp = &q_cols[p * m..(p + 1) * m];
                for i in 0..m {
                    dot += qp[i] * v[i];
                }
                r[p * n + j] += dot;
                for i in 0..m {
                    v[i] -= dot * qp[i];
                }
            }
        }
        let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        if q_rank < k && norm > 1e-13 {
            let inv = 1.0 / norm;
            for i in 0..m {
                q_cols[q_rank * m + i] = v[i] * inv;
            }
            r[q_rank * n + j] = norm;
            q_rank += 1;
        }
    }

    let out_k = q_rank.max(1);
    let mut q = vec![0.0_f64; m * out_k];
    for p in 0..out_k {
        for i in 0..m {
            q[i * out_k + p] = q_cols[p * m + i];
        }
    }
    let mut r_out = vec![0.0_f64; out_k * n];
    for p in 0..out_k {
        for j in 0..n {
            r_out[p * n + j] = r[p * n + j];
        }
    }
    (q, r_out, out_k)
}

/// Entropía de entrelazamiento de von Neumann (proxy del rastro térmico en el corte)
/// calculada directamente desde los valores singulares normalizados:
///   S_ent = -sum_r sigma_tilde_r^2 * ln(sigma_tilde_r^2)
pub fn entanglement_entropy_from_singular_values(s: &[f64]) -> f64 {
    let norm2: f64 = s.iter().map(|x| x * x).sum();
    if norm2 <= 1e-30 {
        return 0.0;
    }
    let mut ent = 0.0_f64;
    for &sv in s {
        let p = (sv * sv) / norm2;
        if p > 1e-15 {
            ent -= p * p.ln();
        }
    }
    ent.max(0.0)
}
