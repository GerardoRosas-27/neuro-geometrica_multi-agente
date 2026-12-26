use crate::observation::povm::WeakPovm;
use num_complex::Complex64;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CausalRecord {
    pub tick: u64,
    pub node_k: usize,
    pub lambda: f64,
    pub outcome_m: usize,
    pub prob_fwd: f64,
    pub surprise: f64,
    pub local_rho: [Complex64; 4],
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RetrodictionReport {
    pub window_len: usize,
    pub trajectory_error: f64,
    pub mean_smoothed_prob: f64,
    pub max_shift: f64,
}

/// Búfer circular acotado de retrodicción diferida (especificación §3.5).
/// No altera jamás el pasado físico del sustrato; únicamente ejecuta un pase
/// retrodictivo de efecto cuántico (análogo a suavizado Rauch-Tung-Striebel /
/// formalismo de dos estados) sobre la ventana `[t - Delta, t]`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RetrodictionBuffer {
    pub capacity: usize,
    records: VecDeque<CausalRecord>,
}

impl RetrodictionBuffer {
    pub fn new(capacity: usize) -> Self {
        let cap = capacity.max(2);
        Self {
            capacity: cap,
            records: VecDeque::with_capacity(cap),
        }
    }

    pub fn push(&mut self, rec: CausalRecord) {
        if self.records.len() >= self.capacity {
            self.records.pop_front();
        }
        self.records.push_back(rec);
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.records.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }

    /// Ejecuta el pase retrodictivo adjunto sobre la ventana `[t - Delta, t]`
    /// propagando el efecto `E_t = M_{m_t}^† M_{m_t}` hacia atrás:
    ///   `E <- M_{m_tau}^† E M_{m_tau} / Tr(...)`
    pub fn run_backward_pass(
        &self,
        trigger_lambda: f64,
        trigger_outcome: usize,
    ) -> RetrodictionReport {
        if self.records.is_empty() {
            return RetrodictionReport {
                window_len: 0,
                trajectory_error: 0.0,
                mean_smoothed_prob: 0.5,
                max_shift: 0.0,
            };
        }

        let povm_t = WeakPovm::new(trigger_lambda);
        let mt = if trigger_outcome == 0 {
            &povm_t.m0
        } else {
            &povm_t.m1
        };
        // Efecto inicial E = M_t^† M_t
        let mut eff = [Complex64::new(0.0, 0.0); 4];
        for i in 0..2 {
            for j in 0..2 {
                let mut acc = Complex64::new(0.0, 0.0);
                for k in 0..2 {
                    acc += mt[k * 2 + i].conj() * mt[k * 2 + j];
                }
                eff[i * 2 + j] = acc;
            }
        }

        let mut err_sum = 0.0_f64;
        let mut prob_sum = 0.0_f64;
        let mut max_shift = 0.0_f64;
        let mut count = 0usize;

        for rec in self.records.iter().rev() {
            // Normalizar traza del efecto retrodictivo para estabilidad numérica
            let tr_e = (eff[0].re + eff[3].re).max(1e-15);
            let mut tr_er = 0.0_f64;
            for i in 0..2 {
                for j in 0..2 {
                    tr_er += (eff[i * 2 + j] * rec.local_rho[j * 2 + i]).re;
                }
            }
            let p_smooth = (tr_er / tr_e).clamp(0.0, 1.0);
            let shift = (p_smooth - rec.prob_fwd).abs();
            err_sum += shift;
            prob_sum += p_smooth;
            if shift > max_shift {
                max_shift = shift;
            }
            count += 1;

            // Propagar E hacia atrás: E_prev = M_tau^† E M_tau
            let povm = WeakPovm::new(rec.lambda);
            let m = if rec.outcome_m == 0 {
                &povm.m0
            } else {
                &povm.m1
            };
            let mut temp = [Complex64::new(0.0, 0.0); 4];
            for i in 0..2 {
                for j in 0..2 {
                    let mut acc = Complex64::new(0.0, 0.0);
                    for k in 0..2 {
                        acc += eff[i * 2 + k] * m[k * 2 + j];
                    }
                    temp[i * 2 + j] = acc;
                }
            }
            let mut next_eff = [Complex64::new(0.0, 0.0); 4];
            for i in 0..2 {
                for j in 0..2 {
                    let mut acc = Complex64::new(0.0, 0.0);
                    for k in 0..2 {
                        acc += m[k * 2 + i].conj() * temp[k * 2 + j];
                    }
                    next_eff[i * 2 + j] = acc;
                }
            }
            let ntr = (next_eff[0].re + next_eff[3].re).max(1e-15);
            for x in &mut next_eff {
                *x *= 1.0 / ntr;
            }
            eff = next_eff;
        }

        let denom = count.max(1) as f64;
        RetrodictionReport {
            window_len: count,
            trajectory_error: err_sum / denom,
            mean_smoothed_prob: prob_sum / denom,
            max_shift,
        }
    }
}
