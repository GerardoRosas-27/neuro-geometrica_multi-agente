use crate::config::StateError;
use crate::state::mpo::{MpoState, QuantumState};
use num_complex::Complex64;
use rand::Rng;
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MeasurementOutcome {
    pub site: usize,
    pub lambda: f64,
    pub outcome_m: usize,
    pub prob_m: f64,
    pub surprise: f64,
    pub completeness_err: f64,
}

/// Operadores de Kraus débiles para d = 2 (especificación §3.3):
///   M_0(lambda) = sqrt((1 + lambda)/2) |0><0| + sqrt((1 - lambda)/2) |1><1|
///   M_1(lambda) = sqrt((1 - lambda)/2) |0><0| + sqrt((1 + lambda)/2) |1><1|
/// Garantiza exactamente M_0^† M_0 + M_1^† M_1 = I.
#[derive(Debug, Clone)]
pub struct WeakPovm {
    pub lambda: f64,
    pub m0: [Complex64; 4],
    pub m1: [Complex64; 4],
}

impl WeakPovm {
    pub fn new(lambda: f64) -> Self {
        let lam = lambda.clamp(0.0, 1.0);
        let a_plus = ((1.0 + lam) * 0.5).sqrt();
        let a_minus = ((1.0 - lam) * 0.5).sqrt();
        let z = Complex64::new(0.0, 0.0);
        Self {
            lambda: lam,
            m0: [
                Complex64::new(a_plus, 0.0),
                z,
                z,
                Complex64::new(a_minus, 0.0),
            ],
            m1: [
                Complex64::new(a_minus, 0.0),
                z,
                z,
                Complex64::new(a_plus, 0.0),
            ],
        }
    }

    /// Verifica la relación de completitud `||M_0^† M_0 + M_1^† M_1 - I||_F`.
    pub fn completeness_error(&self) -> f64 {
        let mut sum = [Complex64::new(0.0, 0.0); 4];
        for op in [&self.m0, &self.m1] {
            for i in 0..2 {
                for j in 0..2 {
                    let mut acc = Complex64::new(0.0, 0.0);
                    for k in 0..2 {
                        acc += op[k * 2 + i].conj() * op[k * 2 + j];
                    }
                    sum[i * 2 + j] += acc;
                }
            }
        }
        let mut err2 = 0.0_f64;
        for i in 0..2 {
            for j in 0..2 {
                let target = if i == j { 1.0 } else { 0.0 };
                err2 += (sum[i * 2 + j] - Complex64::new(target, 0.0)).norm_sqr();
            }
        }
        err2.sqrt()
    }

    /// Calcula las probabilidades locales de Born `p(m) = Tr(M_m^† M_m rho_local)`.
    pub fn born_probabilities(&self, rho_local: &[Complex64]) -> [f64; 2] {
        let p00 = rho_local[0].re.max(0.0);
        let p11 = rho_local[3].re.max(0.0);
        let a = 0.5 * (1.0 + self.lambda);
        let b = 0.5 * (1.0 - self.lambda);
        let mut p0 = (a * p00 + b * p11).max(0.0);
        let mut p1 = (b * p00 + a * p11).max(0.0);
        let s = p0 + p1;
        if s > 1e-15 {
            p0 /= s;
            p1 /= s;
        } else {
            p0 = 0.5;
            p1 = 0.5;
        }
        [p0, p1]
    }

    /// Mide débilmente el sitio `site` usando el RNG determinista `ChaCha8Rng`,
    /// calcula sorpresa `-ln(p(m))` y actualiza el MPO con `M_m rho M_m^† / p(m)`.
    pub fn measure_site(
        &self,
        state: &mut MpoState,
        site: usize,
        rng: &mut ChaCha8Rng,
    ) -> Result<MeasurementOutcome, StateError> {
        let rho_loc = state.reduced_site_density(site)?;
        let probs = self.born_probabilities(&rho_loc);
        let u: f64 = rng.gen();
        let outcome_m = if u < probs[0] { 0 } else { 1 };
        let prob_m = probs[outcome_m].max(1e-15);
        let surprise = -prob_m.ln();
        let op = if outcome_m == 0 { &self.m0 } else { &self.m1 };
        let _applied_p = state.apply_kraus(site, op)?;
        Ok(MeasurementOutcome {
            site,
            lambda: self.lambda,
            outcome_m,
            prob_m,
            surprise,
            completeness_err: self.completeness_error(),
        })
    }
}
