use crate::config::ArbiterParams;
use crate::state::mpo::QuantumState;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum ZenoRegime {
    ZenoFrozen,
    CriticalEdge,
    AntiZenoEscape,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MeasurementDecision {
    pub target_site: usize,
    pub strength_lambda: f64,
}

pub trait MetacognitiveArbiter {
    fn select_focus(&mut self, state: &dyn QuantumState, tick: u64) -> MeasurementDecision;
    fn update_from_outcome(&mut self, site: usize, surprise: f64, entropy_delta: f64);
    fn apply_retrodiction_correction(&mut self, trajectory_error: f64);
}

/// Árbitro metacognitivo Zenón / Anti-Zenón (especificación §3.4):
///   I_k(t+1) = (1 - decay) * I_k(t) + gamma * I[medido(k, t)]
///   lambda_k(t+1) = clamp(lambda_base + alpha * S_k(t) + beta * C_k(t) - I_k(t), l_min, l_max)
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ZenoArbiter {
    pub params: ArbiterParams,
    pub lambda_base: f64,
    pub lambda_min: f64,
    pub lambda_max: f64,
    pub inhibition: Vec<f64>,
    pub last_surprise: Vec<f64>,
    pub last_coherence: Vec<f64>,
    pub visit_counts: Vec<u64>,
    pub dwell_streak: u64,
    pub last_site: Option<usize>,
    pub regime_metric: f64,
    pub regime_label: ZenoRegime,
    pub last_lambda: f64,
}

impl ZenoArbiter {
    pub fn new(
        n_sites: usize,
        params: ArbiterParams,
        lambda_base: f64,
        lambda_min: f64,
        lambda_max: f64,
    ) -> Self {
        let n = n_sites.max(1);
        Self {
            params,
            lambda_base,
            lambda_min,
            lambda_max,
            inhibition: vec![0.0; n],
            last_surprise: vec![0.0; n],
            last_coherence: vec![1.0; n],
            visit_counts: vec![0; n],
            dwell_streak: 0,
            last_site: None,
            regime_metric: 0.0,
            regime_label: ZenoRegime::CriticalEdge,
            last_lambda: lambda_base.clamp(lambda_min, lambda_max),
        }
    }

    pub fn n_sites(&self) -> usize {
        self.inhibition.len()
    }

    pub fn sync_local_coherence(&mut self, coherences: &[f64]) {
        for (k, &c) in coherences.iter().enumerate() {
            if k < self.last_coherence.len() {
                self.last_coherence[k] = c.clamp(0.0, 1.0);
            }
        }
    }

    pub fn resize_absorb(&mut self) {
        self.inhibition.push(0.0);
        self.last_surprise.push(0.35);
        self.last_coherence.push(0.75);
        self.visit_counts.push(0);
    }

    pub fn resize_expel(&mut self, site: usize) {
        if site < self.inhibition.len() && self.inhibition.len() > 1 {
            self.inhibition.remove(site);
            self.last_surprise.remove(site);
            self.last_coherence.remove(site);
            self.visit_counts.remove(site);
            if let Some(last) = self.last_site {
                if last == site {
                    self.last_site = None;
                    self.dwell_streak = 0;
                } else if last > site {
                    self.last_site = Some(last - 1);
                }
            }
        }
    }

    pub fn effective_lambda_for_site(&self, site: usize) -> f64 {
        let s = self.last_surprise.get(site).copied().unwrap_or(0.0);
        let c = self.last_coherence.get(site).copied().unwrap_or(0.5);
        let inh = self.inhibition.get(site).copied().unwrap_or(0.0);
        let raw = self.lambda_base + self.params.alpha * s + self.params.beta * c - inh;
        raw.clamp(self.lambda_min, self.lambda_max)
    }
}

impl MetacognitiveArbiter for ZenoArbiter {
    fn select_focus(&mut self, state: &dyn QuantumState, tick: u64) -> MeasurementDecision {
        let n = self.inhibition.len().max(1);
        let mut best_k = 0usize;
        let mut best_score = f64::NEG_INFINITY;

        for k in 0..n {
            let bond_ent = if n <= 1 {
                0.0
            } else if k == 0 {
                state.entanglement_entropy(0)
            } else if k + 1 == n {
                state.entanglement_entropy(n - 2)
            } else {
                0.5 * (state.entanglement_entropy(k - 1) + state.entanglement_entropy(k))
            };
            let s_k = self.last_surprise[k];
            let c_k = self.last_coherence[k];
            let i_k = self.inhibition[k];
            // Acoplamiento de estabilización Zenón (beta) sobre el foco actual;
            // cuando gamma > 0 la inhibición I_k lo supera y expulsa el foco (Anti-Zenón).
            let zeno_hold = if self.last_site == Some(k) {
                0.35 * self.params.beta
            } else {
                0.0
            };
            // Desempate determinista suave para exploración ordenada en empates exactos
            let tie = 1e-6 * (1.0 - (((k as u64 + tick) % n as u64) as f64 / n as f64));
            let score =
                self.params.alpha * s_k + self.params.beta * c_k + 0.15 * bond_ent + zeno_hold
                    - i_k
                    + tie;
            if score > best_score {
                best_score = score;
                best_k = k;
            }
        }

        let strength_lambda = self.effective_lambda_for_site(best_k);
        self.last_lambda = strength_lambda;
        MeasurementDecision {
            target_site: best_k,
            strength_lambda,
        }
    }

    fn update_from_outcome(&mut self, site: usize, surprise: f64, entropy_delta: f64) {
        let n = self.inhibition.len();
        if site >= n {
            return;
        }
        let d_keep = (1.0 - self.params.decay).clamp(0.0, 1.0);
        for (k, inh) in self.inhibition.iter_mut().enumerate() {
            let hit = if k == site { 1.0 } else { 0.0 };
            *inh = (d_keep * *inh + self.params.gamma * hit).clamp(0.0, 4.0);
        }
        self.last_surprise[site] = surprise.clamp(0.0, 6.0);
        self.visit_counts[site] = self.visit_counts[site].saturating_add(1);

        if self.last_site == Some(site) {
            self.dwell_streak += 1;
        } else {
            self.last_site = Some(site);
            self.dwell_streak = 1;
        }

        // Métrica de régimen Zenón (> 0 congelamiento) vs Anti-Zenón (< 0 escape)
        let mean_inh: f64 = self.inhibition.iter().sum::<f64>() / (n.max(1) as f64);
        self.regime_metric = (self.last_lambda - 0.5) * 2.0
            + 0.15 * (self.dwell_streak as f64 - 1.0)
            - 0.65 * mean_inh
            - 0.25 * entropy_delta.max(0.0);
        self.regime_label = if (self.params.gamma <= 1e-9 && self.last_lambda >= 0.72)
            || self.regime_metric > 0.75
        {
            ZenoRegime::ZenoFrozen
        } else if self.regime_metric < -0.25 {
            ZenoRegime::AntiZenoEscape
        } else {
            ZenoRegime::CriticalEdge
        };
    }

    fn apply_retrodiction_correction(&mut self, trajectory_error: f64) {
        let err = trajectory_error.clamp(0.0, 1.0);
        // Si el error retrodictivo sube, incrementar exploración Anti-Zenón (gamma) y sensibilidad (alpha),
        // acotando suavemente la rigidez Zenón (beta).
        let lr = 0.04;
        self.params.alpha = (self.params.alpha + lr * (err - 0.18)).clamp(0.08, 1.25);
        self.params.beta = (self.params.beta - lr * 0.5 * (err - 0.20)).clamp(0.05, 1.00);
        if self.params.gamma > 0.0 {
            self.params.gamma = (self.params.gamma + lr * (err - 0.16)).clamp(0.05, 1.20);
        }
    }
}
