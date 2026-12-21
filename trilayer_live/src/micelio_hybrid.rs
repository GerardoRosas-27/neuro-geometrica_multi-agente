//! Algoritmo Híbrido Cognitivo-Metacognitivo y POVM Coherente No-Diagonal
//! portado fielmente desde `GerardoRosas-27/agente-IA@exp/micelio-hybrid-metacognition`
//! (`micelio_povm.py` + `adaptive_algorithms.py`) hacia `ECHO-AST-3L-LIVE v7.0`.
//!
//! Separa explícitamente:
//!   1. **Distribución física de Born** (`born_probs`, 5 canales incluyendo `sombra`):
//!      `p_Born(m) = Tr(E_m \rho)`, con `E_m = S^{-1/2} A_m S^{-1/2}` y `\sum_m E_m = I`.
//!   2. **Política híbrida clásica-metacognitiva** (`policy_probs`, 4 canales activos):
//!      `score(c) = 1.35 * utility + 0.85 * epistemic + 0.20 * ln(aco) + 0.18 * ln(born)`
//!      `         + 0.12 * physarum_support - 0.75 * risk_penalty`
//!      seguida de `softmax(scores, T)` con temperatura adaptativa controlada por
//!      el error entre la recompensa esperada pre-acción y el resultado real observado.
//!
//! Actualización exacta de Kraus/POVM:
//!   `\rho' = (M_m \rho M_m^\dagger) / Tr(M_m^\dagger M_m \rho)`, `M_m = U_m E_m^{1/2}`.
//!
//! Sin dependencias externas nuevas y sin tocar ningún crate congelado.

#![allow(clippy::needless_range_loop)]

use crate::kraus_povm::{MatC, C64};
use rand::Rng;
use rand_xoshiro::Xoshiro256StarStar;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use trilayer_consciousness::layer1_gwt::K_MODULES;
use trilayer_consciousness::rng::{make_rng, sha256_f64_slice};

pub const MICELIO_N_ACTIVE: usize = 4;
pub const MICELIO_N_POVM: usize = 5;
pub const MICELIO_IMMUNE_DIM: usize = 4 * K_MODULES + 1; // 25
pub const MICELIO_MAX_CALIB_SAMPLES: usize = 256;

pub const MICELIO_CHANNELS: [&str; MICELIO_N_ACTIVE] =
    ["nutrientes", "explorar", "evitar", "conservar"];
#[allow(dead_code)]
pub const MICELIO_POVM_CHANNELS: [&str; MICELIO_N_POVM] =
    ["nutrientes", "explorar", "evitar", "conservar", "sombra"];

pub fn channel_index(name: &str) -> Option<usize> {
    match name {
        "nutrientes" | "commit" | "consolidar" => Some(0),
        "explorar" | "explore" => Some(1),
        "evitar" | "avoid" | "verify" => Some(2),
        "conservar" | "conserve" | "abstain" => Some(3),
        _ => None,
    }
}

/// Topología sectorial por defecto `2×3` sobre los `K_MODULES = 6` módulos GWT.
/// Vecinos 4-conexos con peso `1.0`, diagonales con peso `0.55`, diagonal `0.0`.
pub fn default_sector_adj() -> [[f64; K_MODULES]; K_MODULES] {
    let mut adj = [[0.0_f64; K_MODULES]; K_MODULES];
    let cols = 3usize;
    for i in 0..K_MODULES {
        let ri = (i / cols) as isize;
        let ci = (i % cols) as isize;
        for j in 0..K_MODULES {
            if i == j {
                continue;
            }
            let rj = (j / cols) as isize;
            let cj = (j % cols) as isize;
            let dr = (ri - rj).abs();
            let dc = (ci - cj).abs();
            if dr + dc == 1 {
                adj[i][j] = 1.0;
            } else if dr == 1 && dc == 1 {
                adj[i][j] = 0.55;
            }
        }
    }
    adj
}

#[inline]
fn normalise_vec(values: &[f64; K_MODULES]) -> [f64; K_MODULES] {
    let mut out = [0.0_f64; K_MODULES];
    let mut total = 0.0;
    for i in 0..K_MODULES {
        let v = if values[i].is_finite() {
            values[i].max(0.0)
        } else {
            0.0
        };
        out[i] = v;
        total += v;
    }
    if total <= 1e-12 {
        return [1.0 / K_MODULES as f64; K_MODULES];
    }
    for v in &mut out {
        *v /= total;
    }
    out
}

#[inline]
fn normalise_4(values: &[f64; MICELIO_N_ACTIVE]) -> [f64; MICELIO_N_ACTIVE] {
    let mut out = [0.0_f64; MICELIO_N_ACTIVE];
    let mut total = 0.0;
    for i in 0..MICELIO_N_ACTIVE {
        let v = if values[i].is_finite() {
            values[i].max(0.0)
        } else {
            0.0
        };
        out[i] = v;
        total += v;
    }
    if total <= 1e-12 {
        return [1.0 / MICELIO_N_ACTIVE as f64; MICELIO_N_ACTIVE];
    }
    for v in &mut out {
        *v /= total;
    }
    out
}

#[inline]
fn softmax_4(values: &[f64; MICELIO_N_ACTIVE], temperature: f64) -> [f64; MICELIO_N_ACTIVE] {
    let t = temperature.max(1e-4);
    let mut max_z = f64::NEG_INFINITY;
    let mut z = [0.0_f64; MICELIO_N_ACTIVE];
    for i in 0..MICELIO_N_ACTIVE {
        let v = values[i] / t;
        z[i] = v;
        if v > max_z {
            max_z = v;
        }
    }
    let mut exp_z = [0.0_f64; MICELIO_N_ACTIVE];
    for i in 0..MICELIO_N_ACTIVE {
        exp_z[i] = (z[i] - max_z).clamp(-60.0, 60.0).exp();
    }
    normalise_4(&exp_z)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum MicelioSelectionMode {
    #[default]
    MetaChampion,
    HybridSymTemp,
    Hybrid,
    Born,
    ClassicalSoftmax,
    NoFeedback,
}

impl MicelioSelectionMode {
    pub fn from_str_opt(s: Option<&str>) -> Self {
        match s.unwrap_or("meta_champion").to_ascii_lowercase().as_str() {
            "meta_champion" | "champion" | "best" => Self::MetaChampion,
            "hybrid_sym_temp" | "sym_temp" => Self::HybridSymTemp,
            "hybrid" | "hybrid_verbatim" => Self::Hybrid,
            "born" => Self::Born,
            "classical_softmax" | "classical" => Self::ClassicalSoftmax,
            "no_feedback" | "nofeedback" => Self::NoFeedback,
            _ => Self::MetaChampion,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::MetaChampion => "meta_champion",
            Self::HybridSymTemp => "hybrid_sym_temp",
            Self::Hybrid => "hybrid",
            Self::Born => "born",
            Self::ClassicalSoftmax => "classical_softmax",
            Self::NoFeedback => "no_feedback",
        }
    }
}

/// Banderas de ablación controlada para medir el aporte real de cada componente.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct MicelioAblationConfig {
    #[serde(default = "default_true")]
    pub use_aco: bool,
    #[serde(default = "default_true")]
    pub use_physarum: bool,
    #[serde(default = "default_true")]
    pub use_ais_epistemic: bool,
    #[serde(default = "default_true")]
    pub use_born_prior: bool,
    #[serde(default = "default_true")]
    pub use_feedback: bool,
    #[serde(default = "default_true")]
    pub use_temp_adapt: bool,
    #[serde(default)]
    pub symmetric_temp: bool,
}

fn default_true() -> bool {
    true
}

impl Default for MicelioAblationConfig {
    fn default() -> Self {
        Self {
            use_aco: true,
            use_physarum: true,
            use_ais_epistemic: true,
            use_born_prior: true,
            use_feedback: true,
            use_temp_adapt: true,
            symmetric_temp: false,
        }
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct MetaMetrics {
    pub confidence: f64,
    pub prediction_error_ema: f64,
    pub anomaly_ema: f64,
    pub decisions: u64,
    pub strategy_changes: u64,
}

/// Red de conductancia tipo Physarum (`decay = 0.08`, `gain = 0.35`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PhysarumNetwork {
    pub conductance: [[f64; K_MODULES]; K_MODULES],
    pub decay: f64,
    pub gain: f64,
}

impl Default for PhysarumNetwork {
    fn default() -> Self {
        Self {
            conductance: [[0.0_f64; K_MODULES]; K_MODULES],
            decay: 0.08,
            gain: 0.35,
        }
    }
}

impl PhysarumNetwork {
    pub fn update(
        &mut self,
        adjacency: &[[f64; K_MODULES]; K_MODULES],
        activity: &[f64; K_MODULES],
    ) -> [[f64; K_MODULES]; K_MODULES] {
        let act = normalise_vec(activity);
        let mut max_c = 0.0_f64;
        for i in 0..K_MODULES {
            for j in 0..K_MODULES {
                if i == j {
                    self.conductance[i][j] = 0.0;
                    continue;
                }
                let aij = adjacency[i][j].max(0.0);
                let aji = adjacency[j][i].max(0.0);
                let adj_sym = 0.5 * (aij + aji);
                let demand = 0.5 * (act[i] + act[j]);
                let updated = ((1.0 - self.decay) * self.conductance[i][j]
                    + self.gain * adj_sym * demand)
                    .max(0.0);
                self.conductance[i][j] = updated;
                if updated > max_c {
                    max_c = updated;
                }
            }
        }
        if max_c > 1e-12 {
            for i in 0..K_MODULES {
                for j in 0..K_MODULES {
                    self.conductance[i][j] /= max_c;
                }
            }
        }
        self.conductance
    }
}

/// Memoria de feromonas ACO (`evaporation = 0.06`, recorte `[0.05, 20.0]`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AntColonyMemory {
    pub pheromone: [f64; MICELIO_N_ACTIVE],
    pub evaporation: f64,
}

impl Default for AntColonyMemory {
    fn default() -> Self {
        Self {
            pheromone: [1.0; MICELIO_N_ACTIVE],
            evaporation: 0.06,
        }
    }
}

impl AntColonyMemory {
    pub fn probabilities(&self) -> [f64; MICELIO_N_ACTIVE] {
        normalise_4(&self.pheromone)
    }

    pub fn reinforce(&mut self, channel: usize, reward: f64) {
        let r = reward.max(0.0);
        for i in 0..MICELIO_N_ACTIVE {
            self.pheromone[i] *= 1.0 - self.evaporation;
        }
        if channel < MICELIO_N_ACTIVE {
            self.pheromone[channel] += r;
        }
        for i in 0..MICELIO_N_ACTIVE {
            self.pheromone[i] = self.pheromone[i].clamp(0.05, 20.0);
        }
    }
}

/// Memoria de anomalías AIS mínima (`lr = 0.08`, piso de varianza `0.05`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ImmuneAnomalyMemory {
    pub mean: Vec<f64>,
    pub var: Vec<f64>,
    pub initialized: bool,
    pub learning_rate: f64,
    pub anomaly_ema: f64,
    pub observations: u64,
}

impl Default for ImmuneAnomalyMemory {
    fn default() -> Self {
        Self {
            mean: vec![0.0; MICELIO_IMMUNE_DIM],
            var: vec![1.0; MICELIO_IMMUNE_DIM],
            initialized: false,
            learning_rate: 0.08,
            anomaly_ema: 0.0,
            observations: 0,
        }
    }
}

impl ImmuneAnomalyMemory {
    pub fn observe(&mut self, features: &[f64; MICELIO_IMMUNE_DIM]) -> f64 {
        if !self.initialized {
            self.mean = features.to_vec();
            self.var = vec![0.25; MICELIO_IMMUNE_DIM];
            self.initialized = true;
            self.observations = 1;
            return 0.0;
        }
        let mut sum_anom = 0.0;
        let lr = self.learning_rate;
        for i in 0..MICELIO_IMMUNE_DIM {
            let x = features[i];
            let z = (x - self.mean[i]).abs() / self.var[i].max(0.05).sqrt();
            sum_anom += (z / 4.0).clamp(0.0, 1.0);
            let delta = x - self.mean[i];
            self.mean[i] += lr * delta;
            self.var[i] = (1.0 - lr) * self.var[i] + lr * delta * delta;
        }
        let anomaly = sum_anom / MICELIO_IMMUNE_DIM as f64;
        self.anomaly_ema = 0.9 * self.anomaly_ema + 0.1 * anomaly;
        self.observations += 1;
        anomaly
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CalibPair {
    pub expected: f64,
    pub observed: f64,
    pub anomaly: f64,
    pub temperature: f64,
    pub action: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MicelioCalibrationStats {
    pub n_samples: usize,
    pub brier: f64,
    pub mae: f64,
    pub ece: f64,
    pub mean_expected: f64,
    pub mean_observed: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MicelioStepReport {
    pub action: String,
    pub action_idx: usize,
    pub selection_mode: String,
    pub born_probs: [f64; MICELIO_N_POVM],
    pub policy_probs: [f64; MICELIO_N_ACTIVE],
    pub scores: [f64; MICELIO_N_ACTIVE],
    pub expected_rewards: [f64; MICELIO_N_ACTIVE],
    pub expected_reward_selected: f64,
    pub information_gain: [f64; MICELIO_N_ACTIVE],
    pub physarum_support: [f64; MICELIO_N_ACTIVE],
    pub aco_pheromones: [f64; MICELIO_N_ACTIVE],
    pub aco_probs: [f64; MICELIO_N_ACTIVE],
    pub anomaly: f64,
    pub anomaly_ema: f64,
    pub confidence: f64,
    pub prediction_error_ema: f64,
    pub temperature: f64,
    pub strategy_changes: u64,
    pub decisions: u64,
    pub trace_denominator: f64,
    pub surprise: f64,
    pub von_neumann_entropy: f64,
    pub purity: f64,
    pub coherence_l1: f64,
    pub completeness_error: f64,
    pub rho_diag: [f64; K_MODULES],
    pub brier: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MicelioFeedbackReport {
    pub action: String,
    pub expected_reward: f64,
    pub observed_reward: f64,
    pub prediction_error: f64,
    pub prediction_error_ema: f64,
    pub confidence: f64,
    pub temperature: f64,
    pub strategy_changes: u64,
    pub aco_pheromones: [f64; MICELIO_N_ACTIVE],
    pub brier: f64,
    pub mae: f64,
    pub ece: f64,
}

/// Construye la matriz de evidencia Hermitiana no-diagonal:
/// `L_m = diag(sqrt(w)) (I + c * (adj * exp(i * phase * (adj - adj^T))))`
/// `A_m = L_m^\dagger L_m + eps * I`
pub fn build_evidence_matrix(
    adj: &[[f64; K_MODULES]; K_MODULES],
    weights: &[f64; K_MODULES],
    coupling_strength: f64,
    phase_bias: f64,
    eps: f64,
) -> MatC {
    let mut l_mat = MatC::zero();
    for i in 0..K_MODULES {
        let root_w = weights[i].max(0.0).sqrt();
        for j in 0..K_MODULES {
            let phase = C64::exp_i(phase_bias * (adj[i][j] - adj[j][i]));
            let coupling = phase.scale(coupling_strength * adj[i][j]);
            let base = if i == j {
                C64::ONE.add(coupling)
            } else {
                coupling
            };
            l_mat.data[i][j] = base.scale(root_w);
        }
    }
    let mut a_mat = l_mat.dagger().matmul(&l_mat);
    for i in 0..K_MODULES {
        a_mat.data[i][i] = a_mat.data[i][i].add(C64::new(eps, 0.0));
    }
    a_mat.hermitize();
    a_mat
}

/// Construye los 5 operadores Kraus/POVM `{M_m}` con completitud exacta `\sum_m M_m^\dagger M_m = I`
/// mediante normalización `E_m = S^{-1/2} A_m S^{-1/2}` y vestimenta unitaria `M_m = U_m E_m^{1/2}`.
pub fn build_micelio_povm(
    adj: &[[f64; K_MODULES]; K_MODULES],
    nut_sense: &[f64; K_MODULES],
    tox_sense: &[f64; K_MODULES],
    frontier_sense: &[f64; K_MODULES],
    vein_sense: &[f64; K_MODULES],
    energy_ratio: f64,
) -> ([MatC; MICELIO_N_POVM], f64) {
    let nut_max = nut_sense.iter().copied().fold(0.0_f64, f64::max);
    let tox_max = tox_sense.iter().copied().fold(0.0_f64, f64::max);
    let front_max = frontier_sense.iter().copied().fold(0.0_f64, f64::max);
    let vein_max = vein_sense.iter().copied().fold(0.0_f64, f64::max);

    let mut nut_norm = [0.0_f64; K_MODULES];
    let mut tox_norm = [0.0_f64; K_MODULES];
    let mut front_norm = [1.0 / K_MODULES as f64; K_MODULES];
    let mut vein_norm = [1.0 / K_MODULES as f64; K_MODULES];
    for i in 0..K_MODULES {
        if nut_max > 1e-4 {
            nut_norm[i] = nut_sense[i] / nut_max.max(1e-6);
        }
        if tox_max > 1e-4 {
            tox_norm[i] = tox_sense[i] / tox_max.max(1e-6);
        }
        if front_max > 1e-4 {
            front_norm[i] = frontier_sense[i] / front_max.max(1e-6);
        }
        if vein_max > 1e-4 {
            vein_norm[i] = vein_sense[i] / vein_max.max(1e-6);
        }
    }

    // 1) nutrientes
    let nut_intensity = (6.5 * nut_max).tanh();
    let nut_gain = 0.50 + 7.2 * nut_intensity;
    let mut w_nut = [0.0_f64; K_MODULES];
    let mut active_nut_count = 0usize;
    let mut coh_norm_sq = 0.0_f64;
    let mut coh_vec = [0.0_f64; K_MODULES];
    for i in 0..K_MODULES {
        let mut bridge = 0.0;
        for j in 0..K_MODULES {
            bridge += adj[i][j] * nut_norm[j];
        }
        bridge *= 0.45;
        w_nut[i] = (nut_gain
            * (0.015 + 3.5 * nut_norm[i].max(0.0).powf(1.25) + 0.95 * bridge)
            * (1.0 - 0.94 * tox_norm[i]))
            .max(0.008);
        if nut_norm[i] > 0.20 {
            active_nut_count += 1;
            coh_vec[i] = nut_norm[i];
            coh_norm_sq += nut_norm[i] * nut_norm[i];
        }
    }
    let mut a_nut = build_evidence_matrix(adj, &w_nut, 0.44, 0.18, 0.012);
    if active_nut_count >= 2 && coh_norm_sq > 1e-16 {
        let inv_n = 1.0 / coh_norm_sq.sqrt();
        for v in &mut coh_vec {
            *v *= inv_n;
        }
        let scale = 1.25 * nut_gain;
        for i in 0..K_MODULES {
            for j in 0..K_MODULES {
                a_nut.data[i][j] =
                    a_nut.data[i][j].add(C64::new(scale * coh_vec[i] * coh_vec[j], 0.0));
            }
        }
        a_nut.hermitize();
    }

    // 2) explorar
    let surplus = (energy_ratio - 0.55).clamp(0.0, 1.8);
    let explore_drive = (2.1 + 3.2 * surplus) / (1.0 + 0.95 * nut_intensity);
    let mut w_exp = [0.0_f64; K_MODULES];
    for i in 0..K_MODULES {
        w_exp[i] = (explore_drive
            * (0.04 + 2.8 * front_norm[i].max(0.0).powf(1.2))
            * (1.0 - 0.95 * tox_norm[i]))
            .max(0.01);
    }
    let a_exp = build_evidence_matrix(adj, &w_exp, 0.38, -0.14, 0.018);

    // 3) evitar
    let tox_intensity = (7.0 * tox_max).tanh();
    let avoid_drive = 0.35 + 6.5 * tox_intensity;
    let mut w_av = [0.0_f64; K_MODULES];
    for i in 0..K_MODULES {
        let safe_mask = (1.0 - 0.99 * tox_norm[i].max(0.0).powf(0.7)).clamp(0.002, 1.0);
        w_av[i] =
            avoid_drive * safe_mask * (0.40 + 0.60 * (0.55 * front_norm[i] + 0.45 * vein_norm[i]));
    }
    let a_av = build_evidence_matrix(adj, &w_av, 0.18, 0.08, 0.004);

    // 4) conservar
    let scarcity = (0.95 - energy_ratio).clamp(0.0, 1.0);
    let conserve_drive = 0.28 + 6.2 * scarcity.powf(1.5);
    let mut w_con = [0.0_f64; K_MODULES];
    for i in 0..K_MODULES {
        w_con[i] = (conserve_drive
            * (0.03 + 2.6 * vein_norm[i] + 1.3 * nut_norm[i])
            * (1.0 - 0.92 * tox_norm[i]))
            .max(0.01);
    }
    let a_con = build_evidence_matrix(adj, &w_con, 0.30, 0.0, 0.012);

    // 5) sombra
    let mut w_shadow = [0.0_f64; K_MODULES];
    let mut a_shadow = MatC::zero();
    for i in 0..K_MODULES {
        let barren = (1.0 - nut_norm[i].max(0.7 * front_norm[i])).clamp(0.05, 1.0);
        w_shadow[i] =
            0.06 * barren + (4.5 * tox_intensity + 0.35) * tox_norm[i].max(0.0).powf(0.85);
        a_shadow.data[i][i] = C64::new(w_shadow[i] + 0.01, 0.0);
    }

    let evidences = [a_nut, a_exp, a_av, a_con, a_shadow];
    let channel_weights = [w_nut, w_exp, w_av, w_con, w_shadow];

    let mut total_s = MatC::zero();
    for a_m in &evidences {
        total_s = total_s.add(a_m);
    }
    total_s.hermitize();
    let inv_sqrt_s = total_s.hermitian_inv_sqrt();

    let mut ops = [
        MatC::zero(),
        MatC::zero(),
        MatC::zero(),
        MatC::zero(),
        MatC::zero(),
    ];
    let mut completeness_sum = MatC::zero();
    for m in 0..MICELIO_N_POVM {
        let mut e_m = inv_sqrt_s.matmul(&evidences[m]).matmul(&inv_sqrt_s);
        e_m.hermitize();
        let sqrt_e = e_m.hermitian_sqrt();
        if m == 4 {
            ops[m] = sqrt_e;
        } else {
            let wm = &channel_weights[m];
            let mut h_m = MatC::zero();
            for i in 0..K_MODULES {
                for j in 0..K_MODULES {
                    let grad_antisym = (wm[i] - wm[j]) * adj[i][j];
                    // H_m = i * 0.26 * grad_antisym (Hermitiana porque grad_antisym es antisimétrica)
                    h_m.data[i][j] = C64::new(0.0, 0.26 * grad_antisym);
                }
            }
            let u_m = MatC::unitary_exp_minus_i_dt(&h_m, 0.18);
            ops[m] = u_m.matmul(&sqrt_e);
        }
        completeness_sum = completeness_sum.add(&ops[m].dagger().matmul(&ops[m]));
    }
    let completeness_err = completeness_sum.frobenius_norm_diff(&MatC::identity());
    (ops, completeness_err)
}

/// Actualización exacta de Kraus/POVM:
/// `\rho' = (M_m \rho M_m^\dagger) / Tr(M_m^\dagger M_m \rho)`.
pub fn apply_micelio_povm_update(rho: &MatC, m_op: &MatC) -> (MatC, f64) {
    let m_dag = m_op.dagger();
    let denom = m_dag.matmul(m_op).matmul(rho).trace().re.max(1e-12);
    let rho_prime = m_op
        .matmul(rho)
        .matmul(&m_dag)
        .scale(1.0 / denom)
        .sanitize_density_matrix();
    (rho_prime, denom)
}

fn default_ch_reward() -> [f64; MICELIO_N_ACTIVE] {
    [0.5; MICELIO_N_ACTIVE]
}

fn default_ch_err() -> [f64; MICELIO_N_ACTIVE] {
    [0.25; MICELIO_N_ACTIVE]
}

/// Motor completo híbrido Micelio (`POVMQuantumBrain` + `HybridCognitiveController` + `MetaChampion` v7.1).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MicelioHybridEngine {
    pub seed: u64,
    pub rho: MatC,
    pub sector_adj: [[f64; K_MODULES]; K_MODULES],
    pub selection_mode: MicelioSelectionMode,
    pub ablation: MicelioAblationConfig,
    pub temperature: f64,
    pub base_temperature: f64,
    pub learning_rate: f64,
    pub aco: AntColonyMemory,
    pub physarum: PhysarumNetwork,
    pub immune: ImmuneAnomalyMemory,
    pub metrics: MetaMetrics,
    pub last_action: Option<usize>,
    pub last_expected_reward: f64,
    pub last_anomaly: f64,
    pub last_prediction_error: f64,
    pub last_completeness_error: f64,
    pub feedback_pending: bool,
    pub calib_log: VecDeque<CalibPair>,
    pub rng: Xoshiro256StarStar,
    #[serde(default = "default_ch_reward")]
    pub channel_reward_ema: [f64; MICELIO_N_ACTIVE],
    #[serde(default)]
    pub channel_obs_count: [u64; MICELIO_N_ACTIVE],
    #[serde(default = "default_ch_err")]
    pub channel_err_ema: [f64; MICELIO_N_ACTIVE],
}

impl MicelioHybridEngine {
    pub fn new(seed: u64) -> Self {
        Self {
            seed,
            rho: MatC::maximally_mixed(),
            sector_adj: default_sector_adj(),
            selection_mode: MicelioSelectionMode::MetaChampion,
            ablation: MicelioAblationConfig::default(),
            temperature: 0.75,
            base_temperature: 0.75,
            learning_rate: 0.12,
            aco: AntColonyMemory::default(),
            physarum: PhysarumNetwork::default(),
            immune: ImmuneAnomalyMemory::default(),
            metrics: MetaMetrics {
                confidence: 0.5,
                prediction_error_ema: 0.0,
                anomaly_ema: 0.0,
                decisions: 0,
                strategy_changes: 0,
            },
            last_action: None,
            last_expected_reward: 0.0,
            last_anomaly: 0.0,
            last_prediction_error: 0.0,
            last_completeness_error: 0.0,
            feedback_pending: false,
            calib_log: VecDeque::with_capacity(MICELIO_MAX_CALIB_SAMPLES),
            rng: make_rng(seed ^ 0xA1CE_1107),
            channel_reward_ema: default_ch_reward(),
            channel_obs_count: [0; MICELIO_N_ACTIVE],
            channel_err_ema: default_ch_err(),
        }
    }

    pub fn configure(
        &mut self,
        selection_mode: Option<MicelioSelectionMode>,
        ablation: Option<MicelioAblationConfig>,
        reset_seed: Option<u64>,
    ) {
        if let Some(s) = reset_seed {
            let mode = selection_mode.unwrap_or_default();
            let ab = ablation.unwrap_or_default();
            *self = Self::new(s);
            self.selection_mode = mode;
            self.ablation = ab;
            return;
        }
        if let Some(m) = selection_mode {
            self.selection_mode = m;
        }
        if let Some(ab) = ablation {
            self.ablation = ab;
        }
    }

    /// Ejecuta un paso cognitivo completo (POVM coherente + Born + política híbrida + actualización de `rho`).
    #[allow(clippy::too_many_arguments)]
    pub fn step(
        &mut self,
        nut_sense: &[f64; K_MODULES],
        tox_sense: &[f64; K_MODULES],
        frontier_sense: &[f64; K_MODULES],
        vein_sense: &[f64; K_MODULES],
        sector_connectivity: &[[f64; K_MODULES]; K_MODULES],
        energy_ratio: f64,
        deterministic: bool,
    ) -> MicelioStepReport {
        let (ops, completeness_error) = build_micelio_povm(
            &self.sector_adj,
            nut_sense,
            tox_sense,
            frontier_sense,
            vein_sense,
            energy_ratio,
        );
        self.last_completeness_error = completeness_error;

        // Probabilidades físicas puras de Born (se mantienen epistemológicamente separadas)
        let mut born_raw = [0.0_f64; MICELIO_N_POVM];
        let mut born_sum = 0.0;
        for m in 0..MICELIO_N_POVM {
            let e_m = ops[m].dagger().matmul(&ops[m]);
            let p = e_m.matmul(&self.rho).trace().re.max(1e-12);
            born_raw[m] = p;
            born_sum += p;
        }
        let mut born_probs = [0.0_f64; MICELIO_N_POVM];
        for m in 0..MICELIO_N_POVM {
            born_probs[m] = born_raw[m] / born_sum.max(1e-12);
        }

        let nut_v = normalise_vec(nut_sense);
        let tox_v = normalise_vec(tox_sense);
        let front_v = normalise_vec(frontier_sense);
        let vein_v = normalise_vec(vein_sense);

        let mut features = [0.0_f64; MICELIO_IMMUNE_DIM];
        for i in 0..K_MODULES {
            features[i] = nut_v[i];
            features[K_MODULES + i] = tox_v[i];
            features[2 * K_MODULES + i] = front_v[i];
            features[3 * K_MODULES + i] = vein_v[i];
        }
        features[4 * K_MODULES] = energy_ratio.clamp(0.0, 3.0) / 3.0;

        let anomaly = self.immune.observe(&features);
        self.metrics.anomaly_ema = self.immune.anomaly_ema;
        self.last_anomaly = anomaly;

        let mut novelty = [0.0_f64; MICELIO_IMMUNE_DIM];
        for i in 0..MICELIO_IMMUNE_DIM {
            novelty[i] = (features[i] - self.immune.mean[i]).abs().clamp(0.0, 1.0);
        }
        let mut information_gain = [0.0_f64; MICELIO_N_ACTIVE];
        for i in 0..K_MODULES {
            information_gain[0] += novelty[i];
            information_gain[2] += novelty[K_MODULES + i];
            information_gain[1] += novelty[2 * K_MODULES + i];
            information_gain[3] += novelty[3 * K_MODULES + i];
        }
        for v in &mut information_gain {
            *v /= K_MODULES as f64;
        }

        let mut activity = [0.0_f64; K_MODULES];
        for i in 0..K_MODULES {
            activity[i] = 0.35 * nut_v[i] + 0.30 * front_v[i] + 0.20 * tox_v[i] + 0.15 * vein_v[i];
        }
        let conductance = self.physarum.update(sector_connectivity, &activity);
        let chan_vecs = [&nut_v, &front_v, &tox_v, &vein_v];
        let mut physarum_support = [0.0_f64; MICELIO_N_ACTIVE];
        for c in 0..MICELIO_N_ACTIVE {
            let mut sup = 0.0;
            for i in 0..K_MODULES {
                let mut ca = 0.0;
                for j in 0..K_MODULES {
                    ca += conductance[i][j] * activity[j];
                }
                sup += chan_vecs[c][i] * ca;
            }
            physarum_support[c] = sup;
        }

        let max_nut = nut_sense.iter().copied().fold(0.0_f64, f64::max);
        let max_tox = tox_sense.iter().copied().fold(0.0_f64, f64::max);
        let max_front = frontier_sense.iter().copied().fold(0.0_f64, f64::max);
        let max_vein = vein_sense.iter().copied().fold(0.0_f64, f64::max);
        let scarcity = (1.0 - energy_ratio).clamp(0.0, 1.0);
        let expected_raw = [
            max_nut.tanh(),
            max_front.tanh() * (0.45 + 0.55 * (1.0 - max_nut.min(1.0))),
            max_tox.tanh(),
            scarcity * (max_vein + 0.1).tanh(),
        ];
        // En MetaChampion: predicción pre-acción calibrada combinando señal sensorial y modelo interno por canal
        let expected_rewards = if matches!(self.selection_mode, MicelioSelectionMode::MetaChampion)
        {
            let mut adj_u = expected_raw;
            if max_tox > 0.35 {
                adj_u[0] *= 1.0 - 0.85 * max_tox.min(1.0);
            }
            let mut cal = [0.0_f64; MICELIO_N_ACTIVE];
            for c in 0..MICELIO_N_ACTIVE {
                let w_learn = (self.channel_obs_count[c] as f64
                    / (self.channel_obs_count[c] as f64 + 6.0))
                    .clamp(0.0, 0.55);
                cal[c] = ((1.0 - w_learn) * adj_u[c] + w_learn * self.channel_reward_ema[c])
                    .clamp(0.0, 1.0);
            }
            cal
        } else {
            expected_raw
        };

        let aco_probs = self.aco.probabilities();
        let born_active_raw = [born_probs[0], born_probs[1], born_probs[2], born_probs[3]];
        let born_active_norm = normalise_4(&born_active_raw);

        let use_born = self.ablation.use_born_prior
            && !matches!(self.selection_mode, MicelioSelectionMode::ClassicalSoftmax);
        let use_aco = self.ablation.use_aco;
        let use_phys = self.ablation.use_physarum;
        let use_epistemic = self.ablation.use_ais_epistemic;

        let mut scores = [0.0_f64; MICELIO_N_ACTIVE];
        let policy_probs = match self.selection_mode {
            MicelioSelectionMode::Born => {
                for c in 0..MICELIO_N_ACTIVE {
                    scores[c] = born_active_norm[c].max(1e-8).ln();
                }
                self.feedback_pending = false;
                born_active_norm
            }
            MicelioSelectionMode::MetaChampion => {
                let risk_w = 0.85 + 0.60 * self.immune.anomaly_ema;
                for c in 0..MICELIO_N_ACTIVE {
                    let utility = expected_rewards[c];
                    let epistemic = if use_epistemic {
                        information_gain[c]
                    } else {
                        0.0
                    };
                    let pheromone = if use_aco {
                        aco_probs[c].max(1e-8).ln()
                    } else {
                        0.0
                    };
                    let prior = if use_born {
                        born_active_norm[c].max(1e-8).ln()
                    } else {
                        0.0
                    };
                    let net_sup = if use_phys { physarum_support[c] } else { 0.0 };
                    let risk_penalty = if c == 0 || c == 1 { max_tox } else { 0.0 };
                    scores[c] = 1.65 * utility
                        + 0.55 * epistemic
                        + 0.28 * pheromone
                        + 0.22 * prior
                        + 0.10 * net_sup
                        - risk_w * risk_penalty;
                }
                self.feedback_pending = true;
                softmax_4(&scores, self.temperature)
            }
            MicelioSelectionMode::Hybrid
            | MicelioSelectionMode::HybridSymTemp
            | MicelioSelectionMode::ClassicalSoftmax
            | MicelioSelectionMode::NoFeedback => {
                for c in 0..MICELIO_N_ACTIVE {
                    let utility = expected_rewards[c];
                    let epistemic = if use_epistemic {
                        information_gain[c]
                    } else {
                        0.0
                    };
                    let pheromone = if use_aco {
                        aco_probs[c].max(1e-8).ln()
                    } else {
                        0.0
                    };
                    let prior = if use_born {
                        born_active_norm[c].max(1e-8).ln()
                    } else {
                        0.0
                    };
                    let net_sup = if use_phys { physarum_support[c] } else { 0.0 };
                    let risk_penalty = if c == 0 || c == 1 { max_tox } else { 0.0 };
                    scores[c] = 1.35 * utility
                        + 0.85 * epistemic
                        + 0.20 * pheromone
                        + 0.18 * prior
                        + 0.12 * net_sup
                        - 0.75 * risk_penalty;
                }
                self.feedback_pending =
                    !matches!(self.selection_mode, MicelioSelectionMode::NoFeedback);
                softmax_4(&scores, self.temperature)
            }
        };

        let action_idx = if deterministic {
            let mut best = 0usize;
            for c in 1..MICELIO_N_ACTIVE {
                if policy_probs[c] > policy_probs[best] {
                    best = c;
                }
            }
            best
        } else {
            let u: f64 = self.rng.gen();
            let mut cum = 0.0;
            let mut picked = MICELIO_N_ACTIVE - 1;
            for c in 0..MICELIO_N_ACTIVE {
                cum += policy_probs[c];
                if u <= cum {
                    picked = c;
                    break;
                }
            }
            picked
        };

        self.last_action = Some(action_idx);
        self.last_expected_reward = expected_rewards[action_idx];
        self.metrics.decisions += 1;

        // Actualización exacta de Kraus/POVM: rho' = (M_m rho M_m^\dagger) / Tr(M_m^\dagger M_m rho)
        let (rho_post, trace_denominator) = apply_micelio_povm_update(&self.rho, &ops[action_idx]);
        let surprise = -born_probs[action_idx].max(1e-12).ln();

        // Evolución unitaria por conectividad cortical/hifal
        let mut h_hypha = MatC::zero();
        for i in 0..K_MODULES {
            for j in 0..K_MODULES {
                let sym = 0.5 * (sector_connectivity[i][j] + sector_connectivity[j][i]);
                h_hypha.data[i][j] = C64::new(0.18 * sym, 0.0);
            }
        }
        let u_cyto = MatC::unitary_exp_minus_i_dt(&h_hypha, 0.24);
        let rho_evolved = u_cyto.matmul(&rho_post).matmul(&u_cyto.dagger());

        // Canal exploratorio suave para reabrir atención hacia fronteras libres
        let tox_max = tox_sense.iter().copied().fold(0.0_f64, f64::max).max(1e-6);
        let mut front_w = [0.0_f64; K_MODULES];
        let mut fw_sum = 0.0;
        for i in 0..K_MODULES {
            let safe = (1.0 - 0.92 * tox_sense[i] / tox_max).clamp(0.02, 1.0);
            front_w[i] = (frontier_sense[i].max(0.0) + 0.05) * safe;
            fw_sum += front_w[i];
        }
        let mut rho_frontier = MatC::zero();
        for i in 0..K_MODULES {
            rho_frontier.data[i][i] = C64::new(front_w[i] / fw_sum.max(1e-12), 0.0);
        }
        let eta = if action_idx == 1 { 0.085 } else { 0.045 };
        self.rho = rho_evolved
            .scale(1.0 - eta)
            .add(&rho_frontier.scale(eta))
            .sanitize_density_matrix();

        let von_neumann_entropy = self.rho.von_neumann_entropy();
        let purity = self.rho.purity();
        let coherence_l1 = self.rho.coherence_l1();
        let rho_diag = self.rho.diag_real();
        let confidence = (1.0 - self.metrics.prediction_error_ema).clamp(0.05, 0.99);
        self.metrics.confidence = confidence;

        MicelioStepReport {
            action: MICELIO_CHANNELS[action_idx].to_string(),
            action_idx,
            selection_mode: self.selection_mode.as_str().to_string(),
            born_probs,
            policy_probs,
            scores,
            expected_rewards,
            expected_reward_selected: self.last_expected_reward,
            information_gain,
            physarum_support,
            aco_pheromones: self.aco.pheromone,
            aco_probs,
            anomaly,
            anomaly_ema: self.immune.anomaly_ema,
            confidence,
            prediction_error_ema: self.metrics.prediction_error_ema,
            temperature: self.temperature,
            strategy_changes: self.metrics.strategy_changes,
            decisions: self.metrics.decisions,
            trace_denominator,
            surprise,
            von_neumann_entropy,
            purity,
            coherence_l1,
            completeness_error,
            rho_diag,
            brier: self.calibration_stats().brier,
        }
    }

    /// Retroalimentación post-acción con el resultado real observado `0..1`.
    pub fn feedback(
        &mut self,
        observed_reward: f64,
        action_override: Option<usize>,
    ) -> MicelioFeedbackReport {
        let chosen = action_override.or(self.last_action).unwrap_or(0) % MICELIO_N_ACTIVE;
        let observed = observed_reward.clamp(0.0, 1.0);
        let expected = self.last_expected_reward.clamp(0.0, 1.0);
        let error = (expected - observed).abs();

        if self.calib_log.len() >= MICELIO_MAX_CALIB_SAMPLES {
            self.calib_log.pop_front();
        }
        self.calib_log.push_back(CalibPair {
            expected,
            observed,
            anomaly: self.last_anomaly,
            temperature: self.temperature,
            action: chosen,
        });

        let allow_fb = self.ablation.use_feedback
            && !matches!(
                self.selection_mode,
                MicelioSelectionMode::Born | MicelioSelectionMode::NoFeedback
            );
        if allow_fb && (self.feedback_pending || action_override.is_some()) {
            self.feedback_pending = false;
            self.last_prediction_error = error;
            let lr = self.learning_rate;
            self.metrics.prediction_error_ema =
                (1.0 - lr) * self.metrics.prediction_error_ema + lr * error;
            self.metrics.confidence = (1.0 - self.metrics.prediction_error_ema).clamp(0.05, 0.99);
            if self.ablation.use_aco {
                self.aco.reinforce(chosen, observed);
            }
            if matches!(self.selection_mode, MicelioSelectionMode::MetaChampion) {
                let lr_ch = (0.16 + 0.34 * self.last_anomaly).clamp(0.16, 0.50);
                self.channel_reward_ema[chosen] =
                    (1.0 - lr_ch) * self.channel_reward_ema[chosen] + lr_ch * observed;
                self.channel_err_ema[chosen] =
                    (1.0 - lr_ch) * self.channel_err_ema[chosen] + lr_ch * error;
                self.channel_obs_count[chosen] += 1;
            }
            if self.ablation.use_temp_adapt {
                let old_temp = self.temperature;
                if matches!(self.selection_mode, MicelioSelectionMode::MetaChampion) {
                    let target = self.base_temperature
                        * (0.28
                            + 2.0 * self.metrics.prediction_error_ema
                            + 0.85 * self.immune.anomaly_ema);
                    self.temperature = (0.78 * self.temperature + 0.22 * target).clamp(0.15, 2.2);
                } else {
                    let sym = self.ablation.symmetric_temp
                        || matches!(self.selection_mode, MicelioSelectionMode::HybridSymTemp);
                    let mult = if sym {
                        0.45 + 1.8 * self.metrics.prediction_error_ema
                    } else {
                        1.0 + 1.8 * self.metrics.prediction_error_ema
                    };
                    let target = self.base_temperature * mult;
                    self.temperature = (0.85 * self.temperature + 0.15 * target).clamp(0.15, 2.5);
                }
                if (self.temperature - old_temp).abs() > 0.015 {
                    self.metrics.strategy_changes += 1;
                }
            }
        }

        let cs = self.calibration_stats();
        MicelioFeedbackReport {
            action: MICELIO_CHANNELS[chosen].to_string(),
            expected_reward: expected,
            observed_reward: observed,
            prediction_error: error,
            prediction_error_ema: self.metrics.prediction_error_ema,
            confidence: self.metrics.confidence,
            temperature: self.temperature,
            strategy_changes: self.metrics.strategy_changes,
            aco_pheromones: self.aco.pheromone,
            brier: cs.brier,
            mae: cs.mae,
            ece: cs.ece,
        }
    }

    /// Consolidación suave en sueño: decoherencia parcial `0.15` de `rho` sin borrar memoria ACO/AIS/temperatura.
    pub fn sleep_consolidate(&mut self) {
        let mut diag_rho = MatC::zero();
        for i in 0..K_MODULES {
            diag_rho.data[i][i] = C64::new(self.rho.data[i][i].re.max(0.0), 0.0);
        }
        self.rho = self
            .rho
            .scale(0.85)
            .add(&diag_rho.scale(0.15))
            .sanitize_density_matrix();
    }

    pub fn calibration_stats(&self) -> MicelioCalibrationStats {
        let n = self.calib_log.len();
        if n == 0 {
            return MicelioCalibrationStats {
                n_samples: 0,
                brier: 0.0,
                mae: 0.0,
                ece: 0.0,
                mean_expected: 0.0,
                mean_observed: 0.0,
            };
        }
        let mut brier = 0.0;
        let mut mae = 0.0;
        let mut sum_exp = 0.0;
        let mut sum_obs = 0.0;
        let n_bins = 5usize;
        let mut bin_cnt = [0usize; 5];
        let mut bin_exp = [0.0_f64; 5];
        let mut bin_obs = [0.0_f64; 5];
        for p in &self.calib_log {
            let d = p.expected - p.observed;
            brier += d * d;
            mae += d.abs();
            sum_exp += p.expected;
            sum_obs += p.observed;
            let b = ((p.expected * n_bins as f64).floor() as usize).min(n_bins - 1);
            bin_cnt[b] += 1;
            bin_exp[b] += p.expected;
            bin_obs[b] += p.observed;
        }
        let mut ece = 0.0;
        for b in 0..n_bins {
            if bin_cnt[b] > 0 {
                let w = bin_cnt[b] as f64 / n as f64;
                ece +=
                    w * ((bin_exp[b] / bin_cnt[b] as f64) - (bin_obs[b] / bin_cnt[b] as f64)).abs();
            }
        }
        let nf = n as f64;
        MicelioCalibrationStats {
            n_samples: n,
            brier: brier / nf,
            mae: mae / nf,
            ece,
            mean_expected: sum_exp / nf,
            mean_observed: sum_obs / nf,
        }
    }

    pub fn verify_invariants(&self) -> Result<(), String> {
        if !self.rho.is_finite() {
            return Err("rho contiene NaN/Inf".to_string());
        }
        let herm = self.rho.hermiticity_error();
        if herm > 1e-6 {
            return Err(format!("hermiticity_error excedido: {herm:.3e}"));
        }
        let tr = self.rho.trace_error();
        if tr > 1e-6 {
            return Err(format!("trace_error excedido: {tr:.3e}"));
        }
        let min_ev = self.rho.min_eigenvalue();
        if min_ev < -1e-6 {
            return Err(format!("rho no PSD: min_eigenvalue={min_ev:.3e}"));
        }
        if !(0.15..=2.5).contains(&self.temperature) {
            return Err(format!(
                "temperature fuera de [0.15, 2.5]: {}",
                self.temperature
            ));
        }
        if self.immune.mean.len() != MICELIO_IMMUNE_DIM
            || self.immune.var.len() != MICELIO_IMMUNE_DIM
        {
            return Err("dimensiones de ImmuneAnomalyMemory inválidas".to_string());
        }
        Ok(())
    }

    fn sha256_base_vec(&self) -> Vec<f64> {
        let mut flat = Vec::with_capacity(280);
        for i in 0..K_MODULES {
            for j in 0..K_MODULES {
                flat.push(self.rho.data[i][j].re);
                flat.push(self.rho.data[i][j].im);
            }
        }
        for i in 0..K_MODULES {
            for j in 0..K_MODULES {
                flat.push(self.physarum.conductance[i][j]);
            }
        }
        flat.extend_from_slice(&self.aco.pheromone);
        flat.extend_from_slice(&self.immune.mean);
        flat.extend_from_slice(&self.immune.var);
        flat.push(self.immune.anomaly_ema);
        flat.push(self.temperature);
        flat.push(self.metrics.prediction_error_ema);
        flat.push(self.metrics.confidence);
        flat.push(self.metrics.decisions as f64);
        flat.push(self.metrics.strategy_changes as f64);
        flat.push(self.last_expected_reward);
        flat.push(self.last_completeness_error);
        flat
    }

    pub fn sha256_hash_v7_compat(&self) -> String {
        sha256_f64_slice(&self.sha256_base_vec())
    }

    pub fn sha256_hash(&self) -> String {
        let mut flat = self.sha256_base_vec();
        flat.extend_from_slice(&self.channel_reward_ema);
        flat.extend_from_slice(&self.channel_err_ema);
        for &cnt in &self.channel_obs_count {
            flat.push(cnt as f64);
        }
        sha256_f64_slice(&flat)
    }

    pub fn status_json(&self) -> serde_json::Value {
        let cs = self.calibration_stats();
        serde_json::json!({
            "selection_mode": self.selection_mode.as_str(),
            "ablation": self.ablation,
            "temperature": self.temperature,
            "base_temperature": self.base_temperature,
            "confidence": self.metrics.confidence,
            "prediction_error_ema": self.metrics.prediction_error_ema,
            "anomaly_ema": self.immune.anomaly_ema,
            "decisions": self.metrics.decisions,
            "strategy_changes": self.metrics.strategy_changes,
            "aco_pheromones": self.aco.pheromone,
            "aco_probs": self.aco.probabilities(),
            "channel_reward_ema": self.channel_reward_ema,
            "channel_err_ema": self.channel_err_ema,
            "channel_obs_count": self.channel_obs_count,
            "rho_diag": self.rho.diag_real(),
            "von_neumann_entropy": self.rho.von_neumann_entropy(),
            "purity": self.rho.purity(),
            "coherence_l1": self.rho.coherence_l1(),
            "completeness_error": self.last_completeness_error,
            "calibration": cs,
            "sha256": self.sha256_hash(),
        })
    }
}
