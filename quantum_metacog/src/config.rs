use serde::{Deserialize, Serialize};
use thiserror::Error;

pub type NodeId = usize;

#[derive(Debug, Error)]
pub enum StateError {
    #[error("índice de sitio inválido: {site} (longitud actual: {len})")]
    InvalidSite { site: usize, len: usize },
    #[error("índice de enlace inválido: {bond} (número de enlaces: {len})")]
    InvalidBond { bond: usize, len: usize },
    #[error("dimensión inválida: esperado {expected}, obtenido {got}")]
    InvalidDimension { expected: usize, got: usize },
    #[error("probabilidad / traza nula o negativa: {0}")]
    ZeroTraceProbability(f64),
    #[error("no se puede trazar parcialmente el último sitio del subsistema")]
    CannotTraceLastSite,
    #[error("valor numérico no finito detectado en {0}")]
    NonFiniteNumerical(&'static str),
    #[error("la descomposición SVD no convergió")]
    SvdConvergenceFailure,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArbiterParams {
    pub alpha: f64, // Peso de sorpresa
    pub beta: f64,  // Peso de estabilización Zenón
    pub gamma: f64, // Inhibición de retorno (Anti-Zenón)
    pub decay: f64, // Tasa de decaimiento de inhibición
}

impl Default for ArbiterParams {
    fn default() -> Self {
        Self {
            alpha: 0.45,
            beta: 0.30,
            gamma: 0.25,
            decay: 0.15,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BoundaryConfig {
    pub eval_interval: u64,
    pub min_sites: usize,
    pub max_sites: usize,
    pub absorb_threshold: f64,
    pub expel_coherence_threshold: f64,
    pub expel_entropy_threshold: f64,
}

impl Default for BoundaryConfig {
    fn default() -> Self {
        Self {
            eval_interval: 8,
            min_sites: 4,
            max_sites: 8,
            absorb_threshold: 0.55,
            expel_coherence_threshold: 0.08,
            expel_entropy_threshold: 0.06,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EngineConfig {
    pub initial_sites: usize,
    pub phys_dim: usize,
    pub max_bond_dim: usize,
    pub svd_cutoff: f64,
    pub lambda_base: f64,
    pub lambda_min: f64,
    pub lambda_max: f64,
    pub surprise_threshold: f64,
    pub retrodiction_window: usize,
    pub coupling_theta: f64,
    pub arbiter: ArbiterParams,
    pub boundary: BoundaryConfig,
    pub seed: u64,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            initial_sites: 6,
            phys_dim: 2,
            max_bond_dim: 8,
            svd_cutoff: 1e-10,
            lambda_base: 0.42,
            lambda_min: 0.05,
            lambda_max: 0.96,
            surprise_threshold: 0.65,
            retrodiction_window: 16,
            coupling_theta: 0.28,
            arbiter: ArbiterParams::default(),
            boundary: BoundaryConfig::default(),
            seed: 0xC0DE_2026_0801,
        }
    }
}
