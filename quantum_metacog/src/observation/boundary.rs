use crate::arbiter::zeno_control::ZenoArbiter;
use crate::config::{BoundaryConfig, StateError};
use crate::state::mpo::{MpoState, QuantumState};
use crate::substrate::causal_graph::CausalGraph;
use crate::substrate::unitary_qca::heisenberg_xxz_gate;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BoundaryEvent {
    None,
    Absorbed { new_site: usize, n_sites: usize },
    Expelled { removed_site: usize, n_sites: usize },
}

/// Frontera dinámica S / E (manta de Markov emergente, especificación §3.6).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DynamicBoundary {
    pub config: BoundaryConfig,
    pub total_absorptions: u64,
    pub total_expulsions: u64,
}

impl DynamicBoundary {
    pub fn new(config: BoundaryConfig) -> Self {
        Self {
            config,
            total_absorptions: 0,
            total_expulsions: 0,
        }
    }

    /// Evalúa periódicamente la frontera S / E:
    /// - Absorbe un nodo de `E` si la correlación de borde + estímulo supera el umbral y `N < N_max`.
    /// - Expulsa (traza parcial) un nodo interno decoherente si `N > N_min` y no es el sitio focal.
    pub fn evaluate(
        &mut self,
        state: &mut MpoState,
        graph: &mut CausalGraph,
        arbiter: &mut ZenoArbiter,
        tick: u64,
        focal_site: usize,
        env_stimulus: f64,
    ) -> Result<BoundaryEvent, StateError> {
        let interval = self.config.eval_interval.max(1);
        if tick == 0 || !tick.is_multiple_of(interval) {
            return Ok(BoundaryEvent::None);
        }

        let n = state.n_sites();
        let edge_ent = if n >= 2 {
            state.entanglement_entropy(n - 2)
        } else {
            0.0
        };
        let boundary_corr = edge_ent + env_stimulus.max(0.0) * 0.45;

        // 1. Absorción desde el entorno E -> S cuando hay fuerte correlación en frontera
        if n < self.config.max_sites && boundary_corr >= self.config.absorb_threshold {
            let env_node = graph.absorb_from_env(state.phys_dim());
            let gate = heisenberg_xxz_gate(env_node.coupling_strength * 0.45, 0.5);
            let new_site = state.absorb_site(&env_node.rho, Some(&gate))?;
            arbiter.resize_absorb();
            self.total_absorptions += 1;
            return Ok(BoundaryEvent::Absorbed {
                new_site,
                n_sites: state.n_sites(),
            });
        }

        // 2. Expulsión S -> E (traza parcial) si un sitio no-focal cae en decoherencia
        if n > self.config.min_sites {
            let mut candidate: Option<(usize, f64)> = None;
            for k in 0..n {
                if k == focal_site {
                    continue;
                }
                let coh = state.local_coherence(k);
                let adj_ent = if k == 0 {
                    state.entanglement_entropy(0)
                } else {
                    state.entanglement_entropy(k - 1)
                };
                if coh < self.config.expel_coherence_threshold
                    && adj_ent < self.config.expel_entropy_threshold
                    && candidate.map(|(_, c)| coh < c).unwrap_or(true)
                {
                    candidate = Some((k, coh));
                }
            }
            if let Some((site_k, _)) = candidate {
                let rho_k = state.reduced_site_density(site_k)?;
                state.partial_trace_site(site_k)?;
                let _ = graph.expel_to_env(site_k, rho_k);
                arbiter.resize_expel(site_k);
                self.total_expulsions += 1;
                return Ok(BoundaryEvent::Expelled {
                    removed_site: site_k,
                    n_sites: state.n_sites(),
                });
            }
        }

        Ok(BoundaryEvent::None)
    }
}
