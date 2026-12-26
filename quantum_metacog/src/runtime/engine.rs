use crate::arbiter::zeno_control::{MetacognitiveArbiter, ZenoArbiter, ZenoRegime};
use crate::config::{EngineConfig, StateError};
use crate::observation::boundary::{BoundaryEvent, DynamicBoundary};
use crate::observation::povm::WeakPovm;
use crate::observation::retrodiction::{CausalRecord, RetrodictionBuffer};
use crate::state::mpo::{MpoState, QuantumState};
use crate::substrate::causal_graph::CausalGraph;
use crate::substrate::unitary_qca::{heisenberg_xxz_gate, rx, rz};
use num_complex::Complex64;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TelemetryRecord {
    pub tick: u64,
    pub target_site: usize,
    pub outcome_m: usize,
    pub prob_m: f64,
    pub trace_err: f64,
    pub max_bond_dim: usize,
    pub entanglement_entropy: f64,
    pub mean_coherence: f64,
    pub surprise: f64,
    pub lambda: f64,
    pub regime_metric: f64,
    pub regime: ZenoRegime,
    pub n_sites: usize,
    pub alpha: f64,
    pub beta: f64,
    pub gamma: f64,
    pub retro_triggered: bool,
    pub retro_error: f64,
    pub boundary_event: BoundaryEvent,
    pub povm_completeness_err: f64,
    pub truncation_err: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuantumMetacogEngine {
    pub config: EngineConfig,
    pub state: MpoState,
    pub graph: CausalGraph,
    pub arbiter: ZenoArbiter,
    pub retro_buf: RetrodictionBuffer,
    pub boundary: DynamicBoundary,
    pub rng: ChaCha8Rng,
    pub tick: u64,
    pub retrodiction_triggers: u64,
    pub disable_retrodiction: bool,
    pub last_retro_error: f64,
    pub last_trace_err: f64,
    pub last_povm_completeness_err: f64,
    pub last_entropy: f64,
}

impl QuantumMetacogEngine {
    pub fn new(config: EngineConfig) -> Result<Self, StateError> {
        let state = MpoState::new_product_zero(
            config.initial_sites,
            config.phys_dim,
            config.max_bond_dim,
            config.svd_cutoff,
        )?;
        let graph = CausalGraph::new(config.initial_sites, config.phys_dim);
        let arbiter = ZenoArbiter::new(
            config.initial_sites,
            config.arbiter.clone(),
            config.lambda_base,
            config.lambda_min,
            config.lambda_max,
        );
        let retro_buf = RetrodictionBuffer::new(config.retrodiction_window);
        let boundary = DynamicBoundary::new(config.boundary.clone());
        let rng = ChaCha8Rng::seed_from_u64(config.seed);

        Ok(Self {
            config,
            state,
            graph,
            arbiter,
            retro_buf,
            boundary,
            rng,
            tick: 0,
            retrodiction_triggers: 0,
            disable_retrodiction: false,
            last_retro_error: 0.0,
            last_trace_err: 0.0,
            last_povm_completeness_err: 0.0,
            last_entropy: 0.0,
        })
    }

    /// Calcula la entropía media de entrelazamiento en todos los cortes activos del MPO.
    pub fn mean_entanglement_entropy(&self) -> f64 {
        let n = self.state.n_sites();
        if n <= 1 {
            return 0.0;
        }
        let mut sum = 0.0_f64;
        for b in 0..(n - 1) {
            sum += self.state.entanglement_entropy(b);
        }
        sum / ((n - 1) as f64)
    }

    /// Calcula la coherencia local media en todos los sitios de `S`.
    pub fn mean_local_coherence(&self) -> f64 {
        let n = self.state.n_sites();
        if n == 0 {
            return 0.0;
        }
        (0..n).map(|k| self.state.local_coherence(k)).sum::<f64>() / (n as f64)
    }

    /// Devuelve la probabilidad de excitación `P(|1>)` para cada sitio (regla de Born diagonal).
    pub fn site_excitation_probs(&self) -> Vec<f64> {
        let n = self.state.n_sites();
        let mut out = Vec::with_capacity(n);
        for k in 0..n {
            let p1 = self
                .state
                .reduced_site_density(k)
                .map(|r| r[3].re.clamp(0.0, 1.0))
                .unwrap_or(0.5);
            out.push(p1);
        }
        out
    }

    /// Ejecuta un tick estándar de la especificación §5 (sin estímulos externos).
    pub fn step(&mut self) -> Result<TelemetryRecord, StateError> {
        self.step_with_sensory_rotations(&[], &[], 0.0)
    }

    /// Ejecuta la secuencia determinista exacta de 7 pasos (§5), permitiendo además
    /// acoplar señales sensoriales externas estrictamente como rotaciones unitarias
    /// locales `R_z(phi_k) R_x(theta_k) in SU(2)` para preservar unitaridad y traza.
    pub fn step_with_sensory_rotations(
        &mut self,
        local_thetas: &[f64],
        local_phis: &[f64],
        env_stimulus: f64,
    ) -> Result<TelemetryRecord, StateError> {
        // 1. Evolución unitaria de fondo (brickwork local + SVD inmediato)
        let n_before = self.state.n_sites();
        for k in 0..n_before {
            let base_th = self.config.coupling_theta * 0.65;
            let ext_th = local_thetas.get(k).copied().unwrap_or(0.0);
            let ext_ph = local_phis.get(k).copied().unwrap_or(0.0);
            let u_x = rx(base_th + ext_th);
            self.state.apply_single_site_unitary(k, &u_x)?;
            if ext_ph.abs() > 1e-12 {
                let u_z = rz(ext_ph);
                self.state.apply_single_site_unitary(k, &u_z)?;
            }
        }
        let pairs = self.graph.brickwork_layer(self.tick);
        let gate = heisenberg_xxz_gate(self.config.coupling_theta, 0.55);
        for (a, b) in pairs {
            self.state.apply_local_unitary(a, b, &gate);
        }

        let ent_before = self.mean_entanglement_entropy();
        let coherences: Vec<f64> = (0..self.state.n_sites())
            .map(|k| self.state.local_coherence(k))
            .collect();
        self.arbiter.sync_local_coherence(&coherences);

        // 2. Selección de foco
        let decision = self.arbiter.select_focus(&self.state, self.tick);

        // 3. Construcción del POVM débil
        let povm = WeakPovm::new(decision.strength_lambda);

        // 4. Medición débil y actualización de Kraus
        let local_rho_vec = self.state.reduced_site_density(decision.target_site)?;
        let mut local_rho = [Complex64::new(0.0, 0.0); 4];
        for (i, &val) in local_rho_vec.iter().take(4).enumerate() {
            local_rho[i] = val;
        }
        let outcome = povm.measure_site(&mut self.state, decision.target_site, &mut self.rng)?;
        let ent_after = self.mean_entanglement_entropy();
        let ent_delta = ent_after - ent_before;

        // 5. Registro y Retrodicción diferida
        self.retro_buf.push(CausalRecord {
            tick: self.tick,
            node_k: decision.target_site,
            lambda: decision.strength_lambda,
            outcome_m: outcome.outcome_m,
            prob_fwd: outcome.prob_m,
            surprise: outcome.surprise,
            local_rho,
        });

        let window = self.config.retrodiction_window.max(2) as u64;
        let should_retro = !self.disable_retrodiction
            && (outcome.surprise > self.config.surprise_threshold
                || (self.tick > 0 && self.tick.is_multiple_of(window)));
        let mut retro_error = 0.0_f64;
        if should_retro {
            let report = self
                .retro_buf
                .run_backward_pass(decision.strength_lambda, outcome.outcome_m);
            retro_error = report.trajectory_error;
            self.last_retro_error = retro_error;
            self.retrodiction_triggers = self.retrodiction_triggers.saturating_add(1);
            self.arbiter.apply_retrodiction_correction(retro_error);
        }

        // 6. Actualización del árbitro (I_k) y frontera dinámica S / E cada K ticks
        self.arbiter
            .update_from_outcome(decision.target_site, outcome.surprise, ent_delta);
        let boundary_event = self.boundary.evaluate(
            &mut self.state,
            &mut self.graph,
            &mut self.arbiter,
            self.tick,
            decision.target_site,
            env_stimulus,
        )?;

        // 7. Telemetría estructurada
        let trace_val = self.state.trace();
        let trace_err = (trace_val - Complex64::new(1.0, 0.0)).norm();
        let mean_coh = self.mean_local_coherence();
        self.last_trace_err = trace_err;
        self.last_povm_completeness_err = outcome.completeness_err;
        self.last_entropy = ent_after;

        let rec = TelemetryRecord {
            tick: self.tick,
            target_site: decision.target_site,
            outcome_m: outcome.outcome_m,
            prob_m: outcome.prob_m,
            trace_err,
            max_bond_dim: self.state.current_max_bond_dim(),
            entanglement_entropy: ent_after,
            mean_coherence: mean_coh,
            surprise: outcome.surprise,
            lambda: decision.strength_lambda,
            regime_metric: self.arbiter.regime_metric,
            regime: self.arbiter.regime_label,
            n_sites: self.state.n_sites(),
            alpha: self.arbiter.params.alpha,
            beta: self.arbiter.params.beta,
            gamma: self.arbiter.params.gamma,
            retro_triggered: should_retro,
            retro_error,
            boundary_event,
            povm_completeness_err: outcome.completeness_err,
            truncation_err: self.state.last_truncation_error,
        };

        self.tick = self.tick.saturating_add(1);
        Ok(rec)
    }

    pub fn sha256_hash(&self) -> String {
        let mut hasher = Sha256::new();
        if let Ok(bytes) = serde_json::to_vec(self) {
            hasher.update(&bytes);
        }
        format!("{:x}", hasher.finalize())
    }
}
