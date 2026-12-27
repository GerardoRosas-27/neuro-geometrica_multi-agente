use quantum_metacog::arbiter::{MetacognitiveArbiter, ZenoRegime};
use quantum_metacog::config::{ArbiterParams, BoundaryConfig, EngineConfig};
use quantum_metacog::observation::BoundaryEvent;
use quantum_metacog::runtime::QuantumMetacogEngine;
use quantum_metacog::state::QuantumState;
use rand::Rng;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

pub const MPO_ACTIONS: [&str; 4] = ["nutrientes", "explorar", "evitar", "conservar"];

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MpoBridgeReport {
    pub action: String,
    pub action_idx: usize,
    pub expected_reward: f64,
    pub expected_rewards: [f64; 4],
    pub policy_probs: [f64; 4],
    pub born_priors: [f64; 4],
    pub confidence: f64,
    pub temperature: f64,
    pub pred_error_ema: f64,
    pub lambda: f64,
    pub surprise: f64,
    pub entanglement_entropy: f64,
    pub coherence: f64,
    pub trace_err: f64,
    pub bond_dim: usize,
    pub n_sites: usize,
    pub regime: String,
    pub regime_metric: f64,
    pub retro_triggered: bool,
    pub retro_error: f64,
    pub alpha: f64,
    pub beta: f64,
    pub gamma: f64,
    pub boundary_event: String,
    pub truncation_err: f64,
    pub povm_completeness_err: f64,
    pub strategy_changes: u64,
    pub decisions: u64,
    pub brier: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MpoFeedbackReport {
    pub observed_reward: f64,
    pub expected_reward: f64,
    pub prediction_error: f64,
    pub pred_error_ema: f64,
    pub confidence: f64,
    pub temperature: f64,
    pub brier: f64,
    pub decisions: u64,
    pub strategy_changes: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MpoLiveBridge {
    pub engine: QuantumMetacogEngine,
    pub channel_reward_ema: [f64; 4],
    pub channel_err_ema: [f64; 4],
    pub channel_obs_count: [u64; 4],
    pub action_counts: [u64; 4],
    pub pred_err_ema: f64,
    pub confidence: f64,
    pub temperature: f64,
    pub brier_sum: f64,
    pub brier_n: u64,
    pub decisions: u64,
    pub strategy_changes: u64,
    pub last_action: usize,
    pub last_expected_reward: f64,
    pub last_regime: ZenoRegime,
    pub last_boundary_event: String,
    pub gamma_override: Option<f64>,
    pub use_mpo_prior: bool,
    pub use_anti_zeno_diversity: bool,
    /// Historial de inhibición suave por acción para prevenir colapso monopolista
    /// (como el 88.6% en `evitar` observado en v7.1).
    pub action_fatigue: [f64; 4],
}

fn default_engine_config(seed: u64) -> EngineConfig {
    EngineConfig {
        initial_sites: 6,
        phys_dim: 2,
        max_bond_dim: 8,
        svd_cutoff: 1e-10,
        lambda_base: 0.44,
        lambda_min: 0.05,
        lambda_max: 0.96,
        surprise_threshold: 0.58,
        retrodiction_window: 16,
        coupling_theta: 0.28,
        arbiter: ArbiterParams {
            alpha: 0.55,
            beta: 0.38,
            gamma: 0.16,
            decay: 0.24,
        },
        boundary: BoundaryConfig {
            eval_interval: 8,
            min_sites: 4,
            max_sites: 8,
            absorb_threshold: 0.55,
            expel_coherence_threshold: 0.08,
            expel_entropy_threshold: 0.06,
        },
        seed,
    }
}

fn boundary_label(ev: &BoundaryEvent) -> String {
    match ev {
        BoundaryEvent::None => "none".to_string(),
        BoundaryEvent::Absorbed { new_site, n_sites } => format!("absorbed:{new_site}->{n_sites}"),
        BoundaryEvent::Expelled {
            removed_site,
            n_sites,
        } => format!("expelled:{removed_site}->{n_sites}"),
    }
}

fn softmax4(logits: &[f64; 4], temp: f64) -> [f64; 4] {
    let t = temp.max(0.08);
    let max_l = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut exps = [0.0_f64; 4];
    let mut sum = 0.0_f64;
    for i in 0..4 {
        let v = ((logits[i] - max_l) / t).clamp(-40.0, 40.0).exp();
        exps[i] = v;
        sum += v;
    }
    if sum <= 1e-15 {
        return [0.25; 4];
    }
    [exps[0] / sum, exps[1] / sum, exps[2] / sum, exps[3] / sum]
}

impl MpoLiveBridge {
    pub fn new(seed: u64) -> Self {
        let cfg = default_engine_config(seed ^ 0x8F09_0001);
        let engine = QuantumMetacogEngine::new(cfg).expect("valid default MPO engine config");
        Self {
            engine,
            channel_reward_ema: [0.55, 0.50, 0.50, 0.50],
            channel_err_ema: [0.15; 4],
            channel_obs_count: [0; 4],
            action_counts: [0; 4],
            pred_err_ema: 0.06,
            confidence: 0.85,
            temperature: 0.38,
            brier_sum: 0.0,
            brier_n: 0,
            decisions: 0,
            strategy_changes: 0,
            last_action: 0,
            last_expected_reward: 0.55,
            last_regime: ZenoRegime::CriticalEdge,
            last_boundary_event: "none".to_string(),
            gamma_override: None,
            use_mpo_prior: true,
            use_anti_zeno_diversity: true,
            action_fatigue: [0.0; 4],
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn configure(
        &mut self,
        n_sites: Option<usize>,
        max_bond_dim: Option<usize>,
        alpha: Option<f64>,
        beta: Option<f64>,
        gamma: Option<f64>,
        decay: Option<f64>,
        disable_retrodiction: Option<bool>,
        use_mpo_prior: Option<bool>,
        use_anti_zeno_diversity: Option<bool>,
        reset_seed: Option<u64>,
    ) {
        if let Some(seed) = reset_seed {
            let mut cfg = default_engine_config(seed);
            if let Some(ns) = n_sites {
                cfg.initial_sites = ns.clamp(4, 8);
                cfg.boundary.min_sites = cfg.initial_sites.saturating_sub(2).max(2);
                cfg.boundary.max_sites = (cfg.initial_sites + 2).min(10);
            }
            if let Some(chi) = max_bond_dim {
                cfg.max_bond_dim = chi.clamp(2, 16);
            }
            if let Some(a) = alpha {
                cfg.arbiter.alpha = a.clamp(0.0, 2.0);
            }
            if let Some(b) = beta {
                cfg.arbiter.beta = b.clamp(0.0, 2.0);
            }
            if let Some(g) = gamma {
                cfg.arbiter.gamma = g.clamp(0.0, 2.0);
            }
            if let Some(d) = decay {
                cfg.arbiter.decay = d.clamp(0.01, 0.99);
            }
            self.engine = QuantumMetacogEngine::new(cfg).expect("valid configured MPO engine");
            self.channel_reward_ema = [0.55, 0.50, 0.50, 0.50];
            self.channel_err_ema = [0.15; 4];
            self.channel_obs_count = [0; 4];
            self.action_counts = [0; 4];
            self.pred_err_ema = 0.06;
            self.confidence = 0.85;
            self.temperature = 0.38;
            self.brier_sum = 0.0;
            self.brier_n = 0;
            self.decisions = 0;
            self.strategy_changes = 0;
            self.last_action = 0;
            self.last_expected_reward = 0.55;
            self.last_regime = ZenoRegime::CriticalEdge;
            self.last_boundary_event = "none".to_string();
            self.action_fatigue = [0.0; 4];
            self.gamma_override = match gamma {
                Some(g) if g <= 1e-9 => Some(0.0),
                _ => None,
            };
            self.use_mpo_prior = use_mpo_prior.unwrap_or(true);
            self.use_anti_zeno_diversity = use_anti_zeno_diversity.unwrap_or(true);
        } else {
            if let Some(chi) = max_bond_dim {
                let c = chi.clamp(2, 16);
                self.engine.config.max_bond_dim = c;
                self.engine.state.max_bond_dim = c;
            }
            if let Some(a) = alpha {
                self.engine.arbiter.params.alpha = a.clamp(0.0, 2.0);
            }
            if let Some(b) = beta {
                self.engine.arbiter.params.beta = b.clamp(0.0, 2.0);
            }
            if let Some(g) = gamma {
                let gv = g.clamp(0.0, 2.0);
                self.engine.arbiter.params.gamma = gv;
                self.gamma_override = if gv <= 1e-9 { Some(0.0) } else { None };
            }
            if let Some(d) = decay {
                self.engine.arbiter.params.decay = d.clamp(0.01, 0.99);
            }
            if let Some(mp) = use_mpo_prior {
                self.use_mpo_prior = mp;
            }
            if let Some(az) = use_anti_zeno_diversity {
                self.use_anti_zeno_diversity = az;
            }
        }
        if let Some(dr) = disable_retrodiction {
            self.engine.disable_retrodiction = dr;
        }
    }

    fn current_brier(&self) -> f64 {
        if self.brier_n == 0 {
            0.0
        } else {
            self.brier_sum / (self.brier_n as f64)
        }
    }

    fn decide_from_signals(
        &mut self,
        drive: [f64; 4],
        local_thetas: [f64; 6],
        local_phis: [f64; 6],
        env_stimulus: f64,
        risk_penalty: [f64; 4],
        deterministic: bool,
    ) -> MpoBridgeReport {
        if let Some(g) = self.gamma_override {
            self.engine.arbiter.params.gamma = g;
        }
        let rec =
            match self
                .engine
                .step_with_sensory_rotations(&local_thetas, &local_phis, env_stimulus)
            {
                Ok(r) => r,
                Err(_) => {
                    // Recuperación CPTP ante deriva extrema de truncamiento: reinicializar el sustrato
                    // MPO preservando parámetros adaptativos del árbitro y memoria del modelo forward.
                    let mut cfg = self.engine.config.clone();
                    cfg.arbiter = self.engine.arbiter.params.clone();
                    cfg.seed = cfg
                        .seed
                        .wrapping_add(self.decisions.wrapping_mul(0x9E37_79B9));
                    let saved_dis = self.engine.disable_retrodiction;
                    if let Ok(mut fresh) = QuantumMetacogEngine::new(cfg) {
                        fresh.tick = self.engine.tick;
                        fresh.disable_retrodiction = saved_dis;
                        self.engine = fresh;
                    }
                    self.engine
                        .step_with_sensory_rotations(&local_thetas, &local_phis, env_stimulus)
                        .expect("fresh MPO engine step must succeed")
                }
            };

        let excitations = self.engine.site_excitation_probs();
        let mut born_priors = [0.25_f64; 4];
        let mut bp_sum = 0.0_f64;
        for i in 0..4 {
            let p1 = excitations.get(i).copied().unwrap_or(0.5);
            let coh = self.engine.state.local_coherence(i.min(rec.n_sites - 1));
            let val = if self.use_mpo_prior {
                (0.65 * p1 + 0.35 * coh + 0.12 * drive[i].max(0.0)).max(0.02)
            } else {
                0.25
            };
            born_priors[i] = val;
            bp_sum += val;
        }
        for bp in &mut born_priors {
            *bp /= bp_sum.max(1e-12);
        }

        // Temperatura metacognitiva nítida en régimen estable y rápida ante shifts
        let retro_excess = (rec.retro_error - 0.22).max(0.0);
        let target_t = (0.68
            * (0.20 + 2.15 * self.pred_err_ema + 0.50 * retro_excess * (0.30 + self.pred_err_ema)))
            .clamp(0.14, 1.75);
        self.temperature = 0.75 * self.temperature + 0.25 * target_t;

        // Predicción de recompensa estrictamente pre-acción (misma base sensorial que v7
        // combinada con el modelo forward por canal) y término Anti-Zenón modulado por ambigüedad.
        let mut sorted_drive = drive;
        sorted_drive.sort_by(|a, b| b.total_cmp(a));
        let drive_gap = (sorted_drive[0] - sorted_drive[1]).max(0.0);
        let ambiguity = (1.0 - drive_gap).clamp(0.15, 1.0);
        let hazard_active = risk_penalty[0] > 0.25 || risk_penalty[1] > 0.25;

        let mut expected_rewards = [0.0_f64; 4];
        let mut logits = [0.0_f64; 4];
        for i in 0..4 {
            let obs_w = (self.channel_obs_count[i] as f64
                / (self.channel_obs_count[i] as f64 + 6.0))
                .clamp(0.0, 0.62);
            let risk_disc = if risk_penalty[i] > 0.28 {
                1.0 - 0.82 * risk_penalty[i].min(1.0)
            } else {
                1.0 - 0.25 * risk_penalty[i].min(1.0)
            };
            let adj_u = (drive[i] * risk_disc).clamp(0.0, 1.0);
            expected_rewards[i] =
                ((1.0 - obs_w) * adj_u + obs_w * self.channel_reward_ema[i]).clamp(0.01, 0.99);

            // Inhibición Anti-Zenón (gamma > 0) acotada por ambigüedad del entorno
            // sin sabotear la evitación de peligros reales.
            let inh_i = self
                .engine
                .arbiter
                .inhibition
                .get(i)
                .copied()
                .unwrap_or(0.0);
            let protect_hazard_avoid = hazard_active && i == 2 && expected_rewards[2] >= 0.50;
            let anti_zeno_term = if self.use_anti_zeno_diversity && !protect_hazard_avoid {
                ambiguity
                    * (1.05 - expected_rewards[i]).clamp(0.12, 1.0)
                    * (0.14 * self.action_fatigue[i] + 0.07 * inh_i * rec.gamma)
            } else {
                0.0
            };
            let uncertainty_bonus =
                0.16 * (1.0 - obs_w) * (0.18 + 0.75 * self.pred_err_ema + 0.35 * retro_excess);
            let risk_w = 1.18 + 0.90 * self.pred_err_ema + 0.60 * retro_excess;
            logits[i] = 1.90 * expected_rewards[i]
                + 0.18 * born_priors[i].max(1e-6).ln()
                + uncertainty_bonus
                - risk_w * risk_penalty[i]
                - anti_zeno_term;
        }

        let probs = softmax4(&logits, self.temperature);
        let best_idx = if deterministic {
            let mut idx = 0usize;
            let mut best_p = f64::NEG_INFINITY;
            for (i, &p) in probs.iter().enumerate() {
                if p > best_p {
                    best_p = p;
                    idx = i;
                }
            }
            idx
        } else {
            let u: f64 = self.engine.rng.gen();
            let mut cum = 0.0_f64;
            let mut picked = 3usize;
            for (i, &p) in probs.iter().enumerate() {
                cum += p;
                if u <= cum {
                    picked = i;
                    break;
                }
            }
            picked
        };

        // Actualizar fatiga de acción con ganancia adaptativa y el decaimiento del árbitro Zenón
        let keep = (1.0 - self.engine.arbiter.params.decay).clamp(0.0, 0.98);
        let gain = if hazard_active && best_idx == 2 {
            0.05
        } else if expected_rewards[best_idx] >= 0.75 && ambiguity < 0.40 {
            0.08
        } else {
            0.24
        };
        for (i, f) in self.action_fatigue.iter_mut().enumerate() {
            let hit = if i == best_idx { 1.0 } else { 0.0 };
            *f = (keep * *f + gain * self.engine.arbiter.params.gamma * hit).clamp(0.0, 2.5);
        }

        if self.decisions > 0 && best_idx != self.last_action {
            self.strategy_changes = self.strategy_changes.saturating_add(1);
        }
        self.decisions = self.decisions.saturating_add(1);
        self.action_counts[best_idx] = self.action_counts[best_idx].saturating_add(1);
        self.last_action = best_idx;
        self.last_expected_reward = expected_rewards[best_idx];
        self.last_regime = rec.regime;
        let b_ev = boundary_label(&rec.boundary_event);
        self.last_boundary_event = b_ev.clone();

        MpoBridgeReport {
            action: MPO_ACTIONS[best_idx].to_string(),
            action_idx: best_idx,
            expected_reward: self.last_expected_reward,
            expected_rewards,
            policy_probs: probs,
            born_priors,
            confidence: self.confidence,
            temperature: self.temperature,
            pred_error_ema: self.pred_err_ema,
            lambda: rec.lambda,
            surprise: rec.surprise,
            entanglement_entropy: rec.entanglement_entropy,
            coherence: rec.mean_coherence,
            trace_err: rec.trace_err,
            bond_dim: rec.max_bond_dim,
            n_sites: rec.n_sites,
            regime: format!("{:?}", rec.regime),
            regime_metric: rec.regime_metric,
            retro_triggered: rec.retro_triggered,
            retro_error: rec.retro_error,
            alpha: rec.alpha,
            beta: rec.beta,
            gamma: rec.gamma,
            boundary_event: b_ev,
            truncation_err: rec.truncation_err,
            povm_completeness_err: rec.povm_completeness_err,
            strategy_changes: self.strategy_changes,
            decisions: self.decisions,
            brier: self.current_brier(),
        }
    }

    /// Interfaz equitativa para la arena controlada multi-semilla (`nut`, `tox`, `front`, `vein`, `energy`).
    /// Usa EXACTAMENTE las mismas señales sensoriales crudas `expected_raw` y penalización `risk_penalty`
    /// que `micelio_hybrid.rs` (`v7_meta_champion`), con muestreo estocástico `softmax` cuando `deterministic=false`.
    pub fn step_arena(
        &mut self,
        nut: &[f64; 6],
        tox: &[f64; 6],
        front: &[f64; 6],
        vein: &[f64; 6],
        energy: f64,
        deterministic: bool,
    ) -> MpoBridgeReport {
        let max_nut = nut.iter().copied().fold(0.0_f64, f64::max);
        let max_tox = tox.iter().copied().fold(0.0_f64, f64::max);
        let max_front = front.iter().copied().fold(0.0_f64, f64::max);
        let max_vein = vein.iter().copied().fold(0.0_f64, f64::max);
        let scarcity = (1.0 - energy).clamp(0.0, 1.0);

        let drive = [
            max_nut.tanh(),
            max_front.tanh() * (0.45 + 0.55 * (1.0 - max_nut.min(1.0))),
            max_tox.tanh(),
            scarcity * (max_vein + 0.1).tanh(),
        ];
        let risk_penalty = [
            if max_tox > 0.0 { max_tox } else { 0.0 },
            if max_tox > 0.0 { max_tox } else { 0.0 },
            0.0,
            0.0,
        ];
        let local_thetas = [
            0.85 * drive[0],
            0.85 * drive[1],
            (1.15 * drive[2]).clamp(0.0, 1.4),
            0.85 * drive[3],
            0.55 * max_tox,
            0.55 * energy.clamp(0.05, 1.5),
        ];
        let local_phis = [
            0.40 * (max_nut - max_tox),
            0.40 * max_front,
            0.45 * max_tox,
            0.40 * scarcity,
            0.30 * max_tox,
            0.30 * max_vein,
        ];
        let env_stimulus = (max_tox + max_front * 0.6 + scarcity * 0.5).clamp(0.0, 2.0);
        self.decide_from_signals(
            drive,
            local_thetas,
            local_phis,
            env_stimulus,
            risk_penalty,
            deterministic,
        )
    }

    /// Interfaz 100% libre de fuga pre-LLM para la red viva (`cmd: "step"`).
    /// NO recibe `ext_conflict` de la primera respuesta del LLM: únicamente señales
    /// internas cognitivas + estado cuántico MPO + indicador FOK de memoria propia.
    #[allow(clippy::too_many_arguments)]
    pub fn step_live_cognitive(
        &mut self,
        epistemic_unc: &[f64; 6],
        hop_sim: f64,
        hop_novelty: f64,
        dual_head_js: f64,
        ast_surprise: f64,
        energy: f64,
        is_fok_candidate: bool,
        tri_norm_entropy: f64,
        hop_purity: f64,
    ) -> MpoBridgeReport {
        let mean_unc = epistemic_unc.iter().copied().sum::<f64>() / 6.0;
        let max_unc = epistemic_unc.iter().copied().fold(0.0_f64, f64::max);
        let sim = hop_sim.clamp(0.0, 1.0);
        let nov = hop_novelty.clamp(0.0, 1.0);
        let js = dual_head_js.clamp(0.0, 1.0);
        let ast = ast_surprise.clamp(0.0, 1.5);
        let e = energy.clamp(0.05, 1.5);

        let fok_boost = if is_fok_candidate { 0.85 } else { 0.0 };
        let n_probe = self.channel_obs_count[0] + self.channel_obs_count[1];
        let probe_w = (n_probe as f64 / (n_probe as f64 + 3.0)).clamp(0.0, 0.85);
        let mean_probe_rew = 0.5 * (self.channel_reward_ema[0] + self.channel_reward_ema[1]);
        let learned_hazard = probe_w * (1.0 - mean_probe_rew).clamp(0.0, 1.0);
        let internal_unc = (0.35 * max_unc
            + 0.25 * tri_norm_entropy.clamp(0.0, 1.0)
            + 0.25 * (1.0 - hop_purity.clamp(0.0, 1.0))
            + 0.15 * js)
            .clamp(0.0, 1.0);

        let drive = [
            // 0: nutrientes (aprovechar conocimiento sólido cuando acuerdo interno es alto)
            (0.62 * sim + 0.38 * (1.0 - internal_unc) - 0.40 * learned_hazard).clamp(0.0, 1.5),
            // 1: explorar (novedad alta + incertidumbre resoluble + energía suficiente)
            (0.62 * nov + 0.30 * mean_unc + 0.20 * ast - 0.30 * learned_hazard).clamp(0.0, 1.5),
            // 2: evitar (riesgo causal aprendido online + incertidumbre interna + desacuerdo dual-head)
            (0.55 * learned_hazard * (0.45 + 0.55 * internal_unc)
                + 0.55 * js
                + 0.40 * internal_unc
                - 0.70 * fok_boost)
                .clamp(0.0, 1.5),
            // 3: conservar (estabilización Zenón en FOK de memoria propia o energía baja)
            (fok_boost + 0.55 * (0.65 - e).max(0.0) + 0.28 * sim * (1.0 - internal_unc))
                .clamp(0.0, 1.5),
        ];
        let risk_penalty = [
            0.45 * learned_hazard + 0.30 * internal_unc + 0.15 * self.channel_err_ema[0],
            0.35 * learned_hazard + 0.20 * internal_unc + 0.12 * self.channel_err_ema[1],
            0.45 * fok_boost + 0.10 * sim * (1.0 - learned_hazard) + 0.08 * self.channel_err_ema[2],
            0.18 * nov + 0.10 * self.channel_err_ema[3],
        ];
        let local_thetas = [
            0.80 * drive[0],
            0.80 * drive[1],
            0.80 * drive[2],
            0.80 * drive[3],
            0.60 * js,
            0.60 * ast,
        ];
        let local_phis = [
            0.35 * sim,
            0.35 * nov,
            0.40 * js,
            0.40 * fok_boost,
            0.30 * max_unc,
            0.30 * (1.0 - e),
        ];
        let env_stimulus = (js + nov * 0.5 + ast * 0.4).clamp(0.0, 2.0);
        self.decide_from_signals(
            drive,
            local_thetas,
            local_phis,
            env_stimulus,
            risk_penalty,
            true,
        )
    }

    pub fn record_feedback(
        &mut self,
        observed_reward: f64,
        action_override: Option<usize>,
    ) -> MpoFeedbackReport {
        let obs = observed_reward.clamp(0.0, 1.0);
        let act = action_override.unwrap_or(self.last_action).min(3);
        let expected = self.last_expected_reward;
        let err = (obs - expected).abs();

        let post_shift =
            err > 0.28 && self.engine.last_retro_error > 0.16 && !self.engine.disable_retrodiction;
        if post_shift {
            self.channel_obs_count[act] = (self.channel_obs_count[act] / 2).max(1);
        } else {
            self.channel_obs_count[act] = self.channel_obs_count[act].saturating_add(1);
        }
        let n_a = self.channel_obs_count[act] as f64;
        // Tasa adaptativa rápida al inicio o ante sorpresa / shift retrodictivo
        let mut lr = (1.0 / n_a.min(10.0)).max(0.18) + if err > 0.35 { 0.22 } else { 0.0 };
        if post_shift {
            lr += 0.18;
        }
        let lr = lr.clamp(0.12, 0.65);

        self.channel_reward_ema[act] = (1.0 - lr) * self.channel_reward_ema[act] + lr * obs;
        self.channel_err_ema[act] = 0.78 * self.channel_err_ema[act] + 0.22 * err;
        self.pred_err_ema = 0.80 * self.pred_err_ema + 0.20 * err;
        self.confidence = (1.0 - self.pred_err_ema).clamp(0.05, 0.99);

        let sq = (obs - expected) * (obs - expected);
        self.brier_sum += sq;
        self.brier_n = self.brier_n.saturating_add(1);

        // Retroalimentar error real al árbitro Zenón/Anti-Zenón cuando hay sorpresa relevante
        if err > 0.30 {
            self.engine.arbiter.apply_retrodiction_correction(err);
            if self.gamma_override.is_none() {
                self.engine.arbiter.params.gamma =
                    self.engine.arbiter.params.gamma.clamp(0.06, 0.42);
            }
        }

        MpoFeedbackReport {
            observed_reward: obs,
            expected_reward: expected,
            prediction_error: err,
            pred_error_ema: self.pred_err_ema,
            confidence: self.confidence,
            temperature: self.temperature,
            brier: self.current_brier(),
            decisions: self.decisions,
            strategy_changes: self.strategy_changes,
        }
    }

    pub fn verify_invariants(&self) -> Result<(), String> {
        let tr = self.engine.state.trace();
        let tr_err = (tr - num_complex::Complex64::new(1.0, 0.0)).norm();
        if !tr_err.is_finite() || tr_err > 1e-6 {
            return Err(format!("traza MPO fuera de tolerancia: {tr_err}"));
        }
        let chi = self.engine.state.current_max_bond_dim();
        if chi > self.engine.config.max_bond_dim {
            return Err(format!(
                "bond dim {chi} excede max_bond_dim {}",
                self.engine.config.max_bond_dim
            ));
        }
        if self.engine.last_povm_completeness_err > 1e-11 {
            return Err(format!(
                "completitud POVM fuera de tolerancia: {}",
                self.engine.last_povm_completeness_err
            ));
        }
        if !self.temperature.is_finite() || !self.confidence.is_finite() {
            return Err("parámetros de MpoLiveBridge no finitos".to_string());
        }
        Ok(())
    }

    pub fn sha256_hash(&self) -> String {
        let mut hasher = Sha256::new();
        if let Ok(bytes) = serde_json::to_vec(self) {
            hasher.update(&bytes);
        }
        format!("{:x}", hasher.finalize())
    }

    pub fn status_json(&self) -> serde_json::Value {
        serde_json::json!({
            "version": "QUANTUM-METACOG v8.1 (MPO-POVM-Zeno)",
            "n_sites": self.engine.state.n_sites(),
            "bond_dims": self.engine.state.bond_dims(),
            "max_bond_dim_limit": self.engine.config.max_bond_dim,
            "max_observed_bond_dim": self.engine.state.max_observed_bond_dim,
            "cumulative_truncation_error": self.engine.state.cumulative_truncation_error,
            "trace_err": self.engine.last_trace_err,
            "povm_completeness_err": self.engine.last_povm_completeness_err,
            "entanglement_entropy": self.engine.last_entropy,
            "mean_coherence": self.engine.mean_local_coherence(),
            "alpha": self.engine.arbiter.params.alpha,
            "beta": self.engine.arbiter.params.beta,
            "gamma": self.engine.arbiter.params.gamma,
            "decay": self.engine.arbiter.params.decay,
            "regime": format!("{:?}", self.last_regime),
            "regime_metric": self.engine.arbiter.regime_metric,
            "retrodiction_triggers": self.engine.retrodiction_triggers,
            "disable_retrodiction": self.engine.disable_retrodiction,
            "last_retro_error": self.engine.last_retro_error,
            "boundary_absorptions": self.engine.boundary.total_absorptions,
            "boundary_expulsions": self.engine.boundary.total_expulsions,
            "last_boundary_event": self.last_boundary_event,
            "decisions": self.decisions,
            "strategy_changes": self.strategy_changes,
            "action_counts": self.action_counts,
            "confidence": self.confidence,
            "temperature": self.temperature,
            "pred_err_ema": self.pred_err_ema,
            "brier": self.current_brier(),
            "sha256": self.sha256_hash(),
        })
    }
}
