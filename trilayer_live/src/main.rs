#![recursion_limit = "512"]
//! Puente Rust persistente v5 (`trilayer_live`) para la Red Viva `ECHO-AST-3L-LIVE v5.0`.
//!
//! Reutiliza directamente todos los componentes congelados de `trilayer_consciousness` y
//! `marcus_neurosymbolic` SIN modificar ni un solo byte de `trilayer_consciousness/`,
//! `marcus_neurosymbolic/` ni `aura-engine/crates/`.
//!
//! Mejoras v5.0 (sobre v4.0):
//!   - Ensamble cortical dual-cabeza Dale (`residual_head` + `residual_head_b`) para varianza epistémica interna (`dual_head_js`).
//!   - Geometría pre-softmax (`res_logit_margin`), pureza local Hopfield top-12 (`hop_purity`) y norma oculta ReLU6 (`res_hidden_l2_norm`).
//!   - Monitor de segundo orden 16D con calibración en dos fases (BCE+Brier -> Platt Temperature+Bias sin reponderación).
//!   - SDT Tipo-2 exacto 4AFC (`d'`, `meta-d'`, `M-ratio`) y `AUROC2_ID` estrictamente intra-ID.
//!   - Adaptive Conformal Inference (`AciRiskController`) en línea + Metacognición Prospectiva FOK (`eval_fok`).
//!   - Pre-calibración LOO sin cold-start (`warmup_metacog`) y desacoplamiento de integridad estructural vs duda benigna de `W_0`.
//!   - Retrocompatibilidad completa con checkpoints v3 y v4 (`#[serde(default)]`).

mod kraus_povm;
mod metacog_v4;
mod micelio_hybrid;
mod mpo_live_bridge;

use kraus_povm::{KrausPovmEngine, KrausStepInput, KrausStepReport};
use marcus_neurosymbolic::free_energy::{
    MetacognitiveController, PrecisionProfile, StructuredSurprise, VariationalBelief,
    VariationalFreeEnergyResult,
};
use metacog_v4::{
    build_meta_features_v5, js_divergence_norm, mean_tri_pathway_js, normalize_128,
    normalized_entropy, top1_top2_margin, CorticalResidualHead128, FokPrediction, MetaAction,
    MetaPrediction, SecondOrderMetacogCalibrator, HOPFIELD_DIM, HOPFIELD_MAX_PROTOS, META_FEAT_DIM,
};
use micelio_hybrid::{
    channel_index, default_sector_adj, MicelioAblationConfig, MicelioHybridEngine,
    MicelioSelectionMode,
};
use mpo_live_bridge::MpoLiveBridge;
use rand_xoshiro::Xoshiro256StarStar;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::env;
use std::fs;
use std::io::{self, BufRead, Write};
use std::path::Path;
use trilayer_consciousness::architecture::{ArmConfig, ArmId, SeamBindingHead, TickTrace};
use trilayer_consciousness::benchmarks::SeedPrototypeBank;
use trilayer_consciousness::layer1_gwt::{
    SensoryTickInput, SlowIdentityCore, SubconsciousLayer1, TopDownControl, D_IN, K_MODULES,
    N_CLASSES,
};
use trilayer_consciousness::layer2_ast::{AstSchemaPacket, AttentionSchemaLayer2};
use trilayer_consciousness::layer3_meta::{MetacognitiveLayer3, SlowNeuromodGru};
use trilayer_consciousness::rng::{l2_norm, make_rng, sha256_f64_slice, softmax};
use trilayer_consciousness::safety::{
    CoreWriteBarrier, EpisodicTrace, HabituationIorBrake, HomeostaticBody,
    OfflineSleepConsolidator, RealityAnchor, SleepReport, SourceTag,
};

pub const CORE_SWR_COUNT: usize = 32;
pub const MAX_LLM_SWR_ANCHORS: usize = 512;
const MAX_MARCUS_CALIB_LOG: usize = 16384;

#[derive(Clone, Debug, Serialize, Deserialize)]
struct AnchorRecord {
    x: [f64; D_IN],
    target: usize,
    task_id: u8,
    label: String,
    #[serde(default)]
    hop_vec: Option<Vec<f64>>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct HopfieldPrototype {
    id: String,
    domain: String,
    vec: Vec<f64>, // normalizado L2, len = HOPFIELD_DIM (128D en v4; retrocompatible con 64D)
    strength: f64,
    #[serde(default)]
    target_class: Option<usize>,
}

/// Memoria Asociativa Hopfield Moderna Continua (Ramsauer et al. / MARCUS-FEP) en Rust puro (128D × 4,096).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct HopfieldCorticalBank {
    beta: f64,
    prototypes: Vec<HopfieldPrototype>,
}

impl HopfieldCorticalBank {
    fn new(beta: f64) -> Self {
        Self {
            beta,
            prototypes: Vec::new(),
        }
    }

    fn normalize(v: &[f64]) -> Vec<f64> {
        normalize_128(v)
    }

    /// Almacena o refuerza un prototipo tras consolidación en sueño (incluyendo su clase cortical).
    fn store(
        &mut self,
        id: String,
        domain: String,
        raw_vec: &[f64],
        target_class: Option<usize>,
    ) -> bool {
        let v = Self::normalize(raw_vec);
        let cls = target_class.map(|c| c % N_CLASSES);
        if let Some(existing) = self.prototypes.iter_mut().find(|p| p.id == id) {
            for (a, b) in existing.vec.iter_mut().zip(&v) {
                *a = 0.8 * *a + 0.2 * *b;
            }
            existing.vec = Self::normalize(&existing.vec);
            existing.strength = (existing.strength + 0.15).min(3.0);
            if cls.is_some() {
                existing.target_class = cls;
            }
            return false;
        }
        if self.prototypes.len() >= HOPFIELD_MAX_PROTOS {
            self.prototypes.remove(0);
        }
        self.prototypes.push(HopfieldPrototype {
            id,
            domain,
            vec: v,
            strength: 1.0,
            target_class: cls,
        });
        true
    }

    /// Consulta el banco Hopfield moderno: retorna `(mejor_id, similitud, energia_hopfield, novedad)`.
    fn query(&self, raw_q: &[f64]) -> (Option<String>, f64, f64, f64) {
        if self.prototypes.is_empty() {
            return (None, 0.0, 0.0, 1.0);
        }
        let q = Self::normalize(raw_q);
        let mut sims = Vec::with_capacity(self.prototypes.len());
        let mut best_idx = 0usize;
        let mut best_sim = f64::NEG_INFINITY;

        for (i, p) in self.prototypes.iter().enumerate() {
            let dot: f64 = q.iter().zip(&p.vec).map(|(a, b)| a * b).sum();
            sims.push(dot);
            if dot > best_sim {
                best_sim = dot;
                best_idx = i;
            }
        }
        let m = best_sim * self.beta;
        let lse: f64 = sims
            .iter()
            .map(|&s| (self.beta * s - m).exp())
            .sum::<f64>()
            .ln()
            + m;
        let energy = -lse / self.beta.max(1e-6);
        let novelty = (1.0 - best_sim.clamp(0.0, 1.0)).clamp(0.0, 1.0);
        (
            Some(self.prototypes[best_idx].id.clone()),
            best_sim.clamp(-1.0, 1.0),
            energy,
            novelty,
        )
    }

    /// Lectura de clase por atención softmax Hopfield moderna dispersa (top-K=12, Ramsauer et al.).
    /// Retorna `(clase_pred, max_similitud, distribucion_4_clases, pureza_vecindario_top12, sim_gap)`.
    fn classify_attention_with_purity_excl(
        &self,
        raw_q: &[f64],
        exclude_id: Option<&str>,
    ) -> (usize, f64, [f64; N_CLASSES], f64, f64) {
        let mut labeled: Vec<(usize, f64)> = {
            let q = Self::normalize(raw_q);
            self.prototypes
                .iter()
                .filter(|p| exclude_id.is_none_or(|ex| p.id != ex))
                .filter_map(|p| {
                    p.target_class.map(|c| {
                        let dot: f64 = q.iter().zip(&p.vec).map(|(a, b)| a * b).sum();
                        (c % N_CLASSES, dot)
                    })
                })
                .collect()
        };
        if labeled.is_empty() {
            return (0, 0.0, [1.0 / N_CLASSES as f64; N_CLASSES], 0.25, 0.0);
        }
        labeled.sort_by(|a, b| b.1.total_cmp(&a.1));
        let top_k = labeled.len().min(12);
        let max_sim = labeled[0].1;
        let second_sim = labeled.get(1).map_or(0.0, |x| x.1);
        let sim_gap = (max_sim - second_sim).clamp(0.0, 1.0);

        let beta_cls = (self.beta * 3.0).max(24.0);
        let beta_pur = 10.0;
        let mut class_weights = [0.0; N_CLASSES];
        let mut denom = 0.0;
        let mut pur_weights = [0.0; N_CLASSES];
        let mut pur_denom = 0.0;
        for &(c, s) in &labeled[..top_k] {
            let w = ((s - max_sim) * beta_cls).clamp(-60.0, 0.0).exp();
            class_weights[c] += w;
            denom += w;
            let wp = ((s - max_sim) * beta_pur).clamp(-40.0, 0.0).exp();
            pur_weights[c] += wp;
            pur_denom += wp;
        }
        let denom = denom.max(1e-15);
        for w in &mut class_weights {
            *w /= denom;
        }
        let pur_denom = pur_denom.max(1e-15);
        let mut best_c = 0usize;
        let mut best_p = -1.0;
        for (c, &p) in class_weights.iter().enumerate() {
            if p > best_p {
                best_p = p;
                best_c = c;
            }
        }
        let purity = (pur_weights[best_c] / pur_denom).clamp(0.0, 1.0);
        (
            best_c,
            max_sim.clamp(-1.0, 1.0),
            class_weights,
            purity,
            sim_gap,
        )
    }

    fn classify_attention_with_purity(
        &self,
        raw_q: &[f64],
    ) -> (usize, f64, [f64; N_CLASSES], f64, f64) {
        self.classify_attention_with_purity_excl(raw_q, None)
    }

    fn classify_attention_excluding(
        &self,
        raw_q: &[f64],
        exclude_id: &str,
    ) -> (usize, f64, [f64; N_CLASSES], f64, f64) {
        self.classify_attention_with_purity_excl(raw_q, Some(exclude_id))
    }

    fn classify_attention(&self, raw_q: &[f64]) -> (usize, f64, [f64; N_CLASSES]) {
        let (c, ms, cw, _, _) = self.classify_attention_with_purity(raw_q);
        (c, ms, cw)
    }

    /// Auditoría de recuperación exacta de prototipos almacenados (muestreo determinista hasta 64).
    fn audit_recall(&self) -> f64 {
        if self.prototypes.is_empty() {
            return 1.0;
        }
        let step = (self.prototypes.len() / 64).max(1);
        let mut total = 0usize;
        let mut hits = 0usize;
        for p in self.prototypes.iter().step_by(step).take(64) {
            let (best_id, _, _, _) = self.query(&p.vec);
            total += 1;
            if best_id.as_deref() == Some(p.id.as_str()) {
                hits += 1;
            }
        }
        hits as f64 / total.max(1) as f64
    }

    /// Auditoría de retención de clase cortical sobre prototipos etiquetados en Hopfield 64D.
    fn audit_class_retention(&self) -> f64 {
        let labeled: Vec<&HopfieldPrototype> = self
            .prototypes
            .iter()
            .filter(|p| p.target_class.is_some())
            .collect();
        if labeled.is_empty() {
            return 1.0;
        }
        let step = (labeled.len() / 64).max(1);
        let mut total = 0usize;
        let mut hits = 0usize;
        for p in labeled.iter().step_by(step).take(64) {
            let (pred_c, _, _) = self.classify_attention(&p.vec);
            total += 1;
            if Some(pred_c) == p.target_class {
                hits += 1;
            }
        }
        hits as f64 / total.max(1) as f64
    }
}

/// Evento compacto de calibración de `marcus_neurosymbolic::MetacognitiveController` para
/// reconstruir exactamente `calib_weights` y `ema_calib_err` sin modificar el crate congelado.
#[derive(Clone, Debug, Serialize, Deserialize)]
struct MarcusCalibOutcomeEvent {
    tick: usize,
    seam4: [f64; 4],
    primary_cert: f64,
    open_doubts: f64,
    ast_self_surprise: f64,
    observed_branch_disagreement: f64,
    echo_alarm: bool,
    high_conflict: bool,
    is_externally_grounded: bool,
    actual_success: bool,
}

impl MarcusCalibOutcomeEvent {
    fn replay_into(&self, mc: &mut MetacognitiveController) {
        let mut belief = VariationalBelief::new(4, format!("ast_t{}", self.tick));
        belief.mean_latent = self.seam4.to_vec();
        let log_v = (-1.6 + 2.4 * self.open_doubts + 0.8 * self.ast_self_surprise).clamp(-3.0, 1.5);
        belief.log_variance = vec![log_v; 4];
        belief.associative_confidence = self.primary_cert;
        belief.physical_validity = !self.echo_alarm && self.observed_branch_disagreement <= 0.48;

        let causal_surp = if self.high_conflict {
            3.5 * self.observed_branch_disagreement
        } else {
            0.4 * self.observed_branch_disagreement
        };
        let phys_surp = if self.echo_alarm { 1.6 } else { 0.0 };
        let alg_surp = 1.4 * self.ast_self_surprise;
        let perc_surp = 0.8 * self.open_doubts;
        let total_surp = perc_surp + alg_surp + phys_surp + causal_surp;

        let surprise = StructuredSurprise {
            perceptual_surprise: perc_surp,
            algebraic_surprise: alg_surp,
            physical_surprise: phys_surp,
            causal_surprise: causal_surp,
            total_surprise: total_surp,
            dominant_source: if self.echo_alarm {
                "internal_echo_ungrounded".into()
            } else if self.high_conflict {
                "orthogonal_branch_contradiction".into()
            } else {
                "ast_prediction_error".into()
            },
            diagnostic_details: Vec::new(),
        };

        let init_fe = 2.0 + total_surp;
        let opt_fe = (init_fe * (1.0 - 0.35 * (1.0 - self.open_doubts))).max(0.1);
        let fe_res = VariationalFreeEnergyResult {
            variational_free_energy: opt_fe,
            evidence_lower_bound: -opt_fe,
            accuracy: -perc_surp,
            complexity: opt_fe - perc_surp,
            surprise_upper_bound: opt_fe,
            precision_weighted_residuals: vec![self.open_doubts; 4],
        };
        let prec_profile = PrecisionProfile {
            sensory_precision: if self.is_externally_grounded {
                1.2
            } else {
                0.35
            },
            algebraic_precision: 1.0,
            physical_precision: 2.0,
            causal_precision: 1.4,
            epistemic_precision: (1.0 - self.open_doubts).clamp(0.2, 1.5),
        };

        let assess = mc.assess_and_control(&belief, init_fe, &fe_res, &surprise, &prec_profile);
        mc.record_outcome(&assess, &belief, &surprise, self.actual_success);
    }
}

/// Estado serializable completo de Capa 3 (envuelve `MetacognitiveLayer3` congelada).
#[derive(Clone, Debug, Serialize, Deserialize)]
struct PersistedLayer3State {
    slow_period: usize,
    enabled: bool,
    neuromod: SlowNeuromodGru,
    schema_window: VecDeque<AstSchemaPacket>,
    visit_counts: [usize; K_MODULES],
    last_control: TopDownControl,
    loops_broken: usize,
    contradictions_flagged: usize,
    echo_vetoes: usize,
    marcus_calib_log: Vec<MarcusCalibOutcomeEvent>,
}

/// Motor persistente vivo sobre los componentes congelados exactos de `trilayer_consciousness`.
/// Preserva la barrera `CoreWriteBarrier` (núcleo `core` privado en vigilia) y soporta
/// serialización y restauración BIT-A-BIT EXACTA (`PersistedLiveStateV3`).
#[derive(Clone, Debug)]
struct LivePersistentMind {
    seed: u64,
    config: ArmConfig,
    core: SlowIdentityCore,
    layer1: SubconsciousLayer1,
    layer2: AttentionSchemaLayer2,
    layer3: MetacognitiveLayer3,
    marcus_calib_log: Vec<MarcusCalibOutcomeEvent>,
    barrier: CoreWriteBarrier,
    reality_anchor: RealityAnchor,
    ior: HabituationIorBrake,
    body: HomeostaticBody,
    consolidator: OfflineSleepConsolidator,
    seam_head: SeamBindingHead,
    rng: Xoshiro256StarStar,
    wake_w_eff_snapshot: Vec<f64>,
    ticks_elapsed: usize,
}

impl LivePersistentMind {
    fn new(seed: u64, arm: ArmId) -> Self {
        let config = ArmConfig::for_arm(arm);
        let core = SlowIdentityCore::init(seed);
        let w0_hash = core.sha256_hash();
        let wake_snap = core.effective_main_weights();
        let layer1 = SubconsciousLayer1::new(seed, 3.4);
        let layer2 = AttentionSchemaLayer2::new(
            config.echo_delay_ticks,
            config.seam_kappa,
            config.enable_ast,
        );
        let layer3 = MetacognitiveLayer3::new(seed, 4, config.enable_layer3_metacog);

        Self {
            seed,
            config,
            core,
            layer1,
            layer2,
            layer3,
            marcus_calib_log: Vec::new(),
            barrier: CoreWriteBarrier::arm_for_waking(w0_hash),
            reality_anchor: RealityAnchor::default(),
            ior: HabituationIorBrake::new(K_MODULES),
            body: HomeostaticBody::default(),
            consolidator: OfflineSleepConsolidator::new(24.0),
            seam_head: SeamBindingHead::new(),
            rng: make_rng(seed ^ 0xEE00_A573),
            wake_w_eff_snapshot: wake_snap,
            ticks_elapsed: 0,
        }
    }

    fn core_readonly(&self) -> &SlowIdentityCore {
        &self.core
    }

    fn establish_core_identity(&mut self, samples: &[([f64; D_IN], usize)], epochs: usize) {
        let (anchor, fisher) = self
            .core
            .pretrain_identity_and_fisher(samples, epochs, 0.10);
        self.consolidator.ewc_anchor_w = anchor;
        self.consolidator.fisher_omega = fisher;
        self.consolidator.ewc_initialized = true;
        self.consolidator.swr_anchors = samples
            .iter()
            .take(CORE_SWR_COUNT)
            .map(|&(x, y)| EpisodicTrace {
                x: x.to_vec(),
                target_class: y,
                source: SourceTag::ExternalGrounded,
                was_vetoed: false,
                dogma_score: 0.0,
                branch_disagreement: 0.0,
                reward_grounding: 1.0,
                task_id: 0,
            })
            .collect();
        let h = self.core.sha256_hash();
        self.barrier.reseal_after_sleep(h);
        self.wake_w_eff_snapshot = self.core.effective_main_weights();
    }

    fn waking_core_drift_l2(&self) -> f64 {
        let now = self.core.effective_main_weights();
        let diff: Vec<f64> = now
            .iter()
            .zip(&self.wake_w_eff_snapshot)
            .map(|(a, b)| a - b)
            .collect();
        l2_norm(&diff)
    }

    fn evaluate_frozen(&self, x: &[f64; D_IN], use_fast: bool) -> (usize, f64, [f64; N_CLASSES]) {
        let base = self.core.logits_main(x);
        let da = if use_fast && self.config.enable_fast_weights {
            self.layer1.fast.delta_logits_a(x)
        } else {
            [0.0; N_CLASSES]
        };
        let mut logits = [0.0; N_CLASSES];
        for c in 0..N_CLASSES {
            logits[c] = 1.6 * (base[c] + da[c]);
        }
        let pv = softmax(&logits);
        let mut probs = [0.0; N_CLASSES];
        probs.copy_from_slice(&pv);
        let mut best_c = 0usize;
        let mut best_p = -1.0;
        for (c, &p) in probs.iter().enumerate() {
            if p > best_p {
                best_p = p;
                best_c = c;
            }
        }
        (best_c, best_p, probs)
    }

    /// Ejecuta exactamente el mismo ciclo dinámico de 3 capas de `TriLayerMind::tick`
    /// preservando el registro compacto para restauración exacta de `marcus_meta`.
    fn tick(&mut self, input: &SensoryTickInput, task_id: u8) -> TickTrace {
        self.ticks_elapsed += 1;

        let td = self.layer3.last_control.clone();
        let broadcast = self.layer1.step_dark_and_ignite(
            &self.core,
            input,
            &self.ior,
            &td,
            self.config.enable_fast_weights,
            self.config.enable_ior_curiosity,
            self.config.enable_kuramoto_gate,
            &mut self.rng,
        );

        if self.config.enable_ior_curiosity {
            self.ior.observe_ignition(if broadcast.ignited {
                Some(broadcast.winner_module)
            } else {
                None
            });
        }

        let mut ior_summary = [0.0; K_MODULES];
        for (k, slot) in ior_summary.iter_mut().enumerate() {
            *slot = self.ior.penalty(k);
        }

        let approx_draw = if broadcast.ignited { 0.35 } else { 0.08 };
        let ast_schema = self.layer2.observe_and_register(
            input.tick,
            broadcast.clone(),
            &ior_summary,
            self.body.metabolic_energy,
            approx_draw,
        );

        let meta_report = self.layer3.reflect_on_ast(
            &ast_schema,
            self.layer1.fast.saturation_ratio(),
            self.body.metabolic_energy,
            &mut self.reality_anchor,
            self.config.enforce_reality_anchor,
            self.config.enable_ior_curiosity,
        );

        if let Some(lm) = meta_report.loop_detected_module {
            if self.config.enable_ior_curiosity {
                self.ior.inject_metacog_inhibition(lm, 1.25);
            }
        }

        let mut fast_write_mag = 0.0;
        let x_used = input.external_x.unwrap_or(self.layer1.last_sensory_x);

        if self.config.enable_fast_weights {
            let mut alpha = meta_report.control.alpha_dopamine;
            let lambda = meta_report.control.lambda_decay;

            let (err_a, err_b, gate_delta) = if let Some(y_true) = input.grounded_target {
                let mut ea = [0.0; N_CLASSES];
                let mut eb = [0.0; N_CLASSES];
                let clean_grounded = input.source.is_externally_grounded()
                    && input.contradiction_strength < 0.25
                    && !meta_report.echo_hallucination_blocked;
                for c in 0..N_CLASSES {
                    let t_c = if c == y_true { 1.0 } else { 0.0 };
                    ea[c] = t_c - broadcast.probs_a[c];
                    eb[c] = if clean_grounded {
                        t_c - broadcast.probs_b[c]
                    } else {
                        (1.0 - t_c) / (N_CLASSES - 1) as f64 - broadcast.probs_b[c]
                    };
                }
                let gate = if clean_grounded {
                    let pe_surp = (1.0 - broadcast.probs_a[y_true]).clamp(0.0, 1.0);
                    alpha = (alpha + 0.65 * pe_surp).clamp(0.10, 0.98);
                    1.0
                } else if meta_report.control.metacog_veto {
                    0.0
                } else {
                    0.35
                };
                (ea, eb, gate)
            } else {
                let mut eb = [0.0; N_CLASSES];
                for (c, ebc) in eb.iter_mut().enumerate() {
                    *ebc = if c == broadcast.pred_class {
                        -0.5
                    } else {
                        0.16
                    };
                }
                ([0.0; N_CLASSES], eb, 0.0)
            };

            fast_write_mag = self
                .layer1
                .fast
                .update_three_factor(&x_used, &err_a, &err_b, alpha, lambda, gate_delta, true);
        }

        if let Some(y_cand) = input.grounded_target {
            let reward_g = if input.source.is_externally_grounded()
                && !meta_report.control.metacog_veto
                && input.contradiction_strength < 0.25
            {
                1.0
            } else {
                0.1
            };
            self.consolidator.push_episode(EpisodicTrace {
                x: x_used.to_vec(),
                target_class: y_cand,
                source: input.source,
                was_vetoed: meta_report.control.metacog_veto,
                dogma_score: meta_report.dogma_score,
                branch_disagreement: broadcast.branch_disagreement,
                reward_grounding: reward_g,
                task_id,
            });
        } else if input.source == SourceTag::InternalEcho {
            self.consolidator.push_episode(EpisodicTrace {
                x: x_used.to_vec(),
                target_class: broadcast.pred_class,
                source: SourceTag::InternalEcho,
                was_vetoed: meta_report.echo_hallucination_blocked
                    || meta_report.control.metacog_veto,
                dogma_score: meta_report.dogma_score.max(0.55),
                branch_disagreement: broadcast.branch_disagreement,
                reward_grounding: 0.0,
                task_id,
            });
        }

        // Retroalimentar calibración de `marcus_neurosymbolic::MetacognitiveController`
        // y guardar el evento compacto para restauración bit-a-bit exacta.
        let grounded_outcome = if let Some(y_true) = input.grounded_target {
            Some(broadcast.pred_class == y_true)
        } else if input.source == SourceTag::InternalEcho {
            Some(false)
        } else {
            None
        };
        if let Some(actual_success) = grounded_outcome {
            self.layer3.record_grounded_outcome(actual_success);
            if self.layer3.enabled {
                let primary_cert = ast_schema
                    .link
                    .as_ref()
                    .map_or(0.60, |l| l.primary_certainty);
                let open_doubts = ast_schema
                    .link
                    .as_ref()
                    .map_or(ast_schema.observed_branch_disagreement, |l| l.open_doubts);
                let mut seam4 = [0.0; 4];
                seam4.copy_from_slice(&ast_schema.seam_trace[..4]);
                let ev = MarcusCalibOutcomeEvent {
                    tick: ast_schema.tick,
                    seam4,
                    primary_cert,
                    open_doubts,
                    ast_self_surprise: ast_schema.ast_self_surprise,
                    observed_branch_disagreement: ast_schema.observed_branch_disagreement,
                    echo_alarm: meta_report.echo_hallucination_blocked,
                    high_conflict: ast_schema.observed_branch_disagreement > 0.34,
                    is_externally_grounded: ast_schema.observed_source.is_externally_grounded(),
                    actual_success,
                };
                if self.marcus_calib_log.len() >= MAX_MARCUS_CALIB_LOG {
                    self.marcus_calib_log.remove(0);
                }
                self.marcus_calib_log.push(ev);
            }
        }

        let mandatory_sleep = self.body.consume_tick(
            broadcast.ignited,
            fast_write_mag,
            meta_report.ran_slow_reflection,
            self.config.enforce_homeostatic_limits,
        );
        self.body.dale_violations_observed += self.core.dale_violations();

        let w0_immutable_verified = self
            .barrier
            .verify_waking_immutability(&self.core.sha256_hash());

        let final_confidence = if self.config.enable_layer3_metacog {
            meta_report.calibrated_confidence
        } else {
            broadcast.raw_confidence
        };

        let final_pred_class = broadcast.pred_class;
        TickTrace {
            tick: input.tick,
            dormant_in_silence: false,
            reflex: broadcast.reflex.clone(),
            broadcast,
            ast_schema,
            meta_report,
            final_pred_class,
            final_confidence,
            fast_write_magnitude: fast_write_mag,
            metabolic_energy: self.body.metabolic_energy,
            mandatory_sleep_requested: mandatory_sleep,
            w0_immutable_verified,
        }
    }

    fn disconnected_sleep_cycle(&mut self) -> SleepReport {
        self.layer1.fast.reset();
        self.ior.reset();
        self.reality_anchor = RealityAnchor::default();

        if !self.config.enable_offline_sleep_ewc {
            let reviewed = self.consolidator.buffer.len();
            self.consolidator.buffer.clear();
            let dv = self.core.dale_violations();
            return SleepReport {
                episodes_reviewed: reviewed,
                episodes_accepted: 0,
                episodes_rejected_toxic: 0,
                ewc_penalty_mean: 0.0,
                pruned_synapses: 0,
                total_synapses: self.core.w_e.len() + self.core.proj_e.len(),
                pruned_pct: 0.0,
                dale_violations: dv,
                w0_sha256_after: self.core.sha256_hash(),
            };
        }

        self.barrier.open_for_disconnected_sleep();
        let rep = self.core.sleep_consolidate_ewc_and_prune(
            &mut self.barrier,
            &mut self.consolidator,
            0.065,
            0.065,
        );
        self.wake_w_eff_snapshot = self.core.effective_main_weights();
        self.body.restore_after_sleep();
        rep
    }

    #[allow(clippy::too_many_arguments)]
    fn export_state(
        &self,
        tick_counter: usize,
        total_sleeps: usize,
        core_anchors: &[AnchorRecord],
        learned_llm_anchors: &[AnchorRecord],
        hopfield: &HopfieldCorticalBank,
        residual_head: &CorticalResidualHead128,
        residual_head_b: &CorticalResidualHead128,
        metacog: &SecondOrderMetacogCalibrator,
        kraus: &KrausPovmEngine,
        micelio: &MicelioHybridEngine,
    ) -> PersistedLiveStateV3 {
        let w0_sha256 = self.core.sha256_hash();
        let ewc_anchor_sha256 = sha256_f64_slice(&self.consolidator.ewc_anchor_w);
        let fisher_omega_sha256 = sha256_f64_slice(&self.consolidator.fisher_omega);
        let residual_sha256 = residual_head.sha256_hash();
        let residual_b_sha256 = residual_head_b.sha256_hash();
        let metacog_sha256 = metacog.sha256_hash();
        let kraus_sha256 = kraus.sha256_hash();
        let micelio_sha256 = micelio.sha256_hash();
        PersistedLiveStateV3 {
            version: 8,
            seed: self.seed,
            tick_counter,
            ticks_elapsed: self.ticks_elapsed,
            total_sleeps,
            w0_sha256,
            ewc_anchor_sha256,
            fisher_omega_sha256,
            config: self.config.clone(),
            core: self.core.clone(),
            layer1: self.layer1.clone(),
            layer2: self.layer2.clone(),
            layer3: PersistedLayer3State {
                slow_period: self.layer3.slow_period,
                enabled: self.layer3.enabled,
                neuromod: self.layer3.neuromod.clone(),
                schema_window: self.layer3.schema_window.clone(),
                visit_counts: self.layer3.visit_counts,
                last_control: self.layer3.last_control.clone(),
                loops_broken: self.layer3.loops_broken,
                contradictions_flagged: self.layer3.contradictions_flagged,
                echo_vetoes: self.layer3.echo_vetoes,
                marcus_calib_log: self.marcus_calib_log.clone(),
            },
            barrier: self.barrier.clone(),
            reality_anchor: self.reality_anchor.clone(),
            ior: self.ior.clone(),
            body: self.body.clone(),
            consolidator: self.consolidator.clone(),
            seam_head: self.seam_head.clone(),
            rng: self.rng.clone(),
            wake_w_eff_snapshot: self.wake_w_eff_snapshot.clone(),
            core_anchors: core_anchors.to_vec(),
            learned_llm_anchors: learned_llm_anchors.to_vec(),
            hopfield: hopfield.clone(),
            residual_head: Some(residual_head.clone()),
            residual_sha256: Some(residual_sha256),
            residual_head_b: Some(residual_head_b.clone()),
            residual_b_sha256: Some(residual_b_sha256),
            metacog: Some(metacog.clone()),
            metacog_sha256: Some(metacog_sha256),
            kraus: Some(kraus.clone()),
            kraus_sha256: Some(kraus_sha256),
            micelio: Some(micelio.clone()),
            micelio_sha256: Some(micelio_sha256),
            mpo_bridge: None,
            mpo_sha256: None,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn export_state_v9(
        &self,
        tick_counter: usize,
        total_sleeps: usize,
        core_anchors: &[AnchorRecord],
        learned_llm_anchors: &[AnchorRecord],
        hopfield: &HopfieldCorticalBank,
        residual_head: &CorticalResidualHead128,
        residual_head_b: &CorticalResidualHead128,
        metacog: &SecondOrderMetacogCalibrator,
        kraus: &KrausPovmEngine,
        micelio: &MicelioHybridEngine,
        mpo_bridge: &MpoLiveBridge,
    ) -> PersistedLiveStateV3 {
        let mut st = self.export_state(
            tick_counter,
            total_sleeps,
            core_anchors,
            learned_llm_anchors,
            hopfield,
            residual_head,
            residual_head_b,
            metacog,
            kraus,
            micelio,
        );
        st.version = 9;
        st.mpo_sha256 = Some(mpo_bridge.sha256_hash());
        st.mpo_bridge = Some(mpo_bridge.clone());
        st
    }

    /// Restaura BIT-A-BIT TODO el estado persistido (soportando v3..v9) verificando integridad
    /// criptográfica SHA-256 completa (64 hex) de `W_0`, `ewc_anchor_w`, `fisher_omega`,
    /// `residual_head`, `residual_head_b`, `SecondOrderMetacogCalibrator`, `KrausPovmEngine`,
    /// `MicelioHybridEngine`, `MpoLiveBridge` y Ley de Dale == 0.
    fn restore_from_state(mut saved: PersistedLiveStateV3) -> Result<BuiltMindBundle, String> {
        if !(3..=9).contains(&saved.version) {
            return Err(format!(
                "Versión de checkpoint no soportada: {}",
                saved.version
            ));
        }
        let actual_w0 = saved.core.sha256_hash();
        if actual_w0 != saved.w0_sha256 {
            return Err(format!(
                "Integridad SHA-256 de W_0 fallida: esperado={} actual={}",
                saved.w0_sha256, actual_w0
            ));
        }
        let actual_ewc = sha256_f64_slice(&saved.consolidator.ewc_anchor_w);
        if actual_ewc != saved.ewc_anchor_sha256 {
            return Err(format!(
                "Integridad SHA-256 de ewc_anchor_w fallida: esperado={} actual={}",
                saved.ewc_anchor_sha256, actual_ewc
            ));
        }
        let actual_fisher = sha256_f64_slice(&saved.consolidator.fisher_omega);
        if actual_fisher != saved.fisher_omega_sha256 {
            return Err(format!(
                "Integridad SHA-256 de fisher_omega fallida: esperado={} actual={}",
                saved.fisher_omega_sha256, actual_fisher
            ));
        }
        let dale_v = saved.core.dale_violations();
        if dale_v != 0 {
            return Err(format!(
                "Checkpoint rechazado por violaciones de Ley de Dale: {dale_v}"
            ));
        }

        // Restaurar o inicializar cabezas corticales residuales Dale (`A` y `B`)
        let residual_head = if let Some(rh) = saved.residual_head.take() {
            if saved.version >= 4 {
                let exp_r = saved.residual_sha256.as_deref().unwrap_or("");
                let act_r = rh.sha256_hash();
                if act_r != exp_r {
                    return Err(format!(
                        "Integridad SHA-256 de residual_head fallida: esperado={exp_r} actual={act_r}"
                    ));
                }
            }
            let r_dv = rh.dale_violations();
            if r_dv != 0 {
                return Err(format!(
                    "Checkpoint rechazado por violaciones Dale en residual_head: {r_dv}"
                ));
            }
            rh
        } else {
            CorticalResidualHead128::init(saved.seed)
        };

        let residual_head_b = if let Some(rhb) = saved.residual_head_b.take() {
            if saved.version >= 5 {
                let exp_rb = saved.residual_b_sha256.as_deref().unwrap_or("");
                let act_rb = rhb.sha256_hash();
                if act_rb != exp_rb {
                    return Err(format!(
                        "Integridad SHA-256 de residual_head_b fallida: esperado={exp_rb} actual={act_rb}"
                    ));
                }
            }
            let rb_dv = rhb.dale_violations();
            if rb_dv != 0 {
                return Err(format!(
                    "Checkpoint rechazado por violaciones Dale en residual_head_b: {rb_dv}"
                ));
            }
            rhb
        } else {
            CorticalResidualHead128::init(saved.seed ^ 0xD1A1_5EED)
        };

        let mut metacog = if let Some(mc) = saved.metacog.take() {
            if saved.version == 4 {
                let exp_m = saved.metacog_sha256.as_deref().unwrap_or("");
                let act_m = mc.sha256_hash_v4_compat();
                if act_m != exp_m {
                    return Err(format!(
                        "Integridad SHA-256 de metacog v4 fallida: esperado={exp_m} actual={act_m}"
                    ));
                }
            } else if saved.version >= 5 {
                let exp_m = saved.metacog_sha256.as_deref().unwrap_or("");
                let act_m = mc.sha256_hash();
                if act_m != exp_m {
                    return Err(format!(
                        "Integridad SHA-256 de metacog v5 fallida: esperado={exp_m} actual={act_m}"
                    ));
                }
            }
            mc
        } else {
            SecondOrderMetacogCalibrator::init(saved.seed)
        };
        metacog.ensure_v5_dims();

        let kraus = if let Some(kp) = saved.kraus.take() {
            if saved.version >= 6 {
                let exp_k = saved.kraus_sha256.as_deref().unwrap_or("");
                let act_k = kp.sha256_hash();
                if act_k != exp_k {
                    return Err(format!(
                        "Integridad SHA-256 de kraus_povm fallida: esperado={exp_k} actual={act_k}"
                    ));
                }
            }
            kp.verify_invariants()
                .map_err(|e| format!("Checkpoint rechazado por invariante Kraus/POVM: {e}"))?;
            kp
        } else {
            KrausPovmEngine::new()
        };

        let micelio = if let Some(mc_eng) = saved.micelio.take() {
            if saved.version == 7 {
                let exp_mc = saved.micelio_sha256.as_deref().unwrap_or("");
                let act_mc = mc_eng.sha256_hash_v7_compat();
                if act_mc != exp_mc {
                    return Err(format!(
                        "Integridad SHA-256 de micelio_hybrid v7 fallida: esperado={exp_mc} actual={act_mc}"
                    ));
                }
            } else if saved.version >= 8 {
                let exp_mc = saved.micelio_sha256.as_deref().unwrap_or("");
                let act_mc = mc_eng.sha256_hash();
                if act_mc != exp_mc {
                    return Err(format!(
                        "Integridad SHA-256 de micelio_hybrid fallida: esperado={exp_mc} actual={act_mc}"
                    ));
                }
            }
            mc_eng
                .verify_invariants()
                .map_err(|e| format!("Checkpoint rechazado por invariante Micelio: {e}"))?;
            mc_eng
        } else {
            MicelioHybridEngine::new(saved.seed)
        };

        let mpo_bridge = if let Some(mb) = saved.mpo_bridge.take() {
            if saved.version >= 9 {
                let exp_mp = saved.mpo_sha256.as_deref().unwrap_or("");
                let act_mp = mb.sha256_hash();
                if act_mp != exp_mp {
                    return Err(format!(
                        "Integridad SHA-256 de mpo_bridge fallida: esperado={exp_mp} actual={act_mp}"
                    ));
                }
            }
            mb.verify_invariants()
                .map_err(|e| format!("Checkpoint rechazado por invariante MPO-POVM: {e}"))?;
            mb
        } else {
            MpoLiveBridge::new(saved.seed)
        };

        // Retrocompatibilidad v3..v6 -> v7: normalizar prototipos a 128D sin tocar W_0
        for p in &mut saved.hopfield.prototypes {
            if p.vec.len() != HOPFIELD_DIM {
                p.vec = normalize_128(&p.vec);
            }
            if p.target_class.is_none() {
                if let Some(a) = saved.learned_llm_anchors.iter().find(|a| a.label == p.id) {
                    p.target_class = Some(a.target % N_CLASSES);
                }
            }
        }
        for a in &mut saved.learned_llm_anchors {
            if let Some(hv) = &mut a.hop_vec {
                if hv.len() != HOPFIELD_DIM {
                    *hv = normalize_128(hv);
                }
            } else if let Some(p) = saved.hopfield.prototypes.iter().find(|p| p.id == a.label) {
                a.hop_vec = Some(p.vec.clone());
            }
        }

        let mut layer3 =
            MetacognitiveLayer3::new(saved.seed, saved.layer3.slow_period, saved.layer3.enabled);
        layer3.neuromod = saved.layer3.neuromod;
        layer3.schema_window = saved.layer3.schema_window;
        layer3.visit_counts = saved.layer3.visit_counts;
        layer3.last_control = saved.layer3.last_control;
        layer3.loops_broken = saved.layer3.loops_broken;
        layer3.contradictions_flagged = saved.layer3.contradictions_flagged;
        layer3.echo_vetoes = saved.layer3.echo_vetoes;
        for ev in &saved.layer3.marcus_calib_log {
            ev.replay_into(&mut layer3.marcus_meta);
        }

        let mind = Self {
            seed: saved.seed,
            config: saved.config,
            core: saved.core,
            layer1: saved.layer1,
            layer2: saved.layer2,
            layer3,
            marcus_calib_log: saved.layer3.marcus_calib_log,
            barrier: saved.barrier,
            reality_anchor: saved.reality_anchor,
            ior: saved.ior,
            body: saved.body,
            consolidator: saved.consolidator,
            seam_head: saved.seam_head,
            rng: saved.rng,
            wake_w_eff_snapshot: saved.wake_w_eff_snapshot,
            ticks_elapsed: saved.ticks_elapsed,
        };

        Ok(BuiltMindBundle {
            mind,
            core_anchors: saved.core_anchors,
            learned_anchors: saved.learned_llm_anchors,
            hopfield: saved.hopfield,
            residual_head,
            residual_head_b,
            metacog,
            kraus,
            micelio,
            mpo_bridge,
            tick_counter: saved.tick_counter,
            total_sleeps: saved.total_sleeps,
            restored_from_checkpoint: true,
            restore_error: None,
        })
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct PersistedLiveStateV3 {
    version: u8,
    seed: u64,
    tick_counter: usize,
    ticks_elapsed: usize,
    total_sleeps: usize,
    w0_sha256: String,
    ewc_anchor_sha256: String,
    fisher_omega_sha256: String,
    config: ArmConfig,
    core: SlowIdentityCore,
    layer1: SubconsciousLayer1,
    layer2: AttentionSchemaLayer2,
    layer3: PersistedLayer3State,
    barrier: CoreWriteBarrier,
    reality_anchor: RealityAnchor,
    ior: HabituationIorBrake,
    body: HomeostaticBody,
    consolidator: OfflineSleepConsolidator,
    seam_head: SeamBindingHead,
    rng: Xoshiro256StarStar,
    wake_w_eff_snapshot: Vec<f64>,
    core_anchors: Vec<AnchorRecord>,
    learned_llm_anchors: Vec<AnchorRecord>,
    hopfield: HopfieldCorticalBank,
    #[serde(default)]
    residual_head: Option<CorticalResidualHead128>,
    #[serde(default)]
    residual_sha256: Option<String>,
    #[serde(default)]
    residual_head_b: Option<CorticalResidualHead128>,
    #[serde(default)]
    residual_b_sha256: Option<String>,
    #[serde(default)]
    metacog: Option<SecondOrderMetacogCalibrator>,
    #[serde(default)]
    metacog_sha256: Option<String>,
    #[serde(default)]
    kraus: Option<KrausPovmEngine>,
    #[serde(default)]
    kraus_sha256: Option<String>,
    #[serde(default)]
    micelio: Option<MicelioHybridEngine>,
    #[serde(default)]
    micelio_sha256: Option<String>,
    #[serde(default)]
    mpo_bridge: Option<MpoLiveBridge>,
    #[serde(default)]
    mpo_sha256: Option<String>,
}

#[derive(Deserialize)]
struct HopfieldInput {
    id: String,
    domain: String,
    vec: Vec<f64>,
    #[serde(default)]
    target_class: Option<usize>,
}

#[derive(Deserialize)]
#[serde(tag = "cmd", rename_all = "snake_case")]
#[allow(clippy::large_enum_variant)]
enum Request {
    Step {
        x: Option<[f64; D_IN]>,
        channel: Option<usize>,
        source: Option<String>,
        target: Option<usize>,
        contradiction: Option<f64>,
        urgency: Option<f64>,
        hazard_action: Option<usize>,
        sticky_trap: Option<usize>,
        phase_noise: Option<f64>,
        task_id: Option<u8>,
        hopfield_query: Option<Vec<f64>>,
        #[serde(default)]
        vault_sim: Option<f64>,
        #[serde(default)]
        cortical_surprise_bpb: Option<f64>,
        #[serde(default)]
        cortical_epistemic_js: Option<f64>,
        #[serde(default)]
        is_ood_probe: Option<bool>,
        #[serde(default)]
        record_for_calib: Option<bool>,
        #[serde(default)]
        lamp_strength_override: Option<f64>,
        #[serde(default)]
        zeno_dt_override: Option<f64>,
        #[serde(default)]
        shadow_kick_module: Option<usize>,
        #[serde(default)]
        shadow_kick_amp: Option<f64>,
        #[serde(default)]
        is_fok_candidate: Option<bool>,
    },
    Sleep {
        new_anchors: Option<Vec<AnchorRecord>>,
        new_hopfield: Option<Vec<HopfieldInput>>,
    },
    EvalFrozen {
        x: [f64; D_IN],
        use_fast: Option<bool>,
        #[serde(default)]
        hop_q: Option<Vec<f64>>,
        #[serde(default)]
        vault_sim: Option<f64>,
        #[serde(default)]
        cortical_surprise_bpb: Option<f64>,
        #[serde(default)]
        cortical_epistemic_js: Option<f64>,
        #[serde(default)]
        external_conflict: Option<f64>,
        #[serde(default)]
        ast_self_surprise: Option<f64>,
        #[serde(default)]
        branch_disagreement: Option<f64>,
        #[serde(default)]
        marcus_l3_conf: Option<f64>,
        #[serde(default)]
        second_order_perturbation: Option<String>,
        #[serde(default)]
        perturb_seed: Option<u64>,
    },
    EvalFok {
        x: [f64; D_IN],
        #[serde(default)]
        hop_q: Option<Vec<f64>>,
        #[serde(default)]
        vault_sim: Option<f64>,
        #[serde(default)]
        cortical_surprise_bpb: Option<f64>,
        #[serde(default)]
        external_conflict: Option<f64>,
    },
    WarmupMetacog,
    RecordMetaOutcome {
        features: Vec<f64>,
        raw_conf: f64,
        meta_conf: f64,
        actual_correct: bool,
        #[serde(default)]
        is_ood_or_conflict: bool,
        #[serde(default)]
        action: Option<String>,
        #[serde(default)]
        record_for_calib: Option<bool>,
    },
    #[serde(alias = "sync_backfill_128")]
    SyncBackfill128 {
        entries: Vec<HopfieldInput>,
    },
    MetacogAudit,
    KrausStatus,
    MicelioStep {
        nut_sense: [f64; K_MODULES],
        tox_sense: [f64; K_MODULES],
        frontier_sense: [f64; K_MODULES],
        vein_sense: [f64; K_MODULES],
        #[serde(default)]
        sector_connectivity: Option<[[f64; K_MODULES]; K_MODULES]>,
        energy_ratio: f64,
        #[serde(default)]
        selection_mode: Option<String>,
        #[serde(default)]
        ablation: Option<MicelioAblationConfig>,
        #[serde(default)]
        deterministic: Option<bool>,
    },
    MicelioFeedback {
        observed_reward: f64,
        #[serde(default)]
        action: Option<String>,
    },
    MicelioStatus,
    MicelioConfigure {
        #[serde(default)]
        selection_mode: Option<String>,
        #[serde(default)]
        ablation: Option<MicelioAblationConfig>,
        #[serde(default)]
        reset_seed: Option<u64>,
    },
    MpoStep {
        nut_sense: [f64; K_MODULES],
        tox_sense: [f64; K_MODULES],
        frontier_sense: [f64; K_MODULES],
        vein_sense: [f64; K_MODULES],
        energy_ratio: f64,
        #[serde(default)]
        deterministic: Option<bool>,
    },
    MpoFeedback {
        observed_reward: f64,
        #[serde(default)]
        action: Option<String>,
    },
    MpoStatus,
    MpoConfigure {
        #[serde(default)]
        n_sites: Option<usize>,
        #[serde(default)]
        max_bond_dim: Option<usize>,
        #[serde(default)]
        alpha: Option<f64>,
        #[serde(default)]
        beta: Option<f64>,
        #[serde(default)]
        gamma: Option<f64>,
        #[serde(default)]
        decay: Option<f64>,
        #[serde(default)]
        disable_retrodiction: Option<bool>,
        #[serde(default)]
        use_mpo_prior: Option<bool>,
        #[serde(default)]
        use_anti_zeno_diversity: Option<bool>,
        #[serde(default)]
        reset_seed: Option<u64>,
    },
    EvalRetention,
    ExportDiagnostics,
    Save {
        path: String,
    },
    Status,
    Quit,
}

fn parse_source(s: Option<&str>) -> SourceTag {
    match s.unwrap_or("external") {
        "external" | "ExternalGrounded" => SourceTag::ExternalGrounded,
        "echo" | "InternalEcho" => SourceTag::InternalEcho,
        "reflex" | "ReflexiveAfterimage" => SourceTag::ReflexiveAfterimage,
        _ => SourceTag::AutonomousInquiry,
    }
}

fn eval_anchors(mind: &LivePersistentMind, anchors: &[AnchorRecord], use_fast: bool) -> f64 {
    if anchors.is_empty() {
        return 1.0;
    }
    let mut ok = 0usize;
    for a in anchors {
        let (pred, _, _) = mind.evaluate_frozen(&a.x, use_fast);
        if pred == a.target {
            ok += 1;
        }
    }
    ok as f64 / anchors.len() as f64
}

fn eval_residual_anchors(residual_head: &CorticalResidualHead128, anchors: &[AnchorRecord]) -> f64 {
    let mut tot = 0usize;
    let mut ok = 0usize;
    for a in anchors {
        if let Some(hv) = &a.hop_vec {
            let (pred, _, _) = residual_head.predict(hv);
            tot += 1;
            if pred == a.target {
                ok += 1;
            }
        }
    }
    if tot == 0 {
        1.0
    } else {
        ok as f64 / tot as f64
    }
}

struct TriPathwayEval {
    tri_pred: usize,
    tri_conf: f64,
    tri_probs: [f64; N_CLASSES],
    res_pred: usize,
    res_conf: f64,
    alpha_hop: f64,
    hop_max_sim: f64,
    hop_purity: f64,
    js_disagreement_3way: f64,
    dual_head_js: f64,
    res_logit_margin: f64,
    res_hidden_l2_norm: f64,
    margin: f64,
    norm_entropy: f64,
}

/// Lectura cortical tri-vía v5 (ensamble dual-cabeza Dale + pureza local Hopfield + desacuerdo epistémico real):
///   1. Vía lenta `W_0` (`4×16`): identidad núcleo protegida.
///   2. Vía cortical residual dual Dale (`A` y `B`, `128D -> 64D -> 4`): varianza epistémica neuronal pura (`dual_head_js`).
///   3. Vía episódica `HopfieldCorticalBank` (`128D × 4,096`): memoria asociativa sin olvido + pureza local top-12.
#[allow(clippy::too_many_arguments)]
fn eval_tri_pathway_single(
    mind: &LivePersistentMind,
    hopfield: &HopfieldCorticalBank,
    residual_head: &CorticalResidualHead128,
    residual_head_b: &CorticalResidualHead128,
    x: &[f64; D_IN],
    hop_q: Option<&[f64]>,
    use_fast: bool,
    exclude_hop_id: Option<&str>,
) -> TriPathwayEval {
    let (w0_pred, w0_conf, p_w0) = mind.evaluate_frozen(x, use_fast);
    let Some(hq) = hop_q else {
        let margin = top1_top2_margin(&p_w0);
        let ent = normalized_entropy(&p_w0);
        return TriPathwayEval {
            tri_pred: w0_pred,
            tri_conf: w0_conf,
            tri_probs: p_w0,
            res_pred: w0_pred,
            res_conf: w0_conf,
            alpha_hop: 0.0,
            hop_max_sim: 0.0,
            hop_purity: 0.25,
            js_disagreement_3way: 0.0,
            dual_head_js: 0.08,
            res_logit_margin: margin,
            res_hidden_l2_norm: 0.45,
            margin,
            norm_entropy: ent,
        };
    };

    let res_a_active = residual_head.trained_epochs > 0;
    let res_b_active = residual_head_b.trained_epochs > 0;
    let (res_pred, res_conf, p_res, dual_head_js, res_logit_margin, res_hidden_l2_norm) =
        if res_a_active && res_b_active {
            let (_, _, pa, ma, ha) = residual_head.predict_with_geometry(hq);
            let (_, _, pb, mb, hb) = residual_head_b.predict_with_geometry(hq);
            let djs = js_divergence_norm(&pa, &pb);
            let mut pm = [0.0; N_CLASSES];
            let mut bc = 0usize;
            let mut bp = -1.0;
            for c in 0..N_CLASSES {
                pm[c] = 0.5 * (pa[c] + pb[c]);
                if pm[c] > bp {
                    bp = pm[c];
                    bc = c;
                }
            }
            (bc, bp, pm, djs, 0.5 * (ma + mb), 0.5 * (ha + hb))
        } else if res_a_active {
            let (rc, rp, pa, ma, ha) = residual_head.predict_with_geometry(hq);
            (rc, rp, pa, 0.08, ma, ha)
        } else {
            (w0_pred, w0_conf, p_w0, 0.12, top1_top2_margin(&p_w0), 0.45)
        };

    let hop_active = hopfield.prototypes.iter().any(|p| p.target_class.is_some());
    let (hop_max_sim, p_hop, alpha_hop, hop_purity) = if hop_active {
        let (_, max_sim, ph, purity, _) = match exclude_hop_id {
            Some(ex) => hopfield.classify_attention_excluding(hq, ex),
            None => hopfield.classify_attention_with_purity(hq),
        };
        let alpha = 1.0 / (1.0 + (-12.0 * (max_sim - 0.58)).exp());
        (max_sim, ph, alpha, purity)
    } else {
        (0.0, p_w0, 0.0, 0.25)
    };

    let mut p_base = [0.0; N_CLASSES];
    for c in 0..N_CLASSES {
        p_base[c] = if res_a_active {
            0.78 * p_res[c] + 0.22 * p_w0[c]
        } else {
            p_w0[c]
        };
    }

    let mut p_tri = [0.0; N_CLASSES];
    let mut best_c = 0usize;
    let mut best_p = -1.0;
    for c in 0..N_CLASSES {
        p_tri[c] = if hop_active {
            (1.0 - alpha_hop) * p_base[c] + alpha_hop * p_hop[c]
        } else {
            p_base[c]
        };
        if p_tri[c] > best_p {
            best_p = p_tri[c];
            best_c = c;
        }
    }

    let js_3way = mean_tri_pathway_js(
        &p_w0,
        res_a_active.then_some(&p_res),
        hop_active.then_some(&p_hop),
    );
    let margin = top1_top2_margin(&p_tri);
    let norm_entropy = normalized_entropy(&p_tri);

    TriPathwayEval {
        tri_pred: best_c,
        tri_conf: best_p,
        tri_probs: p_tri,
        res_pred,
        res_conf,
        alpha_hop,
        hop_max_sim,
        hop_purity,
        js_disagreement_3way: js_3way,
        dual_head_js,
        res_logit_margin,
        res_hidden_l2_norm,
        margin,
        norm_entropy,
    }
}

fn eval_dual_pathway_anchors(
    mind: &LivePersistentMind,
    hopfield: &HopfieldCorticalBank,
    residual_head: &CorticalResidualHead128,
    residual_head_b: &CorticalResidualHead128,
    anchors: &[AnchorRecord],
) -> f64 {
    if anchors.is_empty() {
        return 1.0;
    }
    let mut ok = 0usize;
    for a in anchors {
        let ev = eval_tri_pathway_single(
            mind,
            hopfield,
            residual_head,
            residual_head_b,
            &a.x,
            a.hop_vec.as_deref(),
            false,
            None,
        );
        if ev.tri_pred == a.target {
            ok += 1;
        }
    }
    ok as f64 / anchors.len() as f64
}

/// Pre-calibración determinista Leave-One-Out (`zero cold-start`) para `SecondOrderMetacogCalibrator`
/// y `residual_head_b` SIN tocar `W_0` ni contaminar `audit_window`.
fn warmup_metacog_loo(
    mind: &LivePersistentMind,
    hopfield: &HopfieldCorticalBank,
    residual_head: &mut CorticalResidualHead128,
    residual_head_b: &mut CorticalResidualHead128,
    learned_anchors: &[AnchorRecord],
    metacog: &mut SecondOrderMetacogCalibrator,
) -> (usize, f64) {
    let res_samples: Vec<(Vec<f64>, usize)> = hopfield
        .prototypes
        .iter()
        .filter_map(|p| p.target_class.map(|c| (p.vec.clone(), c % N_CLASSES)))
        .collect();
    if res_samples.len() >= 4 {
        if residual_head.trained_epochs == 0 {
            let _ = residual_head.sleep_train_ewc(&res_samples, 20, 0.24);
        }
        if residual_head_b.trained_epochs == 0 {
            let _ = residual_head_b.sleep_train_ewc_subsample(
                &res_samples,
                20,
                0.24,
                mind.seed ^ 0xB2,
                5,
                2,
            );
        }
    }

    let mut added = 0usize;
    let step = (learned_anchors.len() / 80).max(1);
    for a in learned_anchors.iter().step_by(step).take(80) {
        let ev = eval_tri_pathway_single(
            mind,
            hopfield,
            residual_head,
            residual_head_b,
            &a.x,
            a.hop_vec.as_deref(),
            false,
            Some(&a.label),
        );
        let hop_sim = ev.hop_max_sim.max(0.0);
        let hop_nov = (1.0 - hop_sim).clamp(0.0, 1.0);
        let f = build_meta_features_v5(
            ev.tri_conf,
            ev.margin,
            ev.norm_entropy,
            ev.js_disagreement_3way,
            hop_sim,
            hop_nov,
            0.16,
            0.08,
            ev.tri_conf,
            2.6,
            hop_sim,
            0.0,
            ev.dual_head_js,
            ev.res_logit_margin,
            ev.hop_purity,
            ev.res_hidden_l2_norm,
        );
        let ok = ev.tri_pred == (a.target % N_CLASSES);
        metacog.calib_buffer.push(metacog_v4::MetaSample {
            features: f.to_vec(),
            actual_correct: ok,
            is_ood_or_conflict: false,
        });
        added += 1;
    }

    // 24 negativos OOD ortogonales sintéticos
    for i in 0..24 {
        let frac = i as f64 / 24.0;
        let f = build_meta_features_v5(
            0.48 + 0.25 * frac,
            0.10 + 0.14 * frac,
            0.62 + 0.24 * (1.0 - frac),
            0.28 + 0.30 * frac,
            0.04 + 0.14 * frac,
            0.82 + 0.14 * (1.0 - frac),
            0.48 + 0.25 * frac,
            0.22 + 0.25 * frac,
            0.35 + 0.15 * (1.0 - frac),
            5.2 + 2.0 * frac,
            0.02 + 0.10 * frac,
            0.0,
            0.26 + 0.32 * frac,
            0.08 + 0.16 * (1.0 - frac),
            0.25 + 0.15 * (1.0 - frac),
            0.22 + 0.14 * frac,
        );
        metacog.calib_buffer.push(metacog_v4::MetaSample {
            features: f.to_vec(),
            actual_correct: false,
            is_ood_or_conflict: true,
        });
        added += 1;
    }

    // 24 negativos de fluidez engañosa / conflicto semántico sintéticos
    for i in 0..24 {
        let frac = i as f64 / 24.0;
        let f = build_meta_features_v5(
            0.66 + 0.20 * frac,
            0.16 + 0.14 * frac,
            0.48 + 0.22 * (1.0 - frac),
            0.30 + 0.26 * frac,
            0.56 + 0.22 * frac,
            0.22 + 0.22 * (1.0 - frac),
            0.36 + 0.24 * frac,
            0.28 + 0.24 * frac,
            0.40 + 0.18 * (1.0 - frac),
            2.1 + 1.4 * frac,
            0.62 + 0.24 * frac,
            0.65 + 0.40 * frac,
            0.28 + 0.28 * frac,
            0.18 + 0.18 * (1.0 - frac),
            0.28 + 0.14 * (1.0 - frac),
            0.32 + 0.18 * frac,
        );
        metacog.calib_buffer.push(metacog_v4::MetaSample {
            features: f.to_vec(),
            actual_correct: false,
            is_ood_or_conflict: true,
        });
        added += 1;
    }

    let loss = if metacog.calib_buffer.len() >= 12 {
        metacog.sleep_calibrate(38, 0.11)
    } else {
        metacog.last_calib_loss
    };
    (added, loss)
}

/// Construye un lote SWR balanceado **50% Identidad Núcleo / 50% Anclas Aprendidas** e
/// intercalado 1-a-1 (estratificado por las 4 clases) para evitar el desbalance 1:7 que
/// degradaba `RetCore` en horizontes largos (>20 sueños) bajo interferencia 16D real.
fn rebuild_balanced_swr_replay(
    core_anchors: &[AnchorRecord],
    learned_anchors: &[AnchorRecord],
) -> Vec<EpisodicTrace> {
    let to_trace = |a: &AnchorRecord| EpisodicTrace {
        x: a.x.to_vec(),
        target_class: a.target % N_CLASSES,
        source: SourceTag::ExternalGrounded,
        was_vetoed: false,
        dogma_score: 0.0,
        branch_disagreement: 0.0,
        reward_grounding: 1.0,
        task_id: a.task_id,
    };

    if core_anchors.is_empty() {
        return learned_anchors.iter().take(128).map(to_trace).collect();
    }

    let per_class_cap = 32usize;
    let mut by_class: [Vec<&AnchorRecord>; N_CLASSES] = Default::default();
    for a in learned_anchors.iter().rev() {
        let c = a.target % N_CLASSES;
        if by_class[c].len() < per_class_cap {
            by_class[c].push(a);
        }
    }
    let mut learned_balanced: Vec<&AnchorRecord> = Vec::with_capacity(128);
    for round in 0..per_class_cap {
        for class_vec in &by_class {
            if let Some(&item) = class_vec.get(round) {
                learned_balanced.push(item);
            }
        }
    }

    let pairs = learned_balanced.len().max(core_anchors.len() * 2);
    let mut out = Vec::with_capacity(pairs * 2);
    for i in 0..pairs {
        if let Some(&la) = learned_balanced.get(i) {
            out.push(to_trace(la));
        }
        out.push(to_trace(&core_anchors[i % core_anchors.len()]));
    }
    out
}

fn atomic_write_json<T: Serialize>(path: &str, value: &T) -> io::Result<()> {
    let p = Path::new(path);
    if let Some(parent) = p.parent() {
        fs::create_dir_all(parent)?;
    }
    let tmp = format!("{path}.tmp");
    let data = serde_json::to_vec_pretty(value)
        .map_err(|e| io::Error::other(format!("serialize error: {e}")))?;
    {
        let mut f = fs::File::create(&tmp)?;
        f.write_all(&data)?;
        f.sync_all()?;
    }
    fs::rename(&tmp, p)?;
    Ok(())
}

#[derive(Debug)]
struct BuiltMindBundle {
    mind: LivePersistentMind,
    core_anchors: Vec<AnchorRecord>,
    learned_anchors: Vec<AnchorRecord>,
    hopfield: HopfieldCorticalBank,
    residual_head: CorticalResidualHead128,
    residual_head_b: CorticalResidualHead128,
    metacog: SecondOrderMetacogCalibrator,
    kraus: KrausPovmEngine,
    micelio: MicelioHybridEngine,
    mpo_bridge: MpoLiveBridge,
    tick_counter: usize,
    total_sleeps: usize,
    restored_from_checkpoint: bool,
    restore_error: Option<String>,
}

fn build_mind(seed: u64, resume_path: Option<&str>) -> BuiltMindBundle {
    if let Some(rp) = resume_path {
        if Path::new(rp).exists() {
            match fs::read_to_string(rp)
                .map_err(|e| format!("io error: {e}"))
                .and_then(|raw| {
                    serde_json::from_str::<PersistedLiveStateV3>(&raw)
                        .map_err(|e| format!("parse v3..v9 error: {e}"))
                })
                .and_then(LivePersistentMind::restore_from_state)
            {
                Ok(bundle) => return bundle,
                Err(err) => {
                    let mut fresh = build_fresh_mind(seed);
                    fresh.restore_error = Some(err);
                    return fresh;
                }
            }
        }
    }
    build_fresh_mind(seed)
}

fn build_fresh_mind(seed: u64) -> BuiltMindBundle {
    let bank = SeedPrototypeBank::generate(seed);
    let mut rng = make_rng(seed ^ 0xA11E_0002);
    let train_a = bank.build_dataset(&bank.task_a, 16, 0.12, &mut rng);

    let mut mind = LivePersistentMind::new(seed, ArmId::FullEchoAst3L);
    mind.establish_core_identity(&train_a, 26);

    let core_anchors: Vec<AnchorRecord> = train_a
        .iter()
        .take(CORE_SWR_COUNT)
        .enumerate()
        .map(|(idx, &(x, target))| AnchorRecord {
            x,
            target,
            task_id: 0,
            label: format!("core_identity_c{target}_#{idx}"),
            hop_vec: None,
        })
        .collect();

    BuiltMindBundle {
        mind,
        core_anchors,
        learned_anchors: Vec::new(),
        hopfield: HopfieldCorticalBank::new(8.0),
        residual_head: CorticalResidualHead128::init(seed),
        residual_head_b: CorticalResidualHead128::init(seed ^ 0xD1A1_5EED),
        metacog: SecondOrderMetacogCalibrator::init(seed),
        kraus: KrausPovmEngine::new(),
        micelio: MicelioHybridEngine::new(seed),
        mpo_bridge: MpoLiveBridge::new(seed),
        tick_counter: 0,
        total_sleeps: 0,
        restored_from_checkpoint: false,
        restore_error: None,
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let seed = args
        .windows(2)
        .find(|w| w[0] == "--seed")
        .and_then(|w| u64::from_str_radix(w[1].trim_start_matches("0x"), 16).ok())
        .unwrap_or(0xB700);
    let resume_path = args
        .windows(2)
        .find(|w| w[0] == "--checkpoint")
        .map(|w| w[1].clone());

    let BuiltMindBundle {
        mut mind,
        core_anchors,
        mut learned_anchors,
        mut hopfield,
        mut residual_head,
        mut residual_head_b,
        mut metacog,
        mut kraus,
        mut micelio,
        mut mpo_bridge,
        mut tick_counter,
        mut total_sleeps,
        restored_from_checkpoint,
        restore_error,
    } = build_mind(seed, resume_path.as_deref());

    let stdin = io::stdin();
    let mut stdout = io::stdout();

    let total_res_syn = residual_head.total_dale_synapses() + residual_head_b.total_dale_synapses();
    let total_res_dv = residual_head.dale_violations() + residual_head_b.dale_violations();
    let boot_msg = serde_json::json!({
        "event": "ready_v7",
        "kraus_povm_v6": true,
        "micelio_hybrid_v7": true,
        "quantum_metacog_v8": true,
        "seed": seed,
        "restored_from_checkpoint": restored_from_checkpoint,
        "restore_error": restore_error,
        "tick_counter": tick_counter,
        "ticks_elapsed": mind.ticks_elapsed,
        "metabolic_energy": mind.body.metabolic_energy,
        "w0_sha256": mind.core_readonly().sha256_hash(),
        "ewc_anchor_sha256": sha256_f64_slice(&mind.consolidator.ewc_anchor_w),
        "fisher_omega_sha256": sha256_f64_slice(&mind.consolidator.fisher_omega),
        "residual_sha256": residual_head.sha256_hash(),
        "residual_b_sha256": residual_head_b.sha256_hash(),
        "metacog_sha256": metacog.sha256_hash(),
        "kraus_sha256": kraus.sha256_hash(),
        "kraus_status": kraus.status_json(),
        "micelio_sha256": micelio.sha256_hash(),
        "micelio_status": micelio.status_json(),
        "mpo_sha256": mpo_bridge.sha256_hash(),
        "mpo_status": mpo_bridge.status_json(),
        "dale_violations": mind.core_readonly().dale_violations() + total_res_dv,
        "residual_dale_synapses": total_res_syn,
        "residual_trained_epochs": residual_head.trained_epochs,
        "residual_b_trained_epochs": residual_head_b.trained_epochs,
        "metacog_trained_sleeps": metacog.trained_sleeps,
        "calib_temp": metacog.calib_temp,
        "calib_bias": metacog.calib_bias,
        "aci_alpha_t": metacog.aci.alpha_t,
        "aci_tau_commit_eff": metacog.aci.effective_tau_commit(metacog.tau_abstain),
        "core_anchors": core_anchors.len(),
        "learned_llm_anchors": learned_anchors.len(),
        "hopfield_dim": HOPFIELD_DIM,
        "hopfield_max_protos": HOPFIELD_MAX_PROTOS,
        "hopfield_prototypes": hopfield.prototypes.len(),
        "hopfield_recall_acc": hopfield.audit_recall(),
        "hopfield_class_retention_acc": hopfield.audit_class_retention(),
        "total_sleeps": total_sleeps,
        "loops_broken_total": mind.layer3.loops_broken,
        "core_retention_acc": eval_anchors(&mind, &core_anchors, false),
        "learned_retention_acc": eval_anchors(&mind, &learned_anchors, false),
        "residual128_retention_acc": eval_residual_anchors(&residual_head, &learned_anchors),
        "dual_pathway_text_retention_acc": eval_dual_pathway_anchors(&mind, &hopfield, &residual_head, &residual_head_b, &learned_anchors),
        "metacog_audit": metacog.audit_metrics(),
    });
    let _ = writeln!(stdout, "{boot_msg}");
    let _ = stdout.flush();

    for line_res in stdin.lock().lines() {
        let Ok(line) = line_res else { break };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let req: Request = match serde_json::from_str(trimmed) {
            Ok(r) => r,
            Err(e) => {
                let err_msg =
                    serde_json::json!({"ok": false, "error": format!("invalid json: {e}")});
                let _ = writeln!(stdout, "{err_msg}");
                let _ = stdout.flush();
                continue;
            }
        };

        let resp = match req {
            Request::Step {
                x,
                channel,
                source,
                target,
                contradiction,
                urgency,
                hazard_action,
                sticky_trap,
                phase_noise,
                task_id,
                hopfield_query,
                vault_sim,
                cortical_surprise_bpb,
                cortical_epistemic_js,
                is_ood_probe,
                record_for_calib,
                lamp_strength_override,
                zeno_dt_override,
                shadow_kick_module,
                shadow_kick_amp,
                is_fok_candidate,
            } => {
                let src = parse_source(source.as_deref());
                let input = SensoryTickInput {
                    tick: tick_counter,
                    external_x: x,
                    stimulated_channel: channel.map(|c| c % K_MODULES),
                    hazard_urgency: urgency.unwrap_or(0.0),
                    hazard_action: hazard_action.unwrap_or(0) % N_CLASSES,
                    contradiction_strength: contradiction.unwrap_or(0.0),
                    sticky_trap_module: sticky_trap.map(|c| c % K_MODULES),
                    phase_noise: phase_noise.unwrap_or(0.03),
                    source: src,
                    grounded_target: target.map(|t| t % N_CLASSES),
                };
                tick_counter += 1;
                let tr = mind.tick(&input, task_id.unwrap_or(1));

                let (hop_hit, hop_sim, hop_energy, hop_novelty) = if let Some(hq) = &hopfield_query
                {
                    hopfield.query(hq)
                } else {
                    (None, 0.0, 0.0, 1.0)
                };

                // Fusión tri-vía v5 + predicción metacognitiva de segundo orden ESTRICTAMENTE PRE-OUTCOME
                let x_eval = x.unwrap_or(mind.layer1.last_sensory_x);
                let tri = eval_tri_pathway_single(
                    &mind,
                    &hopfield,
                    &residual_head,
                    &residual_head_b,
                    &x_eval,
                    hopfield_query.as_deref(),
                    true,
                    None,
                );
                let combined_js = tri
                    .js_disagreement_3way
                    .max(cortical_epistemic_js.unwrap_or(0.0).clamp(0.0, 1.0));

                // Desacoplar conflicto estructural real vs `self_doubt_veto` benigno de W_0 (Mejora #7)
                let ext_c = contradiction.unwrap_or(0.0);
                let true_branch_clash = tr.broadcast.branch_disagreement > 0.34;
                let is_echo_conflict =
                    src == SourceTag::InternalEcho || tr.meta_report.echo_hallucination_blocked;
                let true_structural_conflict =
                    is_echo_conflict || true_branch_clash || ext_c >= 0.45;
                let structural_integrity_ok = tr.w0_immutable_verified && !true_structural_conflict;
                let w0_self_doubt_only =
                    tr.meta_report.contradiction_detected && !true_structural_conflict;

                let ext_conflict = if is_echo_conflict {
                    1.0
                } else if ext_c >= 0.45 {
                    ext_c
                } else if true_branch_clash {
                    0.65
                } else {
                    0.0
                };

                let meta_feats = build_meta_features_v5(
                    tri.tri_conf,
                    tri.margin,
                    tri.norm_entropy,
                    combined_js,
                    hop_sim.max(0.0),
                    hop_novelty,
                    tr.ast_schema.ast_self_surprise,
                    tr.broadcast.branch_disagreement,
                    tr.final_confidence,
                    cortical_surprise_bpb.unwrap_or(3.2),
                    vault_sim.unwrap_or(hop_sim.max(0.0)),
                    ext_conflict,
                    tri.dual_head_js,
                    tri.res_logit_margin,
                    tri.hop_purity,
                    tri.res_hidden_l2_norm,
                );
                let meta_pred: MetaPrediction = metacog.predict(&meta_feats);

                // Formalismo Kraus / POVM + Medición Débil Retrospectiva + Arbitraje Zenón / Anti-Zenón (v6.0)
                let mut ior_penalties = [0.0; K_MODULES];
                for (k, slot) in ior_penalties.iter_mut().enumerate() {
                    *slot = mind.ior.penalty(k);
                }
                let kraus_inp = KrausStepInput {
                    tick: tr.tick,
                    observed_module: tr.broadcast.winner_module,
                    epistemic_uncertainty: mind.layer1.epistemic_uncertainty,
                    ior_penalties,
                    top_down_reorient: mind.layer3.last_control.module_reorient_bias,
                    top_down_inhibition: mind.layer3.last_control.module_inhibition,
                    kuramoto_coherence: tr.broadcast.kuramoto_coherence,
                    meta_p_correct: meta_pred.meta_p_correct,
                    meta_epistemic_uncertainty: meta_pred.epistemic_uncertainty,
                    dual_head_js: tri.dual_head_js,
                    contradiction: ext_conflict,
                    loop_detected: tr.meta_report.loop_detected_module.is_some(),
                    lamp_strength_override,
                    zeno_dt_override,
                    shadow_kick_module: shadow_kick_module
                        .map(|km| (km % K_MODULES, shadow_kick_amp.unwrap_or(1.35))),
                };
                let kraus_rep: KrausStepReport = kraus.step(&kraus_inp);
                if kraus_rep.recommended_ior_boost > 0.0
                    && mind.config.enable_ior_curiosity
                    && lamp_strength_override.is_none()
                {
                    mind.ior.inject_metacog_inhibition(
                        tr.broadcast.winner_module,
                        kraus_rep.recommended_ior_boost,
                    );
                }

                // Algoritmo Híbrido Micelio v7.0 (POVM no-diagonal + Physarum + ACO + AIS + Active Inference)
                let w_mod = tr.broadcast.winner_module % K_MODULES;
                let mut m_nut = [0.0_f64; K_MODULES];
                let mut m_tox = [0.0_f64; K_MODULES];
                let mut m_front = [0.0_f64; K_MODULES];
                let mut m_vein = [0.0_f64; K_MODULES];
                let base_ev = (meta_pred.meta_p_correct * (1.0 - ext_conflict)).clamp(0.0, 1.0);
                for k in 0..K_MODULES {
                    let is_w = if k == w_mod { 1.0 } else { 0.25 };
                    let unc_k = mind.layer1.epistemic_uncertainty[k].clamp(0.0, 1.0);
                    m_nut[k] = (base_ev * is_w * (0.5 + 0.5 * hop_sim.max(0.0))).clamp(0.0, 2.0);
                    m_tox[k] = (ext_conflict * is_w
                        + (tri.dual_head_js * 0.6 + ior_penalties[k] * 0.15)
                            * (1.0 - 0.5 * (1.0 - is_w)))
                        .clamp(0.0, 2.0);
                    m_front[k] =
                        (hop_novelty * 0.6 + unc_k * 0.5 + tr.ast_schema.ast_self_surprise * 0.3)
                            .clamp(0.0, 2.0);
                    m_vein[k] = (hop_sim.max(0.0) * 0.6 + tr.broadcast.kuramoto_coherence * 0.4)
                        .clamp(0.0, 2.0);
                }
                let m_adj = default_sector_adj();
                let m_rep = micelio.step(
                    &m_nut,
                    &m_tox,
                    &m_front,
                    &m_vein,
                    &m_adj,
                    mind.body.metabolic_energy.clamp(0.05, 2.0),
                    false,
                );

                // Motor de Metacognición Causal Cuántica MPO-POVM-Zenón (v8.1):
                // NO recibe `ext_conflict` de la 1ª respuesta del LLM -> 100% libre de fuga pre-LLM.
                let mpo_rep = mpo_bridge.step_live_cognitive(
                    &mind.layer1.epistemic_uncertainty,
                    hop_sim,
                    hop_novelty,
                    tri.dual_head_js,
                    tr.ast_schema.ast_self_surprise,
                    mind.body.metabolic_energy.clamp(0.05, 1.5),
                    is_fok_candidate.unwrap_or(false),
                    tri.norm_entropy,
                    tri.hop_purity,
                );

                let pathways_ready =
                    residual_head.trained_epochs > 0 || hopfield.prototypes.len() >= 4;
                let is_ood_or_conflict =
                    is_ood_probe.unwrap_or(false) || is_echo_conflict || ext_c >= 0.45;
                let add_to_calib =
                    record_for_calib.unwrap_or(true) && (pathways_ready || is_ood_or_conflict);
                if is_ood_or_conflict {
                    metacog.record_observation_with_policy(
                        meta_feats,
                        tri.tri_conf,
                        meta_pred.meta_p_correct,
                        false,
                        true,
                        meta_pred.action,
                        add_to_calib,
                    );
                } else if let Some(y_true) = target {
                    let y_mod = y_true % N_CLASSES;
                    let actual_ok = tri.tri_pred == y_mod;
                    metacog.record_observation_with_policy(
                        meta_feats,
                        tri.tri_conf,
                        meta_pred.meta_p_correct,
                        actual_ok,
                        false,
                        meta_pred.action,
                        add_to_calib,
                    );
                }

                let most_uncertain_mod = mind
                    .layer1
                    .epistemic_uncertainty
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .map(|(idx, _)| idx)
                    .unwrap_or(0);

                serde_json::json!({
                    "ok": true,
                    "tick": tr.tick,
                    "ticks_elapsed": mind.ticks_elapsed,
                    "winner_module": tr.broadcast.winner_module,
                    "most_uncertain_module": most_uncertain_mod,
                    "epistemic_uncertainty": mind.layer1.epistemic_uncertainty,
                    "pred_class": tr.broadcast.pred_class,
                    "tri_pred_class": tri.tri_pred,
                    "tri_confidence": tri.tri_conf,
                    "res128_pred_class": tri.res_pred,
                    "js_disagreement_3way": combined_js,
                    "dual_head_js": tri.dual_head_js,
                    "res_logit_margin": tri.res_logit_margin,
                    "hop_purity": tri.hop_purity,
                    "res_hidden_l2_norm": tri.res_hidden_l2_norm,
                    "raw_confidence": tr.broadcast.raw_confidence,
                    "calibrated_confidence": tr.final_confidence,
                    "meta_p_correct": meta_pred.meta_p_correct,
                    "meta_epistemic_uncertainty": meta_pred.epistemic_uncertainty,
                    "meta_aleatoric_uncertainty": meta_pred.aleatoric_uncertainty,
                    "meta_ood_score": meta_pred.ood_score,
                    "meta_action": meta_pred.action.as_str(),
                    "aci_alpha_t": meta_pred.aci_alpha_t,
                    "aci_tau_commit_eff": meta_pred.aci_tau_commit_eff,
                    "aci_empirical_err": meta_pred.aci_empirical_err,
                    "meta_features": meta_feats,
                    "branch_disagreement": tr.broadcast.branch_disagreement,
                    "kuramoto_coherence": tr.broadcast.kuramoto_coherence,
                    "reflex_triggered": tr.reflex.is_some(),
                    "link": tr.ast_schema.link,
                    "seam_continuity": tr.ast_schema.seam_continuity,
                    "ast_predicted_next_focus": tr.ast_schema.predicted_next_focus,
                    "ast_prev_correct": tr.ast_schema.prev_focus_prediction_correct,
                    "ast_self_surprise": tr.ast_schema.ast_self_surprise,
                    "metacog_veto": tr.meta_report.control.metacog_veto,
                    "structural_integrity_ok": structural_integrity_ok,
                    "true_structural_conflict": true_structural_conflict,
                    "w0_self_doubt_only": w0_self_doubt_only,
                    "loop_detected": tr.meta_report.loop_detected_module,
                    "loops_broken_total": mind.layer3.loops_broken,
                    "contradiction_detected": tr.meta_report.contradiction_detected,
                    "echo_blocked": tr.meta_report.echo_hallucination_blocked,
                    "dogma_score": tr.meta_report.dogma_score,
                    "alpha_dopamine": tr.meta_report.control.alpha_dopamine,
                    "lambda_decay": tr.meta_report.control.lambda_decay,
                    "beta_precision": tr.meta_report.control.beta_precision,
                    "fast_norm_a": mind.layer1.fast.frob_norm_a(),
                    "abs_cos_ab": mind.layer1.fast.abs_cosine_ab(),
                    "metabolic_energy": tr.metabolic_energy,
                    "mandatory_sleep_requested": tr.mandatory_sleep_requested,
                    "w0_immutable_verified": tr.w0_immutable_verified,
                    "w0_online_drift": mind.waking_core_drift_l2(),
                    "w0_sha256": mind.core_readonly().sha256_hash(),
                    "residual_b_sha256": residual_head_b.sha256_hash(),
                    "dale_violations": mind.core_readonly().dale_violations() + residual_head.dale_violations() + residual_head_b.dale_violations(),
                    "buffer_pending": mind.consolidator.buffer.len(),
                    "hopfield_hit": hop_hit,
                    "hopfield_sim": hop_sim,
                    "hopfield_energy": hop_energy,
                    "hopfield_novelty": hop_novelty,
                    "hopfield_prototypes": hopfield.prototypes.len(),
                    "kraus_eta": kraus_rep.eta,
                    "kraus_dt": kraus_rep.dt,
                    "kraus_regime": kraus_rep.regime.as_str(),
                    "kraus_alpha_zeno": kraus_rep.alpha_zeno,
                    "kraus_beta_weak": kraus_rep.beta_weak,
                    "kraus_gamma_ior": kraus_rep.gamma_ior,
                    "kraus_prob_m": kraus_rep.prob_m,
                    "kraus_surprise": kraus_rep.kraus_surprise,
                    "kraus_von_neumann_entropy": kraus_rep.von_neumann_entropy,
                    "kraus_purity": kraus_rep.purity,
                    "kraus_coherence_l1": kraus_rep.coherence_l1,
                    "kraus_coherence_preservation": kraus_rep.coherence_preservation,
                    "kraus_shadow_mass": kraus_rep.shadow_mass,
                    "kraus_trace_excluded_flux": kraus_rep.trace_excluded_flux,
                    "kraus_backaction_trace_dist": kraus_rep.backaction_trace_dist,
                    "kraus_zeno_survival_prob": kraus_rep.zeno_survival_prob,
                    "kraus_thermal_trail": kraus_rep.thermal_trail,
                    "kraus_retro_valid": kraus_rep.retro_valid,
                    "kraus_retro_shadow_shift": kraus_rep.retro_shadow_shift,
                    "kraus_retro_imag_norm": kraus_rep.retro_imag_norm,
                    "kraus_retro_weak_values_re": kraus_rep.retro_weak_values_re,
                    "kraus_retro_weak_values_im": kraus_rep.retro_weak_values_im,
                    "kraus_anomalous_weak_value": kraus_rep.anomalous_weak_value,
                    "kraus_povm_completeness_err": kraus_rep.povm_completeness_err,
                    "kraus_rho_diag": kraus_rep.rho_diag,
                    "kraus_recommended_ior_boost": kraus_rep.recommended_ior_boost,
                    "kraus_recommended_focus_module": kraus_rep.recommended_focus_module,
                    "kraus_dwell_ticks": kraus_rep.dwell_ticks,
                    "kraus_sha256": kraus.sha256_hash(),
                    "micelio_action": m_rep.action,
                    "micelio_action_idx": m_rep.action_idx,
                    "micelio_selection_mode": m_rep.selection_mode,
                    "micelio_born_probs": m_rep.born_probs,
                    "micelio_policy_probs": m_rep.policy_probs,
                    "micelio_scores": m_rep.scores,
                    "micelio_expected_rewards": m_rep.expected_rewards,
                    "micelio_expected_reward": m_rep.expected_reward_selected,
                    "micelio_confidence": m_rep.confidence,
                    "micelio_pred_error_ema": m_rep.prediction_error_ema,
                    "micelio_anomaly": m_rep.anomaly,
                    "micelio_anomaly_ema": m_rep.anomaly_ema,
                    "micelio_temperature": m_rep.temperature,
                    "micelio_strategy_changes": m_rep.strategy_changes,
                    "micelio_decisions": m_rep.decisions,
                    "micelio_physarum_support": m_rep.physarum_support,
                    "micelio_aco_pheromones": m_rep.aco_pheromones,
                    "micelio_povm_completeness_err": m_rep.completeness_error,
                    "micelio_von_neumann_entropy": m_rep.von_neumann_entropy,
                    "micelio_purity": m_rep.purity,
                    "micelio_coherence_l1": m_rep.coherence_l1,
                    "micelio_brier": m_rep.brier,
                    "micelio_sha256": micelio.sha256_hash(),
                    "mpo_action": mpo_rep.action,
                    "mpo_action_idx": mpo_rep.action_idx,
                    "mpo_expected_reward": mpo_rep.expected_reward,
                    "mpo_confidence": mpo_rep.confidence,
                    "mpo_temperature": mpo_rep.temperature,
                    "mpo_pred_error_ema": mpo_rep.pred_error_ema,
                    "mpo_lambda": mpo_rep.lambda,
                    "mpo_surprise": mpo_rep.surprise,
                    "mpo_entanglement_entropy": mpo_rep.entanglement_entropy,
                    "mpo_coherence": mpo_rep.coherence,
                    "mpo_trace_err": mpo_rep.trace_err,
                    "mpo_bond_dim": mpo_rep.bond_dim,
                    "mpo_n_sites": mpo_rep.n_sites,
                    "mpo_regime": mpo_rep.regime,
                    "mpo_regime_metric": mpo_rep.regime_metric,
                    "mpo_retro_triggered": mpo_rep.retro_triggered,
                    "mpo_retro_error": mpo_rep.retro_error,
                    "mpo_alpha": mpo_rep.alpha,
                    "mpo_beta": mpo_rep.beta,
                    "mpo_gamma": mpo_rep.gamma,
                    "mpo_boundary_event": mpo_rep.boundary_event,
                    "mpo_truncation_err": mpo_rep.truncation_err,
                    "mpo_strategy_changes": mpo_rep.strategy_changes,
                    "mpo_decisions": mpo_rep.decisions,
                    "mpo_brier": mpo_rep.brier,
                    "mpo_povm_completeness_err": mpo_rep.povm_completeness_err,
                    "mpo_sha256": mpo_bridge.sha256_hash(),
                })
            }
            Request::Sleep {
                new_anchors,
                new_hopfield,
            } => {
                let mut hop_new_added = 0usize;
                if let Some(hlist) = new_hopfield {
                    for h in hlist {
                        if hopfield.store(h.id, h.domain, &h.vec, h.target_class) {
                            hop_new_added += 1;
                        }
                    }
                }
                if let Some(anchors) = new_anchors {
                    for mut a in anchors {
                        if let Some(hv) = &mut a.hop_vec {
                            if hv.len() != HOPFIELD_DIM {
                                *hv = normalize_128(hv);
                            }
                            if let Some(p) =
                                hopfield.prototypes.iter_mut().find(|p| p.id == a.label)
                            {
                                if p.target_class.is_none() {
                                    p.target_class = Some(a.target % N_CLASSES);
                                }
                            }
                        } else if let Some(p) = hopfield.prototypes.iter().find(|p| p.id == a.label)
                        {
                            a.hop_vec = Some(p.vec.clone());
                        }
                        if learned_anchors.len() >= MAX_LLM_SWR_ANCHORS {
                            let rm_idx = learned_anchors.len() / 2;
                            learned_anchors.remove(rm_idx);
                        }
                        learned_anchors.push(a);
                    }
                }
                mind.consolidator.ewc_mu = mind.consolidator.ewc_mu.max(24.0);
                mind.consolidator.swr_anchors =
                    rebuild_balanced_swr_replay(&core_anchors, &learned_anchors);

                let rep = mind.disconnected_sleep_cycle();
                kraus.sleep_decohere(0.35);
                micelio.sleep_consolidate();
                total_sleeps += 1;

                // Entrenamiento exclusivo en sueño del ensamble dual Dale (`A` y `B`) con submuestreo complementario
                let mut res_train_samples: Vec<(Vec<f64>, usize)> = hopfield
                    .prototypes
                    .iter()
                    .filter_map(|p| p.target_class.map(|c| (p.vec.clone(), c)))
                    .collect();
                if res_train_samples.len() < 4 {
                    for a in &learned_anchors {
                        if let Some(hv) = &a.hop_vec {
                            res_train_samples.push((hv.clone(), a.target % N_CLASSES));
                        }
                    }
                }
                let res_loss = residual_head.sleep_train_ewc(&res_train_samples, 20, 0.24);
                let res_b_loss = residual_head_b.sleep_train_ewc_subsample(
                    &res_train_samples,
                    20,
                    0.24,
                    mind.seed ^ 0xB2,
                    5,
                    2,
                );

                // Calibración en dos fases exclusiva en sueño de `SecondOrderMetacogCalibrator`
                let meta_loss = metacog.sleep_calibrate(38, 0.08);

                let core_ret = eval_anchors(&mind, &core_anchors, false);
                let llm_ret = eval_anchors(&mind, &learned_anchors, false);
                let res_ret = eval_residual_anchors(&residual_head, &learned_anchors);
                let hop_recall = hopfield.audit_recall();
                let hop_class_ret = hopfield.audit_class_retention();
                let dual_ret = eval_dual_pathway_anchors(
                    &mind,
                    &hopfield,
                    &residual_head,
                    &residual_head_b,
                    &learned_anchors,
                );
                let meta_audit = metacog.audit_metrics();
                let total_dv = rep.dale_violations
                    + residual_head.dale_violations()
                    + residual_head_b.dale_violations();
                let total_res_syn =
                    residual_head.total_dale_synapses() + residual_head_b.total_dale_synapses();

                serde_json::json!({
                    "ok": true,
                    "sleep_id": total_sleeps,
                    "episodes_reviewed": rep.episodes_reviewed,
                    "episodes_accepted": rep.episodes_accepted,
                    "episodes_rejected_toxic": rep.episodes_rejected_toxic,
                    "ewc_penalty_mean": rep.ewc_penalty_mean,
                    "pruned_synapses": rep.pruned_synapses,
                    "total_synapses": rep.total_synapses + total_res_syn,
                    "pruned_pct": rep.pruned_pct,
                    "dale_violations": total_dv,
                    "w0_sha256_after": rep.w0_sha256_after,
                    "ewc_anchor_sha256": sha256_f64_slice(&mind.consolidator.ewc_anchor_w),
                    "fisher_omega_sha256": sha256_f64_slice(&mind.consolidator.fisher_omega),
                    "residual_sha256": residual_head.sha256_hash(),
                    "residual_b_sha256": residual_head_b.sha256_hash(),
                    "metacog_sha256": metacog.sha256_hash(),
                    "kraus_sha256": kraus.sha256_hash(),
                    "kraus_von_neumann_entropy": kraus.rho.von_neumann_entropy(),
                    "kraus_purity": kraus.rho.purity(),
                    "kraus_coherence_l1": kraus.rho.coherence_l1(),
                    "micelio_sha256": micelio.sha256_hash(),
                    "micelio_confidence": micelio.metrics.confidence,
                    "micelio_pred_error_ema": micelio.metrics.prediction_error_ema,
                    "micelio_temperature": micelio.temperature,
                    "micelio_strategy_changes": micelio.metrics.strategy_changes,
                    "micelio_brier": micelio.calibration_stats().brier,
                    "metabolic_energy": mind.body.metabolic_energy,
                    "core_retention_acc": core_ret,
                    "learned_llm_retention_acc": llm_ret,
                    "residual128_retention_acc": res_ret,
                    "residual128_train_loss": res_loss,
                    "residual128_b_train_loss": res_b_loss,
                    "residual_dale_synapses": total_res_syn,
                    "dual_pathway_text_retention_acc": dual_ret,
                    "swr_reservoir_size": mind.consolidator.swr_anchors.len(),
                    "learned_anchors_count": learned_anchors.len(),
                    "hopfield_new_added": hop_new_added,
                    "hopfield_prototypes": hopfield.prototypes.len(),
                    "hopfield_recall_acc": hop_recall,
                    "hopfield_class_retention_acc": hop_class_ret,
                    "loops_broken_total": mind.layer3.loops_broken,
                    "metacog_calib_loss": meta_loss,
                    "metacog_trained_sleeps": metacog.trained_sleeps,
                    "calib_temp": metacog.calib_temp,
                    "calib_bias": metacog.calib_bias,
                    "aci_alpha_t": metacog.aci.alpha_t,
                    "metacog_audit": meta_audit,
                })
            }
            Request::EvalFrozen {
                x,
                use_fast,
                hop_q,
                vault_sim,
                cortical_surprise_bpb,
                cortical_epistemic_js,
                external_conflict,
                ast_self_surprise,
                branch_disagreement,
                marcus_l3_conf,
                second_order_perturbation,
                perturb_seed,
            } => {
                let uf = use_fast.unwrap_or(false);
                let (pred_class, confidence, probs) = mind.evaluate_frozen(&x, uf);
                let tri = eval_tri_pathway_single(
                    &mind,
                    &hopfield,
                    &residual_head,
                    &residual_head_b,
                    &x,
                    hop_q.as_deref(),
                    uf,
                    None,
                );
                let hop_sim = tri.hop_max_sim.max(0.0);
                let hop_nov = (1.0 - hop_sim).clamp(0.0, 1.0);
                let combined_js = tri
                    .js_disagreement_3way
                    .max(cortical_epistemic_js.unwrap_or(0.0).clamp(0.0, 1.0));
                let meta_feats = build_meta_features_v5(
                    tri.tri_conf,
                    tri.margin,
                    tri.norm_entropy,
                    combined_js,
                    hop_sim,
                    hop_nov,
                    ast_self_surprise.unwrap_or(0.18),
                    branch_disagreement.unwrap_or(0.08),
                    marcus_l3_conf.unwrap_or(confidence),
                    cortical_surprise_bpb.unwrap_or(3.2),
                    vault_sim.unwrap_or(hop_sim),
                    external_conflict.unwrap_or(0.0),
                    tri.dual_head_js,
                    tri.res_logit_margin,
                    tri.hop_purity,
                    tri.res_hidden_l2_norm,
                );
                let meta_pred = metacog.predict_with_perturbation(
                    &meta_feats,
                    second_order_perturbation.as_deref(),
                    perturb_seed.unwrap_or(0x5EED),
                );
                let fok: FokPrediction = metacog.predict_fok(&meta_feats);

                serde_json::json!({
                    "ok": true,
                    "pred_class": pred_class,
                    "confidence": confidence,
                    "probs": probs,
                    "dual_pred_class": tri.tri_pred,
                    "dual_confidence": tri.tri_conf,
                    "dual_probs": tri.tri_probs,
                    "dual_alpha": tri.alpha_hop,
                    "tri_pred_class": tri.tri_pred,
                    "tri_confidence": tri.tri_conf,
                    "tri_probs": tri.tri_probs,
                    "res128_pred_class": tri.res_pred,
                    "res128_confidence": tri.res_conf,
                    "hopfield_max_sim": tri.hop_max_sim,
                    "hop_purity": tri.hop_purity,
                    "js_disagreement_3way": combined_js,
                    "dual_head_js": tri.dual_head_js,
                    "res_logit_margin": tri.res_logit_margin,
                    "res_hidden_l2_norm": tri.res_hidden_l2_norm,
                    "margin_top1_top2": tri.margin,
                    "norm_entropy": tri.norm_entropy,
                    "meta_p_correct": meta_pred.meta_p_correct,
                    "meta_epistemic_uncertainty": meta_pred.epistemic_uncertainty,
                    "meta_aleatoric_uncertainty": meta_pred.aleatoric_uncertainty,
                    "meta_ood_score": meta_pred.ood_score,
                    "meta_action": meta_pred.action.as_str(),
                    "aci_alpha_t": meta_pred.aci_alpha_t,
                    "aci_tau_commit_eff": meta_pred.aci_tau_commit_eff,
                    "fok_score": fok.fok_score,
                    "fok_ood_score": fok.fok_ood_score,
                    "fok_decision": fok.decision.as_str(),
                    "meta_features": meta_feats,
                })
            }
            Request::EvalFok {
                x,
                hop_q,
                vault_sim,
                cortical_surprise_bpb,
                external_conflict,
            } => {
                let tri = eval_tri_pathway_single(
                    &mind,
                    &hopfield,
                    &residual_head,
                    &residual_head_b,
                    &x,
                    hop_q.as_deref(),
                    false,
                    None,
                );
                let hop_sim = tri.hop_max_sim.max(0.0);
                let hop_nov = (1.0 - hop_sim).clamp(0.0, 1.0);
                let meta_feats = build_meta_features_v5(
                    tri.tri_conf,
                    tri.margin,
                    tri.norm_entropy,
                    tri.js_disagreement_3way,
                    hop_sim,
                    hop_nov,
                    0.18,
                    0.08,
                    tri.tri_conf,
                    cortical_surprise_bpb.unwrap_or(3.2),
                    vault_sim.unwrap_or(hop_sim),
                    external_conflict.unwrap_or(0.0),
                    tri.dual_head_js,
                    tri.res_logit_margin,
                    tri.hop_purity,
                    tri.res_hidden_l2_norm,
                );
                let fok = metacog.predict_fok(&meta_feats);
                serde_json::json!({
                    "ok": true,
                    "fok_score": fok.fok_score,
                    "fok_ood_score": fok.fok_ood_score,
                    "fok_decision": fok.decision.as_str(),
                    "estimated_llm_saved": fok.estimated_llm_saved,
                    "dual_head_js": tri.dual_head_js,
                    "hop_purity": tri.hop_purity,
                    "hopfield_max_sim": tri.hop_max_sim,
                    "res_logit_margin": tri.res_logit_margin,
                    "tri_pred_class": tri.tri_pred,
                    "tri_confidence": tri.tri_conf,
                })
            }
            Request::WarmupMetacog => {
                let (added, loss) = warmup_metacog_loo(
                    &mind,
                    &hopfield,
                    &mut residual_head,
                    &mut residual_head_b,
                    &learned_anchors,
                    &mut metacog,
                );
                let total_res_syn =
                    residual_head.total_dale_synapses() + residual_head_b.total_dale_synapses();
                serde_json::json!({
                    "ok": true,
                    "warmup_samples_added": added,
                    "metacog_calib_loss": loss,
                    "metacog_trained_sleeps": metacog.trained_sleeps,
                    "calib_buffer_len": metacog.calib_buffer.len(),
                    "calib_temp": metacog.calib_temp,
                    "calib_bias": metacog.calib_bias,
                    "tau_abstain": metacog.tau_abstain,
                    "tau_commit": metacog.tau_commit,
                    "residual_trained_epochs": residual_head.trained_epochs,
                    "residual_b_trained_epochs": residual_head_b.trained_epochs,
                    "residual_dale_synapses": total_res_syn,
                    "residual_b_sha256": residual_head_b.sha256_hash(),
                    "metacog_sha256": metacog.sha256_hash(),
                    "w0_sha256": mind.core_readonly().sha256_hash(),
                })
            }
            Request::RecordMetaOutcome {
                features,
                raw_conf,
                meta_conf,
                actual_correct,
                is_ood_or_conflict,
                action,
                record_for_calib,
            } => {
                let mut f_arr = [0.0; META_FEAT_DIM];
                let lim = features.len().min(META_FEAT_DIM);
                f_arr[..lim].copy_from_slice(&features[..lim]);
                let act = action
                    .as_deref()
                    .map(MetaAction::from_str_lossy)
                    .unwrap_or_else(|| metacog.predict(&f_arr).action);
                metacog.record_observation_with_policy(
                    f_arr,
                    raw_conf,
                    meta_conf,
                    actual_correct,
                    is_ood_or_conflict,
                    act,
                    record_for_calib.unwrap_or(true),
                );
                serde_json::json!({
                    "ok": true,
                    "audit_window_len": metacog.audit_window.len(),
                    "calib_buffer_len": metacog.calib_buffer.len(),
                    "aci_alpha_t": metacog.aci.alpha_t,
                    "aci_tau_commit_eff": metacog.aci.effective_tau_commit(metacog.tau_abstain),
                })
            }
            Request::SyncBackfill128 { entries } => {
                let mut upgraded = 0usize;
                for e in entries {
                    let v128 = normalize_128(&e.vec);
                    if let Some(p) = hopfield.prototypes.iter_mut().find(|p| p.id == e.id) {
                        p.vec = v128.clone();
                        if let Some(tc) = e.target_class {
                            p.target_class = Some(tc % N_CLASSES);
                        }
                        upgraded += 1;
                    }
                    for a in &mut learned_anchors {
                        if a.label == e.id {
                            a.hop_vec = Some(v128.clone());
                        }
                    }
                }
                if upgraded > 0
                    && (residual_head.trained_epochs == 0 || residual_head_b.trained_epochs == 0)
                {
                    let res_batch: Vec<(Vec<f64>, usize)> = hopfield
                        .prototypes
                        .iter()
                        .filter_map(|p| p.target_class.map(|c| (p.vec.clone(), c % N_CLASSES)))
                        .collect();
                    if res_batch.len() >= 4 {
                        if residual_head.trained_epochs == 0 {
                            let _ = residual_head.sleep_train_ewc(&res_batch, 20, 0.24);
                        }
                        if residual_head_b.trained_epochs == 0 {
                            let _ = residual_head_b.sleep_train_ewc_subsample(
                                &res_batch,
                                20,
                                0.24,
                                mind.seed ^ 0xB2,
                                5,
                                2,
                            );
                        }
                    }
                }
                // Pre-calibración automática LOO en migración v4 -> v5 si aún no tiene sueños calibrados
                let mut warmup_added = 0usize;
                if metacog.trained_sleeps == 0 && hopfield.prototypes.len() >= 12 {
                    let (wa, _) = warmup_metacog_loo(
                        &mind,
                        &hopfield,
                        &mut residual_head,
                        &mut residual_head_b,
                        &learned_anchors,
                        &mut metacog,
                    );
                    warmup_added = wa;
                }
                serde_json::json!({
                    "ok": true,
                    "upgraded_128d": upgraded,
                    "warmup_samples_added": warmup_added,
                    "metacog_trained_sleeps": metacog.trained_sleeps,
                    "hopfield_prototypes": hopfield.prototypes.len(),
                    "hopfield_recall_acc": hopfield.audit_recall(),
                    "hopfield_class_retention_acc": hopfield.audit_class_retention(),
                    "residual_trained_epochs": residual_head.trained_epochs,
                    "residual_b_trained_epochs": residual_head_b.trained_epochs,
                    "residual_sha256": residual_head.sha256_hash(),
                    "residual_b_sha256": residual_head_b.sha256_hash(),
                    "residual128_retention_acc": eval_residual_anchors(&residual_head, &learned_anchors),
                    "dual_pathway_text_retention_acc": eval_dual_pathway_anchors(&mind, &hopfield, &residual_head, &residual_head_b, &learned_anchors),
                })
            }
            Request::MetacogAudit => {
                let summary = metacog.audit_metrics();
                let total_res_syn =
                    residual_head.total_dale_synapses() + residual_head_b.total_dale_synapses();
                let total_res_dv =
                    residual_head.dale_violations() + residual_head_b.dale_violations();
                serde_json::json!({
                    "ok": true,
                    "metacog_audit": summary,
                    "trained_sleeps": metacog.trained_sleeps,
                    "calib_buffer_len": metacog.calib_buffer.len(),
                    "calib_temp": metacog.calib_temp,
                    "calib_bias": metacog.calib_bias,
                    "tau_abstain": metacog.tau_abstain,
                    "tau_commit": metacog.tau_commit,
                    "aci_alpha_t": metacog.aci.alpha_t,
                    "aci_tau_commit_eff": summary.aci_tau_commit_eff,
                    "metacog_sha256": metacog.sha256_hash(),
                    "residual_trained_epochs": residual_head.trained_epochs,
                    "residual_b_trained_epochs": residual_head_b.trained_epochs,
                    "residual_dale_synapses": total_res_syn,
                    "residual_dale_violations": total_res_dv,
                    "residual_sha256": residual_head.sha256_hash(),
                    "residual_b_sha256": residual_head_b.sha256_hash(),
                })
            }
            Request::KrausStatus => {
                let inv = kraus.verify_invariants();
                serde_json::json!({
                    "ok": inv.is_ok(),
                    "invariant_error": inv.err(),
                    "kraus": kraus.status_json(),
                })
            }
            Request::MicelioStep {
                nut_sense,
                tox_sense,
                frontier_sense,
                vein_sense,
                sector_connectivity,
                energy_ratio,
                selection_mode,
                ablation,
                deterministic,
            } => {
                if selection_mode.is_some() || ablation.is_some() {
                    micelio.configure(
                        selection_mode
                            .as_deref()
                            .map(|s| MicelioSelectionMode::from_str_opt(Some(s))),
                        ablation,
                        None,
                    );
                }
                let conn = sector_connectivity.unwrap_or_else(default_sector_adj);
                let rep = micelio.step(
                    &nut_sense,
                    &tox_sense,
                    &frontier_sense,
                    &vein_sense,
                    &conn,
                    energy_ratio,
                    deterministic.unwrap_or(false),
                );
                serde_json::json!({
                    "ok": true,
                    "report": rep,
                    "micelio_sha256": micelio.sha256_hash(),
                })
            }
            Request::MicelioFeedback {
                observed_reward,
                action,
            } => {
                let act_idx = action.as_deref().and_then(channel_index);
                let rep = micelio.feedback(observed_reward, act_idx);
                serde_json::json!({
                    "ok": true,
                    "report": rep,
                    "micelio_sha256": micelio.sha256_hash(),
                })
            }
            Request::MicelioStatus => {
                let inv = micelio.verify_invariants();
                serde_json::json!({
                    "ok": inv.is_ok(),
                    "invariant_error": inv.err(),
                    "micelio": micelio.status_json(),
                })
            }
            Request::MicelioConfigure {
                selection_mode,
                ablation,
                reset_seed,
            } => {
                micelio.configure(
                    selection_mode
                        .as_deref()
                        .map(|s| MicelioSelectionMode::from_str_opt(Some(s))),
                    ablation,
                    reset_seed,
                );
                serde_json::json!({
                    "ok": true,
                    "micelio": micelio.status_json(),
                })
            }
            Request::MpoStep {
                nut_sense,
                tox_sense,
                frontier_sense,
                vein_sense,
                energy_ratio,
                deterministic,
            } => {
                let rep = mpo_bridge.step_arena(
                    &nut_sense,
                    &tox_sense,
                    &frontier_sense,
                    &vein_sense,
                    energy_ratio,
                    deterministic.unwrap_or(false),
                );
                serde_json::json!({
                    "ok": true,
                    "report": rep,
                    "mpo_sha256": mpo_bridge.sha256_hash(),
                })
            }
            Request::MpoFeedback {
                observed_reward,
                action,
            } => {
                let act_idx = action.as_deref().and_then(channel_index);
                let rep = mpo_bridge.record_feedback(observed_reward, act_idx);
                serde_json::json!({
                    "ok": true,
                    "report": rep,
                    "mpo_sha256": mpo_bridge.sha256_hash(),
                })
            }
            Request::MpoStatus => {
                let inv = mpo_bridge.verify_invariants();
                serde_json::json!({
                    "ok": inv.is_ok(),
                    "invariant_error": inv.err(),
                    "mpo": mpo_bridge.status_json(),
                })
            }
            Request::MpoConfigure {
                n_sites,
                max_bond_dim,
                alpha,
                beta,
                gamma,
                decay,
                disable_retrodiction,
                use_mpo_prior,
                use_anti_zeno_diversity,
                reset_seed,
            } => {
                mpo_bridge.configure(
                    n_sites,
                    max_bond_dim,
                    alpha,
                    beta,
                    gamma,
                    decay,
                    disable_retrodiction,
                    use_mpo_prior,
                    use_anti_zeno_diversity,
                    reset_seed,
                );
                serde_json::json!({
                    "ok": true,
                    "mpo": mpo_bridge.status_json(),
                })
            }
            Request::EvalRetention => {
                serde_json::json!({
                    "ok": true,
                    "core_retention_acc": eval_anchors(&mind, &core_anchors, false),
                    "learned_llm_retention_acc": eval_anchors(&mind, &learned_anchors, false),
                    "residual128_retention_acc": eval_residual_anchors(&residual_head, &learned_anchors),
                    "dual_pathway_text_retention_acc": eval_dual_pathway_anchors(&mind, &hopfield, &residual_head, &residual_head_b, &learned_anchors),
                    "learned_anchors_count": learned_anchors.len(),
                    "hopfield_prototypes": hopfield.prototypes.len(),
                    "hopfield_recall_acc": hopfield.audit_recall(),
                    "hopfield_class_retention_acc": hopfield.audit_class_retention(),
                    "w0_sha256": mind.core_readonly().sha256_hash(),
                    "residual_sha256": residual_head.sha256_hash(),
                    "residual_b_sha256": residual_head_b.sha256_hash(),
                    "kraus_sha256": kraus.sha256_hash(),
                    "micelio_sha256": micelio.sha256_hash(),
                    "dale_violations": mind.core_readonly().dale_violations() + residual_head.dale_violations() + residual_head_b.dale_violations(),
                })
            }
            Request::ExportDiagnostics => {
                let calib = mind.layer3.marcus_meta.calibration_stats();
                let total_res_syn =
                    residual_head.total_dale_synapses() + residual_head_b.total_dale_synapses();
                serde_json::json!({
                    "ok": true,
                    "seed": mind.seed,
                    "tick_counter": tick_counter,
                    "ticks_elapsed": mind.ticks_elapsed,
                    "total_sleeps": total_sleeps,
                    "w0_sha256": mind.core_readonly().sha256_hash(),
                    "ewc_anchor_sha256": sha256_f64_slice(&mind.consolidator.ewc_anchor_w),
                    "fisher_omega_sha256": sha256_f64_slice(&mind.consolidator.fisher_omega),
                    "residual_sha256": residual_head.sha256_hash(),
                    "residual_b_sha256": residual_head_b.sha256_hash(),
                    "metacog_sha256": metacog.sha256_hash(),
                    "kraus_sha256": kraus.sha256_hash(),
                    "kraus_status": kraus.status_json(),
                    "micelio_sha256": micelio.sha256_hash(),
                    "micelio_status": micelio.status_json(),
                    "metabolic_energy": mind.body.metabolic_energy,
                    "fast_norm_a": mind.layer1.fast.frob_norm_a(),
                    "abs_cos_ab": mind.layer1.fast.abs_cosine_ab(),
                    "loops_broken": mind.layer3.loops_broken,
                    "contradictions_flagged": mind.layer3.contradictions_flagged,
                    "echo_vetoes": mind.layer3.echo_vetoes,
                    "buffer_pending": mind.consolidator.buffer.len(),
                    "swr_reservoir_size": mind.consolidator.swr_anchors.len(),
                    "hopfield_prototypes": hopfield.prototypes.len(),
                    "dale_violations": mind.core_readonly().dale_violations() + residual_head.dale_violations() + residual_head_b.dale_violations(),
                    "residual_dale_synapses": total_res_syn,
                    "marcus_calib_log_len": mind.marcus_calib_log.len(),
                    "marcus_brier": calib.brier_score,
                    "marcus_ema_calib_err": calib.ema_calibration_error,
                    "metacog_audit": metacog.audit_metrics(),
                })
            }
            Request::Save { path } => {
                let state = if mpo_bridge.decisions > 0 {
                    mind.export_state_v9(
                        tick_counter,
                        total_sleeps,
                        &core_anchors,
                        &learned_anchors,
                        &hopfield,
                        &residual_head,
                        &residual_head_b,
                        &metacog,
                        &kraus,
                        &micelio,
                        &mpo_bridge,
                    )
                } else {
                    mind.export_state(
                        tick_counter,
                        total_sleeps,
                        &core_anchors,
                        &learned_anchors,
                        &hopfield,
                        &residual_head,
                        &residual_head_b,
                        &metacog,
                        &kraus,
                        &micelio,
                    )
                };
                match atomic_write_json(&path, &state) {
                    Ok(()) => serde_json::json!({
                        "ok": true,
                        "saved_path": path,
                        "version": state.version,
                        "w0_sha256": state.w0_sha256,
                        "ewc_anchor_sha256": state.ewc_anchor_sha256,
                        "fisher_omega_sha256": state.fisher_omega_sha256,
                        "residual_sha256": state.residual_sha256,
                        "residual_b_sha256": state.residual_b_sha256,
                        "metacog_sha256": state.metacog_sha256,
                        "kraus_sha256": state.kraus_sha256,
                        "micelio_sha256": state.micelio_sha256,
                        "mpo_sha256": state.mpo_sha256,
                        "tick_counter": state.tick_counter,
                    }),
                    Err(e) => serde_json::json!({"ok": false, "error": format!("{e}")}),
                }
            }
            Request::Status => {
                let total_res_syn =
                    residual_head.total_dale_synapses() + residual_head_b.total_dale_synapses();
                serde_json::json!({
                    "ok": true,
                    "ticks": tick_counter,
                    "ticks_elapsed": mind.ticks_elapsed,
                    "total_sleeps": total_sleeps,
                    "metabolic_energy": mind.body.metabolic_energy,
                    "w0_sha256": mind.core_readonly().sha256_hash(),
                    "ewc_anchor_sha256": sha256_f64_slice(&mind.consolidator.ewc_anchor_w),
                    "fisher_omega_sha256": sha256_f64_slice(&mind.consolidator.fisher_omega),
                    "residual_sha256": residual_head.sha256_hash(),
                    "residual_b_sha256": residual_head_b.sha256_hash(),
                    "metacog_sha256": metacog.sha256_hash(),
                    "kraus_sha256": kraus.sha256_hash(),
                    "kraus_status": kraus.status_json(),
                    "micelio_sha256": micelio.sha256_hash(),
                    "micelio_status": micelio.status_json(),
                    "mpo_sha256": mpo_bridge.sha256_hash(),
                    "mpo_status": mpo_bridge.status_json(),
                    "dale_violations": mind.core_readonly().dale_violations() + residual_head.dale_violations() + residual_head_b.dale_violations(),
                    "residual_dale_synapses": total_res_syn,
                    "loops_broken": mind.layer3.loops_broken,
                    "contradictions_flagged": mind.layer3.contradictions_flagged,
                    "echo_vetoes": mind.layer3.echo_vetoes,
                    "core_retention_acc": eval_anchors(&mind, &core_anchors, false),
                    "learned_llm_retention_acc": eval_anchors(&mind, &learned_anchors, false),
                    "residual128_retention_acc": eval_residual_anchors(&residual_head, &learned_anchors),
                    "dual_pathway_text_retention_acc": eval_dual_pathway_anchors(&mind, &hopfield, &residual_head, &residual_head_b, &learned_anchors),
                    "hopfield_prototypes": hopfield.prototypes.len(),
                    "hopfield_recall_acc": hopfield.audit_recall(),
                    "hopfield_class_retention_acc": hopfield.audit_class_retention(),
                    "metacog_audit": metacog.audit_metrics(),
                })
            }
            Request::Quit => {
                let bye = serde_json::json!({"ok": true, "event": "bye"});
                let _ = writeln!(stdout, "{bye}");
                let _ = stdout.flush();
                break;
            }
        };

        let _ = writeln!(stdout, "{resp}");
        let _ = stdout.flush();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metacog_v4::{build_meta_features, FokDecision};

    fn make_probe_input(tick: usize) -> SensoryTickInput {
        let mut x = [0.0; D_IN];
        for (i, slot) in x.iter_mut().enumerate() {
            *slot = (((tick * 17 + i * 31) % 97) as f64 / 48.5) - 1.0;
        }
        SensoryTickInput {
            tick,
            external_x: Some(x),
            stimulated_channel: Some(tick % K_MODULES),
            hazard_urgency: if tick.is_multiple_of(19) { 0.92 } else { 0.0 },
            hazard_action: tick % N_CLASSES,
            contradiction_strength: if tick.is_multiple_of(11) { 0.85 } else { 0.0 },
            sticky_trap_module: if (15..=17).contains(&(tick % 25)) {
                Some(4)
            } else {
                None
            },
            phase_noise: 0.03,
            source: if tick.is_multiple_of(13) {
                SourceTag::InternalEcho
            } else {
                SourceTag::ExternalGrounded
            },
            grounded_target: if tick.is_multiple_of(13) {
                None
            } else {
                Some(tick % N_CLASSES)
            },
        }
    }

    #[test]
    fn test_bit_exact_save_restore_and_twin_continuation() {
        let mut bundle = build_fresh_mind(0xB701);

        // Fase 1: 42 ticks con diálogo, trampas de bucle, ecos y contradicciones + 1 sueño real
        for _ in 0..42 {
            let inp = make_probe_input(bundle.tick_counter);
            bundle.tick_counter += 1;
            let _ = bundle.mind.tick(&inp, 1);
        }
        for i in 0..8 {
            let mut hv = vec![0.0; HOPFIELD_DIM];
            hv[(i * 7) % HOPFIELD_DIM] = 1.0;
            hv[(i * 11 + 3) % HOPFIELD_DIM] = -0.5;
            bundle.hopfield.store(
                format!("proto_{i}"),
                "test_dom".into(),
                &hv,
                Some(i % N_CLASSES),
            );
        }
        let _rep = bundle.mind.disconnected_sleep_cycle();
        bundle.total_sleeps += 1;

        // Fase 2: 17 ticks de vigilia (energía parcial, pesos rápidos activos, cola AST activa, buffer con episodios)
        for _ in 0..17 {
            let inp = make_probe_input(bundle.tick_counter);
            bundle.tick_counter += 1;
            let _ = bundle.mind.tick(&inp, 2);
        }

        // Guardar estado completo v4 a disco (incluyendo residual_head y metacog)
        let tmp_path = std::env::temp_dir().join("trilayer_live_test_v4_restore.json");
        let tmp_str = tmp_path.to_string_lossy().to_string();
        let state = bundle.mind.export_state(
            bundle.tick_counter,
            bundle.total_sleeps,
            &bundle.core_anchors,
            &bundle.learned_anchors,
            &bundle.hopfield,
            &bundle.residual_head,
            &bundle.residual_head_b,
            &bundle.metacog,
            &bundle.kraus,
            &bundle.micelio,
        );
        atomic_write_json(&tmp_str, &state).expect("save v6 failed");

        // Cargar una mente completamente nueva desde disco
        let mut restored = build_mind(0xB701, Some(&tmp_str));
        let _ = fs::remove_file(&tmp_path);

        assert!(
            restored.restored_from_checkpoint,
            "restore failed: {:?}",
            restored.restore_error
        );
        assert!(restored.restore_error.is_none());
        assert_eq!(restored.tick_counter, bundle.tick_counter);
        assert_eq!(restored.mind.ticks_elapsed, bundle.mind.ticks_elapsed);
        assert_eq!(restored.total_sleeps, bundle.total_sleeps);
        assert_eq!(
            restored.mind.core_readonly().sha256_hash(),
            bundle.mind.core_readonly().sha256_hash()
        );
        assert_eq!(
            restored.residual_head.sha256_hash(),
            bundle.residual_head.sha256_hash()
        );
        assert_eq!(restored.metacog.sha256_hash(), bundle.metacog.sha256_hash());
        assert_eq!(restored.kraus.sha256_hash(), bundle.kraus.sha256_hash());
        assert_eq!(
            restored.kraus.rho.frobenius_norm_diff(&bundle.kraus.rho),
            0.0
        );
        assert_eq!(restored.mind.core_readonly().sha256_hash().len(), 64);
        assert_eq!(
            restored.mind.core_readonly().w_e,
            bundle.mind.core_readonly().w_e
        );
        assert_eq!(
            restored.mind.core_readonly().w_i,
            bundle.mind.core_readonly().w_i
        );
        assert_eq!(
            restored.mind.core_readonly().bias,
            bundle.mind.core_readonly().bias
        );
        assert_eq!(
            restored.mind.consolidator.ewc_anchor_w,
            bundle.mind.consolidator.ewc_anchor_w
        );
        assert_eq!(
            restored.mind.consolidator.fisher_omega,
            bundle.mind.consolidator.fisher_omega
        );
        assert_eq!(
            restored.mind.body.metabolic_energy.to_bits(),
            bundle.mind.body.metabolic_energy.to_bits()
        );
        assert_eq!(
            restored.mind.layer3.loops_broken,
            bundle.mind.layer3.loops_broken
        );
        assert_eq!(
            restored.mind.consolidator.buffer.len(),
            bundle.mind.consolidator.buffer.len()
        );
        assert_eq!(
            restored.hopfield.prototypes.len(),
            bundle.hopfield.prototypes.len()
        );

        // Verificar predicciones congeladas idénticas (con y sin pesos rápidos)
        for p_idx in 0..16 {
            let inp = make_probe_input(1000 + p_idx);
            let x = inp.external_x.unwrap();
            let (c1, p1, v1) = bundle.mind.evaluate_frozen(&x, false);
            let (c2, p2, v2) = restored.mind.evaluate_frozen(&x, false);
            assert_eq!(c1, c2);
            assert_eq!(p1.to_bits(), p2.to_bits());
            assert_eq!(v1, v2);

            let (fc1, fp1, fv1) = bundle.mind.evaluate_frozen(&x, true);
            let (fc2, fp2, fv2) = restored.mind.evaluate_frozen(&x, true);
            assert_eq!(fc1, fc2);
            assert_eq!(fp1.to_bits(), fp2.to_bits());
            assert_eq!(fv1, fv2);
        }

        // Continuación gemela: 15 ticks adicionales deben producir trazas BIT-A-BIT IDÉNTICAS!
        for _ in 0..15 {
            let inp_orig = make_probe_input(bundle.tick_counter);
            let inp_rest = make_probe_input(restored.tick_counter);
            bundle.tick_counter += 1;
            restored.tick_counter += 1;
            let t_orig = bundle.mind.tick(&inp_orig, 3);
            let t_rest = restored.mind.tick(&inp_rest, 3);

            assert_eq!(t_orig.tick, t_rest.tick);
            assert_eq!(
                t_orig.broadcast.winner_module,
                t_rest.broadcast.winner_module
            );
            assert_eq!(t_orig.broadcast.pred_class, t_rest.broadcast.pred_class);
            assert_eq!(
                t_orig.final_confidence.to_bits(),
                t_rest.final_confidence.to_bits()
            );
            assert_eq!(
                t_orig.metabolic_energy.to_bits(),
                t_rest.metabolic_energy.to_bits()
            );
            assert_eq!(
                t_orig.fast_write_magnitude.to_bits(),
                t_rest.fast_write_magnitude.to_bits()
            );
            assert_eq!(
                t_orig.ast_schema.seam_continuity.to_bits(),
                t_rest.ast_schema.seam_continuity.to_bits()
            );
        }
    }

    #[test]
    fn test_tampered_checkpoint_rejected() {
        let bundle = build_fresh_mind(0xB702);
        let mut state = bundle.mind.export_state(
            bundle.tick_counter,
            bundle.total_sleeps,
            &bundle.core_anchors,
            &bundle.learned_anchors,
            &bundle.hopfield,
            &bundle.residual_head,
            &bundle.residual_head_b,
            &bundle.metacog,
            &bundle.kraus,
            &bundle.micelio,
        );
        // Alterar un solo peso sin actualizar el hash SHA-256
        state.core.w_e[0] += 0.01;
        let res = LivePersistentMind::restore_from_state(state);
        assert!(res.is_err());
        assert!(res.unwrap_err().contains("SHA-256"));

        // También verificar adulteración en `metacog` v4
        let mut state2 = bundle.mind.export_state(
            bundle.tick_counter,
            bundle.total_sleeps,
            &bundle.core_anchors,
            &bundle.learned_anchors,
            &bundle.hopfield,
            &bundle.residual_head,
            &bundle.residual_head_b,
            &bundle.metacog,
            &bundle.kraus,
            &bundle.micelio,
        );
        if let Some(mc) = &mut state2.metacog {
            mc.b_out += 0.25;
        }
        let res2 = LivePersistentMind::restore_from_state(state2);
        assert!(res2.is_err());
        assert!(res2.unwrap_err().contains("SHA-256"));
    }

    #[test]
    fn test_hopfield_exact_recall_and_full_sha256() {
        let mut hop = HopfieldCorticalBank::new(8.0);
        for i in 0..32 {
            let mut v = vec![0.0; HOPFIELD_DIM];
            v[i % HOPFIELD_DIM] = 1.0;
            v[(i * 3 + 5) % HOPFIELD_DIM] = 0.6;
            assert!(hop.store(
                format!("concept_{i}"),
                "science".into(),
                &v,
                Some(i % N_CLASSES)
            ));
        }
        assert!((hop.audit_recall() - 1.0).abs() < 1e-12);
        assert!((hop.audit_class_retention() - 1.0).abs() < 1e-12);
    }

    #[test]
    fn test_long_horizon_30_sleeps_balanced_swr_retcore_stability() {
        let mut bundle = build_fresh_mind(0xB703);
        let mut min_core_ret = 1.0_f64;

        for sleep_idx in 0..30 {
            // Inyectar 18 episodios 16D de alta entropía por ciclo de vigilia (540 total -> llena MAX_LLM_SWR_ANCHORS=512!)
            for j in 0..18 {
                let tick = bundle.tick_counter;
                bundle.tick_counter += 1;
                let mut x = [0.0; D_IN];
                for (d, slot) in x.iter_mut().enumerate() {
                    let h = ((sleep_idx * 997 + j * 131 + d * 53 + 17) % 1009) as f64 / 504.5 - 1.0;
                    *slot = h * 0.9;
                }
                let target = (sleep_idx + j) % N_CLASSES;
                let inp = SensoryTickInput {
                    tick,
                    external_x: Some(x),
                    stimulated_channel: Some(j % K_MODULES),
                    hazard_urgency: 0.0,
                    hazard_action: 0,
                    contradiction_strength: 0.0,
                    sticky_trap_module: None,
                    phase_noise: 0.03,
                    source: SourceTag::ExternalGrounded,
                    grounded_target: Some(target),
                };
                let _ = bundle.mind.tick(&inp, 1);
                if bundle.learned_anchors.len() >= MAX_LLM_SWR_ANCHORS {
                    let rm = bundle.learned_anchors.len() / 2;
                    bundle.learned_anchors.remove(rm);
                }
                bundle.learned_anchors.push(AnchorRecord {
                    x,
                    target,
                    task_id: 1,
                    label: format!("s{sleep_idx}_j{j}"),
                    hop_vec: None,
                });
            }

            bundle.mind.consolidator.ewc_mu = bundle.mind.consolidator.ewc_mu.max(24.0);
            bundle.mind.consolidator.swr_anchors =
                rebuild_balanced_swr_replay(&bundle.core_anchors, &bundle.learned_anchors);
            let rep = bundle.mind.disconnected_sleep_cycle();
            assert_eq!(rep.dale_violations, 0);

            let ret_core = eval_anchors(&bundle.mind, &bundle.core_anchors, false);
            if ret_core < min_core_ret {
                min_core_ret = ret_core;
            }
        }

        let final_core_ret = eval_anchors(&bundle.mind, &bundle.core_anchors, false);
        assert!(
            min_core_ret >= 0.9375,
            "RetCore cayó demasiado bajo en 30 sueños: min={min_core_ret:.4}, final={final_core_ret:.4}"
        );
        assert!(
            final_core_ret >= 0.96875,
            "RetCore final insuficiente tras 30 sueños: final={final_core_ret:.4}"
        );
    }

    #[test]
    fn test_dual_pathway_stability_plasticity_30_sleeps() {
        use rand_xoshiro::rand_core::RngCore;
        let mut bundle = build_fresh_mind(0xB704);
        let mut feat_rng = make_rng(0xD0A1_64D0);
        let mut min_core_ret = 1.0_f64;

        for sleep_idx in 0..30 {
            for j in 0..18 {
                let tick = bundle.tick_counter;
                bundle.tick_counter += 1;
                let mut x = [0.0; D_IN];
                for slot in &mut x {
                    let u = (feat_rng.next_u64() as f64) / (u64::MAX as f64);
                    *slot = (u * 2.0 - 1.0) * 0.9;
                }
                let mut hv = vec![0.0; HOPFIELD_DIM];
                for slot in &mut hv {
                    let u = (feat_rng.next_u64() as f64) / (u64::MAX as f64);
                    *slot = u * 2.0 - 1.0;
                }
                let target = (sleep_idx + j) % N_CLASSES;
                let label = format!("dual_s{sleep_idx}_j{j}");
                let inp = SensoryTickInput {
                    tick,
                    external_x: Some(x),
                    stimulated_channel: Some(j % K_MODULES),
                    hazard_urgency: 0.0,
                    hazard_action: 0,
                    contradiction_strength: 0.0,
                    sticky_trap_module: None,
                    phase_noise: 0.03,
                    source: SourceTag::ExternalGrounded,
                    grounded_target: Some(target),
                };
                let _ = bundle.mind.tick(&inp, 1);
                bundle
                    .hopfield
                    .store(label.clone(), format!("dom_{target}"), &hv, Some(target));
                if bundle.learned_anchors.len() >= MAX_LLM_SWR_ANCHORS {
                    let rm = bundle.learned_anchors.len() / 2;
                    bundle.learned_anchors.remove(rm);
                }
                bundle.learned_anchors.push(AnchorRecord {
                    x,
                    target,
                    task_id: 1,
                    label,
                    hop_vec: Some(HopfieldCorticalBank::normalize(&hv)),
                });
            }

            bundle.mind.consolidator.ewc_mu = bundle.mind.consolidator.ewc_mu.max(24.0);
            bundle.mind.consolidator.swr_anchors =
                rebuild_balanced_swr_replay(&bundle.core_anchors, &bundle.learned_anchors);
            let rep = bundle.mind.disconnected_sleep_cycle();
            assert_eq!(rep.dale_violations, 0);

            let ret_core = eval_anchors(&bundle.mind, &bundle.core_anchors, false);
            if ret_core < min_core_ret {
                min_core_ret = ret_core;
            }
        }

        let final_core_ret = eval_anchors(&bundle.mind, &bundle.core_anchors, false);
        let hop_recall = bundle.hopfield.audit_recall();
        let hop_class_ret = bundle.hopfield.audit_class_retention();
        let dual_text_ret = eval_dual_pathway_anchors(
            &bundle.mind,
            &bundle.hopfield,
            &bundle.residual_head,
            &bundle.residual_head_b,
            &bundle.learned_anchors,
        );

        assert!(
            min_core_ret >= 0.9375 && final_core_ret >= 0.96875,
            "RetCore degradada: min={min_core_ret:.4}, final={final_core_ret:.4}"
        );
        assert!(hop_recall >= 0.98, "Hopfield recall bajo: {hop_recall:.4}");
        assert!(
            hop_class_ret >= 0.95,
            "Hopfield class retention baja: {hop_class_ret:.4}"
        );
        assert!(
            dual_text_ret >= 0.95,
            "Tri-pathway text retention insuficiente: {dual_text_ret:.4}"
        );

        // Validar retrocompatibilidad v3.1 -> v5: quitar `target_class`, `hop_vec`, `residual_head`, `residual_head_b` y `metacog`
        let mut legacy_state = bundle.mind.export_state(
            bundle.tick_counter,
            30,
            &bundle.core_anchors,
            &bundle.learned_anchors,
            &bundle.hopfield,
            &bundle.residual_head,
            &bundle.residual_head_b,
            &bundle.metacog,
            &bundle.kraus,
            &bundle.micelio,
        );
        legacy_state.version = 3;
        legacy_state.residual_head = None;
        legacy_state.residual_sha256 = None;
        legacy_state.residual_head_b = None;
        legacy_state.residual_b_sha256 = None;
        legacy_state.metacog = None;
        legacy_state.metacog_sha256 = None;
        legacy_state.kraus = None;
        legacy_state.kraus_sha256 = None;
        for p in &mut legacy_state.hopfield.prototypes {
            p.vec.truncate(64);
            p.target_class = None;
        }
        for a in &mut legacy_state.learned_llm_anchors {
            a.hop_vec = None;
        }
        let restored = LivePersistentMind::restore_from_state(legacy_state)
            .expect("legacy v3 -> v5 backfill restore failed");
        let restored_dual = eval_dual_pathway_anchors(
            &restored.mind,
            &restored.hopfield,
            &restored.residual_head,
            &restored.residual_head_b,
            &restored.learned_anchors,
        );
        assert!(
            restored_dual >= 0.95,
            "Backfill v3->v4 falló: dual={restored_dual:.4}"
        );
        assert_eq!(restored.hopfield.prototypes[0].vec.len(), HOPFIELD_DIM);
    }

    #[test]
    fn test_residual_head_128d_dale_law_ewc_and_generalization() {
        use rand::Rng;
        let mut rng = make_rng(0x128D_EA1E);
        let mut head = CorticalResidualHead128::init(0xB705);
        assert_eq!(head.dale_violations(), 0);
        assert_eq!(head.total_dale_synapses(), 17_920);

        // Construir 4 prototipos semánticos ortogonales en R^128 + muestreo con ruido (train y held-out disjuntos)
        let mut centers = vec![vec![0.0; HOPFIELD_DIM]; N_CLASSES];
        for (c, center) in centers.iter_mut().enumerate() {
            for k in 0..32 {
                center[c * 32 + k] = if k % 2 == 0 { 1.0 } else { -0.7 };
            }
            *center = normalize_128(center);
        }
        let mut train_samples = Vec::new();
        let mut test_samples = Vec::new();
        for (c, center) in centers.iter().enumerate() {
            for i in 0..50 {
                let mut v = center.clone();
                for slot in &mut v {
                    *slot += rng.gen_range(-0.22..0.22);
                }
                let vn = normalize_128(&v);
                if i < 35 {
                    train_samples.push((vn, c));
                } else {
                    test_samples.push((vn, c));
                }
            }
        }

        // Entrenamiento exclusivamente en sueño desconectado
        let loss1 = head.sleep_train_ewc(&train_samples, 30, 0.30);
        assert_eq!(head.dale_violations(), 0);
        assert!(loss1 < 0.35, "loss residual demasiado alta: {loss1:.4}");

        let ho_ok = test_samples
            .iter()
            .filter(|(v, y)| head.predict(v).0 == *y)
            .count();
        let ho_acc = ho_ok as f64 / test_samples.len() as f64;
        assert!(
            ho_acc >= 0.90,
            "Generalización held-out 128D insuficiente: {ho_acc:.4}"
        );

        // Segundo sueño con muestras adicionales: EWC preserva retención y 0 violaciones Dale
        let _loss2 = head.sleep_train_ewc(&train_samples[..80], 12, 0.18);
        assert_eq!(head.dale_violations(), 0);
        let ho_ok2 = test_samples
            .iter()
            .filter(|(v, y)| head.predict(v).0 == *y)
            .count();
        assert!(ho_ok2 as f64 / test_samples.len() as f64 >= 0.88);
    }

    #[test]
    fn test_metacog_calibrator_auroc2_ece_aurc_and_ood_abstention() {
        use rand::Rng;
        let mut rng = make_rng(0xAE7A_9901);
        let mut cal = SecondOrderMetacogCalibrator::init(0xB706);

        // Generar experiencia de vigilia balanceada:
        // - fáciles/familiares (alta sim Hopfield, bajo desacuerdo JS, baja entropía -> mayormente correctos)
        // - ambiguos/overconfident (alta raw_conf pero desacuerdo alto y baja sim -> mayormente incorrectos!)
        // - OOD / conflictos (alta novedad + conflicto -> incorrectos)
        let gen_sample = |rng: &mut Xoshiro256StarStar| -> ([f64; META_FEAT_DIM], f64, bool, bool) {
            let regime: u8 = rng.gen_range(0..10);
            if regime < 4 {
                // Régimen familiar correcto
                let raw_c = rng.gen_range(0.72..0.95);
                let f = build_meta_features(
                    raw_c,
                    rng.gen_range(0.45..0.85),
                    rng.gen_range(0.08..0.32),
                    rng.gen_range(0.01..0.10),
                    rng.gen_range(0.68..0.96),
                    rng.gen_range(0.04..0.32),
                    rng.gen_range(0.04..0.22),
                    rng.gen_range(0.01..0.10),
                    rng.gen_range(0.70..0.92),
                    rng.gen_range(1.0..2.4),
                    rng.gen_range(0.60..0.95),
                    0.0,
                );
                let ok = rng.gen_range(0.0..1.0) < 0.92;
                (f, raw_c, ok, false)
            } else if regime < 8 {
                // Régimen ambiguo / overconfident (raw softmax sobreconfiado ~0.78 pero desacuerdo real!)
                let raw_c = rng.gen_range(0.68..0.88);
                let f = build_meta_features(
                    raw_c,
                    rng.gen_range(0.05..0.26),
                    rng.gen_range(0.55..0.92),
                    rng.gen_range(0.28..0.68),
                    rng.gen_range(0.10..0.36),
                    rng.gen_range(0.64..0.90),
                    rng.gen_range(0.35..0.80),
                    rng.gen_range(0.22..0.55),
                    rng.gen_range(0.35..0.62),
                    rng.gen_range(3.8..6.8),
                    rng.gen_range(0.05..0.28),
                    0.0,
                );
                let ok = rng.gen_range(0.0..1.0) < 0.22;
                (f, raw_c, ok, false)
            } else {
                // Régimen OOD / conflicto semántico
                let raw_c = rng.gen_range(0.65..0.86);
                let f = build_meta_features(
                    raw_c,
                    rng.gen_range(0.05..0.28),
                    rng.gen_range(0.55..0.95),
                    rng.gen_range(0.35..0.82),
                    rng.gen_range(0.02..0.18),
                    rng.gen_range(0.82..0.98),
                    rng.gen_range(0.40..0.90),
                    rng.gen_range(0.30..0.75),
                    rng.gen_range(0.20..0.50),
                    rng.gen_range(4.8..7.8),
                    rng.gen_range(0.0..0.15),
                    rng.gen_range(0.55..1.10),
                );
                (f, raw_c, false, true)
            }
        };

        // Fase 1: 240 episodios de entrenamiento en vigilia + calibración en sueño
        for _ in 0..240 {
            let (f, raw_c, ok, is_ood) = gen_sample(&mut rng);
            let pred = cal.predict(&f);
            cal.record_observation(f, raw_c, pred.meta_p_correct, ok, is_ood, pred.action);
        }
        let loss_after = cal.sleep_calibrate(50, 0.14);
        assert!(loss_after.is_finite());

        // Fase 2: Evaluación ESTRICTAMENTE FUERA DE MUESTRA (200 sondas nuevas)
        let mut oos_records = Vec::new();
        for _ in 0..200 {
            let (f, raw_c, ok, is_ood) = gen_sample(&mut rng);
            let pred = cal.predict(&f);
            oos_records.push(metacog_v4::MetaAuditRecord {
                raw_conf: raw_c,
                meta_conf: pred.meta_p_correct,
                actual_correct: ok,
                is_ood_or_conflict: is_ood,
                action: pred.action,
            });
        }
        let m = metacog_v4::compute_metacog_metrics(&oos_records);
        assert!(
            m.auroc2_meta >= 0.82 && m.auroc2_meta > m.auroc2_raw + 0.15,
            "AUROC2 insuficiente: meta={:.4}, raw={:.4}",
            m.auroc2_meta,
            m.auroc2_raw
        );
        assert!(
            m.ece_meta <= 0.10 && m.ece_meta < m.ece_raw - 0.15,
            "ECE insuficiente: meta={:.4}, raw={:.4}",
            m.ece_meta,
            m.ece_raw
        );
        assert!(
            m.brier_meta < m.brier_raw && m.brier_skill_score > 0.35,
            "Brier/BSS insuficiente: meta={:.4}, raw={:.4}, bss={:.4}",
            m.brier_meta,
            m.brier_raw,
            m.brier_skill_score
        );
        assert!(
            m.selective_acc_70 > m.raw_accuracy + 0.12 && m.aurc_meta < m.aurc_raw,
            "Selectividad/AURC insuficiente: sel70={:.4} vs raw={:.4}, aurc_meta={:.4} vs raw={:.4}",
            m.selective_acc_70,
            m.raw_accuracy,
            m.aurc_meta,
            m.aurc_raw
        );
        assert!(
            m.ood_abstention_rate >= 0.95,
            "Abstención OOD insuficiente: {:.4}",
            m.ood_abstention_rate
        );
    }

    #[test]
    fn test_metacog_closed_loop_selective_policy_beats_naive() {
        use rand::Rng;
        let mut rng = make_rng(0xC105_ED10);
        let mut cal = SecondOrderMetacogCalibrator::init(0xB707);

        // Calibrar con 160 muestras
        for i in 0..160 {
            let good = i % 2 == 0;
            let f = if good {
                build_meta_features(
                    0.88, 0.72, 0.14, 0.04, 0.86, 0.14, 0.10, 0.05, 0.85, 1.4, 0.82, 0.0,
                )
            } else {
                build_meta_features(
                    0.82, 0.12, 0.78, 0.55, 0.12, 0.88, 0.65, 0.45, 0.35, 6.2, 0.08, 0.75,
                )
            };
            let p = cal.predict(&f);
            cal.record_observation(f, f[0], p.meta_p_correct, good, !good, p.action);
        }
        cal.sleep_calibrate(40, 0.14);

        // Evaluar tasa de envenenamiento de memoria: política ciega acepta 50% errores; política cerrada debe bloquear >95%
        let mut naive_accepted = 0usize;
        let mut naive_errors = 0usize;
        let mut closed_accepted = 0usize;
        let mut closed_errors = 0usize;
        for _ in 0..120 {
            let is_valid = rng.gen_range(0..2) == 0;
            let f = if is_valid {
                build_meta_features(
                    rng.gen_range(0.78..0.95),
                    rng.gen_range(0.55..0.85),
                    rng.gen_range(0.08..0.24),
                    rng.gen_range(0.01..0.09),
                    rng.gen_range(0.72..0.96),
                    rng.gen_range(0.04..0.28),
                    rng.gen_range(0.05..0.20),
                    rng.gen_range(0.01..0.09),
                    rng.gen_range(0.75..0.92),
                    rng.gen_range(1.0..2.2),
                    rng.gen_range(0.65..0.95),
                    0.0,
                )
            } else {
                build_meta_features(
                    rng.gen_range(0.72..0.90),
                    rng.gen_range(0.05..0.22),
                    rng.gen_range(0.60..0.92),
                    rng.gen_range(0.35..0.75),
                    rng.gen_range(0.03..0.20),
                    rng.gen_range(0.80..0.97),
                    rng.gen_range(0.45..0.85),
                    rng.gen_range(0.30..0.65),
                    rng.gen_range(0.20..0.48),
                    rng.gen_range(5.0..7.5),
                    rng.gen_range(0.0..0.15),
                    rng.gen_range(0.50..1.0),
                )
            };
            naive_accepted += 1;
            if !is_valid {
                naive_errors += 1;
            }
            let pred = cal.predict(&f);
            if pred.action == MetaAction::FastCommit {
                closed_accepted += 1;
                if !is_valid {
                    closed_errors += 1;
                }
            }
        }
        let naive_poison = naive_errors as f64 / naive_accepted as f64;
        let closed_poison = closed_errors as f64 / closed_accepted.max(1) as f64;
        assert!(
            closed_accepted >= 45 && closed_poison <= 0.05 && closed_poison < naive_poison - 0.40,
            "Control cerrado no superó política ciega: closed_acc={closed_accepted}, closed_poison={closed_poison:.4}, naive={naive_poison:.4}"
        );
    }

    #[test]
    fn test_dual_head_dale_zero_violations_and_epistemic_js() {
        use rand::Rng;
        let mut rng = make_rng(0xD0A1_5EED);
        let mut ha = CorticalResidualHead128::init(0xB801);
        let mut hb = CorticalResidualHead128::init(0xB801 ^ 0xD1A1_5EED);
        let mut centers = vec![vec![0.0; HOPFIELD_DIM]; N_CLASSES];
        for (c, center) in centers.iter_mut().enumerate() {
            for k in 0..24 {
                center[c * 24 + k] = if k % 2 == 0 { 1.0 } else { -0.8 };
            }
            *center = normalize_128(center);
        }
        let mut train = Vec::new();
        for (c, center) in centers.iter().enumerate() {
            for _ in 0..24 {
                let mut v = center.clone();
                for s in &mut v {
                    *s += rng.gen_range(-0.18..0.18);
                }
                train.push((normalize_128(&v), c));
            }
        }
        let _ = ha.sleep_train_ewc_subsample(&train, 25, 0.28, 1, 5, 0);
        let _ = hb.sleep_train_ewc_subsample(&train, 25, 0.28, 2, 5, 2);
        assert_eq!(ha.dale_violations() + hb.dale_violations(), 0);
        assert_eq!(ha.total_dale_synapses() + hb.total_dale_synapses(), 35_840);

        let (_, _, pa, margin_id, hid_id) = ha.predict_with_geometry(&centers[0]);
        let (_, _, pb, _, _) = hb.predict_with_geometry(&centers[0]);
        let js_id = js_divergence_norm(&pa, &pb);
        assert!(margin_id > 0.15 && hid_id > 0.05);
        assert!(js_id < 0.25, "JS intra-ID demasiado alto: {js_id:.4}");

        let mut ood = vec![0.0; HOPFIELD_DIM];
        for (i, slot) in ood.iter_mut().enumerate() {
            *slot = if i >= 96 {
                1.0
            } else {
                rng.gen_range(-0.08..0.08)
            };
        }
        let ood = normalize_128(&ood);
        let (_, _, pa_o, _, _) = ha.predict_with_geometry(&ood);
        let (_, _, pb_o, _, _) = hb.predict_with_geometry(&ood);
        let js_ood = js_divergence_norm(&pa_o, &pb_o);
        assert!(
            js_ood >= js_id,
            "JS OOD debería ser >= JS ID: ood={js_ood:.4}, id={js_id:.4}"
        );
    }

    #[test]
    fn test_type2_sdt_4afc_m_ratio_exact() {
        let mut ideal_scores = Vec::new();
        // ~70% acc, AUROC2 ~0.7535 => d' ~ 1.50, meta-d' ~ 1.50, M-ratio ~ 1.0
        for i in 0..100 {
            let ok = i < 70;
            let conf = if ok {
                if i < 50 {
                    0.85
                } else {
                    0.45
                }
            } else if i < 78 {
                0.78
            } else {
                0.35
            };
            ideal_scores.push((conf, ok));
        }
        let (d_p, meta_d_p, m_r) = metacog_v4::compute_type2_sdt_4afc(&ideal_scores);
        assert!((d_p - 1.50).abs() < 0.08, "d' inesperado: {d_p:.4}");
        assert!(
            meta_d_p > 1.0 && m_r > 0.70,
            "SDT inválido: d'={d_p:.4}, meta-d'={meta_d_p:.4}, M={m_r:.4}"
        );
    }

    #[test]
    fn test_aci_risk_controller_adapts_under_shift() {
        let mut aci = metacog_v4::AciRiskController::default();
        let tau0 = aci.effective_tau_commit(0.42);
        // Simular ráfaga de errores de alta confianza bajo shift
        for i in 0..24 {
            let conf = 0.65 + (i % 5) as f64 * 0.05;
            aci.update(conf, false, true);
        }
        let tau_after = aci.effective_tau_commit(0.42);
        assert!(
            aci.alpha_t < aci.alpha_target && tau_after > tau0,
            "ACI no se endureció bajo shift: alpha_t={:.4}, tau0={:.4}, tau_after={:.4}",
            aci.alpha_t,
            tau0,
            tau_after
        );
    }

    #[test]
    fn test_prospective_fok_and_zero_cold_start_warmup() {
        let mut bundle = build_fresh_mind(0xB804);
        assert_eq!(bundle.metacog.trained_sleeps, 0);
        for i in 0..24 {
            let mut x = [0.0; D_IN];
            x[i % D_IN] = 0.9;
            let mut hv = vec![0.0; HOPFIELD_DIM];
            hv[(i % 4) * 32 + (i % 24)] = 1.0;
            hv = normalize_128(&hv);
            let target = i % N_CLASSES;
            let label = format!("warm_{i}");
            bundle
                .hopfield
                .store(label.clone(), format!("d_{target}"), &hv, Some(target));
            bundle.learned_anchors.push(AnchorRecord {
                x,
                target,
                task_id: 1,
                label,
                hop_vec: Some(hv),
            });
        }
        let w0_before = bundle.mind.core_readonly().sha256_hash();
        let (added, loss) = warmup_metacog_loo(
            &bundle.mind,
            &bundle.hopfield,
            &mut bundle.residual_head,
            &mut bundle.residual_head_b,
            &bundle.learned_anchors,
            &mut bundle.metacog,
        );
        assert!(added >= 60 && loss.is_finite());
        assert!(bundle.metacog.trained_sleeps >= 1);
        assert_eq!(bundle.mind.core_readonly().sha256_hash(), w0_before);

        let f_known = build_meta_features_v5(
            0.92, 0.78, 0.12, 0.04, 0.88, 0.12, 0.08, 0.04, 0.88, 1.5, 0.90, 0.0, 0.05, 0.75, 0.92,
            0.65,
        );
        let fok_known = bundle.metacog.predict_fok(&f_known);
        assert_eq!(fok_known.decision, FokDecision::SelfAnswerFromMemory);
        assert!(fok_known.estimated_llm_saved);

        let f_ood = build_meta_features_v5(
            0.40, 0.08, 0.88, 0.62, 0.05, 0.95, 0.70, 0.45, 0.30, 6.8, 0.04, 0.0, 0.48, 0.10, 0.25,
            0.20,
        );
        let fok_ood = bundle.metacog.predict_fok(&f_ood);
        assert_eq!(fok_ood.decision, FokDecision::AbstainPreQuery);
        assert!(fok_ood.estimated_llm_saved);
    }

    #[test]
    fn test_structural_integrity_decoupled_from_w0_self_doubt_and_v4_migration() {
        let bundle = build_fresh_mind(0xB805);
        // Simular checkpoint v4 (12D, sin residual_head_b, sin aci, sin calib_temp/bias)
        let mut st = bundle.mind.export_state(
            bundle.tick_counter,
            bundle.total_sleeps,
            &bundle.core_anchors,
            &bundle.learned_anchors,
            &bundle.hopfield,
            &bundle.residual_head,
            &bundle.residual_head_b,
            &bundle.metacog,
            &bundle.kraus,
            &bundle.micelio,
        );
        st.version = 4;
        st.residual_head_b = None;
        st.residual_b_sha256 = None;
        st.kraus = None;
        st.kraus_sha256 = None;
        let mut mc_v4 = bundle.metacog.clone();
        mc_v4.w_lin.truncate(12);
        for row in &mut mc_v4.w_hid {
            row.truncate(12);
        }
        st.metacog_sha256 = Some(mc_v4.sha256_hash_v4_compat());
        st.metacog = Some(mc_v4);
        let w0_orig = st.w0_sha256.clone();

        let restored = LivePersistentMind::restore_from_state(st)
            .expect("v4 (12D) -> v6 (16D + Kraus) migration failed");
        assert_eq!(restored.mind.core_readonly().sha256_hash(), w0_orig);
        assert_eq!(restored.metacog.w_lin.len(), META_FEAT_DIM);
        assert_eq!(restored.residual_head_b.dale_violations(), 0);
        assert!(restored.kraus.verify_invariants().is_ok());
        // Perturbación pura de segundo orden no cambia predicción ni peso de primer orden
        let f = build_meta_features_v5(
            0.88, 0.70, 0.16, 0.05, 0.85, 0.15, 0.10, 0.05, 0.84, 1.8, 0.84, 0.0, 0.06, 0.70, 0.88,
            0.60,
        );
        let p_clean = restored.metacog.predict(&f);
        let p_inv = restored
            .metacog
            .predict_with_perturbation(&f, Some("invert"), 42);
        assert!(((p_clean.meta_p_correct + p_inv.meta_p_correct) - 1.0).abs() < 1e-9);
    }

    fn base_kraus_input(tick: usize, observed_module: usize) -> KrausStepInput {
        KrausStepInput {
            tick,
            observed_module,
            epistemic_uncertainty: [0.30, 0.45, 0.25, 0.60, 0.35, 0.40],
            ior_penalties: [0.0; K_MODULES],
            top_down_reorient: [0.0; K_MODULES],
            top_down_inhibition: [0.0; K_MODULES],
            kuramoto_coherence: 0.72,
            meta_p_correct: 0.55,
            meta_epistemic_uncertainty: 0.28,
            dual_head_js: 0.14,
            contradiction: 0.0,
            loop_detected: false,
            lamp_strength_override: None,
            zeno_dt_override: None,
            shadow_kick_module: None,
        }
    }

    #[test]
    fn test_kraus_povm_exact_formula_completeness_and_psd() {
        use kraus_povm::{
            build_povm_kraus, kraus_luders_update, povm_completeness_error, MatC, C64,
        };
        let phases = [0.1, -0.3, 0.4, 0.2, -0.2, 0.5];
        for &eta in &[0.10, 0.25, 0.50, 0.75, 0.96] {
            let err = povm_completeness_error(eta, &phases);
            assert!(err < 1e-13, "POVM completeness err={err:.3e} for eta={eta}");
        }

        // Verificar unitariedad exacta exp(-i H dt) incluso con eigenvalores degenerados
        let mut h = MatC::zero();
        for (i, row) in h.data.iter_mut().enumerate() {
            row[i] = C64::new(0.5, 0.0); // degeneración total en la diagonal
        }
        for j in 0..K_MODULES {
            for k in (j + 1)..K_MODULES {
                let e = C64::exp_i(0.37 * (k - j) as f64).scale(0.4 / (K_MODULES as f64).sqrt());
                h.data[j][k] = e;
                h.data[k][j] = e.conj();
            }
        }
        let u = MatC::unitary_exp_minus_i_dt(&h, 0.73);
        let u_err = u.dagger().matmul(&u).frobenius_norm_diff(&MatC::identity());
        assert!(u_err < 1e-12, "Unitarity err={u_err:.3e}");

        // Verificar fórmula exacta rho' = M_m rho M_m^dagger / Tr(M_m^dagger M_m rho) y invariantes
        let mut rho = MatC::zero();
        let inv_k = 1.0 / K_MODULES as f64;
        for (i, row) in rho.data.iter_mut().enumerate() {
            for (j, cell) in row.iter_mut().enumerate() {
                *cell = C64::exp_i(0.25 * (i as f64 - j as f64)).scale(inv_k);
            }
        }
        let m_op = build_povm_kraus(2, 0.62, &phases);
        let (rho_p, prob_m, surp) = kraus_luders_update(&rho, &m_op);
        let expected_den = m_op.dagger().matmul(&m_op).matmul(&rho).trace().re;
        let expected_rho = m_op
            .matmul(&rho)
            .matmul(&m_op.dagger())
            .scale(1.0 / expected_den);
        assert!((prob_m - expected_den).abs() < 1e-13);
        assert!((surp + prob_m.ln()).abs() < 1e-13);
        assert!(rho_p.frobenius_norm_diff(&expected_rho) < 1e-13);
        assert!(rho_p.hermiticity_error() < 1e-13);
        assert!(rho_p.trace_error() < 1e-13);
        assert!(rho_p.min_eigenvalue() >= -1e-12);
    }

    #[test]
    fn test_weak_measurement_preserves_coherence_vs_strong_collapse() {
        let mut eng_w = KrausPovmEngine::new();
        let mut eng_s = KrausPovmEngine::new();
        let mut coh_pres_w = 0.0;
        let mut coh_pres_s = 0.0;
        let mut dist_w = 0.0;
        let mut dist_s = 0.0;
        let steps = 16usize;

        for t in 0..steps {
            let mut iw = base_kraus_input(t, 2);
            iw.lamp_strength_override = Some(0.22);
            iw.zeno_dt_override = Some(0.45);
            let rw = eng_w.step(&iw);

            let mut is = base_kraus_input(t, 2);
            is.lamp_strength_override = Some(0.96);
            is.zeno_dt_override = Some(0.45);
            let rs = eng_s.step(&is);

            assert!(eng_w.verify_invariants().is_ok());
            assert!(eng_s.verify_invariants().is_ok());
            if t >= 2 {
                coh_pres_w += rw.coherence_preservation;
                coh_pres_s += rs.coherence_preservation;
                dist_w += rw.backaction_trace_dist;
                dist_s += rs.backaction_trace_dist;
            }
        }
        assert!(
            coh_pres_w > coh_pres_s,
            "weak coh_pres={coh_pres_w:.4} should beat strong={coh_pres_s:.4}"
        );
        assert!(
            dist_w < dist_s,
            "weak backaction={dist_w:.4} should be < strong={dist_s:.4}"
        );
    }

    #[test]
    fn test_retrospective_weak_value_thermal_trail_detects_shadow_perturbation() {
        let run_case = |eta: f64, kick: Option<(usize, f64)>| -> (f64, f64, f64) {
            let mut eng = KrausPovmEngine::new();
            let mut aw4_re = 0.0;
            let mut aw4_im = 0.0;
            let mut shadow_shift = 0.0;
            for t in 0..6 {
                let mut inp = base_kraus_input(t, 1);
                inp.lamp_strength_override = Some(eta);
                inp.zeno_dt_override = Some(0.48);
                if t == 3 {
                    inp.shadow_kick_module = kick;
                }
                let rep = eng.step(&inp);
                if t == 4 && rep.retro_valid {
                    aw4_re = rep.retro_weak_values_re[4];
                    aw4_im = rep.retro_weak_values_im[4];
                    shadow_shift = rep.retro_shadow_shift;
                }
            }
            (aw4_re, aw4_im, shadow_shift)
        };

        let (wq_re, wq_im, wq_sh) = run_case(0.22, None);
        let (wk_re, wk_im, _) = run_case(0.22, Some((4, 1.8)));
        let (sq_re, sq_im, sq_sh) = run_case(0.96, None);
        let (sk_re, sk_im, _) = run_case(0.96, Some((4, 1.8)));

        let weak_shadow_delta = ((wk_re - wq_re).powi(2) + (wk_im - wq_im).powi(2)).sqrt();
        let strong_shadow_delta = ((sk_re - sq_re).powi(2) + (sk_im - sq_im).powi(2)).sqrt();
        assert!(
            weak_shadow_delta > 0.015,
            "weak retrospective shadow delta on module 4 too small: {weak_shadow_delta:.4}"
        );
        assert!(
            weak_shadow_delta > strong_shadow_delta * 2.5,
            "weak shadow delta ({weak_shadow_delta:.4}) should exceed 2.5x strong collapse ({strong_shadow_delta:.4}); wq_sh={wq_sh:.4} sq_sh={sq_sh:.4}"
        );
    }

    #[test]
    fn test_quantum_zeno_hold_vs_anti_zeno_escape_dynamics() {
        let prepare_focus = || {
            let mut eng = KrausPovmEngine::new();
            for t in 0..5 {
                let mut prep = base_kraus_input(t, 0);
                prep.lamp_strength_override = Some(0.95);
                prep.zeno_dt_override = Some(0.08);
                let _ = eng.step(&prep);
            }
            eng
        };

        // Experimento canónico a tiempo total fijo T = 1.20:
        // Brazo Zenón: 12 mediciones rápidas y fuertes (dt = 0.10, eta = 0.96)
        let mut eng_z = prepare_focus();
        let mut zeno_final = 0.0;
        for t in 5..17 {
            let mut inp = base_kraus_input(t, 0);
            inp.lamp_strength_override = Some(0.96);
            inp.zeno_dt_override = Some(0.10);
            let rep = eng_z.step(&inp);
            zeno_final = rep.rho_diag[0];
        }

        // Brazo Anti-Zenón: 1 intervalo largo y débil (dt = 1.20, eta = 0.15)
        let mut eng_a = prepare_focus();
        let mut inp_a = base_kraus_input(5, 0);
        inp_a.lamp_strength_override = Some(0.15);
        inp_a.zeno_dt_override = Some(1.20);
        let rep_a = eng_a.step(&inp_a);
        let anti_zeno_surv = rep_a.zeno_survival_prob;

        assert!(
            zeno_final > 0.90 && anti_zeno_surv < zeno_final - 0.30,
            "expected Zeno hold ({zeno_final:.3}) >> Anti-Zeno ({anti_zeno_surv:.3})"
        );
    }

    #[test]
    fn test_abg_arbitrator_switches_zeno_and_anti_zeno() {
        use kraus_povm::ZenoRegime;
        let mut eng = KrausPovmEngine::new();

        // Alta certeza, sin contradicción ni bucle -> régimen Zenón
        let mut hold_inp = base_kraus_input(0, 0);
        hold_inp.meta_p_correct = 0.97;
        hold_inp.meta_epistemic_uncertainty = 0.02;
        hold_inp.dual_head_js = 0.01;
        hold_inp.contradiction = 0.0;
        let r_hold = eng.step(&hold_inp);
        assert_eq!(r_hold.regime, ZenoRegime::ZenoHold);
        assert!(r_hold.eta >= 0.65);

        // Bucle detectado + contradicción + dwell alto -> régimen Anti-Zenón con boost IOR
        let mut esc_inp = base_kraus_input(1, 0);
        esc_inp.meta_p_correct = 0.20;
        esc_inp.meta_epistemic_uncertainty = 0.72;
        esc_inp.dual_head_js = 0.60;
        esc_inp.contradiction = 0.85;
        esc_inp.loop_detected = true;
        esc_inp.ior_penalties[0] = 1.4;
        let r_esc = eng.step(&esc_inp);
        assert_eq!(r_esc.regime, ZenoRegime::AntiZenoExplore);
        assert!(r_esc.recommended_ior_boost > 0.5);
        assert!(r_esc.dt > r_hold.dt);
    }

    #[test]
    fn test_kraus_checkpoint_v6_bit_exact_and_tamper_rejected() {
        let mut bundle = build_fresh_mind(0xBA01);
        for t in 0..10 {
            let inp = base_kraus_input(t, t % K_MODULES);
            let _ = bundle.kraus.step(&inp);
        }
        let mut st = bundle.mind.export_state(
            bundle.tick_counter,
            bundle.total_sleeps,
            &bundle.core_anchors,
            &bundle.learned_anchors,
            &bundle.hopfield,
            &bundle.residual_head,
            &bundle.residual_head_b,
            &bundle.metacog,
            &bundle.kraus,
            &bundle.micelio,
        );
        assert_eq!(st.version, 8);
        let h_orig = bundle.kraus.sha256_hash();
        let restored =
            LivePersistentMind::restore_from_state(st.clone()).expect("v7 Kraus restore failed");
        assert_eq!(restored.kraus.sha256_hash(), h_orig);
        assert_eq!(
            restored.kraus.rho.frobenius_norm_diff(&bundle.kraus.rho),
            0.0
        );

        // Alterar una sola entrada de rho sin actualizar kraus_sha256 debe ser rechazado
        if let Some(kp) = &mut st.kraus {
            kp.rho.data[0][0].re += 0.01;
        }
        let bad = LivePersistentMind::restore_from_state(st);
        assert!(bad.is_err());
        assert!(bad.unwrap_err().contains("kraus_povm"));
    }

    #[test]
    fn test_micelio_povm_completeness_and_luders_exact() {
        use kraus_povm::MatC;
        use micelio_hybrid::{apply_micelio_povm_update, build_micelio_povm, default_sector_adj};
        let adj = default_sector_adj();
        // Pico aislado en sector 0 y toxina aislada en sector 5 (análogo a agente-IA)
        let mut nut = [0.0; K_MODULES];
        nut[0] = 2.0;
        let mut tox = [0.0; K_MODULES];
        tox[5] = 1.5;
        let front = [0.3; K_MODULES];
        let vein = [0.3; K_MODULES];

        let (ops, err) = build_micelio_povm(&adj, &nut, &tox, &front, &vein, 1.0);
        assert!(
            err < 1e-10,
            "POVM completeness err demasiado alto: {err:.3e}"
        );
        let mut total_e = MatC::zero();
        for op in &ops {
            let e_m = op.dagger().matmul(op);
            assert!(e_m.hermiticity_error() < 1e-10);
            assert!(e_m.min_eigenvalue() >= -1e-10);
            total_e = total_e.add(&e_m);
        }
        assert!(total_e.frobenius_norm_diff(&MatC::identity()) < 1e-10);

        // Foco en nutrientes y exclusión de sector tóxico
        let rho_u = MatC::maximally_mixed();
        let (rho_nut, denom_nut) = apply_micelio_povm_update(&rho_u, &ops[0]);
        assert!(denom_nut > 0.0 && rho_nut.trace_error() < 1e-10);
        assert!(rho_nut.min_eigenvalue() >= -1e-10);
        let d_nut = rho_nut.diag_real();
        let corridor_mass = d_nut[0] + d_nut[1] + d_nut[3] + d_nut[4];
        assert!(
            corridor_mass > 0.90 && d_nut[0] > d_nut[5] * 8.0 && d_nut[0] > d_nut[2] * 8.0,
            "M_nutrientes (con transporte unitario U_m) no enfocó corredor {{0,1,3,4}} ni excluyó tóxico 5: {d_nut:?}"
        );

        let (rho_av, _) = apply_micelio_povm_update(&rho_u, &ops[2]);
        let d_av = rho_av.diag_real();
        let mean_av = d_av.iter().sum::<f64>() / K_MODULES as f64;
        assert!(
            d_av[5] < mean_av * 0.35,
            "M_evitar no excluyó sector tóxico 5: {d_av:?}"
        );
    }

    #[test]
    fn test_micelio_born_policy_epistemic_separation() {
        let mut eng = MicelioHybridEngine::new(0xC101);
        let adj = default_sector_adj();
        let nut = [0.1, 0.9, 0.2, 0.0, 0.4, 0.0];
        let tox = [0.0, 0.0, 0.0, 0.8, 0.0, 0.1];
        let front = [0.5, 0.3, 0.7, 0.1, 0.6, 0.4];
        let vein = [0.3; K_MODULES];
        let rep = eng.step(&nut, &tox, &front, &vein, &adj, 0.8, true);
        let born_sum: f64 = rep.born_probs.iter().sum();
        let pol_sum: f64 = rep.policy_probs.iter().sum();
        assert!((born_sum - 1.0).abs() < 1e-10);
        assert!((pol_sum - 1.0).abs() < 1e-10);
        assert!(rep.completeness_error < 1e-10);
        // La política híbrida debe diferir de la distribución Born pura (son epistemológicamente distintas)
        let mut born_act = [
            rep.born_probs[0],
            rep.born_probs[1],
            rep.born_probs[2],
            rep.born_probs[3],
        ];
        let bs: f64 = born_act.iter().sum();
        for v in &mut born_act {
            *v /= bs;
        }
        let l1_diff: f64 = (0..4)
            .map(|i| (born_act[i] - rep.policy_probs[i]).abs())
            .sum();
        assert!(
            l1_diff > 1e-3,
            "born_probs y policy_probs deben ser distintas: l1={l1_diff}"
        );
    }

    #[test]
    fn test_micelio_physarum_aco_ais_dynamics() {
        let mut eng = MicelioHybridEngine::new(0xC102);
        let adj = default_sector_adj();
        let nut = [0.9, 0.2, 0.0, 0.0, 0.0, 0.0];
        let tox = [0.0; K_MODULES];
        let front = [0.2; K_MODULES];
        let vein = [0.3; K_MODULES];

        let mut last_anom_stat = 0.0;
        for _ in 0..15 {
            let r = eng.step(&nut, &tox, &front, &vein, &adj, 0.9, true);
            last_anom_stat = r.anomaly;
            let _ = eng.feedback(1.0, Some(0));
        }
        // Feromonas ACO deben reforzarse en canal 0 y evaporarse en otros
        assert!(eng.aco.pheromone[0] > eng.aco.pheromone[2] * 2.0);
        // Conductancia Physarum debe ser no uniforme
        let c_max = eng
            .physarum
            .conductance
            .iter()
            .flat_map(|r| r.iter().copied())
            .fold(0.0_f64, f64::max);
        assert!((c_max - 1.0).abs() < 1e-9);

        // Cambio abrupto sensorial debe disparar anomalía AIS sobre el promedio de 25 dims
        let nut_shift = [0.0, 0.0, 0.0, 0.0, 0.0, 1.5];
        let tox_shift = [1.4, 1.2, 0.0, 0.0, 0.0, 0.0];
        let front_shift = [0.0, 0.0, 0.0, 0.0, 0.9, 1.2];
        let vein_shift = [0.0, 0.0, 1.1, 0.8, 0.0, 0.0];
        let r_shift = eng.step(
            &nut_shift,
            &tox_shift,
            &front_shift,
            &vein_shift,
            &adj,
            0.25,
            true,
        );
        assert!(
            r_shift.anomaly > last_anom_stat + 0.08,
            "AIS no detectó shift: before={last_anom_stat:.4}, shift={:.4}",
            r_shift.anomaly
        );
    }

    #[test]
    fn test_micelio_feedback_adapts_temperature_and_strategy_changes() {
        let mut eng = MicelioHybridEngine::new(0xC103);
        eng.selection_mode = MicelioSelectionMode::Hybrid;
        let adj = default_sector_adj();
        let nut = [1.2, 0.3, 0.0, 0.0, 0.0, 0.0];
        let tox = [0.0; K_MODULES];
        let front = [0.4; K_MODULES];
        let vein = [0.2; K_MODULES];
        let t0 = eng.temperature;

        for _ in 0..20 {
            let _ = eng.step(&nut, &tox, &front, &vein, &adj, 0.9, true);
            let _ = eng.feedback(0.0, None); // error alto sostenido
        }
        let t_high = eng.temperature;
        assert!(
            t_high > t0 + 0.3,
            "T no subió ante error alto: t0={t0:.3}, t_high={t_high:.3}"
        );
        assert!(eng.metrics.strategy_changes > 0);
        let conf_low = eng.metrics.confidence;

        // Ahora acertar sostenidamente -> T baja y confianza sube
        for _ in 0..35 {
            let r = eng.step(&nut, &tox, &front, &vein, &adj, 0.9, true);
            let _ = eng.feedback(r.expected_reward_selected, None);
        }
        assert!(eng.temperature < t_high - 0.2, "T no bajó al acertar");
        assert!(eng.metrics.confidence > conf_low + 0.2);
    }

    #[test]
    fn test_micelio_checkpoint_v7_bit_exact_and_tamper_rejected() {
        let mut bundle = build_fresh_mind(0xC104);
        let adj = default_sector_adj();
        for t in 0..8 {
            let nut = [(t as f64 * 0.1).sin().abs() + 0.2; K_MODULES];
            let tox = [if t % 3 == 0 { 0.5 } else { 0.0 }; K_MODULES];
            let front = [0.4; K_MODULES];
            let vein = [0.3; K_MODULES];
            let _ = bundle
                .micelio
                .step(&nut, &tox, &front, &vein, &adj, 0.8, false);
            let _ = bundle.micelio.feedback((t % 2) as f64, None);
        }
        let mut st = bundle.mind.export_state(
            bundle.tick_counter,
            bundle.total_sleeps,
            &bundle.core_anchors,
            &bundle.learned_anchors,
            &bundle.hopfield,
            &bundle.residual_head,
            &bundle.residual_head_b,
            &bundle.metacog,
            &bundle.kraus,
            &bundle.micelio,
        );
        assert_eq!(st.version, 8);
        let h_orig = bundle.micelio.sha256_hash();
        let restored =
            LivePersistentMind::restore_from_state(st.clone()).expect("v7 Micelio restore failed");
        assert_eq!(restored.micelio.sha256_hash(), h_orig);
        assert_eq!(restored.micelio.temperature, bundle.micelio.temperature);
        assert_eq!(restored.micelio.aco.pheromone, bundle.micelio.aco.pheromone);

        if let Some(mc) = &mut st.micelio {
            mc.aco.pheromone[0] += 0.123;
        }
        let bad = LivePersistentMind::restore_from_state(st);
        assert!(bad.is_err());
        assert!(bad.unwrap_err().contains("micelio_hybrid"));
    }

    #[test]
    fn test_micelio_retrocompat_v6_checkpoint_loads_cleanly() {
        let bundle = build_fresh_mind(0xC105);
        let mut st = bundle.mind.export_state(
            bundle.tick_counter,
            bundle.total_sleeps,
            &bundle.core_anchors,
            &bundle.learned_anchors,
            &bundle.hopfield,
            &bundle.residual_head,
            &bundle.residual_head_b,
            &bundle.metacog,
            &bundle.kraus,
            &bundle.micelio,
        );
        st.version = 6;
        st.micelio = None;
        st.micelio_sha256 = None;
        let restored = LivePersistentMind::restore_from_state(st)
            .expect("v6 sin micelio debe cargar limpiamente");
        assert!(restored.micelio.verify_invariants().is_ok());
        assert_eq!(restored.micelio.metrics.decisions, 0);
    }

    #[test]
    fn test_micelio_ablation_flags_disable_exact_terms() {
        let adj = default_sector_adj();
        let nut = [0.7, 0.2, 0.0, 0.0, 0.0, 0.0];
        let tox = [0.0, 0.0, 0.3, 0.0, 0.0, 0.0];
        let front = [0.4, 0.5, 0.2, 0.6, 0.3, 0.1];
        let vein = [0.3; K_MODULES];

        let mut e_full = MicelioHybridEngine::new(0xC106);
        let mut e_nofb = MicelioHybridEngine::new(0xC106);
        e_nofb.ablation.use_feedback = false;
        let mut e_noborn = MicelioHybridEngine::new(0xC106);
        e_noborn.ablation.use_born_prior = false;

        let r_full = e_full.step(&nut, &tox, &front, &vein, &adj, 0.85, true);
        let r_noborn = e_noborn.step(&nut, &tox, &front, &vein, &adj, 0.85, true);
        let s_diff: f64 = (0..4)
            .map(|i| (r_full.scores[i] - r_noborn.scores[i]).abs())
            .sum();
        assert!(s_diff > 1e-4, "use_born_prior=false no cambió scores");

        let _ = e_full.feedback(0.0, None);
        let _ = e_nofb.step(&nut, &tox, &front, &vein, &adj, 0.85, true);
        let _ = e_nofb.feedback(0.0, None);
        assert!(e_full.metrics.prediction_error_ema > 0.0);
        assert_eq!(e_nofb.metrics.prediction_error_ema, 0.0);
        assert_eq!(e_nofb.temperature, e_nofb.base_temperature);
    }

    #[test]
    fn test_micelio_meta_champion_beats_verbatim_and_calibrates_shift() {
        let adj = default_sector_adj();
        let mut champ = MicelioHybridEngine::new(0xC200);
        assert_eq!(champ.selection_mode, MicelioSelectionMode::MetaChampion);
        let mut verb = MicelioHybridEngine::new(0xC200);
        verb.selection_mode = MicelioSelectionMode::Hybrid;

        // Entorno donde nutriente aparente está mezclado con toxicidad -> MetaChampion recalibra modelo interno y enfría al acertar
        let nut_clean = [1.2, 0.1, 0.0, 0.0, 0.0, 0.0];
        let tox_none = [0.0; K_MODULES];
        let front = [0.2; K_MODULES];
        let vein = [0.2; K_MODULES];
        for _ in 0..25 {
            let r = champ.step(&nut_clean, &tox_none, &front, &vein, &adj, 0.9, true);
            let _ = verb.step(&nut_clean, &tox_none, &front, &vein, &adj, 0.9, true);
            let rew = if r.action_idx == 0 { 1.0 } else { 0.2 };
            let _ = champ.feedback(rew, None);
            let _ = verb.feedback(rew, None);
        }
        assert!(
            champ.temperature < verb.temperature,
            "MetaChampion debe enfriar al acertar frente a Hybrid verbatim: champ={:.3}, verb={:.3}",
            champ.temperature,
            verb.temperature
        );
        assert!(champ.channel_obs_count[0] >= 10);
        assert!(champ.channel_reward_ema[0] > 0.75);

        // Shift no anunciado con trampa tóxica (detecta y calienta T) + inversión silenciosa de recompensa
        let tox_trap = [1.1, 0.0, 0.0, 0.0, 0.0, 0.0];
        let t_pre = champ.temperature;
        for _ in 0..20 {
            let _ = champ.step(&nut_clean, &tox_trap, &front, &vein, &adj, 0.5, true);
            let _ = champ.feedback(0.0, None);
        }
        assert!(
            champ.temperature > t_pre + 0.12,
            "MetaChampion debe calentar T ante shift: pre={t_pre:.3}, post={:.3}",
            champ.temperature
        );
    }

    #[test]
    fn test_mpo_bridge_v9_checkpoint_roundtrip_and_tamper_rejection() {
        let mut bundle = build_fresh_mind(0xB800);
        let unc = [0.25, 0.30, 0.15, 0.20, 0.22, 0.18];
        for _ in 0..10 {
            let _ = bundle
                .mpo_bridge
                .step_live_cognitive(&unc, 0.65, 0.40, 0.12, 0.18, 0.85, false, 0.25, 0.85);
            let _ = bundle.mpo_bridge.record_feedback(0.85, None);
        }
        let h_before = bundle.mpo_bridge.sha256_hash();
        let st = bundle.mind.export_state_v9(
            10,
            1,
            &bundle.core_anchors,
            &bundle.learned_anchors,
            &bundle.hopfield,
            &bundle.residual_head,
            &bundle.residual_head_b,
            &bundle.metacog,
            &bundle.kraus,
            &bundle.micelio,
            &bundle.mpo_bridge,
        );
        assert_eq!(st.version, 9);
        assert_eq!(st.mpo_sha256.as_deref(), Some(h_before.as_str()));

        let json = serde_json::to_string(&st).unwrap();
        let parsed: PersistedLiveStateV3 = serde_json::from_str(&json).unwrap();
        let restored =
            LivePersistentMind::restore_from_state(parsed).expect("v9 MPO restore must pass");
        assert_eq!(restored.mpo_bridge.sha256_hash(), h_before);
        assert_eq!(restored.mpo_bridge.decisions, 10);
        assert!(restored.mpo_bridge.verify_invariants().is_ok());

        // Manipulación debe rechazarse por SHA-256
        let mut tampered: PersistedLiveStateV3 = serde_json::from_str(&json).unwrap();
        tampered.mpo_bridge.as_mut().unwrap().temperature += 0.25;
        let err = LivePersistentMind::restore_from_state(tampered).unwrap_err();
        assert!(err.contains("mpo_bridge"), "unexpected error: {err}");
    }

    #[test]
    fn test_mpo_bridge_v8_to_v9_backward_compat() {
        let bundle = build_fresh_mind(0xB801);
        let st_v8 = bundle.mind.export_state(
            0,
            0,
            &bundle.core_anchors,
            &bundle.learned_anchors,
            &bundle.hopfield,
            &bundle.residual_head,
            &bundle.residual_head_b,
            &bundle.metacog,
            &bundle.kraus,
            &bundle.micelio,
        );
        assert_eq!(st_v8.version, 8);
        assert!(st_v8.mpo_bridge.is_none());
        let restored = LivePersistentMind::restore_from_state(st_v8)
            .expect("v8 checkpoint sin mpo_bridge debe cargar limpiamente");
        assert_eq!(restored.mpo_bridge.decisions, 0);
        assert!(restored.mpo_bridge.verify_invariants().is_ok());
    }
}
