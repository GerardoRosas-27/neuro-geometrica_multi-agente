//! Puente Rust persistente v3 (`trilayer_live`) para la Red Viva `ECHO-AST-3L-LIVE v3`.
//!
//! Reutiliza directamente todos los componentes congelados de `trilayer_consciousness` y
//! `marcus_neurosymbolic` SIN modificar ni un solo byte de `trilayer_consciousness/`,
//! `marcus_neurosymbolic/` ni `aura-engine/crates/`.
//!
//! Correcciones críticas v3 (auditoría de ingeniería):
//!   1. **Restauración BIT-A-BIT EXACTA del estado completo Rust (`LivePersistentMind`):**
//!      Serializa y restaura directamente (sin reconstruir desde semilla ni re-ejecutar sueño)
//!      el núcleo lento `SlowIdentityCore` (`w_e`, `w_i`, `bias`, `proj_e`, `proj_i`, `proj_b`),
//!      el consolidador `OfflineSleepConsolidator` (`ewc_anchor_w`, `fisher_omega`, `swr_anchors`,
//!      `buffer`), Capa 1 (`SubconsciousLayer1`, pesos rápidos `F_t^A ⊥ F_t^B`), Capa 2
//!      (`AttentionSchemaLayer2`), Capa 3 (`MetacognitiveLayer3` + calibración bit-exacta de
//!      `marcus_meta`), `CoreWriteBarrier`, `RealityAnchor`, `HabituationIorBrake`,
//!      `HomeostaticBody` (`metabolic_energy`), `SeamBindingHead`, `ticks_elapsed`, `tick_counter`,
//!      PRNG `Xoshiro256StarStar` y el banco asociativo `HopfieldCorticalBank`.
//!   2. **Sellado SHA-256 completo (64 caracteres hexadecimales = 256 bits)** para `W_0`,
//!      `ewc_anchor_w` y `fisher_omega`, rechazando checkpoints alterados o corruptos.
//!   3. **Comandos RPC de auditoría (`eval_frozen`, `export_diagnostics`)** para verificar desde
//!      pruebas externas continuidad exacta tras reinicio, no olvido y ablaciones causales.

use marcus_neurosymbolic::free_energy::{
    MetacognitiveController, PrecisionProfile, StructuredSurprise, VariationalBelief,
    VariationalFreeEnergyResult,
};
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

pub const HOPFIELD_DIM: usize = 64;
pub const HOPFIELD_MAX_PROTOS: usize = 2048;
pub const CORE_SWR_COUNT: usize = 32;
pub const MAX_LLM_SWR_ANCHORS: usize = 224;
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
    vec: Vec<f64>, // normalizado L2, len = HOPFIELD_DIM
    strength: f64,
    #[serde(default)]
    target_class: Option<usize>,
}

/// Memoria Asociativa Hopfield Moderna Continua (Ramsauer et al. / MARCUS-FEP) en Rust puro.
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
        let mut out = vec![0.0; HOPFIELD_DIM];
        let lim = v.len().min(HOPFIELD_DIM);
        out[..lim].copy_from_slice(&v[..lim]);
        let norm: f64 = out.iter().map(|x| x * x).sum::<f64>().sqrt();
        if norm > 1e-10 {
            for x in &mut out {
                *x /= norm;
            }
        }
        out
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

    /// Lectura de clase por atención softmax Hopfield moderna dispersa (top-K=12, Ramsauer et al., 64D × 2,048).
    /// Evita que la cola de hasta 2,048 prototipos lejanos ahogue al atractor ganador en textos reales.
    /// Retorna `(clase_pred, max_similitud, distribucion_4_clases)`.
    fn classify_attention(&self, raw_q: &[f64]) -> (usize, f64, [f64; N_CLASSES]) {
        let mut labeled: Vec<(usize, f64)> = {
            let q = Self::normalize(raw_q);
            self.prototypes
                .iter()
                .filter_map(|p| {
                    p.target_class.map(|c| {
                        let dot: f64 = q.iter().zip(&p.vec).map(|(a, b)| a * b).sum();
                        (c % N_CLASSES, dot)
                    })
                })
                .collect()
        };
        if labeled.is_empty() {
            return (0, 0.0, [1.0 / N_CLASSES as f64; N_CLASSES]);
        }
        labeled.sort_by(|a, b| b.1.total_cmp(&a.1));
        let top_k = labeled.len().min(12);
        let max_sim = labeled[0].1;
        let beta_cls = (self.beta * 3.0).max(24.0);
        let mut class_weights = [0.0; N_CLASSES];
        let mut denom = 0.0;
        for &(c, s) in &labeled[..top_k] {
            let w = ((s - max_sim) * beta_cls).clamp(-60.0, 0.0).exp();
            class_weights[c] += w;
            denom += w;
        }
        let denom = denom.max(1e-15);
        for w in &mut class_weights {
            *w /= denom;
        }
        let mut best_c = 0usize;
        let mut best_p = -1.0;
        for (c, &p) in class_weights.iter().enumerate() {
            if p > best_p {
                best_p = p;
                best_c = c;
            }
        }
        (best_c, max_sim.clamp(-1.0, 1.0), class_weights)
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

    fn export_state(
        &self,
        tick_counter: usize,
        total_sleeps: usize,
        core_anchors: &[AnchorRecord],
        learned_llm_anchors: &[AnchorRecord],
        hopfield: &HopfieldCorticalBank,
    ) -> PersistedLiveStateV3 {
        let w0_sha256 = self.core.sha256_hash();
        let ewc_anchor_sha256 = sha256_f64_slice(&self.consolidator.ewc_anchor_w);
        let fisher_omega_sha256 = sha256_f64_slice(&self.consolidator.fisher_omega);
        PersistedLiveStateV3 {
            version: 3,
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
        }
    }

    /// Restaura BIT-A-BIT TODO el estado persistido verificando integridad criptográfica
    /// SHA-256 completa (64 hex) de `W_0`, `ewc_anchor_w`, `fisher_omega` y Ley de Dale == 0.
    fn restore_from_state(mut saved: PersistedLiveStateV3) -> Result<BuiltMindBundle, String> {
        if saved.version != 3 {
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

        // Retrocompatibilidad v3.0/v3.1 -> v3.2: sincronizar `target_class` y `hop_vec` entre
        // prototipos Hopfield 64D y anclas aprendidas sin alterar ningún peso ni hash de `W_0`.
        for p in &mut saved.hopfield.prototypes {
            if p.target_class.is_none() {
                if let Some(a) = saved.learned_llm_anchors.iter().find(|a| a.label == p.id) {
                    p.target_class = Some(a.target % N_CLASSES);
                }
            }
        }
        for a in &mut saved.learned_llm_anchors {
            if a.hop_vec.is_none() {
                if let Some(p) = saved.hopfield.prototypes.iter().find(|p| p.id == a.label) {
                    a.hop_vec = Some(p.vec.clone());
                }
            }
        }

        // Reconstruir Capa 3 restaurando pesos GRU, ventanas, contadores y calibración exacta de marcus_meta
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

/// Lectura cortical de doble vía (estabilidad–plasticidad, cero fuga de etiquetas):
/// - Vía lenta `W_0` (`4×16`): identidad núcleo + generalización lineal compacta.
/// - Vía cortical `HopfieldCorticalBank` (`64D × 2,048`): atención softmax sobre prototipos
///   semánticos consolidados en sueño (consulta estricta por vector 64D, nunca por ID).
///
/// Una compuerta sigmoide de familiaridad `alpha(max_sim)` fusiona ambas distribuciones.
fn eval_dual_pathway_single(
    mind: &LivePersistentMind,
    hopfield: &HopfieldCorticalBank,
    x: &[f64; D_IN],
    hop_q: Option<&[f64]>,
    use_fast: bool,
) -> (usize, f64, [f64; N_CLASSES], f64, f64) {
    let (w0_pred, w0_conf, p_w0) = mind.evaluate_frozen(x, use_fast);
    let Some(hq) = hop_q else {
        return (w0_pred, w0_conf, p_w0, 0.0, 0.0);
    };
    if !hopfield.prototypes.iter().any(|p| p.target_class.is_some()) {
        return (w0_pred, w0_conf, p_w0, 0.0, 0.0);
    }
    let (_, max_sim, p_hop) = hopfield.classify_attention(hq);
    let alpha = 1.0 / (1.0 + (-12.0 * (max_sim - 0.55)).exp());
    let mut p_dual = [0.0; N_CLASSES];
    let mut best_c = 0usize;
    let mut best_p = -1.0;
    for c in 0..N_CLASSES {
        p_dual[c] = (1.0 - alpha) * p_w0[c] + alpha * p_hop[c];
        if p_dual[c] > best_p {
            best_p = p_dual[c];
            best_c = c;
        }
    }
    (best_c, best_p, p_dual, alpha, max_sim)
}

fn eval_dual_pathway_anchors(
    mind: &LivePersistentMind,
    hopfield: &HopfieldCorticalBank,
    anchors: &[AnchorRecord],
) -> f64 {
    if anchors.is_empty() {
        return 1.0;
    }
    let mut ok = 0usize;
    for a in anchors {
        let (pred, _, _, _, _) =
            eval_dual_pathway_single(mind, hopfield, &a.x, a.hop_vec.as_deref(), false);
        if pred == a.target {
            ok += 1;
        }
    }
    ok as f64 / anchors.len() as f64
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
        return learned_anchors.iter().take(64).map(to_trace).collect();
    }

    // Muestrear hasta 64 anclas aprendidas recientes estratificadas por las 4 clases (16 por clase)
    let per_class_cap = 16usize;
    let mut by_class: [Vec<&AnchorRecord>; N_CLASSES] = Default::default();
    for a in learned_anchors.iter().rev() {
        let c = a.target % N_CLASSES;
        if by_class[c].len() < per_class_cap {
            by_class[c].push(a);
        }
    }
    let mut learned_balanced: Vec<&AnchorRecord> = Vec::with_capacity(64);
    for round in 0..per_class_cap {
        for class_vec in &by_class {
            if let Some(&item) = class_vec.get(round) {
                learned_balanced.push(item);
            }
        }
    }

    // Intercalar 1:1 (exactamente 50% núcleo / 50% aprendido; mínimo 64 pasos de núcleo = 2x las 32 anclas)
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
                        .map_err(|e| format!("parse v3 error: {e}"))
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
        mut tick_counter,
        mut total_sleeps,
        restored_from_checkpoint,
        restore_error,
    } = build_mind(seed, resume_path.as_deref());

    let stdin = io::stdin();
    let mut stdout = io::stdout();

    let boot_msg = serde_json::json!({
        "event": "ready_v3",
        "seed": seed,
        "restored_from_checkpoint": restored_from_checkpoint,
        "restore_error": restore_error,
        "tick_counter": tick_counter,
        "ticks_elapsed": mind.ticks_elapsed,
        "metabolic_energy": mind.body.metabolic_energy,
        "w0_sha256": mind.core_readonly().sha256_hash(),
        "ewc_anchor_sha256": sha256_f64_slice(&mind.consolidator.ewc_anchor_w),
        "fisher_omega_sha256": sha256_f64_slice(&mind.consolidator.fisher_omega),
        "dale_violations": mind.core_readonly().dale_violations(),
        "core_anchors": core_anchors.len(),
        "learned_llm_anchors": learned_anchors.len(),
        "hopfield_prototypes": hopfield.prototypes.len(),
        "hopfield_recall_acc": hopfield.audit_recall(),
        "hopfield_class_retention_acc": hopfield.audit_class_retention(),
        "total_sleeps": total_sleeps,
        "loops_broken_total": mind.layer3.loops_broken,
        "core_retention_acc": eval_anchors(&mind, &core_anchors, false),
        "learned_retention_acc": eval_anchors(&mind, &learned_anchors, false),
        "dual_pathway_text_retention_acc": eval_dual_pathway_anchors(&mind, &hopfield, &learned_anchors),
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

                let (hop_hit, hop_sim, hop_energy, hop_novelty) = if let Some(hq) = hopfield_query {
                    hopfield.query(&hq)
                } else {
                    (None, 0.0, 0.0, 1.0)
                };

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
                    "raw_confidence": tr.broadcast.raw_confidence,
                    "calibrated_confidence": tr.final_confidence,
                    "branch_disagreement": tr.broadcast.branch_disagreement,
                    "kuramoto_coherence": tr.broadcast.kuramoto_coherence,
                    "reflex_triggered": tr.reflex.is_some(),
                    "link": tr.ast_schema.link,
                    "seam_continuity": tr.ast_schema.seam_continuity,
                    "ast_predicted_next_focus": tr.ast_schema.predicted_next_focus,
                    "ast_prev_correct": tr.ast_schema.prev_focus_prediction_correct,
                    "ast_self_surprise": tr.ast_schema.ast_self_surprise,
                    "metacog_veto": tr.meta_report.control.metacog_veto,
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
                    "dale_violations": mind.core_readonly().dale_violations(),
                    "buffer_pending": mind.consolidator.buffer.len(),
                    "hopfield_hit": hop_hit,
                    "hopfield_sim": hop_sim,
                    "hopfield_energy": hop_energy,
                    "hopfield_novelty": hop_novelty,
                    "hopfield_prototypes": hopfield.prototypes.len(),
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
                        if a.hop_vec.is_none() {
                            if let Some(p) = hopfield.prototypes.iter().find(|p| p.id == a.label) {
                                a.hop_vec = Some(p.vec.clone());
                            }
                        } else if let Some(p) =
                            hopfield.prototypes.iter_mut().find(|p| p.id == a.label)
                        {
                            if p.target_class.is_none() {
                                p.target_class = Some(a.target % N_CLASSES);
                            }
                        }
                        if learned_anchors.len() >= MAX_LLM_SWR_ANCHORS {
                            let rm_idx = learned_anchors.len() / 2;
                            learned_anchors.remove(rm_idx);
                        }
                        learned_anchors.push(a);
                    }
                }
                // Balanceo estricto 50% núcleo / 50% aprendido e intercalado 1:1 antes de consolidar
                mind.consolidator.ewc_mu = mind.consolidator.ewc_mu.max(24.0);
                mind.consolidator.swr_anchors =
                    rebuild_balanced_swr_replay(&core_anchors, &learned_anchors);

                let rep = mind.disconnected_sleep_cycle();
                total_sleeps += 1;

                let core_ret = eval_anchors(&mind, &core_anchors, false);
                let llm_ret = eval_anchors(&mind, &learned_anchors, false);
                let hop_recall = hopfield.audit_recall();
                let hop_class_ret = hopfield.audit_class_retention();
                let dual_ret = eval_dual_pathway_anchors(&mind, &hopfield, &learned_anchors);

                serde_json::json!({
                    "ok": true,
                    "sleep_id": total_sleeps,
                    "episodes_reviewed": rep.episodes_reviewed,
                    "episodes_accepted": rep.episodes_accepted,
                    "episodes_rejected_toxic": rep.episodes_rejected_toxic,
                    "ewc_penalty_mean": rep.ewc_penalty_mean,
                    "pruned_synapses": rep.pruned_synapses,
                    "total_synapses": rep.total_synapses,
                    "pruned_pct": rep.pruned_pct,
                    "dale_violations": rep.dale_violations,
                    "w0_sha256_after": rep.w0_sha256_after,
                    "ewc_anchor_sha256": sha256_f64_slice(&mind.consolidator.ewc_anchor_w),
                    "fisher_omega_sha256": sha256_f64_slice(&mind.consolidator.fisher_omega),
                    "metabolic_energy": mind.body.metabolic_energy,
                    "core_retention_acc": core_ret,
                    "learned_llm_retention_acc": llm_ret,
                    "dual_pathway_text_retention_acc": dual_ret,
                    "swr_reservoir_size": mind.consolidator.swr_anchors.len(),
                    "learned_anchors_count": learned_anchors.len(),
                    "hopfield_new_added": hop_new_added,
                    "hopfield_prototypes": hopfield.prototypes.len(),
                    "hopfield_recall_acc": hop_recall,
                    "hopfield_class_retention_acc": hop_class_ret,
                    "loops_broken_total": mind.layer3.loops_broken,
                })
            }
            Request::EvalFrozen { x, use_fast, hop_q } => {
                let uf = use_fast.unwrap_or(false);
                let (pred_class, confidence, probs) = mind.evaluate_frozen(&x, uf);
                let (dual_pred, dual_conf, dual_probs, dual_alpha, hop_max_sim) =
                    eval_dual_pathway_single(&mind, &hopfield, &x, hop_q.as_deref(), uf);
                serde_json::json!({
                    "ok": true,
                    "pred_class": pred_class,
                    "confidence": confidence,
                    "probs": probs,
                    "dual_pred_class": dual_pred,
                    "dual_confidence": dual_conf,
                    "dual_probs": dual_probs,
                    "dual_alpha": dual_alpha,
                    "hopfield_max_sim": hop_max_sim,
                })
            }
            Request::EvalRetention => {
                serde_json::json!({
                    "ok": true,
                    "core_retention_acc": eval_anchors(&mind, &core_anchors, false),
                    "learned_llm_retention_acc": eval_anchors(&mind, &learned_anchors, false),
                    "dual_pathway_text_retention_acc": eval_dual_pathway_anchors(&mind, &hopfield, &learned_anchors),
                    "learned_anchors_count": learned_anchors.len(),
                    "hopfield_prototypes": hopfield.prototypes.len(),
                    "hopfield_recall_acc": hopfield.audit_recall(),
                    "hopfield_class_retention_acc": hopfield.audit_class_retention(),
                    "w0_sha256": mind.core_readonly().sha256_hash(),
                    "dale_violations": mind.core_readonly().dale_violations(),
                })
            }
            Request::ExportDiagnostics => {
                let calib = mind.layer3.marcus_meta.calibration_stats();
                serde_json::json!({
                    "ok": true,
                    "seed": mind.seed,
                    "tick_counter": tick_counter,
                    "ticks_elapsed": mind.ticks_elapsed,
                    "total_sleeps": total_sleeps,
                    "w0_sha256": mind.core_readonly().sha256_hash(),
                    "ewc_anchor_sha256": sha256_f64_slice(&mind.consolidator.ewc_anchor_w),
                    "fisher_omega_sha256": sha256_f64_slice(&mind.consolidator.fisher_omega),
                    "metabolic_energy": mind.body.metabolic_energy,
                    "fast_norm_a": mind.layer1.fast.frob_norm_a(),
                    "abs_cos_ab": mind.layer1.fast.abs_cosine_ab(),
                    "loops_broken": mind.layer3.loops_broken,
                    "contradictions_flagged": mind.layer3.contradictions_flagged,
                    "echo_vetoes": mind.layer3.echo_vetoes,
                    "buffer_pending": mind.consolidator.buffer.len(),
                    "swr_reservoir_size": mind.consolidator.swr_anchors.len(),
                    "hopfield_prototypes": hopfield.prototypes.len(),
                    "dale_violations": mind.core_readonly().dale_violations(),
                    "marcus_calib_log_len": mind.marcus_calib_log.len(),
                    "marcus_brier": calib.brier_score,
                    "marcus_ema_calib_err": calib.ema_calibration_error,
                })
            }
            Request::Save { path } => {
                let state = mind.export_state(
                    tick_counter,
                    total_sleeps,
                    &core_anchors,
                    &learned_anchors,
                    &hopfield,
                );
                match atomic_write_json(&path, &state) {
                    Ok(()) => serde_json::json!({
                        "ok": true,
                        "saved_path": path,
                        "version": state.version,
                        "w0_sha256": state.w0_sha256,
                        "ewc_anchor_sha256": state.ewc_anchor_sha256,
                        "fisher_omega_sha256": state.fisher_omega_sha256,
                        "tick_counter": state.tick_counter,
                    }),
                    Err(e) => serde_json::json!({"ok": false, "error": format!("{e}")}),
                }
            }
            Request::Status => {
                serde_json::json!({
                    "ok": true,
                    "ticks": tick_counter,
                    "ticks_elapsed": mind.ticks_elapsed,
                    "total_sleeps": total_sleeps,
                    "metabolic_energy": mind.body.metabolic_energy,
                    "w0_sha256": mind.core_readonly().sha256_hash(),
                    "ewc_anchor_sha256": sha256_f64_slice(&mind.consolidator.ewc_anchor_w),
                    "fisher_omega_sha256": sha256_f64_slice(&mind.consolidator.fisher_omega),
                    "dale_violations": mind.core_readonly().dale_violations(),
                    "loops_broken": mind.layer3.loops_broken,
                    "contradictions_flagged": mind.layer3.contradictions_flagged,
                    "echo_vetoes": mind.layer3.echo_vetoes,
                    "core_retention_acc": eval_anchors(&mind, &core_anchors, false),
                    "learned_llm_retention_acc": eval_anchors(&mind, &learned_anchors, false),
                    "dual_pathway_text_retention_acc": eval_dual_pathway_anchors(&mind, &hopfield, &learned_anchors),
                    "hopfield_prototypes": hopfield.prototypes.len(),
                    "hopfield_recall_acc": hopfield.audit_recall(),
                    "hopfield_class_retention_acc": hopfield.audit_class_retention(),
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

        // Guardar estado completo v3 a disco
        let tmp_path = std::env::temp_dir().join("trilayer_live_test_v3_restore.json");
        let tmp_str = tmp_path.to_string_lossy().to_string();
        let state = bundle.mind.export_state(
            bundle.tick_counter,
            bundle.total_sleeps,
            &bundle.core_anchors,
            &bundle.learned_anchors,
            &bundle.hopfield,
        );
        atomic_write_json(&tmp_str, &state).expect("save v3 failed");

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
        );
        // Alterar un solo peso sin actualizar el hash SHA-256
        state.core.w_e[0] += 0.01;
        let res = LivePersistentMind::restore_from_state(state);
        assert!(res.is_err());
        assert!(res.unwrap_err().contains("SHA-256"));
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
            // Inyectar 18 episodios 16D de alta entropía por ciclo de vigilia (540 total -> llena MAX_LLM_SWR_ANCHORS=224!)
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
        let dual_text_ret =
            eval_dual_pathway_anchors(&bundle.mind, &bundle.hopfield, &bundle.learned_anchors);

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
            "Dual-pathway text retention insuficiente: {dual_text_ret:.4}"
        );

        // Validar retrocompatibilidad v3.1 -> v3.2: quitar `target_class` y `hop_vec` antes de restaurar
        let mut legacy_state = bundle.mind.export_state(
            bundle.tick_counter,
            30,
            &bundle.core_anchors,
            &bundle.learned_anchors,
            &bundle.hopfield,
        );
        for p in &mut legacy_state.hopfield.prototypes {
            p.target_class = None;
        }
        for a in &mut legacy_state.learned_llm_anchors {
            a.hop_vec = None;
        }
        let restored = LivePersistentMind::restore_from_state(legacy_state)
            .expect("legacy backfill restore failed");
        let restored_dual = eval_dual_pathway_anchors(
            &restored.mind,
            &restored.hopfield,
            &restored.learned_anchors,
        );
        assert!(
            restored_dual >= 0.95,
            "Backfill v3.1->v3.2 falló: dual={restored_dual:.4}"
        );
    }
}
