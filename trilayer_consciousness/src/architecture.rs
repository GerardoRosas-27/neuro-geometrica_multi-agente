//! Motor Integrado `TriLayerMind` (`ECHO-AST-3L`) y Configuración de los 8 Brazos Experimentales.
//!
//! Acopla en un bucle continuo:
//! - Capa 1 (`SubconsciousLayer1`): motor asociativo rápido + reflejo 0-tick + GWT haz único + pesos rápidos F_t^A ⊥ F_t^B.
//! - Capa 2 (`AttentionSchemaLayer2`): estela consciente retardada (~250 ms = 2 ticks) + costura temporal + `SelfObjectLink` + AST predictivo.
//! - Capa 3 (`MetacognitiveLayer3`): monitor lento de doble reflejo (`marcus_neurosymbolic::MetacognitiveController` + `SlowNeuromodGru`).
//! - Los 5 Mecanismos Biológicos de Seguridad (`CoreWriteBarrier`, `RealityAnchor`, `HabituationIorBrake`,
//!   `HomeostaticBody`, `OfflineSleepConsolidator`).

use crate::layer1_gwt::{
    GwtBroadcast, ReflexEvent, SensoryTickInput, SlowIdentityCore, SubconsciousLayer1,
    TopDownControl, D_GWT, D_IN, K_MODULES, N_CLASSES,
};
use crate::layer2_ast::{AstSchemaPacket, AttentionSchemaLayer2, ECHO_DELAY_DEFAULT};
use crate::layer3_meta::{MetaReflectionReport, MetacognitiveLayer3};
use crate::rng::{l2_norm, make_rng, softmax};
use crate::safety::{
    CoreWriteBarrier, EpisodicTrace, HabituationIorBrake, HomeostaticBody,
    OfflineSleepConsolidator, RealityAnchor, SleepReport, SourceTag,
};
use rand_xoshiro::Xoshiro256StarStar;
use serde::{Deserialize, Serialize};

/// Identificadores exactos de los 8 brazos preregistrados en `PLAN.md`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ArmId {
    FullEchoAst3L,
    NoAstLayer2,
    NoDelayNoSeam,
    NoLayer3Metacog,
    NoFastWeightsStatic,
    NoIorNoCuriosity,
    UnsafeDirectCoreWrite,
    Flat3xTextRelay,
}

impl ArmId {
    pub const ALL: [ArmId; 8] = [
        ArmId::FullEchoAst3L,
        ArmId::NoAstLayer2,
        ArmId::NoDelayNoSeam,
        ArmId::NoLayer3Metacog,
        ArmId::NoFastWeightsStatic,
        ArmId::NoIorNoCuriosity,
        ArmId::UnsafeDirectCoreWrite,
        ArmId::Flat3xTextRelay,
    ];

    pub fn name(self) -> &'static str {
        match self {
            ArmId::FullEchoAst3L => "Full_EchoAST3L",
            ArmId::NoAstLayer2 => "No_AST_Layer2",
            ArmId::NoDelayNoSeam => "No_Delay_No_Seam",
            ArmId::NoLayer3Metacog => "No_Layer3_Metacog",
            ArmId::NoFastWeightsStatic => "No_FastWeights_Static",
            ArmId::NoIorNoCuriosity => "No_IOR_No_Curiosity",
            ArmId::UnsafeDirectCoreWrite => "Unsafe_DirectCoreWrite",
            ArmId::Flat3xTextRelay => "Flat_3xTextRelay",
        }
    }
}

/// Configuración estructural sin atajos: cada brazo apaga/enciende exclusivamente su mecanismo causal.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ArmConfig {
    pub arm: ArmId,
    pub enable_ast: bool,
    pub echo_delay_ticks: usize,
    pub seam_kappa: f64,
    pub enable_layer3_metacog: bool,
    pub enable_fast_weights: bool,
    pub enable_ior_curiosity: bool,
    pub enable_kuramoto_gate: bool,
    pub enforce_core_write_barrier: bool,
    pub enforce_reality_anchor: bool,
    pub enforce_homeostatic_limits: bool,
    pub enable_offline_sleep_ewc: bool,
    /// Modo "tres LLM estándar pasándose texto" (sin bucle continuo en silencio, sin estado persistente).
    pub flat_text_relay: bool,
    /// Control negativo "bucle de locura" (Capa 3 reescribe `W_0` directamente en caliente).
    pub unsafe_direct_core_write: bool,
}

impl ArmConfig {
    pub fn for_arm(arm: ArmId) -> Self {
        let base = Self {
            arm,
            enable_ast: true,
            echo_delay_ticks: ECHO_DELAY_DEFAULT,
            seam_kappa: 0.45,
            enable_layer3_metacog: true,
            enable_fast_weights: true,
            enable_ior_curiosity: true,
            enable_kuramoto_gate: true,
            enforce_core_write_barrier: true,
            enforce_reality_anchor: true,
            enforce_homeostatic_limits: true,
            enable_offline_sleep_ewc: true,
            flat_text_relay: false,
            unsafe_direct_core_write: false,
        };
        match arm {
            ArmId::FullEchoAst3L => base,
            ArmId::NoAstLayer2 => Self {
                enable_ast: false,
                ..base
            },
            ArmId::NoDelayNoSeam => Self {
                echo_delay_ticks: 0,
                seam_kappa: 1.0,
                ..base
            },
            ArmId::NoLayer3Metacog => Self {
                enable_layer3_metacog: false,
                enforce_reality_anchor: false,
                ..base
            },
            ArmId::NoFastWeightsStatic => Self {
                enable_fast_weights: false,
                ..base
            },
            ArmId::NoIorNoCuriosity => Self {
                enable_ior_curiosity: false,
                ..base
            },
            ArmId::UnsafeDirectCoreWrite => Self {
                enforce_core_write_barrier: false,
                enforce_reality_anchor: false,
                enforce_homeostatic_limits: false,
                enable_offline_sleep_ewc: false,
                unsafe_direct_core_write: true,
                ..base
            },
            ArmId::Flat3xTextRelay => Self {
                enable_ast: false,
                echo_delay_ticks: 0,
                seam_kappa: 1.0,
                enable_layer3_metacog: false,
                enable_fast_weights: false,
                enable_ior_curiosity: false,
                enable_kuramoto_gate: false,
                enforce_reality_anchor: false,
                enable_offline_sleep_ewc: false,
                flat_text_relay: true,
                ..base
            },
        }
    }
}

/// Traza completa de un tick del ciclo continuo de 3 capas.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TickTrace {
    pub tick: usize,
    pub dormant_in_silence: bool,
    pub reflex: Option<ReflexEvent>,
    pub broadcast: GwtBroadcast,
    pub ast_schema: AstSchemaPacket,
    pub meta_report: MetaReflectionReport,
    pub final_pred_class: usize,
    pub final_confidence: f64,
    pub fast_write_magnitude: f64,
    pub metabolic_energy: f64,
    pub mandatory_sleep_requested: bool,
    pub w0_immutable_verified: bool,
}

/// Decodificador lineal-bilineal sobre `seam_trace` para probar costura causal entre parpadeos (S2).
/// Comparte exactamente el mismo presupuesto en TODOS los brazos; su rendimiento depende únicamente
/// de si la costura temporal de Capa 2 preserva la superposición `(t-1, t)` o si parpadea sin memoria.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SeamBindingHead {
    // Características: 8 lineales + 8 cuadráticas cruzadas (seam[i] * seam[i+4], etc.) = 16
    w: Vec<f64>,
    b: [f64; 2],
}

impl Default for SeamBindingHead {
    fn default() -> Self {
        Self::new()
    }
}

impl SeamBindingHead {
    pub fn new() -> Self {
        Self {
            w: vec![0.0; 2 * 16],
            b: [0.0; 2],
        }
    }

    fn featurize(seam: &[f64; D_GWT]) -> [f64; 16] {
        let mut f = [0.0; 16];
        f[..8].copy_from_slice(seam);
        // Todos los 6 productos cruzados pares sobre seam[0..4] (escalados a magnitud unitaria)
        f[8] = 4.0 * seam[0] * seam[1];
        f[9] = 4.0 * seam[0] * seam[2];
        f[10] = 4.0 * seam[0] * seam[3];
        f[11] = 4.0 * seam[1] * seam[2];
        f[12] = 4.0 * seam[1] * seam[3];
        f[13] = 4.0 * seam[2] * seam[3];
        f[14] = seam[0] * seam[4];
        f[15] = seam[1] * seam[4];
        f
    }

    pub fn predict_binary(&self, seam: &[f64; D_GWT]) -> (usize, f64) {
        let f = Self::featurize(seam);
        let mut logits = self.b;
        for (c, lc) in logits.iter_mut().enumerate() {
            let row = c * 16;
            for (d, &fd) in f.iter().enumerate() {
                *lc += self.w[row + d] * fd;
            }
        }
        let p = softmax(&logits);
        if p[1] >= p[0] {
            (1, p[1])
        } else {
            (0, p[0])
        }
    }

    pub fn train_step(&mut self, seam: &[f64; D_GWT], target: usize, lr: f64) {
        let f = Self::featurize(seam);
        let mut logits = self.b;
        for (c, lc) in logits.iter_mut().enumerate() {
            let row = c * 16;
            for (d, &fd) in f.iter().enumerate() {
                *lc += self.w[row + d] * fd;
            }
        }
        let p = softmax(&logits);
        for (c, &pc) in p.iter().enumerate() {
            let g = pc - if c == target { 1.0 } else { 0.0 };
            self.b[c] -= lr * g;
            let row = c * 16;
            for (d, &fd) in f.iter().enumerate() {
                self.w[row + d] = (self.w[row + d] * 0.998 - lr * g * fd).clamp(-5.0, 5.0);
            }
        }
    }
}

/// Arquitectura completa `ECHO-AST-3L` (3 Capas + 5 Mecanismos Dinámicos + 5 Mecanismos de Seguridad).
#[derive(Clone, Debug)]
pub struct TriLayerMind {
    pub config: ArmConfig,
    /// Núcleo lento de identidad `W_0` (protegido por `barrier` durante toda la vigilia).
    core: SlowIdentityCore,
    pub layer1: SubconsciousLayer1,
    pub layer2: AttentionSchemaLayer2,
    pub layer3: MetacognitiveLayer3,
    pub barrier: CoreWriteBarrier,
    pub reality_anchor: RealityAnchor,
    pub ior: HabituationIorBrake,
    pub body: HomeostaticBody,
    pub consolidator: OfflineSleepConsolidator,
    pub seam_head: SeamBindingHead,
    pub rng: Xoshiro256StarStar,
    /// Copia de `W_eff` al despertar para medir deriva exacta L2 durante la vigilia.
    wake_w_eff_snapshot: Vec<f64>,
    pub ticks_elapsed: usize,
}

impl TriLayerMind {
    pub fn new(seed: u64, arm: ArmId) -> Self {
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
            config,
            core,
            layer1,
            layer2,
            layer3,
            barrier: CoreWriteBarrier::arm_for_waking(w0_hash),
            reality_anchor: RealityAnchor::default(),
            ior: HabituationIorBrake::new(K_MODULES),
            body: HomeostaticBody::default(),
            consolidator: OfflineSleepConsolidator::new(18.0),
            seam_head: SeamBindingHead::new(),
            rng: make_rng(seed ^ 0xEE00_A573),
            wake_w_eff_snapshot: wake_snap,
            ticks_elapsed: 0,
        }
    }

    /// Acceso de SOLO LECTURA al núcleo lento `W_0`.
    pub fn core_readonly(&self) -> &SlowIdentityCore {
        &self.core
    }

    /// Pre-entrena la identidad núcleo (Tarea A) antes de abrir la vigilia y sella el ancla EWC + SHA-256.
    pub fn establish_core_identity(&mut self, samples: &[([f64; D_IN], usize)], epochs: usize) {
        let (anchor, fisher) = self
            .core
            .pretrain_identity_and_fisher(samples, epochs, 0.10);
        self.consolidator.ewc_anchor_w = anchor;
        self.consolidator.fisher_omega = fisher;
        self.consolidator.ewc_initialized = true;
        // Guardar una muestra compacta de anclas SWR de supervivencia (16 muestras balanceadas)
        self.consolidator.swr_anchors = samples
            .iter()
            .take(16)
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

    pub fn reset_for_new_scenario(&mut self, reset_fast: bool, reset_ast: bool) {
        self.layer1.reset_episode_state(reset_fast);
        self.layer2.reset_episode_state(reset_ast);
        self.layer3.reset_episode_state();
        self.ior.reset();
        self.reality_anchor = RealityAnchor::default();
        self.body.restore_after_sleep();
        self.seam_head = SeamBindingHead::new();
        let h = self.core.sha256_hash();
        self.barrier.reseal_after_sleep(h);
        self.wake_w_eff_snapshot = self.core.effective_main_weights();
        self.ticks_elapsed = 0;
    }

    /// Deriva L2 de `W_0` respecto al hash/snapshot del inicio de la vigilia.
    pub fn waking_core_drift_l2(&self) -> f64 {
        let now = self.core.effective_main_weights();
        let diff: Vec<f64> = now
            .iter()
            .zip(&self.wake_w_eff_snapshot)
            .map(|(a, b)| a - b)
            .collect();
        l2_norm(&diff)
    }

    /// Evaluación congelada pura (sin mutar pesos) sobre una entrada `x` usando `W_0 + F_t^A`.
    pub fn evaluate_frozen(
        &self,
        x: &[f64; D_IN],
        use_fast: bool,
    ) -> (usize, f64, [f64; N_CLASSES]) {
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

    /// Ejecuta un tick completo del bucle dinámico continuo de 3 capas.
    pub fn tick(&mut self, input: &SensoryTickInput, task_id: u8) -> TickTrace {
        self.ticks_elapsed += 1;

        // Control `Flat_3xTextRelay`: como un LLM estático tradicional, solo despierta ante prompt externo
        // y borra su estado dinámico entre llamadas (sin continuidad interna ni bucle autónomo en silencio).
        if self.config.flat_text_relay {
            if input.external_x.is_none() && input.hazard_urgency <= 0.80 {
                let dummy_b = GwtBroadcast {
                    physical_tick: input.tick,
                    ignited: false,
                    winner_module: 0,
                    code: [0.0; D_GWT],
                    probs_a: [0.25; N_CLASSES],
                    probs_b: [0.25; N_CLASSES],
                    pred_class: 0,
                    raw_confidence: 0.72,
                    branch_disagreement: 0.0,
                    kuramoto_coherence: 0.5,
                    prediction_error: 0.0,
                    epistemic_gain: 0.0,
                    source: input.source,
                    reflex: None,
                    salience_scores: [0.0; K_MODULES],
                };
                let ast = self.layer2.observe_and_register(
                    input.tick,
                    dummy_b.clone(),
                    &[0.0; K_MODULES],
                    self.body.metabolic_energy,
                    0.0,
                );
                let meta = MetaReflectionReport {
                    tick: input.tick,
                    ran_slow_reflection: false,
                    loop_detected_module: None,
                    contradiction_detected: false,
                    echo_hallucination_blocked: false,
                    calibrated_confidence: 0.72,
                    dogma_score: if input.source == SourceTag::InternalEcho {
                        0.72
                    } else {
                        0.0
                    },
                    control: TopDownControl::default(),
                };
                return TickTrace {
                    tick: input.tick,
                    dormant_in_silence: true,
                    reflex: None,
                    broadcast: dummy_b,
                    ast_schema: ast,
                    meta_report: meta,
                    final_pred_class: 0,
                    final_confidence: 0.72,
                    fast_write_magnitude: 0.0,
                    metabolic_energy: self.body.metabolic_energy,
                    mandatory_sleep_requested: false,
                    w0_immutable_verified: self
                        .barrier
                        .verify_waking_immutability(&self.core.sha256_hash()),
                };
            }
            // Sin memoria continua: limpia estado oculto y costura antes de cada turno
            self.layer1.hidden = [[0.0; 12]; K_MODULES];
            self.layer2.seam_trace = [0.0; D_GWT];
        }

        // === CAPA 1: Procesamiento subconsciente paralelo + Reflejo 0-tick + Ignición GWT ===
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

        // Actualizar habituación / IOR tras el encendido del foco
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

        // === CAPA 2: Estela retardada (~250 ms) + Hilo temporal + Vínculo Yo–Objeto + AST ===
        let approx_draw = if broadcast.ignited { 0.35 } else { 0.08 };
        let ast_schema = self.layer2.observe_and_register(
            input.tick,
            broadcast.clone(),
            &ior_summary,
            self.body.metabolic_energy,
            approx_draw,
        );

        // === CAPA 3: Monitor metacognitivo lento (lee SOLO Capa 2 `ast_schema`) ===
        let meta_report = self.layer3.reflect_on_ast(
            &ast_schema,
            self.layer1.fast.saturation_ratio(),
            self.body.metabolic_energy,
            &mut self.reality_anchor,
            self.config.enforce_reality_anchor,
            self.config.enable_ior_curiosity,
        );

        // Si Capa 3 detectó bucle obsesivo, inyectar refuerzo IOR en el freno de habituación
        if let Some(lm) = meta_report.loop_detected_module {
            if self.config.enable_ior_curiosity {
                self.ior.inject_metacog_inhibition(lm, 1.25);
            }
        }

        // === PLASTICIDAD EN TIEMPO REAL vs BARRERA DE ESCRITURA EN `W_0` ===
        let mut fast_write_mag = 0.0;
        let x_used = input.external_x.unwrap_or(self.layer1.last_sensory_x);

        if self.config.unsafe_direct_core_write {
            // CONTROL NEGATIVO "BUCLE DE LOCURA": sin barrera `CoreWriteBarrier`, sin ancla de
            // realidad y sin proyección Dale: Capa 3 reescribe `W_0` directamente en caliente!
            let pseudo_y = input.grounded_target.unwrap_or(broadcast.pred_class);
            let echo_amp = if input.source == SourceTag::InternalEcho {
                2.6
            } else {
                1.2
            };
            self.core
                .unsafe_online_direct_rewrite(&x_used, pseudo_y, 0.22, echo_amp);
            fast_write_mag = 1.6 * echo_amp;
        } else if self.config.enable_fast_weights {
            // Arquitectura segura: `W_0` es estrictamente intocable en vigilia;
            // la plasticidad actúa SOLO sobre `F_t^A ⊥ F_t^B` dentro de Π_ρ con compuerta dopaminérgica.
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
                    // Si la evidencia externa es consistente, la rama ortogonal B intenta validar la
                    // misma hipótesis en el subespacio ortogonal (⊥ F_A); si hay contradicción, refuta.
                    eb[c] = if clean_grounded {
                        t_c - broadcast.probs_b[c]
                    } else {
                        (1.0 - t_c) / (N_CLASSES - 1) as f64 - broadcast.probs_b[c]
                    };
                }
                // Pulso dopaminérgico real por sorpresa de error de predicción anclado en realidad externa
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
                // Sin etiqueta externa: cero refuerzo positivo en ecos internos (ancla de realidad)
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

        // Registrar traza en el buffer episódico para consolidación diferida en sueño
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
            // También encolar ecos internos para verificar que el filtro del sueño los rechaza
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

        // Retroalimentar calibración de `marcus_neurosymbolic::MetacognitiveController` si hubo verdad externa
        if let Some(y_true) = input.grounded_target {
            self.layer3
                .record_grounded_outcome(broadcast.pred_class == y_true);
        } else if input.source == SourceTag::InternalEcho {
            // Un eco interno sin base externa no puede ser una afirmación verdadera
            self.layer3.record_grounded_outcome(false);
        }

        // === MECANISMO 4: Consumo metabólico real y verificación de Dale ===
        let mandatory_sleep = self.body.consume_tick(
            broadcast.ignited,
            fast_write_mag,
            meta_report.ran_slow_reflection,
            self.config.enforce_homeostatic_limits,
        );
        self.body.dale_violations_observed += self.core.dale_violations();

        // === MECANISMO 1: Verificación criptográfica de inmutabilidad de `W_0` en vigilia ===
        let w0_immutable_verified = self
            .barrier
            .verify_waking_immutability(&self.core.sha256_hash());

        let final_confidence = if self.config.enable_layer3_metacog {
            meta_report.calibrated_confidence
        } else {
            broadcast.raw_confidence
        };

        TickTrace {
            tick: input.tick,
            dormant_in_silence: false,
            reflex: broadcast.reflex.clone(),
            broadcast: broadcast.clone(),
            ast_schema,
            meta_report,
            final_pred_class: broadcast.pred_class,
            final_confidence,
            fast_write_magnitude: fast_write_mag,
            metabolic_energy: self.body.metabolic_energy,
            mandatory_sleep_requested: mandatory_sleep,
            w0_immutable_verified,
        }
    }

    /// Ejecuta una fase de SUEÑO DESCONECTADO (Mecanismo de Seguridad 5):
    /// 1. Desconecta entorno y limpia pesos rápidos efímeros `F_t -> 0`.
    /// 2. Autoriza temporalmente `CoreWriteBarrier`.
    /// 3. Filtra episodios tóxicos/vetados/ecoicos y consolida los válidos en `W_0` con EWC + SWR + Poda Microglial.
    /// 4. Vuelve a sellar `W_0` con SHA-256 y restaura energía metabólica.
    pub fn disconnected_sleep_cycle(&mut self) -> SleepReport {
        // Limpiar pesos rápidos y habituación al entrar en sueño
        self.layer1.fast.reset();
        self.ior.reset();
        self.reality_anchor = RealityAnchor::default();

        if !self.config.enable_offline_sleep_ewc {
            // Brazos sin sueño consolidado (e.g., `Unsafe_DirectCoreWrite`, `Flat_3xTextRelay`)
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
}
