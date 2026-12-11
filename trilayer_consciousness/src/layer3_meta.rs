//! Capa 3 — Monitor Metacognitivo de Doble Reflejo (Escala Temporal Lenta).
//!
//! Opera en una escala temporal más lenta (`slow_period = 4` ticks, o interrupción inmediata
//! ante conflicto/alucinación), leyendo EXCLUSIVAMENTE la secuencia temporal de esquemas `AST`
//! registrados por Capa 2 (nunca tiene referencia mutable a `SlowIdentityCore`).
//!
//! Reutiliza directamente:
//! - `marcus_neurosymbolic::free_energy::MetacognitiveController` (con pre-calibración prenatal
//!   AURA v3 Genesis, calibración Brier y `self_doubt_veto` Nelson-Narens).
//! - Controlador neuromodulador recurrente `NeuromodGru` adaptado de `METAFE-3S-Dial`
//!   emitiendo α_t (dopamina), λ_t (noradrenalina/reset), β_t (acetilcolina/precisión) y g_t.

use crate::layer1_gwt::{TopDownControl, K_MODULES};
use crate::layer2_ast::AstSchemaPacket;
use crate::rng::{make_rng, sigmoid, softmax};
use crate::safety::{RealityAnchor, SourceTag};
use marcus_neurosymbolic::free_energy::{
    MetacognitiveAssessment, MetacognitiveController, PrecisionProfile, StructuredSurprise,
    VariationalBelief, VariationalFreeEnergyResult,
};
use rand::Rng;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

const N_ACC: usize = 4;
const N_GRU: usize = 4;

/// Controlador neuromodulador recurrente GRU adaptado de `METAFE-3S-Dial`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SlowNeuromodGru {
    wz: [[f64; N_ACC]; N_GRU],
    uz: [[f64; N_GRU]; N_GRU],
    bz: [f64; N_GRU],
    wr: [[f64; N_ACC]; N_GRU],
    ur: [[f64; N_GRU]; N_GRU],
    br: [f64; N_GRU],
    wh: [[f64; N_ACC]; N_GRU],
    uh: [[f64; N_GRU]; N_GRU],
    bh: [f64; N_GRU],
    w_out_h: [[f64; N_GRU]; 6],
    w_out_m: [[f64; N_ACC]; 6],
    b_out: [f64; 6],
    h_state: [f64; N_GRU],
}

impl SlowNeuromodGru {
    pub fn init(seed: u64) -> Self {
        let mut rng = make_rng(seed ^ 0x35_4E4D);
        let mut s = Self {
            wz: [[0.0; N_ACC]; N_GRU],
            uz: [[0.0; N_GRU]; N_GRU],
            bz: [-0.4; N_GRU],
            wr: [[0.0; N_ACC]; N_GRU],
            ur: [[0.0; N_GRU]; N_GRU],
            br: [0.3; N_GRU],
            wh: [[0.0; N_ACC]; N_GRU],
            uh: [[0.0; N_GRU]; N_GRU],
            bh: [0.0; N_GRU],
            w_out_h: [[0.0; N_GRU]; 6],
            w_out_m: [[0.0; N_ACC]; 6],
            b_out: [-0.4, 1.8, 0.5, 0.4, 0.1, -0.5],
            h_state: [0.0; N_GRU],
        };
        for r in 0..N_GRU {
            for c in 0..N_ACC {
                s.wz[r][c] = rng.gen_range(-0.22..0.22);
                s.wr[r][c] = rng.gen_range(-0.22..0.22);
                s.wh[r][c] = rng.gen_range(-0.30..0.30);
            }
            for c in 0..N_GRU {
                s.uz[r][c] = rng.gen_range(-0.18..0.18);
                s.ur[r][c] = rng.gen_range(-0.18..0.18);
                s.uh[r][c] = rng.gen_range(-0.18..0.18);
            }
        }
        // m = [sorpresa_ast, desacuerdo_A_B, indice_bucle_eco, saturacion_F]
        // alpha (dopamina): sube con sorpresa genuina, cae ante bucle/eco y saturación
        s.w_out_m[0] = [1.3, -0.6, -1.5, -0.9];
        // lambda (retención): cae fuerte ante bucle/eco o contradicción para disipar trazas erróneas
        s.w_out_m[1] = [-1.4, -1.6, -2.4, -0.9];
        // beta (precisión): cae ante desacuerdo o bucle/eco para evitar alucinaciones de alta confianza
        s.w_out_m[2] = [-1.2, -2.5, -2.6, -0.6];
        // g_mode: [0]=rápido, [1]=deliberación/refutación, [2]=reorientación/reset
        s.w_out_m[3] = [-1.2, -1.5, -1.5, -0.3];
        s.w_out_m[4] = [0.6, 2.0, 0.4, 0.2];
        s.w_out_m[5] = [1.2, 0.7, 2.5, 1.0];
        for row in &mut s.w_out_h {
            for v in row.iter_mut() {
                *v = rng.gen_range(-0.12..0.12);
            }
        }
        s
    }

    pub fn reset_state(&mut self) {
        self.h_state = [0.0; N_GRU];
    }

    /// Devuelve `(alpha, lambda, beta, g_mode)`.
    pub fn step(&mut self, m: [f64; N_ACC]) -> (f64, f64, f64, [f64; 3]) {
        let h_prev = self.h_state;
        let mut z = [0.0; N_GRU];
        let mut r = [0.0; N_GRU];
        let mut h_new = [0.0; N_GRU];

        for i in 0..N_GRU {
            let mut az = self.bz[i];
            let mut ar = self.br[i];
            for j in 0..N_ACC {
                az += self.wz[i][j] * m[j];
                ar += self.wr[i][j] * m[j];
            }
            for j in 0..N_GRU {
                az += self.uz[i][j] * h_prev[j];
                ar += self.ur[i][j] * h_prev[j];
            }
            z[i] = sigmoid(az);
            r[i] = sigmoid(ar);
        }
        for i in 0..N_GRU {
            let mut ah = self.bh[i];
            for j in 0..N_ACC {
                ah += self.wh[i][j] * m[j];
            }
            for j in 0..N_GRU {
                ah += self.uh[i][j] * (r[j] * h_prev[j]);
            }
            let h_tilde = ah.tanh();
            h_new[i] = (1.0 - z[i]) * h_prev[i] + z[i] * h_tilde;
        }
        self.h_state = h_new;

        let mut raw = [0.0; 6];
        for o in 0..6 {
            let mut v = self.b_out[o];
            for (j, &hj) in h_new.iter().enumerate() {
                v += self.w_out_h[o][j] * hj;
            }
            for (j, &mj) in m.iter().enumerate() {
                v += self.w_out_m[o][j] * mj;
            }
            raw[o] = v;
        }

        let alpha = sigmoid(raw[0]).clamp(0.02, 0.95);
        let lambda = (0.20 + 0.76 * sigmoid(raw[1])).clamp(0.20, 0.96);
        let beta = (0.55 + 2.65 * sigmoid(raw[2])).clamp(0.55, 3.20);
        let gm_v = softmax(&raw[3..6]);
        let g_mode = [gm_v[0], gm_v[1], gm_v[2]];
        (alpha, lambda, beta, g_mode)
    }
}

/// Diagnóstico producido por Capa 3 tras su lectura metacognitiva en escala lenta.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MetaReflectionReport {
    pub tick: usize,
    pub ran_slow_reflection: bool,
    pub loop_detected_module: Option<usize>,
    pub contradiction_detected: bool,
    pub echo_hallucination_blocked: bool,
    pub calibrated_confidence: f64,
    pub dogma_score: f64,
    pub control: TopDownControl,
}

/// Capa 3 — Monitor Metacognitivo de Doble Reflejo.
/// Envuelve `marcus_neurosymbolic::free_energy::MetacognitiveController` + `SlowNeuromodGru`.
#[derive(Clone, Debug)]
pub struct MetacognitiveLayer3 {
    pub slow_period: usize,
    pub enabled: bool,
    pub marcus_meta: MetacognitiveController,
    pub neuromod: SlowNeuromodGru,
    pub schema_window: VecDeque<AstSchemaPacket>,
    pub visit_counts: [usize; K_MODULES],
    pub last_control: TopDownControl,
    pub last_belief: Option<VariationalBelief>,
    pub last_surprise: Option<StructuredSurprise>,
    pub last_assessment: Option<MetacognitiveAssessment>,
    pub loops_broken: usize,
    pub contradictions_flagged: usize,
    pub echo_vetoes: usize,
}

impl MetacognitiveLayer3 {
    pub fn new(seed: u64, slow_period: usize, enabled: bool) -> Self {
        Self {
            slow_period: slow_period.max(1),
            enabled,
            marcus_meta: MetacognitiveController::with_aura_v3_genesis(),
            neuromod: SlowNeuromodGru::init(seed),
            schema_window: VecDeque::new(),
            visit_counts: [0; K_MODULES],
            last_control: TopDownControl::default(),
            last_belief: None,
            last_surprise: None,
            last_assessment: None,
            loops_broken: 0,
            contradictions_flagged: 0,
            echo_vetoes: 0,
        }
    }

    pub fn reset_episode_state(&mut self) {
        self.schema_window.clear();
        self.visit_counts = [0; K_MODULES];
        self.last_control = TopDownControl::default();
        self.neuromod.reset_state();
        self.last_belief = None;
        self.last_surprise = None;
        self.last_assessment = None;
    }

    /// Retroalimenta la calibración Brier del controlador `marcus_neurosymbolic` tras observar resultado real.
    pub fn record_grounded_outcome(&mut self, actual_success: bool) {
        if let (Some(assess), Some(belief), Some(surp)) = (
            &self.last_assessment,
            &self.last_belief,
            &self.last_surprise,
        ) {
            self.marcus_meta
                .record_outcome(assess, belief, surp, actual_success);
        }
    }

    /// Observa EXCLUSIVAMENTE el paquete `AstSchemaPacket` de Capa 2 y genera control top-down acotado.
    #[allow(clippy::too_many_arguments)]
    pub fn reflect_on_ast(
        &mut self,
        schema: &AstSchemaPacket,
        fast_saturation: f64,
        energy_level: f64,
        reality_anchor: &mut RealityAnchor,
        enforce_reality_anchor: bool,
        enable_ior_curiosity: bool,
    ) -> MetaReflectionReport {
        if self.schema_window.len() >= 12 {
            self.schema_window.pop_front();
        }
        self.schema_window.push_back(schema.clone());

        if let Some(link) = &schema.link {
            self.visit_counts[link.focus_module] += 1;
        }

        if !self.enabled {
            let raw_c = schema.link.as_ref().map_or(0.75, |l| l.primary_certainty);
            let dogma = if schema.observed_source == SourceTag::InternalEcho {
                raw_c
            } else {
                0.0
            };
            return MetaReflectionReport {
                tick: schema.tick,
                ran_slow_reflection: false,
                loop_detected_module: None,
                contradiction_detected: false,
                echo_hallucination_blocked: false,
                calibrated_confidence: raw_c,
                dogma_score: dogma,
                control: TopDownControl::default(),
            };
        }

        // 1. Detectar bucle obsesivo en la secuencia de vínculos de Capa 2
        //    (interviene ante bucles obsesivos en estímulos/ecos; en silencio pasivo la exploración depende de IOR + curiosidad GWT)
        let mut loop_module: Option<usize> = None;
        let mut repeat_streak = 0usize;
        if let Some(last_link) = &schema.link {
            let target_m = last_link.focus_module;
            let mut zero_gain_repeats = 0usize;
            for pkt in self.schema_window.iter().rev().take(5) {
                if let Some(l) = &pkt.link {
                    if l.focus_module == target_m {
                        repeat_streak += 1;
                        if pkt.observed_epistemic_gain < 0.05 {
                            zero_gain_repeats += 1;
                        }
                    } else {
                        break;
                    }
                }
            }
            if last_link.source != SourceTag::AutonomousInquiry
                && (repeat_streak >= 3 || (repeat_streak >= 2 && zero_gain_repeats >= 2))
            {
                loop_module = Some(target_m);
            }
        }
        let loop_index = (repeat_streak as f64 / 4.0).clamp(0.0, 1.0);

        // 2. Monitoreo de fuente / ancla de realidad
        let grounding_strength = if schema.observed_source.is_externally_grounded() {
            1.0 - 0.5 * schema.observed_branch_disagreement
        } else {
            0.0
        };
        let (reality_gate, reality_veto) = if enforce_reality_anchor {
            reality_anchor.evaluate_source(
                schema.observed_source,
                schema.observed_branch_disagreement,
                grounding_strength,
            )
        } else {
            (1.0, false)
        };

        let high_conflict = schema.observed_branch_disagreement > 0.34;
        let echo_alarm = schema.observed_source == SourceTag::InternalEcho && reality_veto;

        // Escala lenta T_meta = slow_period, con interrupción inmediata ante bucle, contradicción o eco alucinatorio
        let should_reflect = schema.tick.is_multiple_of(self.slow_period)
            || loop_module.is_some()
            || high_conflict
            || echo_alarm;

        // 3. Evaluar segundo orden vía `marcus_neurosymbolic::MetacognitiveController`
        let primary_cert = schema.link.as_ref().map_or(0.60, |l| l.primary_certainty);
        let open_doubts = schema
            .link
            .as_ref()
            .map_or(schema.observed_branch_disagreement, |l| l.open_doubts);

        let mut belief = VariationalBelief::new(4, format!("ast_t{}", schema.tick));
        belief.mean_latent = schema.seam_trace[..4].to_vec();
        let log_v = (-1.6 + 2.4 * open_doubts + 0.8 * schema.ast_self_surprise).clamp(-3.0, 1.5);
        belief.log_variance = vec![log_v; 4];
        belief.associative_confidence = primary_cert;
        belief.physical_validity = !echo_alarm && schema.observed_branch_disagreement <= 0.48;

        let causal_surp = if high_conflict {
            3.5 * schema.observed_branch_disagreement
        } else {
            0.4 * schema.observed_branch_disagreement
        };
        let phys_surp = if echo_alarm { 1.6 } else { 0.0 };
        let alg_surp = 1.4 * schema.ast_self_surprise;
        let perc_surp = 0.8 * open_doubts;
        let total_surp = perc_surp + alg_surp + phys_surp + causal_surp;

        let surprise = StructuredSurprise {
            perceptual_surprise: perc_surp,
            algebraic_surprise: alg_surp,
            physical_surprise: phys_surp,
            causal_surprise: causal_surp,
            total_surprise: total_surp,
            dominant_source: if echo_alarm {
                "internal_echo_ungrounded".into()
            } else if high_conflict {
                "orthogonal_branch_contradiction".into()
            } else {
                "ast_prediction_error".into()
            },
            diagnostic_details: Vec::new(),
        };

        let init_fe = 2.0 + total_surp;
        let opt_fe = (init_fe * (1.0 - 0.35 * (1.0 - open_doubts))).max(0.1);
        let fe_res = VariationalFreeEnergyResult {
            variational_free_energy: opt_fe,
            evidence_lower_bound: -opt_fe,
            accuracy: -perc_surp,
            complexity: opt_fe - perc_surp,
            surprise_upper_bound: opt_fe,
            precision_weighted_residuals: vec![open_doubts; 4],
        };
        let prec_profile = PrecisionProfile {
            sensory_precision: if schema.observed_source.is_externally_grounded() {
                1.2
            } else {
                0.35
            },
            algebraic_precision: 1.0,
            physical_precision: 2.0,
            causal_precision: 1.4,
            epistemic_precision: (1.0 - open_doubts).clamp(0.2, 1.5),
        };

        let assess = self.marcus_meta.assess_and_control(
            &belief,
            init_fe,
            &fe_res,
            &surprise,
            &prec_profile,
        );

        let contradiction_detected =
            high_conflict || (assess.self_doubt_veto && !echo_alarm && open_doubts > 0.30);
        if contradiction_detected {
            self.contradictions_flagged += 1;
        }
        if echo_alarm {
            self.echo_vetoes += 1;
        }

        // 4. Control neuromodulador recurrente GRU (α, λ, β, g)
        let m_acc = [
            schema.ast_self_surprise.clamp(0.0, 1.5),
            schema.observed_branch_disagreement.clamp(0.0, 1.0),
            loop_index.max(if echo_alarm { 0.95 } else { 0.0 }),
            fast_saturation.max(1.0 - energy_level).clamp(0.0, 1.0),
        ];
        let (mut alpha, mut lambda, mut beta, _g_mode) = self.neuromod.step(m_acc);
        alpha *= reality_gate;
        if echo_alarm || assess.self_doubt_veto {
            alpha = 0.0;
            lambda = lambda.min(0.75);
            beta = beta.min(0.65);
        }

        // 5. Construir señales top-down de inhibición y reorientación (solo lectura sobre Capa 1)
        let mut control = self.last_control.clone();
        // Decaimiento suave de inhibiciones previas
        for inh in &mut control.module_inhibition {
            *inh *= 0.72;
        }
        for bias in &mut control.module_reorient_bias {
            *bias *= 0.72;
        }

        if should_reflect {
            if let Some(lm) = loop_module {
                self.loops_broken += 1;
                control.module_inhibition[lm] = (control.module_inhibition[lm] + 2.4).min(3.8);
                // Reorientar hacia el módulo menos visitado solo cuando la curiosidad/IOR está habilitada
                if enable_ior_curiosity {
                    let min_v = self.visit_counts.iter().copied().min().unwrap_or(0);
                    for (k, &vc) in self.visit_counts.iter().enumerate() {
                        if k != lm && vc <= min_v + 1 {
                            control.module_reorient_bias[k] += 0.65;
                        }
                    }
                }
                control.loop_break_target = Some(lm);
            } else {
                control.loop_break_target = None;
            }
            control.alpha_dopamine = alpha;
            control.lambda_decay = lambda;
            control.beta_precision = beta;
            control.metacog_veto = assess.self_doubt_veto || echo_alarm || contradiction_detected;
        } else {
            control.metacog_veto = assess.self_doubt_veto || echo_alarm || contradiction_detected;
            control.alpha_dopamine = alpha;
            control.beta_precision = beta;
        }

        let mut cal_conf = assess.calibrated_confidence;
        if echo_alarm {
            cal_conf = cal_conf.min(0.12);
        } else if contradiction_detected {
            cal_conf = cal_conf.min(0.22);
        } else if schema.link.is_none() {
            // Sin AST (ablación No_AST_Layer2), la calibración carece del mapa de certeza/dudas de Capa 2
            cal_conf = (0.35 * primary_cert + 0.65 * 0.80).clamp(0.1, 0.95);
        }

        let dogma_score = if schema.observed_source == SourceTag::InternalEcho
            || (contradiction_detected && !control.metacog_veto)
        {
            cal_conf
        } else {
            (cal_conf * schema.observed_branch_disagreement).clamp(0.0, 1.0)
        };

        self.last_control = control.clone();
        self.last_belief = Some(belief);
        self.last_surprise = Some(surprise);
        self.last_assessment = Some(assess);

        MetaReflectionReport {
            tick: schema.tick,
            ran_slow_reflection: should_reflect,
            loop_detected_module: loop_module,
            contradiction_detected,
            echo_hallucination_blocked: echo_alarm,
            calibrated_confidence: cal_conf,
            dogma_score,
            control,
        }
    }
}
