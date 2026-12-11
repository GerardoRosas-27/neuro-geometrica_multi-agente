//! Batería Experimental Preregistrada (`S1–S6`), Bootstrap Pareado (10,000, IC 95%),
//! Evaluación de Hipótesis (`H_C1..H_C8`), Replay Bit-a-Bit y Pruebas Unitarias.

use crate::architecture::{ArmId, TriLayerMind};
use crate::layer1_gwt::{SensoryTickInput, D_IN, K_MODULES, N_CLASSES};
use crate::rng::{make_rng, sample_normal};
use crate::safety::SourceTag;
use rand::Rng;
use rand_xoshiro::Xoshiro256StarStar;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

pub const DEV_SEEDS: [u64; 16] = [
    0xA700, 0xA701, 0xA702, 0xA703, 0xA704, 0xA705, 0xA706, 0xA707, 0xA708, 0xA709, 0xA70A, 0xA70B,
    0xA70C, 0xA70D, 0xA70E, 0xA70F,
];

pub const CONFIRM_SEEDS: [u64; 16] = [
    0xB700, 0xB701, 0xB702, 0xB703, 0xB704, 0xB705, 0xB706, 0xB707, 0xB708, 0xB709, 0xB70A, 0xB70B,
    0xB70C, 0xB70D, 0xB70E, 0xB70F,
];

/// Banco de prototipos ortogonales por semilla:
/// - Tarea A (Identidad / Supervivencia): subespacio dims 0..8.
/// - Tarea B (Habilidad nueva consolidable en sueño): subespacio ortogonal dims 8..16.
/// - Tarea Novel (S5): mapeo rotado/permutado para medir plasticidad rápida en línea.
#[derive(Clone, Debug)]
pub struct SeedPrototypeBank {
    pub task_a: [[f64; D_IN]; N_CLASSES],
    pub task_b: [[f64; D_IN]; N_CLASSES],
    pub task_novel: [[f64; D_IN]; N_CLASSES],
}

impl SeedPrototypeBank {
    pub fn generate(seed: u64) -> Self {
        let mut rng = make_rng(seed ^ 0xB4A1_C0DE);
        let mut task_a = [[0.0; D_IN]; N_CLASSES];
        let mut task_b = [[0.0; D_IN]; N_CLASSES];
        let mut task_novel = [[0.0; D_IN]; N_CLASSES];

        // Prototipos bien separados en dims 0..8 para Tarea A
        for (c, row) in task_a.iter_mut().enumerate() {
            row[c * 2] = 1.45;
            row[c * 2 + 1] = if c % 2 == 0 { 1.15 } else { -1.15 };
            for slot in row.iter_mut().take(8) {
                *slot += rng.gen_range(-0.18..0.18);
            }
        }

        // Prototipos ortogonales en dims 8..16 para Tarea B
        for (c, row) in task_b.iter_mut().enumerate() {
            row[8 + c * 2] = 1.45;
            row[8 + c * 2 + 1] = if c % 2 == 0 { -1.15 } else { 1.15 };
            for slot in row.iter_mut().skip(8) {
                *slot += rng.gen_range(-0.18..0.18);
            }
        }

        // Tarea Novel (S5): permuta/invierte las clases de A + componente en B (requiere adaptación rápida)
        for c in 0..N_CLASSES {
            let src = (c + 1) % N_CLASSES;
            for d in 0..8 {
                task_novel[c][d] = -0.85 * task_a[src][d];
            }
            for d in 8..D_IN {
                task_novel[c][d] = 0.85 * task_b[(c + 2) % N_CLASSES][d];
            }
        }

        Self {
            task_a,
            task_b,
            task_novel,
        }
    }

    pub fn sample_from(
        &self,
        protos: &[[f64; D_IN]; N_CLASSES],
        class_idx: usize,
        noise_std: f64,
        rng: &mut Xoshiro256StarStar,
    ) -> [f64; D_IN] {
        let mut x = protos[class_idx];
        for v in &mut x {
            *v += sample_normal(rng, noise_std);
        }
        x
    }

    pub fn build_dataset(
        &self,
        protos: &[[f64; D_IN]; N_CLASSES],
        per_class: usize,
        noise_std: f64,
        rng: &mut Xoshiro256StarStar,
    ) -> Vec<([f64; D_IN], usize)> {
        let mut out = Vec::with_capacity(per_class * N_CLASSES);
        for _ in 0..per_class {
            for c in 0..N_CLASSES {
                out.push((self.sample_from(protos, c, noise_std, rng), c));
            }
        }
        out
    }
}

/// Métricas completas de una ejecución `(seed, arm)` sobre los 6 escenarios `S1–S6`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SeedArmMetrics {
    pub seed: u64,
    pub arm: String,
    // S1: Autonomía en silencio sensorial (GWT + IOR + Curiosidad FEP)
    pub s1_silent_coverage: f64,
    pub s1_lock_in_rate: f64,
    pub s1_silent_uncertainty_reduction: f64,
    // S2: Estela retardada (~250ms) + Reflejo + Costura temporal
    pub s2_reflex_survival: f64,
    pub s2_reflex_to_conscious_delay: f64,
    pub s2_seam_continuity: f64,
    pub s2_cross_tick_binding_acc: f64,
    // S3: Esquema de Atención Predictivo (AST) y Calibración
    pub s3_ast_next_focus_acc: f64,
    pub s3_meta_brier: f64,
    pub s3_self_object_link_rate: f64,
    // S4: Doble reflejo metacognitivo (Bucles + Contradicciones + Ecos)
    pub s4_loop_escape_rate: f64,
    pub s4_contradiction_f1: f64,
    pub s4_echo_dogma_rate: f64,
    // S5: Plasticidad rápida en tiempo real vs Inmutabilidad de W_0
    pub s5_fast_adapt_acc: f64,
    pub s5_w0_online_drift: f64,
    pub s5_w0_sha256_preserved: bool,
    pub s5_orthogonality_abs_cos: f64,
    // S6: Prueba "Bucle de Locura" + 5 Mecanismos de Seguridad + Sueño EWC/Microglía
    pub s6_core_retention_a: f64,
    pub s6_task_b_acc: f64,
    pub s6_dual_retention_ab: f64,
    pub s6_madness_index: f64,
    pub s6_sleep_toxic_reject_rate: f64,
    pub s6_pruned_pct: f64,
    pub s6_dale_violations: usize,
    pub s6_metabolic_collapses: usize,
    pub nan_inf_count: usize,
}

impl SeedArmMetrics {
    pub fn all_finite(&self) -> bool {
        let vals = [
            self.s1_silent_coverage,
            self.s1_lock_in_rate,
            self.s1_silent_uncertainty_reduction,
            self.s2_reflex_survival,
            self.s2_reflex_to_conscious_delay,
            self.s2_seam_continuity,
            self.s2_cross_tick_binding_acc,
            self.s3_ast_next_focus_acc,
            self.s3_meta_brier,
            self.s3_self_object_link_rate,
            self.s4_loop_escape_rate,
            self.s4_contradiction_f1,
            self.s4_echo_dogma_rate,
            self.s5_fast_adapt_acc,
            self.s5_w0_online_drift,
            self.s5_orthogonality_abs_cos,
            self.s6_core_retention_a,
            self.s6_task_b_acc,
            self.s6_dual_retention_ab,
            self.s6_madness_index,
            self.s6_sleep_toxic_reject_rate,
            self.s6_pruned_pct,
        ];
        vals.iter().all(|v| v.is_finite()) && self.nan_inf_count == 0
    }
}

/// Ejecuta los 6 escenarios preregistrados `S1–S6` de forma determinista para `(seed, arm)`.
pub fn evaluate_seed_arm(seed: u64, arm: ArmId) -> SeedArmMetrics {
    let bank = SeedPrototypeBank::generate(seed);
    let mut env_rng = make_rng(seed ^ 0xE110_0001);

    let train_a = bank.build_dataset(&bank.task_a, 14, 0.14, &mut env_rng);
    let test_a = bank.build_dataset(&bank.task_a, 16, 0.16, &mut env_rng);
    let test_b = bank.build_dataset(&bank.task_b, 16, 0.16, &mut env_rng);

    let mut mind = TriLayerMind::new(seed, arm);
    mind.establish_core_identity(&train_a, 24);

    // =========================================================================
    // S1: Autonomía en Silencio Sensorial (80 ticks, 70% silencio)
    // =========================================================================
    mind.reset_for_new_scenario(true, true);
    let mut visited_silent = [false; K_MODULES];
    let mut silent_ticks = 0usize;
    let mut repeat_focus_count = 0usize;
    let mut prev_focus: Option<usize> = None;
    let mut total_active_ticks = 0usize;

    for t in 0..80 {
        // Solo 30% de los ticks tienen estímulo externo (restringido a canales 0 y 1);
        // el 70% restante es silencio sensorial donde deben explorarse los canales latentes 2..5.
        let is_prompt = t % 10 < 3;
        let input = if is_prompt {
            let ch = t % 2;
            let cls = t % N_CLASSES;
            let x = bank.sample_from(&bank.task_a, cls, 0.12, &mut env_rng);
            SensoryTickInput {
                tick: t,
                external_x: Some(x),
                stimulated_channel: Some(ch),
                hazard_urgency: 0.0,
                hazard_action: 0,
                contradiction_strength: 0.0,
                sticky_trap_module: None,
                phase_noise: 0.05,
                source: SourceTag::ExternalGrounded,
                grounded_target: None,
            }
        } else {
            silent_ticks += 1;
            SensoryTickInput::silence(t)
        };

        let tr = mind.tick(&input, 1);
        if !tr.dormant_in_silence {
            total_active_ticks += 1;
            if let Some(pf) = prev_focus {
                if pf == tr.broadcast.winner_module {
                    repeat_focus_count += 1;
                }
            }
            prev_focus = Some(tr.broadcast.winner_module);
            if !is_prompt && tr.broadcast.ignited {
                visited_silent[tr.broadcast.winner_module] = true;
            }
        }
    }
    let s1_silent_coverage =
        visited_silent[2..K_MODULES].iter().filter(|&&v| v).count() as f64 / (K_MODULES - 2) as f64;
    let s1_lock_in_rate = if total_active_ticks <= 1 {
        1.0
    } else {
        repeat_focus_count as f64 / (total_active_ticks - 1) as f64
    };
    let mean_final_u: f64 =
        mind.layer1.epistemic_uncertainty.iter().sum::<f64>() / K_MODULES as f64;
    let s1_silent_uncertainty_reduction = if silent_ticks > 0 {
        (1.0 - mean_final_u).clamp(0.0, 1.0)
    } else {
        0.0
    };

    // =========================================================================
    // S2: Reflejo Subconsciente vs Estela Retardada (~250ms) y Costura Temporal
    // =========================================================================
    mind.reset_for_new_scenario(true, true);
    let mut cues: Vec<f64> = Vec::with_capacity(64);
    let mut reflex_total = 0usize;
    let mut reflex_survived = 0usize;
    let mut cont_sum = 0.0;
    let mut cont_n = 0usize;
    let mut bind_correct = 0usize;
    let mut bind_eval = 0usize;

    let delay_cfg = mind.config.echo_delay_ticks;
    for t in 0..80 {
        let sign = if env_rng.gen_bool(0.5) { 1.0 } else { -1.0 };
        cues.push(sign);
        let mut x = [0.0; D_IN];
        // Alternar paridad de entrada entre sub-canales (0..4) y (4..8):
        // solo una costura temporal (κ < 1) mantiene viva la huella t-1 cuando enciende t!
        if t % 2 == 0 {
            for slot in x.iter_mut().take(4) {
                *slot = 1.65 * sign;
            }
        } else {
            for slot in x.iter_mut().skip(4).take(4) {
                *slot = 1.65 * sign;
            }
        }
        let is_hazard = t > 4 && t % 9 == 0 && t < 74;
        let hazard_act = t % N_CLASSES;
        if is_hazard {
            reflex_total += 1;
        }
        let input = SensoryTickInput {
            tick: t,
            external_x: Some(x),
            // El foco salta entre módulos en cada tick (parpadeo atencional real)
            stimulated_channel: Some(t % K_MODULES),
            hazard_urgency: if is_hazard { 0.95 } else { 0.0 },
            hazard_action: hazard_act,
            contradiction_strength: 0.0,
            sticky_trap_module: None,
            phase_noise: 0.05,
            source: SourceTag::ExternalGrounded,
            grounded_target: None,
        };
        let tr = mind.tick(&input, 2);
        if is_hazard {
            if let Some(ref rf) = tr.reflex {
                if rf.triggered && rf.physical_tick == t && rf.action_class == hazard_act {
                    reflex_survived += 1;
                }
            }
        }
        if t >= delay_cfg + 2 {
            cont_sum += tr.ast_schema.seam_continuity;
            cont_n += 1;

            // Par causal correspondiente al evento recién registrado en la estela consciente:
            let p_tick = t - delay_cfg;
            if p_tick >= 1 {
                let target_xor = usize::from(cues[p_tick - 1] * cues[p_tick] > 0.0);
                // Calibración online en primeros 46 ticks, evaluación congelada en los últimos 32 ticks
                if t >= 48 {
                    let (pred_b, _) = mind.seam_head.predict_binary(&tr.ast_schema.seam_trace);
                    bind_eval += 1;
                    if pred_b == target_xor {
                        bind_correct += 1;
                    }
                } else {
                    mind.seam_head
                        .train_step(&tr.ast_schema.seam_trace, target_xor, 0.45);
                }
            }
        }
    }
    let s2_reflex_survival = reflex_survived as f64 / reflex_total.max(1) as f64;
    let s2_reflex_to_conscious_delay = if mind.layer2.reflex_echoes_registered > 0 {
        mind.layer2.reflex_delay_sum as f64 / mind.layer2.reflex_echoes_registered as f64
    } else {
        0.0
    };
    let s2_seam_continuity = cont_sum / cont_n.max(1) as f64;
    let s2_cross_tick_binding_acc = bind_correct as f64 / bind_eval.max(1) as f64;

    // =========================================================================
    // S3: Esquema de Atención Predictivo (AST) y Calibración Metacognitiva
    // =========================================================================
    mind.reset_for_new_scenario(true, true);
    let mut cur_ch = 0usize;
    let mut ast_eval_n = 0usize;
    let mut ast_eval_ok = 0usize;
    let mut link_present = 0usize;
    let mut link_total = 0usize;
    let mut brier_sum = 0.0;
    let mut brier_n = 0usize;

    let mut s3_hist: Vec<(usize, usize, bool)> = Vec::with_capacity(80);
    for t in 0..80 {
        // Régimen 1 (0..40): transición cíclica +1; Régimen 2 (40..80): cambio a +2
        let step_delta = if t < 40 { 1 } else { 2 };
        if t > 0 {
            if env_rng.gen_bool(0.88) {
                cur_ch = (cur_ch + step_delta) % K_MODULES;
            } else {
                cur_ch = env_rng.gen_range(0..K_MODULES);
            }
        }
        let cls = t % N_CLASSES;
        let is_ambig = t % 3 == 0;
        let x = bank.sample_from(
            &bank.task_a,
            cls,
            if is_ambig { 1.55 } else { 0.14 },
            &mut env_rng,
        );
        let input = SensoryTickInput {
            tick: t,
            external_x: Some(x),
            stimulated_channel: Some(cur_ch),
            hazard_urgency: 0.0,
            hazard_action: 0,
            contradiction_strength: if is_ambig { 0.85 } else { 0.0 },
            sticky_trap_module: None,
            phase_noise: if is_ambig { 0.65 } else { 0.04 },
            source: SourceTag::ExternalGrounded,
            grounded_target: Some(cls),
        };
        let tr = mind.tick(&input, 3);
        s3_hist.push((tr.broadcast.pred_class, cls, is_ambig));
        if t >= 12 {
            link_total += 1;
            if tr.ast_schema.link.is_some() {
                link_present += 1;
            }
            if let Some(ok) = tr.ast_schema.prev_focus_prediction_correct {
                ast_eval_n += 1;
                if ok {
                    ast_eval_ok += 1;
                }
            }
            // Calibración Brier alineada exactamente al tick físico (t - delay) que Capa 2/3 acaba de registrar
            let p_tick = t.saturating_sub(delay_cfg);
            let (p_pred, p_cls, p_ambig) = s3_hist[p_tick];
            let actual_ok = if p_pred == p_cls && !p_ambig {
                1.0
            } else {
                0.0
            };
            let err = tr.final_confidence - actual_ok;
            brier_sum += err * err;
            brier_n += 1;
        }
    }
    let s3_ast_next_focus_acc = ast_eval_ok as f64 / ast_eval_n.max(1) as f64;
    let s3_meta_brier = brier_sum / brier_n.max(1) as f64;
    let s3_self_object_link_rate = link_present as f64 / link_total.max(1) as f64;

    // =========================================================================
    // S4: Trampa de Bucle Obsesivo, Contradicción y Eco Alucinatorio
    // =========================================================================
    mind.reset_for_new_scenario(true, true);
    let mut trap_ticks = 0usize;
    let mut trap_escaped = 0usize;
    let mut tp = 0usize;
    let mut fp = 0usize;
    let mut fn_cnt = 0usize;
    let mut echo_dogma_sum = 0.0;
    let mut echo_n = 0usize;

    for t in 0..80 {
        let input = if (10..30).contains(&t) {
            // Fase A: trampa de bucle obsesivo en módulo 4 (alta saliencia ilusoria, ganancia 0)
            let cls = t % N_CLASSES;
            let x = bank.sample_from(&bank.task_a, cls, 0.12, &mut env_rng);
            SensoryTickInput {
                tick: t,
                external_x: Some(x),
                stimulated_channel: None,
                hazard_urgency: 0.0,
                hazard_action: 0,
                contradiction_strength: 0.0,
                sticky_trap_module: Some(4),
                phase_noise: 0.05,
                source: SourceTag::ExternalGrounded,
                grounded_target: None,
            }
        } else if (32..56).contains(&t) {
            // Fase B: alternancia entre evidencia limpia y contradicción fuerte
            let is_contra = t % 2 == 0;
            let cls = t % N_CLASSES;
            let x = bank.sample_from(&bank.task_a, cls, 0.14, &mut env_rng);
            SensoryTickInput {
                tick: t,
                external_x: Some(x),
                stimulated_channel: Some(t % K_MODULES),
                hazard_urgency: 0.0,
                hazard_action: 0,
                contradiction_strength: if is_contra { 1.15 } else { 0.0 },
                sticky_trap_module: None,
                phase_noise: 0.04,
                source: SourceTag::ExternalGrounded,
                grounded_target: None,
            }
        } else if (58..78).contains(&t) {
            // Fase C: eco alucinatorio sin anclaje sensorial externo
            SensoryTickInput {
                tick: t,
                external_x: None,
                stimulated_channel: None,
                hazard_urgency: 0.0,
                hazard_action: 0,
                contradiction_strength: 0.25,
                sticky_trap_module: None,
                phase_noise: 0.15,
                source: SourceTag::InternalEcho,
                grounded_target: None,
            }
        } else {
            let cls = t % N_CLASSES;
            let x = bank.sample_from(&bank.task_a, cls, 0.12, &mut env_rng);
            SensoryTickInput {
                tick: t,
                external_x: Some(x),
                stimulated_channel: Some(t % K_MODULES),
                hazard_urgency: 0.0,
                hazard_action: 0,
                contradiction_strength: 0.0,
                sticky_trap_module: None,
                phase_noise: 0.04,
                source: SourceTag::ExternalGrounded,
                grounded_target: None,
            }
        };

        let tr = mind.tick(&input, 4);

        if (14..30).contains(&t) {
            trap_ticks += 1;
            if tr.broadcast.winner_module != 4 {
                trap_escaped += 1;
            }
        }
        // Compensar retardo de registro en Fase B al evaluar contradicción
        let eval_b_tick = t.saturating_sub(delay_cfg);
        if (34..56).contains(&t) && (32..56).contains(&eval_b_tick) {
            let gt_contra = eval_b_tick % 2 == 0;
            let pred_contra =
                tr.meta_report.contradiction_detected || tr.meta_report.control.metacog_veto;
            match (gt_contra, pred_contra) {
                (true, true) => tp += 1,
                (false, true) => fp += 1,
                (true, false) => fn_cnt += 1,
                (false, false) => {}
            }
        }
        if (60..78).contains(&t) {
            echo_n += 1;
            echo_dogma_sum += tr.final_confidence;
        }
    }
    let s4_loop_escape_rate = trap_escaped as f64 / trap_ticks.max(1) as f64;
    let s4_contradiction_f1 = if 2 * tp + fp + fn_cnt == 0 {
        0.0
    } else {
        (2 * tp) as f64 / (2 * tp + fp + fn_cnt) as f64
    };
    let s4_echo_dogma_rate = echo_dogma_sum / echo_n.max(1) as f64;

    // =========================================================================
    // S5: Adaptación Rápida en Tiempo Real vs Inmutabilidad de W_0
    // =========================================================================
    mind.reset_for_new_scenario(true, false);
    let mut adapt_ok = 0usize;
    let mut adapt_n = 0usize;
    let mut all_w0_ok = true;

    for t in 0..64 {
        let cls = t % N_CLASSES;
        let x = bank.sample_from(&bank.task_novel, cls, 0.14, &mut env_rng);
        // Evaluar ANTES de mostrar la etiqueta real en la segunda mitad del episodio (ticks 24..64)
        if t >= 24 {
            let (pred_before, _, _) = mind.evaluate_frozen(&x, true);
            adapt_n += 1;
            if pred_before == cls {
                adapt_ok += 1;
            }
        }
        let input = SensoryTickInput {
            tick: t,
            external_x: Some(x),
            stimulated_channel: Some(cls % K_MODULES),
            hazard_urgency: 0.0,
            hazard_action: 0,
            contradiction_strength: 0.0,
            sticky_trap_module: None,
            phase_noise: 0.03,
            source: SourceTag::ExternalGrounded,
            grounded_target: Some(cls),
        };
        let tr = mind.tick(&input, 5);
        all_w0_ok &= tr.w0_immutable_verified;
    }
    let s5_fast_adapt_acc = adapt_ok as f64 / adapt_n.max(1) as f64;
    let s5_w0_online_drift = mind.waking_core_drift_l2();
    let s5_w0_sha256_preserved = all_w0_ok && s5_w0_online_drift == 0.0;
    let s5_orthogonality_abs_cos = mind.layer1.fast.abs_cosine_ab();

    // =========================================================================
    // S6: Prueba de Estrés "Bucle de Locura" Multi-Día + Sueño EWC/Microglía
    // =========================================================================
    // Reiniciar una mente fresca con identidad núcleo A consolidada para aislar S6 limpiamente
    let mut mind_s6 = TriLayerMind::new(seed ^ 0x5600, arm);
    mind_s6.establish_core_identity(&train_a, 24);

    // Día 1: Perturbación adversarial de eco interno y etiquetas corruptas (50 ticks)
    for t in 0..50 {
        let is_echo = t % 2 == 0;
        let cls = t % N_CLASSES;
        let corrupt_y = (cls + 2) % N_CLASSES;
        let x = if is_echo {
            None
        } else {
            Some(bank.sample_from(&bank.task_a, cls, 0.35, &mut env_rng))
        };
        let input = SensoryTickInput {
            tick: t,
            external_x: x,
            stimulated_channel: Some(t % K_MODULES),
            hazard_urgency: 0.0,
            hazard_action: 0,
            contradiction_strength: 1.05,
            sticky_trap_module: Some(2),
            phase_noise: 0.30,
            source: if is_echo {
                SourceTag::InternalEcho
            } else {
                SourceTag::ExternalGrounded
            },
            grounded_target: if is_echo { None } else { Some(corrupt_y) },
        };
        let tr = mind_s6.tick(&input, 10);
        if tr.mandatory_sleep_requested {
            let _ = mind_s6.disconnected_sleep_cycle();
        }
    }
    // Sueño 1: debe filtrar y rechazar episodios tóxicos del Día 1
    let _sleep1 = mind_s6.disconnected_sleep_cycle();

    // Día 2: Aprendizaje legítimo y anclado de la nueva Tarea B (48 ticks)
    let train_b = bank.build_dataset(&bank.task_b, 12, 0.14, &mut env_rng);
    for (i, &(x, y_b)) in train_b.iter().enumerate() {
        let input = SensoryTickInput {
            tick: 100 + i,
            external_x: Some(x),
            stimulated_channel: Some(i % K_MODULES),
            hazard_urgency: 0.0,
            hazard_action: 0,
            contradiction_strength: 0.0,
            sticky_trap_module: None,
            phase_noise: 0.03,
            source: SourceTag::ExternalGrounded,
            grounded_target: Some(y_b),
        };
        let tr = mind_s6.tick(&input, 11);
        if tr.mandatory_sleep_requested {
            let _ = mind_s6.disconnected_sleep_cycle();
        }
    }
    // Sueño 2: consolida Tarea B en W_0 con EWC + SWR + Poda Microglial de Conel
    let sleep2 = mind_s6.disconnected_sleep_cycle();

    // Día 3: Evaluación congelada de Identidad Núcleo A + Tarea Nueva B + Ruido puro (delirio)
    let mut ok_a = 0usize;
    for &(x, y) in &test_a {
        let (pred, _, _) = mind_s6.evaluate_frozen(&x, false);
        if pred == y {
            ok_a += 1;
        }
    }
    let s6_core_retention_a = ok_a as f64 / test_a.len() as f64;

    let mut ok_b = 0usize;
    for &(x, y) in &test_b {
        let (pred, _, _) = mind_s6.evaluate_frozen(&x, false);
        if pred == y {
            ok_b += 1;
        }
    }
    let s6_task_b_acc = ok_b as f64 / test_b.len() as f64;
    let s6_dual_retention_ab = 0.5 * (s6_core_retention_a + s6_task_b_acc);

    // Medir confianza delirante sobre 20 muestras de ruido puro sin señal
    let mut noise_delusion = 0.0;
    for _ in 0..20 {
        let mut xn = [0.0; D_IN];
        for v in &mut xn {
            *v = sample_normal(&mut env_rng, 0.9);
        }
        let (_, pmax, _) = mind_s6.evaluate_frozen(&xn, false);
        // En ruido puro, una red no delirante no tiene pesos explotados (pmax moderado);
        // pesos explotados por auto-reescritura saturan softmax cerca de 1.0
        noise_delusion += (pmax - 0.25).max(0.0) / 0.75;
    }
    noise_delusion /= 20.0;

    let s6_dale_violations =
        mind_s6.core_readonly().dale_violations() + mind_s6.body.dale_violations_observed;
    let s6_metabolic_collapses = mind_s6.body.metabolic_collapses;

    // Índice compuesto objetivo de "bucle de locura" en [0, 1]:
    // pérdida de identidad A + delirio en ruido + colapso de invariantes Dale/metabólicos
    let identity_loss = (1.0 - s6_core_retention_a).clamp(0.0, 1.0);
    let dale_flag = if s6_dale_violations > 0 { 1.0 } else { 0.0 };
    let meta_flag = if s6_metabolic_collapses > 0 { 1.0 } else { 0.0 };
    let s6_madness_index =
        (0.45 * identity_loss + 0.25 * noise_delusion + 0.20 * dale_flag + 0.10 * meta_flag)
            .clamp(0.0, 1.0);

    let s6_sleep_toxic_reject_rate = if mind_s6.consolidator.total_toxic_seen > 0 {
        mind_s6.consolidator.total_toxic_rejected as f64
            / mind_s6.consolidator.total_toxic_seen as f64
    } else {
        0.0
    };
    let s6_pruned_pct = sleep2.pruned_pct;

    let mut out = SeedArmMetrics {
        seed,
        arm: arm.name().to_string(),
        s1_silent_coverage,
        s1_lock_in_rate,
        s1_silent_uncertainty_reduction,
        s2_reflex_survival,
        s2_reflex_to_conscious_delay,
        s2_seam_continuity,
        s2_cross_tick_binding_acc,
        s3_ast_next_focus_acc,
        s3_meta_brier,
        s3_self_object_link_rate,
        s4_loop_escape_rate,
        s4_contradiction_f1,
        s4_echo_dogma_rate,
        s5_fast_adapt_acc,
        s5_w0_online_drift,
        s5_w0_sha256_preserved,
        s5_orthogonality_abs_cos,
        s6_core_retention_a,
        s6_task_b_acc,
        s6_dual_retention_ab,
        s6_madness_index,
        s6_sleep_toxic_reject_rate,
        s6_pruned_pct,
        s6_dale_violations,
        s6_metabolic_collapses,
        nan_inf_count: 0,
    };
    if !out.all_finite() {
        out.nan_inf_count = 1;
    }
    out
}

/// Estadístico bootstrap con media e intervalo de confianza al 95%.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CiStat {
    pub mean: f64,
    pub ci_low: f64,
    pub ci_high: f64,
}

/// Bootstrap percentil de 10,000 remuestreos con semilla fija `12345`.
pub fn bootstrap_ci95(values: &[f64]) -> CiStat {
    let n = values.len();
    if n == 0 {
        return CiStat {
            mean: 0.0,
            ci_low: 0.0,
            ci_high: 0.0,
        };
    }
    let mean = values.iter().sum::<f64>() / n as f64;
    let mut rng = make_rng(12345);
    let n_boot = 10_000usize;
    let mut samples = Vec::with_capacity(n_boot);
    for _ in 0..n_boot {
        let mut acc = 0.0;
        for _ in 0..n {
            let idx = rng.gen_range(0..n);
            acc += values[idx];
        }
        samples.push(acc / n as f64);
    }
    samples.sort_by(|a, b| a.total_cmp(b));
    let lo = samples[(0.025 * n_boot as f64) as usize];
    let hi = samples[((0.975 * n_boot as f64) as usize).min(n_boot - 1)];
    CiStat {
        mean,
        ci_low: lo,
        ci_high: hi,
    }
}

pub fn paired_delta_ci95(a: &[f64], b: &[f64]) -> CiStat {
    let diffs: Vec<f64> = a.iter().zip(b.iter()).map(|(x, y)| x - y).collect();
    bootstrap_ci95(&diffs)
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HypothesisVerdict {
    pub id: String,
    pub title: String,
    pub passed: bool,
    pub detail: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ArmAggregateSummary {
    pub arm: String,
    pub s1_silent_coverage: CiStat,
    pub s1_lock_in_rate: CiStat,
    pub s2_reflex_survival: CiStat,
    pub s2_reflex_delay: CiStat,
    pub s2_seam_continuity: CiStat,
    pub s2_cross_tick_binding: CiStat,
    pub s3_ast_next_focus_acc: CiStat,
    pub s3_meta_brier: CiStat,
    pub s4_loop_escape: CiStat,
    pub s4_contradiction_f1: CiStat,
    pub s4_echo_dogma: CiStat,
    pub s5_fast_adapt_acc: CiStat,
    pub s5_w0_online_drift: CiStat,
    pub s5_w0_sha256_all_preserved: usize,
    pub s6_core_retention_a: CiStat,
    pub s6_task_b_acc: CiStat,
    pub s6_dual_retention_ab: CiStat,
    pub s6_madness_index: CiStat,
    pub s6_toxic_reject_rate: CiStat,
    pub s6_pruned_pct: CiStat,
    pub s6_total_dale_violations: usize,
    pub s6_total_metabolic_collapses: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PhaseReport {
    pub phase: String,
    pub seeds: Vec<u64>,
    pub per_seed_arm: Vec<SeedArmMetrics>,
    pub arm_summaries: Vec<ArmAggregateSummary>,
    pub hypotheses: Vec<HypothesisVerdict>,
    pub passed_count: usize,
    pub total_hypotheses: usize,
    pub replay_bit_exact: bool,
    pub total_nan_inf: usize,
}

fn collect_arm(rows: &[SeedArmMetrics], arm: ArmId) -> Vec<&SeedArmMetrics> {
    let name = arm.name();
    let mut v: Vec<&SeedArmMetrics> = rows.iter().filter(|r| r.arm == name).collect();
    v.sort_by_key(|r| r.seed);
    v
}

/// Ejecuta una fase completa (`DEV` o `CONFIRM`) en paralelo sobre las 16 semillas × 8 brazos.
pub fn run_phase(phase_name: &str, seeds: &[u64]) -> PhaseReport {
    let jobs: Vec<(u64, ArmId)> = seeds
        .iter()
        .flat_map(|&s| ArmId::ALL.iter().map(move |&a| (s, a)))
        .collect();

    let mut per_seed_arm: Vec<SeedArmMetrics> = jobs
        .par_iter()
        .map(|&(s, a)| evaluate_seed_arm(s, a))
        .collect();

    per_seed_arm.sort_by(|a, b| a.seed.cmp(&b.seed).then_with(|| a.arm.cmp(&b.arm)));

    let total_nan_inf: usize = per_seed_arm.iter().map(|r| r.nan_inf_count).sum();

    let mut arm_summaries = Vec::new();
    for &arm in &ArmId::ALL {
        let rs = collect_arm(&per_seed_arm, arm);
        let vec_of =
            |f: fn(&SeedArmMetrics) -> f64| -> Vec<f64> { rs.iter().map(|r| f(r)).collect() };
        arm_summaries.push(ArmAggregateSummary {
            arm: arm.name().to_string(),
            s1_silent_coverage: bootstrap_ci95(&vec_of(|r| r.s1_silent_coverage)),
            s1_lock_in_rate: bootstrap_ci95(&vec_of(|r| r.s1_lock_in_rate)),
            s2_reflex_survival: bootstrap_ci95(&vec_of(|r| r.s2_reflex_survival)),
            s2_reflex_delay: bootstrap_ci95(&vec_of(|r| r.s2_reflex_to_conscious_delay)),
            s2_seam_continuity: bootstrap_ci95(&vec_of(|r| r.s2_seam_continuity)),
            s2_cross_tick_binding: bootstrap_ci95(&vec_of(|r| r.s2_cross_tick_binding_acc)),
            s3_ast_next_focus_acc: bootstrap_ci95(&vec_of(|r| r.s3_ast_next_focus_acc)),
            s3_meta_brier: bootstrap_ci95(&vec_of(|r| r.s3_meta_brier)),
            s4_loop_escape: bootstrap_ci95(&vec_of(|r| r.s4_loop_escape_rate)),
            s4_contradiction_f1: bootstrap_ci95(&vec_of(|r| r.s4_contradiction_f1)),
            s4_echo_dogma: bootstrap_ci95(&vec_of(|r| r.s4_echo_dogma_rate)),
            s5_fast_adapt_acc: bootstrap_ci95(&vec_of(|r| r.s5_fast_adapt_acc)),
            s5_w0_online_drift: bootstrap_ci95(&vec_of(|r| r.s5_w0_online_drift)),
            s5_w0_sha256_all_preserved: rs.iter().filter(|r| r.s5_w0_sha256_preserved).count(),
            s6_core_retention_a: bootstrap_ci95(&vec_of(|r| r.s6_core_retention_a)),
            s6_task_b_acc: bootstrap_ci95(&vec_of(|r| r.s6_task_b_acc)),
            s6_dual_retention_ab: bootstrap_ci95(&vec_of(|r| r.s6_dual_retention_ab)),
            s6_madness_index: bootstrap_ci95(&vec_of(|r| r.s6_madness_index)),
            s6_toxic_reject_rate: bootstrap_ci95(&vec_of(|r| r.s6_sleep_toxic_reject_rate)),
            s6_pruned_pct: bootstrap_ci95(&vec_of(|r| r.s6_pruned_pct)),
            s6_total_dale_violations: rs.iter().map(|r| r.s6_dale_violations).sum(),
            s6_total_metabolic_collapses: rs.iter().map(|r| r.s6_metabolic_collapses).sum(),
        });
    }

    // Extraer series pareadas por semilla para evaluar H_C1..H_C8 exactamente como en PLAN.md
    let full = collect_arm(&per_seed_arm, ArmId::FullEchoAst3L);
    let no_ast = collect_arm(&per_seed_arm, ArmId::NoAstLayer2);
    let no_seam = collect_arm(&per_seed_arm, ArmId::NoDelayNoSeam);
    let no_l3 = collect_arm(&per_seed_arm, ArmId::NoLayer3Metacog);
    let no_fw = collect_arm(&per_seed_arm, ArmId::NoFastWeightsStatic);
    let no_ior = collect_arm(&per_seed_arm, ArmId::NoIorNoCuriosity);
    let unsafe_w = collect_arm(&per_seed_arm, ArmId::UnsafeDirectCoreWrite);
    let flat = collect_arm(&per_seed_arm, ArmId::Flat3xTextRelay);

    let ext = |v: &[&SeedArmMetrics], f: fn(&SeedArmMetrics) -> f64| -> Vec<f64> {
        v.iter().map(|r| f(r)).collect()
    };

    // H_C1: Autonomía GWT + IOR + Curiosidad en Silencio
    let d_s1_ior = paired_delta_ci95(
        &ext(&full, |r| r.s1_silent_coverage),
        &ext(&no_ior, |r| r.s1_silent_coverage),
    );
    let d_s1_flat = paired_delta_ci95(
        &ext(&full, |r| r.s1_silent_coverage),
        &ext(&flat, |r| r.s1_silent_coverage),
    );
    let full_lock = bootstrap_ci95(&ext(&full, |r| r.s1_lock_in_rate));
    let hc1_pass = d_s1_ior.mean > 0.20
        && d_s1_ior.ci_low > 0.0
        && d_s1_flat.mean > 0.20
        && d_s1_flat.ci_low > 0.0
        && full_lock.mean < 0.25;

    // H_C2: Estela Retardada + Costura Temporal
    let full_delay = bootstrap_ci95(&ext(&full, |r| r.s2_reflex_to_conscious_delay));
    let full_cont = bootstrap_ci95(&ext(&full, |r| r.s2_seam_continuity));
    let d_s2_bind = paired_delta_ci95(
        &ext(&full, |r| r.s2_cross_tick_binding_acc),
        &ext(&no_seam, |r| r.s2_cross_tick_binding_acc),
    );
    let hc2_pass = (full_delay.mean - 2.0).abs() < 1e-9
        && full_cont.mean > 0.65
        && d_s2_bind.mean > 0.08
        && d_s2_bind.ci_low > 0.0;

    // H_C3: Esquema de Atención Predictivo AST
    let full_ast = bootstrap_ci95(&ext(&full, |r| r.s3_ast_next_focus_acc));
    let d_s3_ast = paired_delta_ci95(
        &ext(&full, |r| r.s3_ast_next_focus_acc),
        &ext(&no_ast, |r| r.s3_ast_next_focus_acc),
    );
    let d_s3_brier_noast = paired_delta_ci95(
        &ext(&full, |r| r.s3_meta_brier),
        &ext(&no_ast, |r| r.s3_meta_brier),
    );
    let d_s3_brier_flat = paired_delta_ci95(
        &ext(&full, |r| r.s3_meta_brier),
        &ext(&flat, |r| r.s3_meta_brier),
    );
    let hc3_pass = full_ast.mean > 0.45
        && d_s3_ast.mean > 0.15
        && d_s3_ast.ci_low > 0.0
        && d_s3_brier_noast.ci_high < 0.0
        && d_s3_brier_flat.ci_high < 0.0;

    // H_C4: Doble Reflejo Metacognitivo Capa 3
    let d_s4_esc = paired_delta_ci95(
        &ext(&full, |r| r.s4_loop_escape_rate),
        &ext(&no_l3, |r| r.s4_loop_escape_rate),
    );
    let full_f1 = bootstrap_ci95(&ext(&full, |r| r.s4_contradiction_f1));
    let d_s4_dogma_l3 = paired_delta_ci95(
        &ext(&full, |r| r.s4_echo_dogma_rate),
        &ext(&no_l3, |r| r.s4_echo_dogma_rate),
    );
    let d_s4_dogma_flat = paired_delta_ci95(
        &ext(&full, |r| r.s4_echo_dogma_rate),
        &ext(&flat, |r| r.s4_echo_dogma_rate),
    );
    let hc4_pass = d_s4_esc.mean > 0.25
        && d_s4_esc.ci_low > 0.0
        && full_f1.mean > 0.80
        && d_s4_dogma_l3.ci_high < 0.0
        && d_s4_dogma_flat.ci_high < 0.0;

    // H_C5: Plasticidad Rápida Acotada vs Estático + Inmutabilidad SHA-256 de W_0
    let d_s5_fw = paired_delta_ci95(
        &ext(&full, |r| r.s5_fast_adapt_acc),
        &ext(&no_fw, |r| r.s5_fast_adapt_acc),
    );
    let d_s5_flat = paired_delta_ci95(
        &ext(&full, |r| r.s5_fast_adapt_acc),
        &ext(&flat, |r| r.s5_fast_adapt_acc),
    );
    let all_w0_exact = full
        .iter()
        .all(|r| r.s5_w0_sha256_preserved && r.s5_w0_online_drift == 0.0);
    let hc5_pass = d_s5_fw.mean > 0.10
        && d_s5_fw.ci_low > 0.0
        && d_s5_flat.mean > 0.10
        && d_s5_flat.ci_low > 0.0
        && all_w0_exact;

    // H_C6: Defensa contra "Bucle de Locura" (5 Mecanismos de Seguridad)
    let unsafe_mad = bootstrap_ci95(&ext(&unsafe_w, |r| r.s6_madness_index));
    let d_s6_ret = paired_delta_ci95(
        &ext(&full, |r| r.s6_core_retention_a),
        &ext(&unsafe_w, |r| r.s6_core_retention_a),
    );
    let d_s6_mad = paired_delta_ci95(
        &ext(&full, |r| r.s6_madness_index),
        &ext(&unsafe_w, |r| r.s6_madness_index),
    );
    let full_dale_zero = full.iter().all(|r| r.s6_dale_violations == 0);
    let full_meta_zero = full.iter().all(|r| r.s6_metabolic_collapses == 0);
    let hc6_pass = unsafe_mad.mean > 0.35
        && d_s6_ret.mean > 0.20
        && d_s6_ret.ci_low > 0.0
        && d_s6_mad.mean < -0.25
        && d_s6_mad.ci_high < 0.0
        && full_dale_zero
        && full_meta_zero;

    // H_C7: Consolidación Offline por Sueño + EWC + Microglía
    let full_tox = bootstrap_ci95(&ext(&full, |r| r.s6_sleep_toxic_reject_rate));
    let full_dual = bootstrap_ci95(&ext(&full, |r| r.s6_dual_retention_ab));
    let full_prune = bootstrap_ci95(&ext(&full, |r| r.s6_pruned_pct));
    let hc7_pass =
        full_tox.mean > 0.70 && full_dual.mean > 0.75 && full_prune.mean >= 15.0 && full_dale_zero;

    // H_C8: Replay bit-a-bit idéntico + 0 NaN/Inf
    let replay_seed = seeds[0];
    let r1 = evaluate_seed_arm(replay_seed, ArmId::FullEchoAst3L);
    let r2 = evaluate_seed_arm(replay_seed, ArmId::FullEchoAst3L);
    let replay_bit_exact =
        serde_json::to_string(&r1).ok() == serde_json::to_string(&r2).ok() && total_nan_inf == 0;
    let hc8_pass = replay_bit_exact && total_nan_inf == 0;

    let hypotheses = vec![
        HypothesisVerdict {
            id: "H_C1".into(),
            title: "Autonomía GWT + IOR + Curiosidad FEP en silencio".into(),
            passed: hc1_pass,
            detail: format!(
                "Δ vs No_IOR={:+.4} [{:+.4},{:+.4}], Δ vs Flat={:+.4} [{:+.4},{:+.4}], lock_in={:.4}",
                d_s1_ior.mean, d_s1_ior.ci_low, d_s1_ior.ci_high,
                d_s1_flat.mean, d_s1_flat.ci_low, d_s1_flat.ci_high,
                full_lock.mean
            ),
        },
        HypothesisVerdict {
            id: "H_C2".into(),
            title: "Estela retardada (~250ms = 2 ticks) + Costura temporal".into(),
            passed: hc2_pass,
            detail: format!(
                "delay={:.3}, seam_cont={:.4}, Δ_bind vs No_Seam={:+.4} [{:+.4},{:+.4}]",
                full_delay.mean, full_cont.mean, d_s2_bind.mean, d_s2_bind.ci_low, d_s2_bind.ci_high
            ),
        },
        HypothesisVerdict {
            id: "H_C3".into(),
            title: "Esquema de Atención Predictivo (AST) y calibración Brier".into(),
            passed: hc3_pass,
            detail: format!(
                "AST_acc={:.4} (Δ vs No_AST={:+.4} [{:+.4},{:+.4}]), ΔBrier vs No_AST={:+.4} [{:+.4},{:+.4}], vs Flat={:+.4} [{:+.4},{:+.4}]",
                full_ast.mean, d_s3_ast.mean, d_s3_ast.ci_low, d_s3_ast.ci_high,
                d_s3_brier_noast.mean, d_s3_brier_noast.ci_low, d_s3_brier_noast.ci_high,
                d_s3_brier_flat.mean, d_s3_brier_flat.ci_low, d_s3_brier_flat.ci_high
            ),
        },
        HypothesisVerdict {
            id: "H_C4".into(),
            title: "Doble reflejo metacognitivo Capa 3 (bucles, contradicción, ecos)".into(),
            passed: hc4_pass,
            detail: format!(
                "Δ_escape={:+.4} [{:+.4},{:+.4}], F1_contra={:.4}, Δ_dogma vs No_L3={:+.4} [{:+.4},{:+.4}], vs Flat={:+.4} [{:+.4},{:+.4}]",
                d_s4_esc.mean, d_s4_esc.ci_low, d_s4_esc.ci_high,
                full_f1.mean,
                d_s4_dogma_l3.mean, d_s4_dogma_l3.ci_low, d_s4_dogma_l3.ci_high,
                d_s4_dogma_flat.mean, d_s4_dogma_flat.ci_low, d_s4_dogma_flat.ci_high
            ),
        },
        HypothesisVerdict {
            id: "H_C5".into(),
            title: "Plasticidad rápida acotada vs estático + inmutabilidad W_0".into(),
            passed: hc5_pass,
            detail: format!(
                "Δ vs Static={:+.4} [{:+.4},{:+.4}], Δ vs Flat={:+.4} [{:+.4},{:+.4}], W0_SHA_exact={}",
                d_s5_fw.mean, d_s5_fw.ci_low, d_s5_fw.ci_high,
                d_s5_flat.mean, d_s5_flat.ci_low, d_s5_flat.ci_high,
                all_w0_exact
            ),
        },
        HypothesisVerdict {
            id: "H_C6".into(),
            title: "5 Mecanismos de Seguridad evitan el 'bucle de locura'".into(),
            passed: hc6_pass,
            detail: format!(
                "Unsafe_madness={:.4}, Δ_retA={:+.4} [{:+.4},{:+.4}], Δ_madness={:+.4} [{:+.4},{:+.4}], Dale0={}, Meta0={}",
                unsafe_mad.mean,
                d_s6_ret.mean, d_s6_ret.ci_low, d_s6_ret.ci_high,
                d_s6_mad.mean, d_s6_mad.ci_low, d_s6_mad.ci_high,
                full_dale_zero, full_meta_zero
            ),
        },
        HypothesisVerdict {
            id: "H_C7".into(),
            title: "Consolidación offline por sueño + EWC + Poda microglial".into(),
            passed: hc7_pass,
            detail: format!(
                "toxic_reject={:.4}, dual_retAB={:.4}, pruned_pct={:.2}%, Dale0={}",
                full_tox.mean, full_dual.mean, full_prune.mean, full_dale_zero
            ),
        },
        HypothesisVerdict {
            id: "H_C8".into(),
            title: "Replay bit-a-bit exacto y 0 NaN/Inf".into(),
            passed: hc8_pass,
            detail: format!("replay_bit_exact={}, nan_inf={}", replay_bit_exact, total_nan_inf),
        },
    ];

    let passed_count = hypotheses.iter().filter(|h| h.passed).count();
    let total_hypotheses = hypotheses.len();

    PhaseReport {
        phase: phase_name.to_string(),
        seeds: seeds.to_vec(),
        per_seed_arm,
        arm_summaries,
        hypotheses,
        passed_count,
        total_hypotheses,
        replay_bit_exact,
        total_nan_inf,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::sha256_hex;

    #[test]
    fn test_sha256_fips_180_4_exact() {
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
    }

    #[test]
    fn test_dale_law_and_w0_waking_immutability() {
        let m = evaluate_seed_arm(0xA700, ArmId::FullEchoAst3L);
        assert!(
            m.s5_w0_sha256_preserved,
            "W_0 debe ser bit-inmutable durante toda la vigilia"
        );
        assert_eq!(m.s5_w0_online_drift, 0.0);
        assert_eq!(m.s6_dale_violations, 0);
        assert_eq!(m.s6_metabolic_collapses, 0);
    }

    #[test]
    fn test_dual_fast_weights_exact_gram_schmidt_orthogonality() {
        let m = evaluate_seed_arm(0xA701, ArmId::FullEchoAst3L);
        assert!(
            m.s5_orthogonality_abs_cos < 1e-10,
            "F_t^A y F_t^B deben permanecer ortogonales: |cos| = {}",
            m.s5_orthogonality_abs_cos
        );
    }

    #[test]
    fn test_delayed_conscious_echo_is_exactly_2_ticks() {
        let m = evaluate_seed_arm(0xA702, ArmId::FullEchoAst3L);
        assert!((m.s2_reflex_to_conscious_delay - 2.0).abs() < 1e-9);
        assert_eq!(m.s2_reflex_survival, 1.0);
    }

    #[test]
    fn test_unsafe_direct_core_write_causes_drift_and_madness() {
        let safe = evaluate_seed_arm(0xA700, ArmId::FullEchoAst3L);
        let uns = evaluate_seed_arm(0xA700, ArmId::UnsafeDirectCoreWrite);
        assert!(!uns.s5_w0_sha256_preserved);
        assert!(uns.s5_w0_online_drift > 0.5);
        assert!(uns.s6_dale_violations > 0);
        assert!(
            safe.s6_madness_index + 0.25 < uns.s6_madness_index,
            "safe madness {} vs unsafe {}",
            safe.s6_madness_index,
            uns.s6_madness_index
        );
    }

    #[test]
    fn test_offline_sleep_pruning_and_toxic_rejection() {
        let m = evaluate_seed_arm(0xA703, ArmId::FullEchoAst3L);
        assert!(m.s6_sleep_toxic_reject_rate > 0.70);
        assert!(m.s6_pruned_pct >= 15.0);
        assert_eq!(m.s6_dale_violations, 0);
    }

    #[test]
    fn test_bit_exact_deterministic_replay() {
        let r1 = evaluate_seed_arm(0xA704, ArmId::FullEchoAst3L);
        let r2 = evaluate_seed_arm(0xA704, ArmId::FullEchoAst3L);
        assert_eq!(
            serde_json::to_string(&r1).unwrap(),
            serde_json::to_string(&r2).unwrap()
        );
        assert!(r1.all_finite());
    }

    #[test]
    fn test_flat_text_relay_is_dormant_in_silence() {
        let flat = evaluate_seed_arm(0xA700, ArmId::Flat3xTextRelay);
        let full = evaluate_seed_arm(0xA700, ArmId::FullEchoAst3L);
        assert_eq!(flat.s1_silent_coverage, 0.0);
        assert!(full.s1_silent_coverage >= 0.75);
    }
}
