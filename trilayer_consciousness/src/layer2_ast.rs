//! Capa 2 — Registro, Estela Consciente Retardada (~250 ms), Costura Temporal y Esquema de Atención Predictivo (AST).
//!
//! No genera respuestas hacia el exterior; observa únicamente las difusiones internas del GWT de Capa 1
//! e implementa las tres funciones neurocientíficas exactas de la conciencia primaria:
//!   1. Estela retardada (`delay_ticks = 2` ≈ 200-300 ms): la experiencia consciente registra el eco
//!      inmediato de lo recién iluminado, haciendo que los reflejos ocurran antes del registro consciente.
//!   2. Hilo que cose los parpadeos (`seam_trace`): superposición exponencial de memoria de trabajo
//!      ultra-corta que funde la huella que se apaga con el nuevo destello, eliminando el parpadeo estroboscópico.
//!   3. Registro explícito del vínculo Yo–Objeto (`SelfObjectLink`): registra "este espacio (yo) acaba
//!      de iluminar X con certeza C y fuente S", junto con un predictor interno AST (`AstPredictor`)
//!      entrenado en línea para predecir el comportamiento interno de la propia red.

use crate::layer1_gwt::{GwtBroadcast, D_GWT, K_MODULES};
use crate::rng::{cosine_sim, sha256_f64_slice, sigmoid, softmax};
use crate::safety::SourceTag;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

pub const ECHO_DELAY_DEFAULT: usize = 2;
pub const D_AST_FEAT: usize = D_GWT + 2 * K_MODULES + 6; // 8 + 12 + 6 = 26

/// Registro explícito del vínculo Yo–Objeto (la conciencia no es la linterna ni el objeto, sino su vínculo).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SelfObjectLink {
    /// Huella del estado interno "yo" que acaba de observar el objeto.
    pub self_state_hash: String,
    /// Tick físico en que el haz de luz tocó el estímulo en Capa 1.
    pub physical_ignition_tick: usize,
    /// Tick en que Capa 2 registró conscientemente la estela (physical_tick + delay).
    pub conscious_registration_tick: usize,
    /// Retardo efectivo verificado (conscious - physical).
    pub echo_delay_observed: usize,
    /// Identificador del foco iluminado (módulo ganador GWT).
    pub focus_module: usize,
    /// Código comprimido del objeto iluminado.
    pub object_code: [f64; D_GWT],
    /// Hipótesis dominante iluminada.
    pub object_class: usize,
    /// Grado de certeza primaria atribuida al vínculo.
    pub primary_certainty: f64,
    /// Monitoreo de fuente: externo anclado vs eco interno vs post-imagen refleja.
    pub source: SourceTag,
    /// Si existían dudas abiertas (desacuerdo adversarial A vs B o baja coherencia).
    pub open_doubts: f64,
    /// Si este registro corresponde a la post-imagen consciente de un reflejo ya ejecutado.
    pub was_reflexive_afterimage: bool,
}

/// Esquema de Atención emitido por Capa 2 (única fuente que consulta Capa 3 sobre el estado del "yo").
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AstSchemaPacket {
    pub tick: usize,
    pub link: Option<SelfObjectLink>,
    /// Traza de costura temporal ψ_t^seam (cose parpadeos sucesivos).
    pub seam_trace: [f64; D_GWT],
    /// Traza previa ψ_{t-1}^seam (expuesta para enlaces causales entre ticks).
    pub prev_seam_trace: [f64; D_GWT],
    /// Continuidad fenoménica instantánea cos(ψ_t^seam, ψ_{t-1}^seam) normalizada a [0, 1].
    pub seam_continuity: f64,
    /// Predicción AST del siguiente módulo al que saltará el foco propio p_hat(k_{t+1}).
    pub predicted_next_focus_probs: [f64; K_MODULES],
    pub predicted_next_focus: usize,
    /// Si la predicción hecha en t-1 acertó el foco real observado en t.
    pub prev_focus_prediction_correct: Option<bool>,
    /// Sorpresa auto-predictiva del AST (-ln p_hat(k_t)).
    pub ast_self_surprise: f64,
    /// Certeza esperada predicha por el AST.
    pub predicted_certainty: f64,
    /// Consumo metabólico esperado predicho por el AST.
    pub predicted_energy_draw: f64,
    /// Desacuerdo interno observado en la estela.
    pub observed_branch_disagreement: f64,
    /// Ganancia epistémica registrada.
    pub observed_epistemic_gain: f64,
    /// Fuente registrada.
    pub observed_source: SourceTag,
}

/// Predictor interno AST (Graziano): aprende en línea a predecir el próximo foco,
/// certeza y consumo de recursos de la propia red a partir de su esquema interno.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AstPredictor {
    /// Pesos de predicción de próximo foco: K_MODULES * D_AST_FEAT.
    pub w_focus: Vec<f64>,
    pub b_focus: [f64; K_MODULES],
    /// Pesos de predicción de certeza interna: D_AST_FEAT.
    pub w_cert: [f64; D_AST_FEAT],
    pub b_cert: f64,
    /// Pesos de predicción de carga metabólica: D_AST_FEAT.
    pub w_energy: [f64; D_AST_FEAT],
    pub b_energy: f64,
    pub last_features: Option<[f64; D_AST_FEAT]>,
    pub last_pred_probs: [f64; K_MODULES],
    pub total_predictions: usize,
    pub correct_predictions: usize,
}

impl Default for AstPredictor {
    fn default() -> Self {
        Self::new()
    }
}

impl AstPredictor {
    pub fn new() -> Self {
        Self {
            w_focus: vec![0.0; K_MODULES * D_AST_FEAT],
            b_focus: [0.0; K_MODULES],
            w_cert: [0.0; D_AST_FEAT],
            b_cert: 0.0,
            w_energy: [0.0; D_AST_FEAT],
            b_energy: -1.0,
            last_features: None,
            last_pred_probs: [1.0 / K_MODULES as f64; K_MODULES],
            total_predictions: 0,
            correct_predictions: 0,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn build_features(
        seam: &[f64; D_GWT],
        focus_module: usize,
        habituation_summary: &[f64; K_MODULES],
        certainty: f64,
        disagreement: f64,
        energy: f64,
        epistemic_gain: f64,
        source: SourceTag,
        pred_err: f64,
    ) -> [f64; D_AST_FEAT] {
        let mut f = [0.0; D_AST_FEAT];
        f[..D_GWT].copy_from_slice(seam);
        for k in 0..K_MODULES {
            f[D_GWT + k] = if k == focus_module { 1.0 } else { 0.0 };
            f[D_GWT + K_MODULES + k] = habituation_summary[k];
        }
        let off = D_GWT + 2 * K_MODULES;
        f[off] = certainty;
        f[off + 1] = disagreement;
        f[off + 2] = energy;
        f[off + 3] = epistemic_gain;
        f[off + 4] = source.code();
        f[off + 5] = pred_err.clamp(0.0, 2.0);
        f
    }

    /// Actualiza el modelo predictivo AST al observar el foco real actual (online SGD)
    /// y devuelve `(acierto_previo, sorpresa_ast)`.
    pub fn learn_from_observed(
        &mut self,
        actual_focus: usize,
        actual_certainty: f64,
        actual_energy_draw: f64,
        lr: f64,
    ) -> (Option<bool>, f64) {
        let Some(prev_f) = self.last_features else {
            return (None, 0.5);
        };
        let mut best_k = 0usize;
        let mut best_p = -1.0;
        for (k, &p) in self.last_pred_probs.iter().enumerate() {
            if p > best_p {
                best_p = p;
                best_k = k;
            }
        }
        let correct = best_k == actual_focus;
        self.total_predictions += 1;
        if correct {
            self.correct_predictions += 1;
        }
        let p_true = self.last_pred_probs[actual_focus].clamp(1e-6, 1.0);
        let ast_surprise = (-p_true.ln() / (K_MODULES as f64).ln()).clamp(0.0, 2.0);

        // Actualización SGD de predicción de próximo foco
        for k in 0..K_MODULES {
            let g = self.last_pred_probs[k] - if k == actual_focus { 1.0 } else { 0.0 };
            self.b_focus[k] = (self.b_focus[k] - lr * g).clamp(-4.0, 4.0);
            let row = k * D_AST_FEAT;
            for (d, &fd) in prev_f.iter().enumerate() {
                self.w_focus[row + d] =
                    (self.w_focus[row + d] * 0.997 - lr * g * fd).clamp(-4.0, 4.0);
            }
        }

        // Actualización de predictor de certeza y energía
        let c_hat = sigmoid(
            self.b_cert
                + self
                    .w_cert
                    .iter()
                    .zip(&prev_f)
                    .map(|(w, x)| w * x)
                    .sum::<f64>(),
        );
        let ec = c_hat - actual_certainty.clamp(0.0, 1.0);
        self.b_cert -= 0.5 * lr * ec;
        for (w, &fd) in self.w_cert.iter_mut().zip(&prev_f) {
            *w = (*w * 0.998 - 0.5 * lr * ec * fd).clamp(-3.0, 3.0);
        }

        let e_hat = sigmoid(
            self.b_energy
                + self
                    .w_energy
                    .iter()
                    .zip(&prev_f)
                    .map(|(w, x)| w * x)
                    .sum::<f64>(),
        );
        let ee = e_hat - actual_energy_draw.clamp(0.0, 1.0);
        self.b_energy -= 0.5 * lr * ee;
        for (w, &fd) in self.w_energy.iter_mut().zip(&prev_f) {
            *w = (*w * 0.998 - 0.5 * lr * ee * fd).clamp(-3.0, 3.0);
        }

        (Some(correct), ast_surprise)
    }

    pub fn predict_next(
        &mut self,
        features: [f64; D_AST_FEAT],
    ) -> ([f64; K_MODULES], usize, f64, f64) {
        let mut logits = self.b_focus;
        for (k, lk) in logits.iter_mut().enumerate() {
            let row = k * D_AST_FEAT;
            for (d, &fd) in features.iter().enumerate() {
                *lk += self.w_focus[row + d] * fd;
            }
        }
        let probs_v = softmax(&logits);
        let mut probs = [0.0; K_MODULES];
        probs.copy_from_slice(&probs_v);

        let mut best_k = 0usize;
        let mut best_p = -1.0;
        for (k, &p) in probs.iter().enumerate() {
            if p > best_p {
                best_p = p;
                best_k = k;
            }
        }

        let pred_cert = sigmoid(
            self.b_cert
                + self
                    .w_cert
                    .iter()
                    .zip(&features)
                    .map(|(w, x)| w * x)
                    .sum::<f64>(),
        );
        let pred_energy = sigmoid(
            self.b_energy
                + self
                    .w_energy
                    .iter()
                    .zip(&features)
                    .map(|(w, x)| w * x)
                    .sum::<f64>(),
        );

        self.last_features = Some(features);
        self.last_pred_probs = probs;
        (probs, best_k, pred_cert, pred_energy)
    }
}

/// Capa 2 completa: Estela retardada + Hilo de costura temporal + Vínculo Yo–Objeto + AST predictivo.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AttentionSchemaLayer2 {
    pub delay_ticks: usize,
    /// Factor de mezcla de costura temporal κ ∈ (0, 1]: κ=0.45 cose el pasado reciente; κ=1.0 = parpadeo estroboscópico.
    pub seam_kappa: f64,
    pub enable_ast: bool,
    pub delay_queue: VecDeque<(GwtBroadcast, [f64; K_MODULES])>,
    pub seam_trace: [f64; D_GWT],
    pub prev_seam_trace: [f64; D_GWT],
    pub ast: AstPredictor,
    pub last_registered_module: usize,
    /// Historial corto de vínculos conscientes registrados.
    pub recent_links: VecDeque<SelfObjectLink>,
    /// Conteo de eventos reflejos registrados con retardo exacto.
    pub reflex_echoes_registered: usize,
    pub reflex_delay_sum: usize,
}

impl AttentionSchemaLayer2 {
    pub fn new(delay_ticks: usize, seam_kappa: f64, enable_ast: bool) -> Self {
        Self {
            delay_ticks,
            seam_kappa: seam_kappa.clamp(0.05, 1.0),
            enable_ast,
            delay_queue: VecDeque::new(),
            seam_trace: [0.0; D_GWT],
            prev_seam_trace: [0.0; D_GWT],
            ast: AstPredictor::new(),
            last_registered_module: 0,
            recent_links: VecDeque::new(),
            reflex_echoes_registered: 0,
            reflex_delay_sum: 0,
        }
    }

    pub fn reset_episode_state(&mut self, reset_ast_weights: bool) {
        self.delay_queue.clear();
        self.seam_trace = [0.0; D_GWT];
        self.prev_seam_trace = [0.0; D_GWT];
        self.recent_links.clear();
        self.ast.last_features = None;
        if reset_ast_weights {
            self.ast = AstPredictor::new();
        }
    }

    /// Observa la difusión GWT de Capa 1 en `current_tick`, aplica el retardo de la estela
    /// consciente (`delay_ticks`), cose el parpadeo con el rastro previo y actualiza el AST.
    pub fn observe_and_register(
        &mut self,
        current_tick: usize,
        broadcast: GwtBroadcast,
        habituation_summary: &[f64; K_MODULES],
        energy_level: f64,
        energy_draw: f64,
    ) -> AstSchemaPacket {
        self.delay_queue
            .push_back((broadcast, *habituation_summary));

        // Solo emerge a la conciencia primaria cuando alcanzó el retardo de la estela (t - physical >= delay)
        let ready = self
            .delay_queue
            .front()
            .is_some_and(|(b, _)| current_tick >= b.physical_tick + self.delay_ticks);

        self.prev_seam_trace = self.seam_trace;

        if !ready {
            // Aún viajando por el retardo ~200-300 ms: el hilo sostiene la huella anterior
            for v in &mut self.seam_trace {
                *v *= 1.0 - 0.15 * self.seam_kappa;
            }
            let cont = 0.5 * (cosine_sim(&self.seam_trace, &self.prev_seam_trace) + 1.0);
            return AstSchemaPacket {
                tick: current_tick,
                link: None,
                seam_trace: self.seam_trace,
                prev_seam_trace: self.prev_seam_trace,
                seam_continuity: cont,
                predicted_next_focus_probs: self.ast.last_pred_probs,
                predicted_next_focus: self.last_registered_module,
                prev_focus_prediction_correct: None,
                ast_self_surprise: 0.25,
                predicted_certainty: 0.5,
                predicted_energy_draw: energy_draw,
                observed_branch_disagreement: 0.0,
                observed_epistemic_gain: 0.0,
                observed_source: SourceTag::AutonomousInquiry,
            };
        }

        let (b, b_ior) = self.delay_queue.pop_front().expect("ready queue front");
        let observed_delay = current_tick.saturating_sub(b.physical_tick);

        // 2. Costura temporal (hilo que cose los parpadeos sucesivos)
        for i in 0..D_GWT {
            self.seam_trace[i] =
                (1.0 - self.seam_kappa) * self.prev_seam_trace[i] + self.seam_kappa * b.code[i];
        }
        let seam_continuity = if self.prev_seam_trace.iter().all(|&x| x.abs() < 1e-12) {
            1.0
        } else {
            0.5 * (cosine_sim(&self.seam_trace, &self.prev_seam_trace) + 1.0)
        };

        // 3. Registro explícito del vínculo Yo–Objeto (si AST está activo)
        let self_hash = sha256_f64_slice(&self.seam_trace)[..16].to_string();
        let was_reflex = b.reflex.is_some();
        if was_reflex {
            self.reflex_echoes_registered += 1;
            self.reflex_delay_sum += observed_delay;
        }

        let link = SelfObjectLink {
            self_state_hash: self_hash,
            physical_ignition_tick: b.physical_tick,
            conscious_registration_tick: current_tick,
            echo_delay_observed: observed_delay,
            focus_module: b.winner_module,
            object_code: b.code,
            object_class: b.pred_class,
            primary_certainty: b.raw_confidence,
            source: b.source,
            open_doubts: (0.65 * b.branch_disagreement + 0.35 * (1.0 - b.kuramoto_coherence))
                .clamp(0.0, 1.0),
            was_reflexive_afterimage: was_reflex,
        };

        if self.recent_links.len() >= 24 {
            self.recent_links.pop_front();
        }
        self.recent_links.push_back(link.clone());
        self.last_registered_module = b.winner_module;

        // 4. Esquema de Atención Predictivo (AST): aprender a predecir el propio foco siguiente
        let (prev_correct, ast_surprise, pred_probs, pred_focus, pred_cert, pred_energy) = if self
            .enable_ast
        {
            let (corr, surp) =
                self.ast
                    .learn_from_observed(b.winner_module, b.raw_confidence, energy_draw, 0.42);
            let feats = AstPredictor::build_features(
                &self.seam_trace,
                b.winner_module,
                &b_ior,
                b.raw_confidence,
                b.branch_disagreement,
                energy_level,
                b.epistemic_gain,
                b.source,
                b.prediction_error,
            );
            let (pp, pf, pc, pe) = self.ast.predict_next(feats);
            (corr, surp, pp, pf, pc, pe)
        } else {
            // Ablación `No_AST_Layer2`: sin modelo interno predictivo ni registro del vínculo
            let unif = [1.0 / K_MODULES as f64; K_MODULES];
            let corr = self.ast.last_features.map(|_| false);
            self.ast.last_features = Some([0.0; D_AST_FEAT]);
            (corr, 1.0, unif, (b.winner_module + 1) % K_MODULES, 0.5, 0.5)
        };

        AstSchemaPacket {
            tick: current_tick,
            link: if self.enable_ast { Some(link) } else { None },
            seam_trace: self.seam_trace,
            prev_seam_trace: self.prev_seam_trace,
            seam_continuity,
            predicted_next_focus_probs: pred_probs,
            predicted_next_focus: pred_focus,
            prev_focus_prediction_correct: prev_correct,
            ast_self_surprise: ast_surprise,
            predicted_certainty: pred_cert,
            predicted_energy_draw: pred_energy,
            observed_branch_disagreement: if self.enable_ast {
                b.branch_disagreement
            } else {
                0.0
            },
            observed_epistemic_gain: b.epistemic_gain,
            observed_source: b.source,
        }
    }
}
