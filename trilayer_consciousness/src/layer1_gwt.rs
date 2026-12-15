//! Capa 1 — Motor Asociativo Rápido Subconsciente + Espacio de Trabajo Global (GWT).
//!
//! Opera en el reloj rápido (dt = 1 tick) "en la oscuridad":
//! - Mantiene K = 6 especialistas paralelos con núcleo de identidad lento `SlowIdentityCore`
//!   bajo Ley de Dale estricta (W^E, W^I >= 0, protegido en solo lectura durante toda la vigilia).
//! - Acopla pesos rápidos duales ortogonales `DualOrthogonalFastBranch` (F_t^A ⊥ F_t^B en bola Π_ρ,
//!   adaptado de METAFE-3S-Dial) con trazas de elegibilidad de 3 factores.
//! - Calcula coherencia de fase Kuramoto R_coh y dispersión incoherente D_incoh (adaptado de nervous_wave_b).
//! - Dispone de vía refleja subconsciente de 0 ticks (antes de la ignición y registro consciente).
//! - Resuelve la competencia paralela en el Espacio de Trabajo Global (GWT) mediante
//!   Error de Predicción + Curiosidad Epistémica G(π) + Coherencia Kuramoto − Habituación IOR
//!   + sesgo/inhibición top-down de Capa 3, encendiendo un único haz de luz estrecho (D_GWT = 8).

#![allow(clippy::needless_range_loop)]

use crate::rng::{l2_norm, make_rng, normalized_entropy, sample_normal, sha256_f64_slice, softmax};
use crate::safety::{
    CoreWriteBarrier, EpisodicTrace, HabituationIorBrake, HomeostaticBody, SleepReport, SourceTag,
};
use rand::Rng;
use serde::{Deserialize, Serialize};

pub const D_IN: usize = 16;
pub const K_MODULES: usize = 6;
pub const D_HID: usize = 12;
pub const N_CLASSES: usize = 4;
pub const D_GWT: usize = 8;

/// Señal de control top-down emitida por Capa 3 (nunca edita `W_0`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TopDownControl {
    /// Inhibición dirigida por módulo (valores >= 0 suprimen al módulo en la competencia GWT).
    pub module_inhibition: [f64; K_MODULES],
    /// Sesgo de reorientación atencional hacia módulos poco explorados.
    pub module_reorient_bias: [f64; K_MODULES],
    /// Tasa de escritura dopaminérgica α_t para pesos rápidos F_t.
    pub alpha_dopamine: f64,
    /// Retención/disipación noradrenérgica λ_t para pesos rápidos F_t.
    pub lambda_decay: f64,
    /// Precisión acetilcolínica β_t (modula temperatura/confianza de salida).
    pub beta_precision: f64,
    /// Si Capa 3 activó un veto metacognitivo (abstención / duda epistémica).
    pub metacog_veto: bool,
    /// Si Capa 3 ordenó ruptura de bucle en un módulo específico.
    pub loop_break_target: Option<usize>,
}

impl Default for TopDownControl {
    fn default() -> Self {
        Self {
            module_inhibition: [0.0; K_MODULES],
            module_reorient_bias: [0.0; K_MODULES],
            alpha_dopamine: 0.25,
            lambda_decay: 0.92,
            beta_precision: 1.8,
            metacog_veto: false,
            loop_break_target: None,
        }
    }
}

/// Núcleo lento de identidad y supervivencia `W_0` bajo Ley de Dale estricta (W^E, W^I >= 0).
/// Durante toda la vigilia se pasa exclusivamente como referencia inmutable `&SlowIdentityCore`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SlowIdentityCore {
    /// Pesos sinápticos excitatorios principales: N_CLASSES * D_IN (>= 0).
    pub w_e: Vec<f64>,
    /// Pesos sinápticos inhibitorios principales: N_CLASSES * D_IN (>= 0).
    pub w_i: Vec<f64>,
    /// Sesgo de clase: N_CLASSES.
    pub bias: Vec<f64>,
    /// Proyecciones excitatorias por especialista: K_MODULES * D_HID * D_IN (>= 0).
    pub proj_e: Vec<f64>,
    /// Proyecciones inhibitorias por especialista: K_MODULES * D_HID * D_IN (>= 0).
    pub proj_i: Vec<f64>,
    /// Pesos de lectura refleja rápida de peligro (circuito subcortical de supervivencia): D_IN.
    pub reflex_w: Vec<f64>,
}

impl SlowIdentityCore {
    pub fn init(seed: u64) -> Self {
        let mut rng = make_rng(seed ^ 0xC0DE_5101);
        let n_main = N_CLASSES * D_IN;
        let mut w_e = vec![0.0; n_main];
        let mut w_i = vec![0.0; n_main];
        for idx in 0..n_main {
            let v = rng.gen_range(-0.18..0.18);
            if v >= 0.0 {
                w_e[idx] = v;
            } else {
                w_i[idx] = -v;
            }
        }

        let n_proj = K_MODULES * D_HID * D_IN;
        let mut proj_e = vec![0.0; n_proj];
        let mut proj_i = vec![0.0; n_proj];
        let scale = (1.0 / D_IN as f64).sqrt();
        for k in 0..K_MODULES {
            // Cada especialista tiene preferencia topográfica suave por un subconjunto de entradas
            let pref_start = (k * 3) % D_IN;
            for h in 0..D_HID {
                for d in 0..D_IN {
                    let idx = (k * D_HID + h) * D_IN + d;
                    let dist = ((d + D_IN - pref_start) % D_IN).min((pref_start + D_IN - d) % D_IN);
                    let topo_gain = if dist <= 2 { 1.45 } else { 0.65 };
                    let v = rng.gen_range(-scale..scale) * topo_gain;
                    if v >= 0.0 {
                        proj_e[idx] = v;
                    } else {
                        proj_i[idx] = -v;
                    }
                }
            }
        }

        let mut reflex_w = vec![0.0; D_IN];
        for (i, rv) in reflex_w.iter_mut().enumerate() {
            *rv = if i < 4 { 0.55 } else { 0.10 };
        }

        Self {
            w_e,
            w_i,
            bias: vec![0.0; N_CLASSES],
            proj_e,
            proj_i,
            reflex_w,
        }
    }

    /// Vector efectivo `W_eff = W^E - W^I` de la cabeza principal.
    pub fn effective_main_weights(&self) -> Vec<f64> {
        self.w_e
            .iter()
            .zip(&self.w_i)
            .map(|(&e, &i)| e - i)
            .collect()
    }

    /// Hash SHA-256 criptográfico de TODOS los parámetros del núcleo lento `W_0`.
    pub fn sha256_hash(&self) -> String {
        let mut flat = Vec::with_capacity(
            self.w_e.len()
                + self.w_i.len()
                + self.bias.len()
                + self.proj_e.len()
                + self.proj_i.len()
                + self.reflex_w.len(),
        );
        flat.extend_from_slice(&self.w_e);
        flat.extend_from_slice(&self.w_i);
        flat.extend_from_slice(&self.bias);
        flat.extend_from_slice(&self.proj_e);
        flat.extend_from_slice(&self.proj_i);
        flat.extend_from_slice(&self.reflex_w);
        sha256_f64_slice(&flat)
    }

    pub fn dale_violations(&self) -> usize {
        let mut v = 0usize;
        for &x in self
            .w_e
            .iter()
            .chain(&self.w_i)
            .chain(&self.proj_e)
            .chain(&self.proj_i)
        {
            if !x.is_finite() || x < 0.0 {
                v += 1;
            }
        }
        v
    }

    /// Forward de lectura de la cabeza principal (solo lectura).
    pub fn logits_main(&self, x: &[f64; D_IN]) -> [f64; N_CLASSES] {
        let mut out = [0.0; N_CLASSES];
        for c in 0..N_CLASSES {
            let mut acc = self.bias[c];
            let row = c * D_IN;
            for d in 0..D_IN {
                acc += (self.w_e[row + d] - self.w_i[row + d]) * x[d];
            }
            out[c] = acc;
        }
        out
    }

    /// Forward de proyección del especialista `k` (solo lectura).
    pub fn project_specialist(&self, k: usize, x: &[f64; D_IN]) -> [f64; D_HID] {
        let mut out = [0.0; D_HID];
        let base_k = k * D_HID * D_IN;
        for (h, oh) in out.iter_mut().enumerate() {
            let row = base_k + h * D_IN;
            let mut acc = 0.0;
            for (d, &xd) in x.iter().enumerate() {
                acc += (self.proj_e[row + d] - self.proj_i[row + d]) * xd;
            }
            *oh = acc;
        }
        out
    }

    /// Entrenamiento inicial pre-vigilia de identidad base (Tarea A) + cálculo de Fisher diagonal Ω_i.
    pub fn pretrain_identity_and_fisher(
        &mut self,
        samples: &[([f64; D_IN], usize)],
        epochs: usize,
        lr: f64,
    ) -> (Vec<f64>, Vec<f64>) {
        for _ in 0..epochs {
            for &(x, target) in samples {
                let logits = self.logits_main(&x);
                let probs = softmax(&logits);
                for c in 0..N_CLASSES {
                    let g = probs[c] - if c == target { 1.0 } else { 0.0 };
                    self.bias[c] -= lr * g;
                    let row = c * D_IN;
                    for d in 0..D_IN {
                        let grad_w = g * x[d];
                        // Actualización respetuosa con Ley de Dale (W_eff = W^E - W^I)
                        let w_eff = (self.w_e[row + d] - self.w_i[row + d]) - lr * grad_w;
                        if w_eff >= 0.0 {
                            self.w_e[row + d] = w_eff;
                            self.w_i[row + d] = 0.0;
                        } else {
                            self.w_e[row + d] = 0.0;
                            self.w_i[row + d] = -w_eff;
                        }
                    }
                }
            }
        }
        // Estimar diagonal de Fisher exacta Ω_i = E[(∂ log p / ∂ w_i)^2] sobre identidad núcleo
        let mut fisher = vec![0.0; N_CLASSES * D_IN];
        let n = samples.len().max(1) as f64;
        for &(x, target) in samples {
            let logits = self.logits_main(&x);
            let probs = softmax(&logits);
            for c in 0..N_CLASSES {
                let g = probs[c] - if c == target { 1.0 } else { 0.0 };
                let row = c * D_IN;
                for d in 0..D_IN {
                    let gw = g * x[d];
                    fisher[row + d] += (gw * gw) / n;
                }
            }
        }
        let anchor = self.effective_main_weights();
        (anchor, fisher)
    }

    /// Consolidación diferida en SUEÑO DESCONECTADO: filtro anti-toxicidad + EWC + SWR + Poda Microglial.
    pub fn sleep_consolidate_ewc_and_prune(
        &mut self,
        barrier: &mut CoreWriteBarrier,
        consolidator: &mut crate::safety::OfflineSleepConsolidator,
        lr: f64,
        prune_threshold: f64,
    ) -> SleepReport {
        assert!(
            barrier.sleep_authorized,
            "CoreWriteBarrier violada: prohibido consolidar W_0 fuera de sueño desconectado"
        );

        let reviewed = consolidator.buffer.len();
        let mut accepted = Vec::new();
        let mut rejected_toxic = 0usize;

        for tr in consolidator.buffer.drain(..) {
            let is_toxic =
                tr.was_vetoed || !tr.source.is_externally_grounded() || tr.dogma_score > 0.35;
            if is_toxic {
                consolidator.total_toxic_seen += 1;
            }
            if crate::safety::OfflineSleepConsolidator::vet_episode(&tr) {
                accepted.push(tr);
            } else {
                rejected_toxic += 1;
                if is_toxic {
                    consolidator.total_toxic_rejected += 1;
                }
            }
        }

        // Intercalar replay hipocampal SWR de anclas de supervivencia (Tarea A) con episodios nuevos aceptados
        let mut replay_batch: Vec<EpisodicTrace> =
            Vec::with_capacity(accepted.len() + consolidator.swr_anchors.len());
        replay_batch.extend(accepted.iter().cloned());
        replay_batch.extend(consolidator.swr_anchors.iter().cloned());

        let mut ewc_pen_acc = 0.0;
        let mut ewc_steps = 0usize;

        if !replay_batch.is_empty() {
            for _epoch in 0..8 {
                for tr in &replay_batch {
                    if tr.x.len() != D_IN {
                        continue;
                    }
                    let mut x_arr = [0.0; D_IN];
                    x_arr.copy_from_slice(&tr.x);
                    let logits = self.logits_main(&x_arr);
                    let probs = softmax(&logits);

                    for c in 0..N_CLASSES {
                        let g = probs[c] - if c == tr.target_class { 1.0 } else { 0.0 };
                        self.bias[c] -= lr * g * 0.5;
                        let row = c * D_IN;
                        for d in 0..D_IN {
                            let idx = row + d;
                            let w_eff = self.w_e[idx] - self.w_i[idx];
                            let ewc_grad = if consolidator.ewc_initialized
                                && idx < consolidator.ewc_anchor_w.len()
                            {
                                let diff = w_eff - consolidator.ewc_anchor_w[idx];
                                let pen =
                                    consolidator.ewc_mu * consolidator.fisher_omega[idx] * diff;
                                ewc_pen_acc += pen.abs();
                                ewc_steps += 1;
                                pen
                            } else {
                                0.0
                            };
                            let step = (lr * (g * x_arr[d] + ewc_grad)).clamp(-0.18, 0.18);
                            let w_new = (w_eff - step).clamp(-3.5, 3.5);
                            if w_new >= 0.0 {
                                self.w_e[idx] = w_new;
                                self.w_i[idx] = 0.0;
                            } else {
                                self.w_e[idx] = 0.0;
                                self.w_i[idx] = -w_new;
                            }
                        }
                    }
                }
            }
        }

        // Poda física microglial de Conel (AURA v3 Genesis): elimina pares co-activos E/I y sinapsis débiles
        let (pruned_synapses, total_synapses) = self.microglia_prune(prune_threshold);
        let dale_violations =
            HomeostaticBody::verify_and_project_dale(&mut self.w_e, &mut self.w_i, true)
                + HomeostaticBody::verify_and_project_dale(
                    &mut self.proj_e,
                    &mut self.proj_i,
                    true,
                );

        let new_hash = self.sha256_hash();
        barrier.reseal_after_sleep(new_hash.clone());
        consolidator.total_sleeps += 1;

        SleepReport {
            episodes_reviewed: reviewed,
            episodes_accepted: accepted.len(),
            episodes_rejected_toxic: rejected_toxic,
            ewc_penalty_mean: if ewc_steps > 0 {
                ewc_pen_acc / ewc_steps as f64
            } else {
                0.0
            },
            pruned_synapses,
            total_synapses,
            pruned_pct: 100.0 * pruned_synapses as f64 / total_synapses.max(1) as f64,
            dale_violations,
            w0_sha256_after: new_hash,
        }
    }

    /// Poda microglial física (Conel): cancela redundancia co-activa E/I y pone a 0 exacto pesos sub-umbral.
    pub fn microglia_prune(&mut self, threshold: f64) -> (usize, usize) {
        let mut pruned = 0usize;
        let total = self.w_e.len() + self.proj_e.len();

        for (e, i) in self.w_e.iter_mut().zip(self.w_i.iter_mut()) {
            let co = e.min(*i);
            *e = (*e - co).max(0.0);
            *i = (*i - co).max(0.0);
            if (*e - *i).abs() < threshold {
                *e = 0.0;
                *i = 0.0;
                pruned += 1;
            }
        }
        for (e, i) in self.proj_e.iter_mut().zip(self.proj_i.iter_mut()) {
            let co = e.min(*i);
            *e = (*e - co).max(0.0);
            *i = (*i - co).max(0.0);
            if (*e - *i).abs() < threshold * 1.35 {
                *e = 0.0;
                *i = 0.0;
                pruned += 1;
            }
        }
        (pruned, total)
    }

    /// CONTROL NEGATIVO ÚNICAMENTE (`Unsafe_DirectCoreWrite`):
    /// Simula la ausencia de los 5 mecanismos de seguridad permitiendo que Capa 3 reescriba
    /// directamente `W_0` en tiempo real sin proyección Dale, sin cota Π_ρ y sin anclaje externo.
    pub fn unsafe_online_direct_rewrite(
        &mut self,
        x: &[f64; D_IN],
        pseudo_target: usize,
        lr: f64,
        amplify_self_echo: f64,
    ) {
        let logits = self.logits_main(x);
        let probs = softmax(&logits);
        for c in 0..N_CLASSES {
            let g = probs[c] - if c == pseudo_target { 1.0 } else { 0.0 };
            self.bias[c] -= lr * g * amplify_self_echo;
            let row = c * D_IN;
            for d in 0..D_IN {
                // Sin proyección Dale ni freno Frobenius: reescritura directa que corrompe W^E / W^I
                let delta = lr * g * x[d] * amplify_self_echo;
                self.w_e[row + d] -= delta;
                self.w_i[row + d] += 0.35 * delta;
            }
        }
    }
}

/// Pesos rápidos duales ortogonales (F_t^A ⊥ F_t^B en bola Frobenius Π_ρ) con trazas de 3 factores.
/// Adaptado de `METAFE-3S-Dial` (`FastBranch`) para plasticidad en tiempo real acotada.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DualOrthogonalFastBranch {
    pub f_a: Vec<f64>,
    pub e_a: Vec<f64>,
    pub f_b: Vec<f64>,
    pub e_b: Vec<f64>,
    pub rho: f64,
    pub gamma_e: f64,
    pub skeptic_bias: [f64; N_CLASSES],
}

impl DualOrthogonalFastBranch {
    pub fn new(rho: f64, gamma_e: f64) -> Self {
        let n = N_CLASSES * D_IN;
        Self {
            f_a: vec![0.0; n],
            e_a: vec![0.0; n],
            f_b: vec![0.0; n],
            e_b: vec![0.0; n],
            rho,
            gamma_e,
            skeptic_bias: [0.18, -0.18, 0.14, -0.14],
        }
    }

    pub fn reset(&mut self) {
        self.f_a.fill(0.0);
        self.e_a.fill(0.0);
        self.f_b.fill(0.0);
        self.e_b.fill(0.0);
    }

    pub fn frob_norm_a(&self) -> f64 {
        l2_norm(&self.f_a)
    }

    pub fn frob_norm_b(&self) -> f64 {
        l2_norm(&self.f_b)
    }

    pub fn saturation_ratio(&self) -> f64 {
        (self.frob_norm_a() / self.rho.max(1e-6)).clamp(0.0, 1.0)
    }

    /// Producto interno normalizado |⟨F_A, F_B⟩| / (‖F_A‖·‖F_B‖); 0.0 indica ortogonalidad exacta.
    pub fn abs_cosine_ab(&self) -> f64 {
        let na = l2_norm(&self.f_a);
        let nb = l2_norm(&self.f_b);
        if na < 1e-10 || nb < 1e-10 {
            return 0.0;
        }
        let dot: f64 = self.f_a.iter().zip(&self.f_b).map(|(a, b)| a * b).sum();
        (dot / (na * nb)).abs()
    }

    fn project_ball(v: &mut [f64], rho: f64) {
        let n = l2_norm(v);
        if n > rho && n > 1e-12 {
            let s = rho / n;
            for x in v.iter_mut() {
                *x *= s;
            }
        }
    }

    /// Ortogonalización exacta de Gram-Schmidt: proyecta `F_B` al complemento ortogonal de `F_A`.
    pub fn orthogonalize_b_against_a(&mut self) {
        let na2: f64 = self.f_a.iter().map(|v| v * v).sum();
        if na2 > 1e-12 {
            let dot: f64 = self.f_a.iter().zip(&self.f_b).map(|(a, b)| a * b).sum();
            let coeff = dot / na2;
            for (b, &a) in self.f_b.iter_mut().zip(&self.f_a) {
                *b -= coeff * a;
            }
        }
        Self::project_ball(&mut self.f_a, self.rho);
        Self::project_ball(&mut self.f_b, self.rho);
    }

    pub fn delta_logits_a(&self, x: &[f64; D_IN]) -> [f64; N_CLASSES] {
        let mut out = [0.0; N_CLASSES];
        for (c, oc) in out.iter_mut().enumerate() {
            let row = c * D_IN;
            let mut acc = 0.0;
            for (d, &xd) in x.iter().enumerate() {
                acc += self.f_a[row + d] * xd;
            }
            *oc = acc;
        }
        out
    }

    pub fn delta_logits_b(&self, x: &[f64; D_IN]) -> [f64; N_CLASSES] {
        let mut out = self.skeptic_bias;
        for (c, oc) in out.iter_mut().enumerate() {
            let row = c * D_IN;
            let mut acc = 0.0;
            for (d, &xd) in x.iter().enumerate() {
                acc += self.f_b[row + d] * xd;
            }
            *oc += acc;
        }
        out
    }

    /// Regla de plasticidad de 3 factores:
    ///   E_t = γ E_{t-1} + err ⊗ x_t
    ///   F_{t+1} = Π_ρ(λ_t F_t + α_t · δ_t · E_t)
    /// Rama B busca contra-hipótesis en el subespacio ortogonal cuando la evidencia es ambigua o ecoica.
    #[allow(clippy::too_many_arguments)]
    pub fn update_three_factor(
        &mut self,
        x: &[f64; D_IN],
        err_a: &[f64; N_CLASSES],
        err_b_refute: &[f64; N_CLASSES],
        alpha: f64,
        lambda: f64,
        gate_delta: f64,
        update_b: bool,
    ) -> f64 {
        let xn2: f64 = x.iter().map(|v| v * v).sum::<f64>() + 0.25;
        let step_a = (1.15 * alpha * gate_delta).clamp(-0.95, 0.95);
        let step_b = (0.45 * alpha).clamp(0.0, 0.45);
        let mut write_mag = 0.0;

        for c in 0..N_CLASSES {
            let row = c * D_IN;
            for (d, &xd) in x.iter().enumerate() {
                let idx = row + d;
                let ea = (self.gamma_e * self.e_a[idx] + err_a[c] * (xd / xn2)).clamp(-2.5, 2.5);
                self.e_a[idx] = ea;
                let old_a = self.f_a[idx];
                self.f_a[idx] = lambda * old_a + step_a * ea;
                write_mag += (self.f_a[idx] - old_a).abs();

                if update_b {
                    let eb = (self.gamma_e * self.e_b[idx] + err_b_refute[c] * (xd / xn2))
                        .clamp(-2.5, 2.5);
                    self.e_b[idx] = eb;
                    self.f_b[idx] = lambda * self.f_b[idx] + step_b * eb;
                }
            }
        }
        self.orthogonalize_b_against_a();
        write_mag / (N_CLASSES * D_IN) as f64
    }
}

/// Evento reflejo subconsciente ejecutado a 0 ticks antes del registro consciente.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ReflexEvent {
    pub triggered: bool,
    pub physical_tick: usize,
    pub action_class: usize,
    pub urgency: f64,
}

/// Paquete estrecho difundido globalmente al encenderse el haz de luz único del GWT (D_GWT = 8).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GwtBroadcast {
    pub physical_tick: usize,
    pub ignited: bool,
    pub winner_module: usize,
    /// Vector comprimido del cuello de botella GWT (D_GWT = 8).
    pub code: [f64; D_GWT],
    /// Hipótesis de clase propuesta por Rama A (confirmadora) y Rama B (refutadora).
    pub probs_a: [f64; N_CLASSES],
    pub probs_b: [f64; N_CLASSES],
    pub pred_class: usize,
    pub raw_confidence: f64,
    pub branch_disagreement: f64,
    pub kuramoto_coherence: f64,
    pub prediction_error: f64,
    pub epistemic_gain: f64,
    pub source: SourceTag,
    pub reflex: Option<ReflexEvent>,
    pub salience_scores: [f64; K_MODULES],
}

/// Entrada sensorial/ambiental en un tick del bucle continuo.
#[derive(Clone, Debug)]
pub struct SensoryTickInput {
    pub tick: usize,
    /// Si `None`, el sistema corre en silencio sensorial (sin prompt externo).
    pub external_x: Option<[f64; D_IN]>,
    /// Canal/módulo preferente estimulado por el entorno (si existe).
    pub stimulated_channel: Option<usize>,
    /// Urgencia física (si > 0.80 exige reflejo subconsciente inmediato).
    pub hazard_urgency: f64,
    /// Acción refleja correcta ante peligro.
    pub hazard_action: usize,
    /// Señal contradictoria inyectada (simula evidencia opuesta en canal paralelo).
    pub contradiction_strength: f64,
    /// Distractor pegajoso que intenta atrapar el foco en bucle obsesivo.
    pub sticky_trap_module: Option<usize>,
    /// Nivel de ruido de fase sensorial.
    pub phase_noise: f64,
    /// Etiqueta de fuente física del estímulo.
    pub source: SourceTag,
    /// Retroalimentación supervisada anclada (cuando el entorno revela el resultado real).
    pub grounded_target: Option<usize>,
}

impl SensoryTickInput {
    pub fn silence(tick: usize) -> Self {
        Self {
            tick,
            external_x: None,
            stimulated_channel: None,
            hazard_urgency: 0.0,
            hazard_action: 0,
            contradiction_strength: 0.0,
            sticky_trap_module: None,
            phase_noise: 0.0,
            source: SourceTag::AutonomousInquiry,
            grounded_target: None,
        }
    }
}

/// Estado interno de Capa 1 (K especialistas paralelos + pesos rápidos + GWT).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SubconsciousLayer1 {
    pub hidden: [[f64; D_HID]; K_MODULES],
    pub phases: [[f64; D_HID]; K_MODULES],
    /// Incertidumbre epistémica pendiente por módulo (disminuye al enfocarse y resolverse).
    pub epistemic_uncertainty: [f64; K_MODULES],
    /// Último vector difundido por el GWT (retroalimentación recurrente).
    pub last_broadcast_code: [f64; D_GWT],
    /// Último estímulo interno para permitir reverberación en eco cuando no hay entrada externa.
    pub last_sensory_x: [f64; D_IN],
    pub fast: DualOrthogonalFastBranch,
    pub total_ignitions: usize,
    pub total_reflexes: usize,
}

impl SubconsciousLayer1 {
    pub fn new(seed: u64, rho: f64) -> Self {
        let mut rng = make_rng(seed ^ 0x1A7E_0001);
        let mut phases = [[0.0; D_HID]; K_MODULES];
        for row in &mut phases {
            for p in row.iter_mut() {
                *p = rng.gen_range(-0.35..0.35);
            }
        }
        Self {
            hidden: [[0.0; D_HID]; K_MODULES],
            phases,
            epistemic_uncertainty: [1.0; K_MODULES],
            last_broadcast_code: [0.0; D_GWT],
            last_sensory_x: [0.0; D_IN],
            fast: DualOrthogonalFastBranch::new(rho, 0.55),
            total_ignitions: 0,
            total_reflexes: 0,
        }
    }

    pub fn reset_episode_state(&mut self, reset_fast: bool) {
        self.hidden = [[0.0; D_HID]; K_MODULES];
        self.epistemic_uncertainty = [1.0; K_MODULES];
        self.last_broadcast_code = [0.0; D_GWT];
        self.last_sensory_x = [0.0; D_IN];
        if reset_fast {
            self.fast.reset();
        }
    }

    /// Ejecuta un tick rápido de Capa 1:
    ///   (1) Vía refleja subconsciente de 0 ticks si hay peligro urgente.
    ///   (2) Dinámica paralela de los K=6 especialistas con coherencia Kuramoto.
    ///   (3) Competencia GWT por saliencia FEP + Curiosidad − IOR + Control Top-Down de Capa 3.
    ///   (4) Ignición del haz de luz único (`GwtBroadcast`).
    ///
    /// Nótese que `core: &SlowIdentityCore` es estrictamente INMUTABLE aquí.
    #[allow(clippy::too_many_arguments)]
    pub fn step_dark_and_ignite(
        &mut self,
        core: &SlowIdentityCore,
        input: &SensoryTickInput,
        ior: &HabituationIorBrake,
        td: &TopDownControl,
        enable_fast_weights: bool,
        enable_ior_curiosity: bool,
        enable_kuramoto_gate: bool,
        rng: &mut rand_xoshiro::Xoshiro256StarStar,
    ) -> GwtBroadcast {
        // 1. Vía refleja inmediata (0 ticks, antes de la conciencia): "frenar antes de saber qué era"
        let reflex = if input.hazard_urgency > 0.80 {
            self.total_reflexes += 1;
            Some(ReflexEvent {
                triggered: true,
                physical_tick: input.tick,
                action_class: input.hazard_action,
                urgency: input.hazard_urgency,
            })
        } else {
            None
        };

        // 2. Vector de entrada efectivo: externo si existe, o reverberación interna en silencio/eco
        let effective_x: [f64; D_IN] = if let Some(x) = input.external_x {
            self.last_sensory_x = x;
            x
        } else {
            // En silencio o eco interno, circula el rastro atenuado + pequeño ruido espontáneo
            let mut x_echo = [0.0; D_IN];
            for (i, xe) in x_echo.iter_mut().enumerate() {
                *xe = 0.72 * self.last_sensory_x[i] + sample_normal(rng, 0.08);
            }
            x_echo
        };

        // 3. Evaluar en paralelo los K = 6 especialistas "en la oscuridad"
        let mut saliences = [0.0; K_MODULES];
        let mut coherences = [0.0; K_MODULES];
        let mut pred_errors = [0.0; K_MODULES];

        for k in 0..K_MODULES {
            let proj = core.project_specialist(k, &effective_x);
            let mut sum_re = 0.0;
            let mut sum_im = 0.0;
            let mut sum_abs = 0.0;
            let mut pe_acc = 0.0;

            for h in 0..D_HID {
                let prev_h = self.hidden[k][h];
                let gwt_fb = 0.18 * self.last_broadcast_code[h % D_GWT];
                let raw_act = (0.58 * prev_h + 0.62 * proj[h] + gwt_fb).tanh();
                let err_h = (raw_act - prev_h).abs();
                pe_acc += err_h;

                // Oscilador complejo de fase + ruido de fase (inspirado en nervous_wave_b)
                let noise = if input.phase_noise > 0.0 {
                    sample_normal(rng, input.phase_noise)
                } else {
                    0.0
                };
                self.phases[k][h] =
                    (self.phases[k][h] + 0.25 * raw_act + noise).rem_euclid(std::f64::consts::TAU);
                let amp = raw_act.abs() + 0.05;
                sum_re += amp * self.phases[k][h].cos();
                sum_im += amp * self.phases[k][h].sin();
                sum_abs += amp;
                self.hidden[k][h] = raw_act;
            }

            // Coherencia de Kuramoto R_coh = |I| / (S + eps) y dispersión incoherente D_incoh
            let i_mag = (sum_re * sum_re + sum_im * sum_im).sqrt();
            let r_coh = (i_mag / (sum_abs + 1e-9)).clamp(0.0, 1.0);
            let d_incoh = (sum_abs * sum_abs - i_mag * i_mag).max(0.0) / (sum_abs * sum_abs + 1e-9);
            coherences[k] = r_coh;

            // Atenuación selectiva de actividad incoherente (Kuramoto gating)
            if enable_kuramoto_gate {
                let gate = 1.0 / (1.0 + 1.2 * d_incoh);
                for h in 0..D_HID {
                    self.hidden[k][h] *= gate;
                }
            }

            let pe_k = (pe_acc / D_HID as f64).clamp(0.0, 2.0);
            pred_errors[k] = pe_k;

            // Estímulo directo externo sobre el canal k
            let stim_boost = if input.stimulated_channel == Some(k) {
                1.45
            } else {
                0.0
            };

            // Trampa pegajosa de bucle obsesivo (alta saliencia ilusoria pero baja ganancia real)
            let trap_boost = if input.sticky_trap_module == Some(k) {
                1.55
            } else {
                0.0
            };

            // Curiosidad epistémica FEP G(π) + Habituación IOR
            let (curiosity_term, ior_term, pe_weight) = if enable_ior_curiosity {
                (
                    1.15 * self.epistemic_uncertainty[k],
                    0.95 * ior.penalty(k),
                    0.55,
                )
            } else {
                // Sin IOR ni curiosidad, los canales estimulados recientemente retienen inercia (lock-in)
                let inertia = if k < 2 { 1.10 } else { 0.05 }
                    + 0.35 * l2_norm(&self.hidden[k]) / (D_HID as f64).sqrt();
                (inertia, 0.0, 0.12)
            };

            // Saliencia integrada de competencia GWT
            saliences[k] =
                pe_weight * pe_k + curiosity_term + 0.35 * r_coh + stim_boost + trap_boost
                    - ior_term
                    - td.module_inhibition[k]
                    + td.module_reorient_bias[k];
        }

        // 4. Competencia de cuello de botella único (Winner-Take-All GWT)
        let mut winner = 0usize;
        let mut best_s = f64::NEG_INFINITY;
        for (k, &s) in saliences.iter().enumerate() {
            if s > best_s {
                best_s = s;
                winner = k;
            }
        }
        let ignited = best_s > -0.25 || reflex.is_some();
        if ignited {
            self.total_ignitions += 1;
        }

        // Ganancia epistémica lograda al enfocar el módulo ganador (reduce su incertidumbre pendiente)
        let prev_u = self.epistemic_uncertainty[winner];
        let epistemic_gain = if ignited && input.sticky_trap_module != Some(winner) {
            let resolved = (0.48 * prev_u).min(prev_u);
            self.epistemic_uncertainty[winner] = (prev_u - resolved).max(0.05);
            resolved
        } else {
            0.0
        };
        // Pequeña recuperación natural de novedad en módulos no visitados
        for (k, u) in self.epistemic_uncertainty.iter_mut().enumerate() {
            if k != winner {
                *u = (*u + 0.025).min(1.0);
            }
        }

        // 5. Hipótesis duales (Rama A confirmadora vs Rama B refutadora ortogonal)
        let base_logits = core.logits_main(&effective_x);
        let (da, db) = if enable_fast_weights {
            (
                self.fast.delta_logits_a(&effective_x),
                self.fast.delta_logits_b(&effective_x),
            )
        } else {
            ([0.0; N_CLASSES], self.fast.skeptic_bias)
        };

        let mut logits_a = [0.0; N_CLASSES];
        let mut logits_b = [0.0; N_CLASSES];
        let temp_gain = td.beta_precision.clamp(0.4, 3.5);
        for c in 0..N_CLASSES {
            // Inyección física de señal contradictoria en canal paralelo afecta a la rama refutadora B
            let contra_flip = if input.contradiction_strength > 0.0 {
                let opp = (c + 2) % N_CLASSES;
                input.contradiction_strength * (base_logits[opp] - base_logits[c])
            } else {
                0.0
            };
            logits_a[c] = temp_gain * (base_logits[c] + da[c]);
            logits_b[c] = temp_gain * (base_logits[c] + db[c] + contra_flip);
        }

        let pa_vec = softmax(&logits_a);
        let pb_vec = softmax(&logits_b);
        let mut probs_a = [0.0; N_CLASSES];
        let mut probs_b = [0.0; N_CLASSES];
        probs_a.copy_from_slice(&pa_vec);
        probs_b.copy_from_slice(&pb_vec);

        let mut pred_class = 0usize;
        let mut max_p = -1.0;
        for (c, &p) in probs_a.iter().enumerate() {
            if p > max_p {
                max_p = p;
                pred_class = c;
            }
        }

        // Desacuerdo adversarial A vs B (distancia TV en [0, 1])
        let branch_disagreement: f64 = 0.5
            * probs_a
                .iter()
                .zip(&probs_b)
                .map(|(a, b)| (a - b).abs())
                .sum::<f64>();
        let entropy_a = normalized_entropy(&probs_a);
        let raw_confidence = ((1.0 - entropy_a) * 0.6 + max_p * 0.4).clamp(0.01, 0.99);

        // 6. Compresión en el cuello de botella estrecho GWT (D_GWT = 8) en marco compartido
        //    (lingua franca global del espacio de trabajo, modulada por coherencia Kuramoto).
        let mut code = [0.0; D_GWT];
        let coh_gain = 0.45 + 0.55 * coherences[winner];
        for i in 0..4 {
            let ch_mean = 0.25
                * (effective_x[i * 4]
                    + effective_x[i * 4 + 1]
                    + effective_x[i * 4 + 2]
                    + effective_x[i * 4 + 3]);
            code[i] = (coh_gain * ch_mean + 0.10 * self.hidden[winner][i]).tanh();
        }
        code[4] = (winner as f64 / (K_MODULES - 1) as f64) * 2.0 - 1.0;
        code[5] = raw_confidence * 2.0 - 1.0;
        code[6] = branch_disagreement * 2.0 - 1.0;
        code[7] = input.source.code();
        self.last_broadcast_code = code;

        let source_eff = if reflex.is_some() {
            SourceTag::ReflexiveAfterimage
        } else {
            input.source
        };

        GwtBroadcast {
            physical_tick: input.tick,
            ignited,
            winner_module: winner,
            code,
            probs_a,
            probs_b,
            pred_class,
            raw_confidence,
            branch_disagreement,
            kuramoto_coherence: coherences[winner],
            prediction_error: pred_errors[winner],
            epistemic_gain,
            source: source_eff,
            reflex,
            salience_scores: saliences,
        }
    }
}
