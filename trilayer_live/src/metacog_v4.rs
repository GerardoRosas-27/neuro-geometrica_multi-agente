//! Expansión Cortical y Metacognitiva de Segundo Orden (`ECHO-AST-3L-LIVE v4`).
//!
//! Implementa sin modificar un solo byte de los crates congelados (`trilayer_consciousness`,
//! `marcus_neurosymbolic`, `aura-engine`):
//!   1. `CorticalResidualHead128`: cabeza cortical no-lineal `128D -> 64D (ReLU6) -> 4` con
//!      Ley de Dale estricta (`W_e >= 0, W_i >= 0`, `16,896` sinapsis Dale en Rust), protección
//!      EWC Fisher y sellado SHA-256 de 64 hex, entrenada EXCLUSIVAMENTE en sueño desconectado.
//!   2. `SecondOrderMetacogCalibrator`: monitor metacognitivo de segundo orden entrenable
//!      (`12D -> 16D tanh + skip lineal -> P(acierto propio)`), alimentado con señales internas
//!      endógenas (nunca etiquetas verdaderas), descomposición epistémica/aleatoria y política
//!      cerrada Nelson–Narens (`FAST_COMMIT` / `VERIFY_AND_CONTRAST` / `ABSTAIN_QUARANTINE`).
//!   3. `compute_metacog_metrics`: auditoría estadística exacta de metacognición fiable:
//!      `AUROC2` (Mann-Whitney con empates), `ECE` (10 bins), `Brier`, `Brier Skill Score`,
//!      `AURC`, `E-AURC`, `SelectiveAcc@70%`, `OOD Abstention` y tabla de fiabilidad por bins.

use rand::Rng;
use serde::{Deserialize, Serialize};
use trilayer_consciousness::layer1_gwt::N_CLASSES;
use trilayer_consciousness::rng::{make_rng, sha256_f64_slice, sigmoid, softmax};

pub const HOPFIELD_DIM: usize = 128;
pub const HOPFIELD_MAX_PROTOS: usize = 4096;
pub const RESIDUAL_HID: usize = 64;
pub const META_FEAT_DIM_V4: usize = 12;
pub const META_FEAT_DIM: usize = 16;
pub const META_HID: usize = 16;
const MAX_META_BUFFER: usize = 1024;
const MAX_AUDIT_WINDOW: usize = 2048;

fn default_one() -> f64 {
    1.0
}

fn default_aci_target() -> f64 {
    0.10
}

fn default_aci_gamma() -> f64 {
    0.12
}

/// Acción metacognitiva de control en bucle cerrado (Nelson & Narens).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum MetaAction {
    FastCommit,
    VerifyAndContrast,
    AbstainQuarantine,
}

impl MetaAction {
    pub fn as_str(&self) -> &'static str {
        match self {
            MetaAction::FastCommit => "FAST_COMMIT",
            MetaAction::VerifyAndContrast => "VERIFY_AND_CONTRAST",
            MetaAction::AbstainQuarantine => "ABSTAIN_QUARANTINE",
        }
    }

    pub fn from_str_lossy(s: &str) -> Self {
        match s {
            "FAST_COMMIT" | "fast_commit" => MetaAction::FastCommit,
            "VERIFY_AND_CONTRAST" | "verify_and_contrast" => MetaAction::VerifyAndContrast,
            _ => MetaAction::AbstainQuarantine,
        }
    }
}

/// Decisión prospectiva pre-consulta (FOK — Feeling of Knowing).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum FokDecision {
    SelfAnswerFromMemory,
    QueryLlmEpistemic,
    AbstainPreQuery,
}

impl FokDecision {
    pub fn as_str(&self) -> &'static str {
        match self {
            FokDecision::SelfAnswerFromMemory => "SELF_ANSWER_FROM_MEMORY",
            FokDecision::QueryLlmEpistemic => "QUERY_LLM_EPISTEMIC",
            FokDecision::AbstainPreQuery => "ABSTAIN_PRE_QUERY",
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FokPrediction {
    pub fok_score: f64,
    pub fok_ood_score: f64,
    pub decision: FokDecision,
    pub estimated_llm_saved: bool,
}

/// Controlador conformal adaptativo en línea (Adaptive Conformal Inference, Gibbs & Candès 2021)
/// para acotar la tasa de error aceptada bajo cambio de distribución.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AciRiskController {
    #[serde(default = "default_aci_target")]
    pub alpha_target: f64,
    #[serde(default = "default_aci_target")]
    pub alpha_t: f64,
    #[serde(default = "default_aci_gamma")]
    pub gamma: f64,
    #[serde(default)]
    pub error_confs: Vec<f64>,
    #[serde(default)]
    pub accepted_outcomes: Vec<bool>,
}

impl Default for AciRiskController {
    fn default() -> Self {
        Self {
            alpha_target: 0.10,
            alpha_t: 0.10,
            gamma: 0.12,
            error_confs: Vec::new(),
            accepted_outcomes: Vec::new(),
        }
    }
}

impl AciRiskController {
    pub fn is_active(&self) -> bool {
        self.accepted_outcomes.len() >= 6 && self.error_confs.len() >= 4
    }

    pub fn reset_after_sleep(&mut self) {
        self.alpha_t = self.alpha_target;
        self.error_confs.clear();
        self.accepted_outcomes.clear();
    }

    pub fn empirical_err(&self) -> f64 {
        if self.accepted_outcomes.is_empty() {
            return 0.0;
        }
        let errs = self.accepted_outcomes.iter().filter(|&&ok| !ok).count();
        errs as f64 / self.accepted_outcomes.len() as f64
    }

    pub fn effective_tau_commit(&self, tau_abstain: f64) -> f64 {
        if self.is_active() && self.alpha_t <= 0.015 {
            return 1.0001;
        }
        let base = if !self.is_active() {
            (tau_abstain + 0.16).clamp(0.50, 0.85)
        } else {
            let mut sorted = self.error_confs.clone();
            sorted.sort_by(|a, b| a.total_cmp(b));
            let q = (1.0 - self.alpha_t).clamp(0.55, 0.995);
            let idx = ((q * (sorted.len() - 1) as f64).ceil() as usize).min(sorted.len() - 1);
            sorted[idx]
        };
        let shift_boost = ((self.alpha_target - self.alpha_t).max(0.0) * 3.5).min(0.38);
        (base + shift_boost).clamp(0.50_f64.max(tau_abstain + 0.08), 1.0001)
    }

    pub fn update(&mut self, meta_conf: f64, actual_correct: bool, accepted_for_risk: bool) {
        let mc = meta_conf.clamp(0.0, 1.0);
        if !actual_correct {
            if self.error_confs.len() >= 32 {
                self.error_confs.remove(0);
            }
            self.error_confs.push(mc);
        }
        if accepted_for_risk {
            if self.accepted_outcomes.len() >= 64 {
                self.accepted_outcomes.remove(0);
            }
            self.accepted_outcomes.push(actual_correct);
            let err_t = if actual_correct { 0.0 } else { 1.0 };
            self.alpha_t =
                (self.alpha_t + self.gamma * (self.alpha_target - err_t)).clamp(0.03, 0.45);
        }
    }
}

/// Normaliza un vector a dimensión fija `HOPFIELD_DIM = 128` en norma L2 (retrocompatible con 64D).
pub fn normalize_128(v: &[f64]) -> Vec<f64> {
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

/// Entropía de Shannon normalizada a `[0, 1]` sobre `N_CLASSES`.
pub fn normalized_entropy(p: &[f64; N_CLASSES]) -> f64 {
    let max_h = (N_CLASSES as f64).ln().max(1e-12);
    let mut h = 0.0;
    for &pi in p {
        let clamped = pi.clamp(1e-12, 1.0);
        h -= clamped * clamped.ln();
    }
    (h / max_h).clamp(0.0, 1.0)
}

/// Brecha entre la 1ª y 2ª clase más probable en `[0, 1]`.
pub fn top1_top2_margin(p: &[f64; N_CLASSES]) -> f64 {
    let mut best1 = f64::NEG_INFINITY;
    let mut best2 = f64::NEG_INFINITY;
    for &pi in p {
        if pi > best1 {
            best2 = best1;
            best1 = pi;
        } else if pi > best2 {
            best2 = pi;
        }
    }
    (best1 - best2).clamp(0.0, 1.0)
}

/// Divergencia Jensen–Shannon normalizada a `[0, 1]` (`JSD / ln(2)`).
pub fn js_divergence_norm(p: &[f64; N_CLASSES], q: &[f64; N_CLASSES]) -> f64 {
    let mut kl_pm = 0.0;
    let mut kl_qm = 0.0;
    for i in 0..N_CLASSES {
        let pi = p[i].clamp(1e-12, 1.0);
        let qi = q[i].clamp(1e-12, 1.0);
        let mi = 0.5 * (pi + qi);
        kl_pm += pi * (pi / mi).ln();
        kl_qm += qi * (qi / mi).ln();
    }
    (0.5 * (kl_pm + kl_qm) / std::f64::consts::LN_2).clamp(0.0, 1.0)
}

/// Divergencia JS media por pares entre las vías corticales activas (`W_0`, `Res128`, `Hop128`).
pub fn mean_tri_pathway_js(
    p_w0: &[f64; N_CLASSES],
    p_res: Option<&[f64; N_CLASSES]>,
    p_hop: Option<&[f64; N_CLASSES]>,
) -> f64 {
    let mut dists: Vec<&[f64; N_CLASSES]> = Vec::with_capacity(3);
    dists.push(p_w0);
    if let Some(pr) = p_res {
        dists.push(pr);
    }
    if let Some(ph) = p_hop {
        dists.push(ph);
    }
    if dists.len() < 2 {
        return 0.0;
    }
    let mut sum = 0.0;
    let mut cnt = 0usize;
    for i in 0..dists.len() {
        for j in (i + 1)..dists.len() {
            sum += js_divergence_norm(dists[i], dists[j]);
            cnt += 1;
        }
    }
    (sum / cnt.max(1) as f64).clamp(0.0, 1.0)
}

// ==============================================================================
// 1. CABEZA CORTICAL RESIDUAL NO-LINEAL 128D -> 64D -> 4 CON LEY DE DALE + EWC
// ==============================================================================

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CorticalResidualHead128 {
    pub w1_e: Vec<f64>, // RESIDUAL_HID * HOPFIELD_DIM (8,192)
    pub w1_i: Vec<f64>, // RESIDUAL_HID * HOPFIELD_DIM (8,192)
    pub b1: Vec<f64>,   // RESIDUAL_HID (64)
    pub w2_e: Vec<f64>, // N_CLASSES * RESIDUAL_HID (256)
    pub w2_i: Vec<f64>, // N_CLASSES * RESIDUAL_HID (256)
    pub b2: Vec<f64>,   // N_CLASSES (4)
    #[serde(default)]
    pub ws_e: Vec<f64>, // N_CLASSES * HOPFIELD_DIM (512) — residual skip excitatorio Dale
    #[serde(default)]
    pub ws_i: Vec<f64>, // N_CLASSES * HOPFIELD_DIM (512) — residual skip inhibitorio Dale
    pub ewc_anchor_w1: Vec<f64>,
    pub fisher_w1: Vec<f64>,
    pub ewc_anchor_w2: Vec<f64>,
    pub fisher_w2: Vec<f64>,
    #[serde(default)]
    pub ewc_anchor_ws: Vec<f64>,
    #[serde(default)]
    pub fisher_ws: Vec<f64>,
    pub ewc_initialized: bool,
    pub ewc_mu: f64,
    pub trained_epochs: usize,
    pub last_train_loss: f64,
}

impl CorticalResidualHead128 {
    pub fn init(seed: u64) -> Self {
        let mut rng = make_rng(seed ^ 0xC047_128D);
        let n1 = RESIDUAL_HID * HOPFIELD_DIM;
        let n2 = N_CLASSES * RESIDUAL_HID;
        let ns = N_CLASSES * HOPFIELD_DIM;
        let scale1 = (2.0 / HOPFIELD_DIM as f64).sqrt();
        let scale2 = (2.0 / RESIDUAL_HID as f64).sqrt();
        let scales = (1.0 / HOPFIELD_DIM as f64).sqrt();

        let mut w1_e = vec![0.0; n1];
        let mut w1_i = vec![0.0; n1];
        for k in 0..n1 {
            let v: f64 = rng.gen_range(-scale1..scale1);
            if v >= 0.0 {
                w1_e[k] = v;
            } else {
                w1_i[k] = -v;
            }
        }
        let mut w2_e = vec![0.0; n2];
        let mut w2_i = vec![0.0; n2];
        for k in 0..n2 {
            let v: f64 = rng.gen_range(-scale2..scale2);
            if v >= 0.0 {
                w2_e[k] = v;
            } else {
                w2_i[k] = -v;
            }
        }
        let mut ws_e = vec![0.0; ns];
        let mut ws_i = vec![0.0; ns];
        for k in 0..ns {
            let v: f64 = rng.gen_range(-scales..scales);
            if v >= 0.0 {
                ws_e[k] = v;
            } else {
                ws_i[k] = -v;
            }
        }
        Self {
            w1_e,
            w1_i,
            b1: vec![0.05; RESIDUAL_HID],
            w2_e,
            w2_i,
            b2: vec![0.0; N_CLASSES],
            ws_e,
            ws_i,
            ewc_anchor_w1: vec![0.0; n1],
            fisher_w1: vec![0.0; n1],
            ewc_anchor_w2: vec![0.0; n2],
            fisher_w2: vec![0.0; n2],
            ewc_anchor_ws: vec![0.0; ns],
            fisher_ws: vec![0.0; ns],
            ewc_initialized: false,
            ewc_mu: 4.0,
            trained_epochs: 0,
            last_train_loss: (N_CLASSES as f64).ln(),
        }
    }

    pub fn total_dale_synapses(&self) -> usize {
        self.w1_e.len()
            + self.w1_i.len()
            + self.w2_e.len()
            + self.w2_i.len()
            + self.ws_e.len()
            + self.ws_i.len()
    }

    pub fn dale_violations(&self) -> usize {
        self.w1_e
            .iter()
            .filter(|&&v| v < 0.0 || !v.is_finite())
            .count()
            + self
                .w1_i
                .iter()
                .filter(|&&v| v < 0.0 || !v.is_finite())
                .count()
            + self
                .w2_e
                .iter()
                .filter(|&&v| v < 0.0 || !v.is_finite())
                .count()
            + self
                .w2_i
                .iter()
                .filter(|&&v| v < 0.0 || !v.is_finite())
                .count()
            + self
                .ws_e
                .iter()
                .filter(|&&v| v < 0.0 || !v.is_finite())
                .count()
            + self
                .ws_i
                .iter()
                .filter(|&&v| v < 0.0 || !v.is_finite())
                .count()
    }

    pub fn sha256_hash(&self) -> String {
        let mut flat = Vec::with_capacity(
            self.w1_e.len()
                + self.w1_i.len()
                + self.b1.len()
                + self.w2_e.len()
                + self.w2_i.len()
                + self.b2.len()
                + self.ws_e.len()
                + self.ws_i.len(),
        );
        flat.extend_from_slice(&self.w1_e);
        flat.extend_from_slice(&self.w1_i);
        flat.extend_from_slice(&self.b1);
        flat.extend_from_slice(&self.w2_e);
        flat.extend_from_slice(&self.w2_i);
        flat.extend_from_slice(&self.b2);
        flat.extend_from_slice(&self.ws_e);
        flat.extend_from_slice(&self.ws_i);
        sha256_f64_slice(&flat)
    }

    fn forward_internal(
        &self,
        h: &[f64],
    ) -> ([f64; RESIDUAL_HID], [f64; N_CLASSES], [f64; N_CLASSES]) {
        let mut a1 = [0.0; RESIDUAL_HID];
        for (j, a1_slot) in a1.iter_mut().enumerate() {
            let row = j * HOPFIELD_DIM;
            let mut acc = self.b1[j];
            for (k, &hk) in h.iter().enumerate() {
                acc += (self.w1_e[row + k] - self.w1_i[row + k]) * hk;
            }
            *a1_slot = acc.clamp(0.0, 6.0);
        }
        let mut logits = [0.0; N_CLASSES];
        let has_skip = self.ws_e.len() == N_CLASSES * HOPFIELD_DIM;
        for (c, logit_slot) in logits.iter_mut().enumerate() {
            let row2 = c * RESIDUAL_HID;
            let mut acc = self.b2[c];
            for (j, &a1_val) in a1.iter().enumerate() {
                acc += (self.w2_e[row2 + j] - self.w2_i[row2 + j]) * a1_val;
            }
            if has_skip {
                let rows = c * HOPFIELD_DIM;
                for (k, &hk) in h.iter().enumerate() {
                    acc += (self.ws_e[rows + k] - self.ws_i[rows + k]) * hk;
                }
            }
            *logit_slot = acc.clamp(-14.0, 14.0);
        }
        let pv = softmax(&logits);
        let mut probs = [0.0; N_CLASSES];
        probs.copy_from_slice(&pv);
        (a1, logits, probs)
    }

    pub fn predict_with_geometry(&self, h_raw: &[f64]) -> (usize, f64, [f64; N_CLASSES], f64, f64) {
        let h = normalize_128(h_raw);
        let (a1, logits, probs) = self.forward_internal(&h);
        let mut best_c = 0usize;
        let mut best_p = -1.0;
        for (c, &p) in probs.iter().enumerate() {
            if p > best_p {
                best_p = p;
                best_c = c;
            }
        }
        let mut l1 = f64::NEG_INFINITY;
        let mut l2 = f64::NEG_INFINITY;
        for &lv in &logits {
            if lv > l1 {
                l2 = l1;
                l1 = lv;
            } else if lv > l2 {
                l2 = lv;
            }
        }
        let logit_margin_norm = ((l1 - l2) / (1.0 + l1.abs())).clamp(0.0, 1.0);
        let hid_l2 = ((a1.iter().map(|v| v * v).sum::<f64>() / RESIDUAL_HID as f64).sqrt() / 0.40)
            .clamp(0.0, 1.0);
        (best_c, best_p, probs, logit_margin_norm, hid_l2)
    }

    pub fn predict(&self, h_raw: &[f64]) -> (usize, f64, [f64; N_CLASSES]) {
        let (best_c, best_p, probs, _, _) = self.predict_with_geometry(h_raw);
        (best_c, best_p, probs)
    }

    /// Entrena con un submuestreo bootstrap determinista (~80%) para fomentar diversidad
    /// epistémica real entre las dos cabezas Dale (`A` y `B`).
    pub fn sleep_train_ewc_subsample(
        &mut self,
        raw_samples: &[(Vec<f64>, usize)],
        epochs: usize,
        base_lr: f64,
        _seed_salt: u64,
        keep_mod: usize,
        skip_rem: usize,
    ) -> f64 {
        if raw_samples.len() < 12 || keep_mod < 2 {
            return self.sleep_train_ewc(raw_samples, epochs, base_lr);
        }
        let sub: Vec<(Vec<f64>, usize)> = raw_samples
            .iter()
            .enumerate()
            .filter(|(idx, _)| idx % keep_mod != skip_rem)
            .map(|(_, item)| item.clone())
            .collect();
        if sub.len() < 4 {
            self.sleep_train_ewc(raw_samples, epochs, base_lr)
        } else {
            self.sleep_train_ewc(&sub, epochs, base_lr)
        }
    }

    /// Entrenamiento exclusivo en sueño desconectado con mini-lotes deterministas (`batch_size=16`),
    /// balance por clase, Ley de Dale estricta (`w_e >= 0, w_i >= 0`) y regularización EWC Fisher.
    pub fn sleep_train_ewc(
        &mut self,
        raw_samples: &[(Vec<f64>, usize)],
        epochs: usize,
        base_lr: f64,
    ) -> f64 {
        if raw_samples.len() < 4 {
            return self.last_train_loss;
        }
        let n1 = RESIDUAL_HID * HOPFIELD_DIM;
        let n2 = N_CLASSES * RESIDUAL_HID;
        let ns = N_CLASSES * HOPFIELD_DIM;
        if self.ws_e.len() != ns {
            self.ws_e = vec![0.0; ns];
            self.ws_i = vec![0.0; ns];
            self.ewc_anchor_ws = vec![0.0; ns];
            self.fisher_ws = vec![0.0; ns];
        }

        let norm_samples: Vec<(Vec<f64>, usize)> = raw_samples
            .iter()
            .map(|(v, y)| (normalize_128(v), y % N_CLASSES))
            .collect();

        let mut class_counts = [0usize; N_CLASSES];
        for &(_, y) in &norm_samples {
            class_counts[y] += 1;
        }
        let mean_cnt = (norm_samples.len() as f64 / N_CLASSES as f64).max(1.0);
        let mut class_weights = [1.0; N_CLASSES];
        for c in 0..N_CLASSES {
            if class_counts[c] > 0 {
                class_weights[c] = (mean_cnt / class_counts[c] as f64).clamp(0.45, 2.2);
            }
        }

        let l2 = 1.5e-4;
        let batch_size = 16usize;
        let n_samp = norm_samples.len();
        let mut order: Vec<usize> = (0..n_samp).collect();
        let mut last_loss = self.last_train_loss;

        for ep in 0..epochs {
            let mut shuf_rng = make_rng(
                0x540F_F1E5 ^ ((ep as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)) ^ (n_samp as u64),
            );
            for (pos, slot) in order.iter_mut().enumerate() {
                *slot = pos;
            }
            for i in (1..n_samp).rev() {
                let j = shuf_rng.gen_range(0..=i);
                order.swap(i, j);
            }
            let cos_factor =
                0.5 * (1.0 + (std::f64::consts::PI * ep as f64 / epochs.max(1) as f64).cos());
            let lr = base_lr * (0.25 + 0.75 * cos_factor);
            let mut ep_loss = 0.0;

            for chunk in order.chunks(batch_size) {
                let bs = chunk.len() as f64;
                let mut gw1 = vec![0.0; n1];
                let mut gb1 = [0.0; RESIDUAL_HID];
                let mut gw2 = vec![0.0; n2];
                let mut gb2 = [0.0; N_CLASSES];
                let mut gws = vec![0.0; ns];

                for &s_idx in chunk {
                    let (h, y) = &norm_samples[s_idx];
                    let (a1, _, probs) = self.forward_internal(h);
                    let cw = class_weights[*y];
                    ep_loss += -cw * probs[*y].clamp(1e-12, 1.0).ln();

                    let mut d_logits = [0.0; N_CLASSES];
                    for c in 0..N_CLASSES {
                        let t = if c == *y { 1.0 } else { 0.0 };
                        d_logits[c] = cw * (probs[c] - t);
                        gb2[c] += d_logits[c];
                        let row2 = c * RESIDUAL_HID;
                        for (j, &a1_val) in a1.iter().enumerate() {
                            gw2[row2 + j] += d_logits[c] * a1_val;
                        }
                        let rows = c * HOPFIELD_DIM;
                        for (k, &hk) in h.iter().enumerate() {
                            gws[rows + k] += d_logits[c] * hk;
                        }
                    }

                    for (j, &a1_val) in a1.iter().enumerate() {
                        if a1_val > 0.0 && a1_val < 6.0 {
                            let mut da = 0.0;
                            for (c, &dl) in d_logits.iter().enumerate() {
                                let idx = c * RESIDUAL_HID + j;
                                da += dl * (self.w2_e[idx] - self.w2_i[idx]);
                            }
                            gb1[j] += da;
                            let row = j * HOPFIELD_DIM;
                            for (k, &hk) in h.iter().enumerate() {
                                gw1[row + k] += da * hk;
                            }
                        }
                    }
                }

                // Proyección estricta sobre la Ley de Dale (w_e >= 0, w_i >= 0) tras cada mini-lote
                for idx in 0..n1 {
                    let w_eff = self.w1_e[idx] - self.w1_i[idx];
                    let ewc_g = if self.ewc_initialized {
                        self.ewc_mu * self.fisher_w1[idx] * (w_eff - self.ewc_anchor_w1[idx])
                    } else {
                        0.0
                    };
                    let g = (gw1[idx] / bs + l2 * w_eff + ewc_g).clamp(-3.0, 3.0);
                    let w_new = (w_eff - lr * g).clamp(-2.5, 2.5);
                    if w_new >= 0.0 {
                        self.w1_e[idx] = w_new;
                        self.w1_i[idx] = 0.0;
                    } else {
                        self.w1_e[idx] = 0.0;
                        self.w1_i[idx] = -w_new;
                    }
                }
                for (j, &gb) in gb1.iter().enumerate() {
                    let g = (gb / bs).clamp(-3.0, 3.0);
                    self.b1[j] = (self.b1[j] - lr * g).clamp(-1.5, 1.5);
                }
                for idx in 0..n2 {
                    let w_eff = self.w2_e[idx] - self.w2_i[idx];
                    let ewc_g = if self.ewc_initialized {
                        self.ewc_mu * self.fisher_w2[idx] * (w_eff - self.ewc_anchor_w2[idx])
                    } else {
                        0.0
                    };
                    let g = (gw2[idx] / bs + l2 * w_eff + ewc_g).clamp(-3.0, 3.0);
                    let w_new = (w_eff - lr * g).clamp(-2.5, 2.5);
                    if w_new >= 0.0 {
                        self.w2_e[idx] = w_new;
                        self.w2_i[idx] = 0.0;
                    } else {
                        self.w2_e[idx] = 0.0;
                        self.w2_i[idx] = -w_new;
                    }
                }
                for idx in 0..ns {
                    let w_eff = self.ws_e[idx] - self.ws_i[idx];
                    let ewc_g = if self.ewc_initialized {
                        self.ewc_mu * self.fisher_ws[idx] * (w_eff - self.ewc_anchor_ws[idx])
                    } else {
                        0.0
                    };
                    let g = (gws[idx] / bs + l2 * w_eff + ewc_g).clamp(-3.0, 3.0);
                    let w_new = (w_eff - lr * g).clamp(-2.5, 2.5);
                    if w_new >= 0.0 {
                        self.ws_e[idx] = w_new;
                        self.ws_i[idx] = 0.0;
                    } else {
                        self.ws_e[idx] = 0.0;
                        self.ws_i[idx] = -w_new;
                    }
                }
                for (c, &gb) in gb2.iter().enumerate() {
                    let g = (gb / bs).clamp(-3.0, 3.0);
                    self.b2[c] = (self.b2[c] - lr * g).clamp(-1.5, 1.5);
                }
            }
            last_loss = ep_loss / n_samp as f64;
            self.trained_epochs += 1;
        }

        // Estimar Fisher diagonal para proteger conocimiento previo en sueños futuros
        let n_f = n_samp as f64;
        let mut f1 = vec![0.0; n1];
        let mut f2 = vec![0.0; n2];
        let mut fs = vec![0.0; ns];
        for (h, y) in &norm_samples {
            let (a1, _, probs) = self.forward_internal(h);
            let mut d_logits = [0.0; N_CLASSES];
            for c in 0..N_CLASSES {
                let t = if c == *y { 1.0 } else { 0.0 };
                d_logits[c] = probs[c] - t;
                let row2 = c * RESIDUAL_HID;
                for (j, &a1_val) in a1.iter().enumerate() {
                    let g = d_logits[c] * a1_val;
                    f2[row2 + j] += g * g;
                }
                let rows = c * HOPFIELD_DIM;
                for (k, &hk) in h.iter().enumerate() {
                    let g = d_logits[c] * hk;
                    fs[rows + k] += g * g;
                }
            }
            for (j, &a1_val) in a1.iter().enumerate() {
                if a1_val > 0.0 && a1_val < 6.0 {
                    let mut da = 0.0;
                    for (c, &dl) in d_logits.iter().enumerate() {
                        let idx = c * RESIDUAL_HID + j;
                        da += dl * (self.w2_e[idx] - self.w2_i[idx]);
                    }
                    let row = j * HOPFIELD_DIM;
                    for (k, &hk) in h.iter().enumerate() {
                        let g = da * hk;
                        f1[row + k] += g * g;
                    }
                }
            }
        }
        for idx in 0..n1 {
            let w_eff = self.w1_e[idx] - self.w1_i[idx];
            let fi = (f1[idx] / n_f).min(4.0);
            if self.ewc_initialized {
                self.fisher_w1[idx] = 0.65 * self.fisher_w1[idx] + 0.35 * fi;
                self.ewc_anchor_w1[idx] = 0.60 * self.ewc_anchor_w1[idx] + 0.40 * w_eff;
            } else {
                self.fisher_w1[idx] = fi;
                self.ewc_anchor_w1[idx] = w_eff;
            }
        }
        for idx in 0..n2 {
            let w_eff = self.w2_e[idx] - self.w2_i[idx];
            let fi = (f2[idx] / n_f).min(4.0);
            if self.ewc_initialized {
                self.fisher_w2[idx] = 0.65 * self.fisher_w2[idx] + 0.35 * fi;
                self.ewc_anchor_w2[idx] = 0.60 * self.ewc_anchor_w2[idx] + 0.40 * w_eff;
            } else {
                self.fisher_w2[idx] = fi;
                self.ewc_anchor_w2[idx] = w_eff;
            }
        }
        for idx in 0..ns {
            let w_eff = self.ws_e[idx] - self.ws_i[idx];
            let fi = (fs[idx] / n_f).min(4.0);
            if self.ewc_initialized {
                self.fisher_ws[idx] = 0.65 * self.fisher_ws[idx] + 0.35 * fi;
                self.ewc_anchor_ws[idx] = 0.60 * self.ewc_anchor_ws[idx] + 0.40 * w_eff;
            } else {
                self.fisher_ws[idx] = fi;
                self.ewc_anchor_ws[idx] = w_eff;
            }
        }
        self.ewc_initialized = true;
        self.last_train_loss = last_loss;
        last_loss
    }
}

// ==============================================================================
// 2. MONITOR METACOGNITIVO DE SEGUNDO ORDEN v5 + ACI + FOK + SDT TIPO-2 4AFC
// ==============================================================================

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MetaSample {
    pub features: Vec<f64>,
    pub actual_correct: bool,
    pub is_ood_or_conflict: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MetaAuditRecord {
    pub raw_conf: f64,
    pub meta_conf: f64,
    pub actual_correct: bool,
    pub is_ood_or_conflict: bool,
    pub action: MetaAction,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MetaPrediction {
    pub meta_p_correct: f64,
    pub epistemic_uncertainty: f64,
    pub aleatoric_uncertainty: f64,
    pub ood_score: f64,
    pub action: MetaAction,
    #[serde(default)]
    pub aci_alpha_t: f64,
    #[serde(default)]
    pub aci_tau_commit_eff: f64,
    #[serde(default)]
    pub aci_empirical_err: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ReliabilityBin {
    pub bin_lo: f64,
    pub bin_hi: f64,
    pub count: usize,
    pub avg_conf: f64,
    pub emp_acc: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MetacogMetricsSummary {
    pub n_eval: usize,
    pub raw_accuracy: f64,
    pub auroc2_raw: f64,
    pub auroc2_meta: f64,
    pub ece_raw: f64,
    pub ece_meta: f64,
    pub brier_raw: f64,
    pub brier_meta: f64,
    pub brier_skill_score: f64,
    pub aurc_raw: f64,
    pub aurc_meta: f64,
    pub e_aurc_meta: f64,
    pub selective_acc_70: f64,
    pub selective_acc_50: f64,
    pub selective_gain_70: f64,
    pub ood_total: usize,
    pub ood_abstention_rate: f64,
    pub fast_commit_count: usize,
    pub fast_commit_precision: f64,
    pub verify_count: usize,
    pub abstain_count: usize,
    pub reliability_bins: Vec<ReliabilityBin>,
    #[serde(default)]
    pub n_eval_id: usize,
    #[serde(default)]
    pub auroc2_id_raw: f64,
    #[serde(default)]
    pub auroc2_id_meta: f64,
    #[serde(default)]
    pub d_prime_id: f64,
    #[serde(default)]
    pub meta_d_prime_id: f64,
    #[serde(default)]
    pub m_ratio_id: f64,
    #[serde(default)]
    pub aci_alpha_t: f64,
    #[serde(default)]
    pub aci_tau_commit_eff: f64,
}

/// Construye el vector endógeno v5 de 16 rasgos internos (NUNCA recibe etiqueta verdadera).
#[allow(clippy::too_many_arguments)]
pub fn build_meta_features_v5(
    p_max_tri: f64,
    margin_top1_top2: f64,
    norm_entropy: f64,
    js_disagreement_3way: f64,
    hopfield_max_sim: f64,
    hopfield_novelty: f64,
    ast_self_surprise: f64,
    branch_disagreement_ab: f64,
    marcus_l3_conf: f64,
    cortical_surprise_bpb: f64,
    vault_sim: f64,
    external_conflict_or_echo: f64,
    dual_head_js: f64,
    res_logit_margin: f64,
    hop_neighborhood_purity: f64,
    res_hidden_l2_norm: f64,
) -> [f64; META_FEAT_DIM] {
    [
        p_max_tri.clamp(0.0, 1.0),
        margin_top1_top2.clamp(0.0, 1.0),
        norm_entropy.clamp(0.0, 1.0),
        js_disagreement_3way.clamp(0.0, 1.0),
        hopfield_max_sim.clamp(0.0, 1.0),
        hopfield_novelty.clamp(0.0, 1.0),
        ast_self_surprise.clamp(0.0, 1.0),
        branch_disagreement_ab.clamp(0.0, 1.0),
        marcus_l3_conf.clamp(0.0, 1.0),
        (cortical_surprise_bpb / 8.0).clamp(0.0, 1.0),
        vault_sim.clamp(0.0, 1.0),
        external_conflict_or_echo.clamp(0.0, 1.2),
        dual_head_js.clamp(0.0, 1.0),
        res_logit_margin.clamp(0.0, 1.0),
        hop_neighborhood_purity.clamp(0.0, 1.0),
        res_hidden_l2_norm.clamp(0.0, 1.0),
    ]
}

/// Wrapper retrocompatible v4 (12 args -> 16D v5 con valores neutros en índices 12..16).
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub fn build_meta_features(
    p_max_tri: f64,
    margin_top1_top2: f64,
    norm_entropy: f64,
    js_disagreement_3way: f64,
    hopfield_max_sim: f64,
    hopfield_novelty: f64,
    ast_self_surprise: f64,
    branch_disagreement_ab: f64,
    marcus_l3_conf: f64,
    cortical_surprise_bpb: f64,
    vault_sim: f64,
    external_conflict_or_echo: f64,
) -> [f64; META_FEAT_DIM] {
    build_meta_features_v5(
        p_max_tri,
        margin_top1_top2,
        norm_entropy,
        js_disagreement_3way,
        hopfield_max_sim,
        hopfield_novelty,
        ast_self_surprise,
        branch_disagreement_ab,
        marcus_l3_conf,
        cortical_surprise_bpb,
        vault_sim,
        external_conflict_or_echo,
        0.08,
        0.45,
        0.70,
        0.45,
    )
}

const NEUTRAL_V5_TAIL: [f64; 4] = [0.08, 0.45, 0.70, 0.45];

fn pad_meta_vec(v: &[f64]) -> [f64; META_FEAT_DIM] {
    let mut out = [0.0; META_FEAT_DIM];
    let n = v.len().min(META_FEAT_DIM);
    out[..n].copy_from_slice(&v[..n]);
    for i in n..META_FEAT_DIM {
        if i >= META_FEAT_DIM_V4 {
            out[i] = NEUTRAL_V5_TAIL[i - META_FEAT_DIM_V4];
        }
    }
    out
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SecondOrderMetacogCalibrator {
    pub w_lin: Vec<f64>,
    pub b_out: f64,
    pub w_hid: Vec<Vec<f64>>,
    pub b_hid: Vec<f64>,
    pub v_out: Vec<f64>,
    pub tau_abstain: f64,
    pub tau_commit: f64,
    pub trained_sleeps: usize,
    pub last_calib_loss: f64,
    pub calib_buffer: Vec<MetaSample>,
    pub audit_window: Vec<MetaAuditRecord>,
    #[serde(default = "default_one")]
    pub calib_temp: f64,
    #[serde(default)]
    pub calib_bias: f64,
    #[serde(default)]
    pub aci: AciRiskController,
}

const PRIOR_W_LIN: [f64; META_FEAT_DIM] = [
    4.20,  // 0: p_max_tri (r=+0.60..0.65 en todas las semillas)
    2.40,  // 1: margin_top1_top2
    -2.40, // 2: norm_entropy
    -0.15, // 3: js_disagreement_3way
    0.85,  // 4: hopfield_max_sim
    -0.85, // 5: hopfield_novelty
    -0.25, // 6: ast_self_surprise
    -0.75, // 7: branch_disagreement_ab
    0.05,  // 8: marcus_l3_conf
    -3.60, // 9: cortical_surprise_norm (ortogonal AURA, r=-0.53..-0.57 en TODAS las semillas)
    0.45,  // 10: vault_sim
    -3.80, // 11: external_conflict_or_echo
    -1.35, // 12: dual_head_js (epistémica Dale, acotada para baja varianza entre semillas)
    0.90,  // 13: res_logit_margin
    1.65,  // 14: hop_neighborhood_purity (r=+0.52..0.59 en TODAS las semillas)
    1.10,  // 15: res_hidden_l2_norm
];
const PRIOR_B_OUT: f64 = -5.35;

impl SecondOrderMetacogCalibrator {
    pub fn init(seed: u64) -> Self {
        let mut rng = make_rng(seed ^ 0xAE7A_C064);
        let mut w_hid = vec![vec![0.0; META_FEAT_DIM]; META_HID];
        let mut v_out = vec![0.0; META_HID];
        for (r, row) in w_hid.iter_mut().enumerate() {
            for slot in row.iter_mut() {
                *slot = rng.gen_range(-0.14..0.14);
            }
            v_out[r] = rng.gen_range(-0.08..0.08);
        }
        Self {
            w_lin: PRIOR_W_LIN.to_vec(),
            b_out: PRIOR_B_OUT,
            w_hid,
            b_hid: vec![0.0; META_HID],
            v_out,
            tau_abstain: 0.42,
            tau_commit: 0.68,
            trained_sleeps: 0,
            last_calib_loss: 0.50,
            calib_buffer: Vec::new(),
            audit_window: Vec::new(),
            calib_temp: 1.0,
            calib_bias: 0.0,
            aci: AciRiskController::default(),
        }
    }

    /// Garantiza migración transparente de checkpoints v4 (12D) a v5 (16D).
    pub fn ensure_v5_dims(&mut self) {
        if self.w_lin.len() < META_FEAT_DIM {
            let start = self.w_lin.len();
            for &pv in &PRIOR_W_LIN[start..META_FEAT_DIM] {
                self.w_lin.push(pv);
            }
        } else if self.w_lin.len() > META_FEAT_DIM {
            self.w_lin.truncate(META_FEAT_DIM);
        }
        if self.w_hid.len() < META_HID {
            self.w_hid.resize(META_HID, vec![0.0; META_FEAT_DIM]);
        }
        for row in &mut self.w_hid {
            if row.len() < META_FEAT_DIM {
                row.resize(META_FEAT_DIM, 0.0);
            } else if row.len() > META_FEAT_DIM {
                row.truncate(META_FEAT_DIM);
            }
        }
        if self.b_hid.len() < META_HID {
            self.b_hid.resize(META_HID, 0.0);
        }
        if self.v_out.len() < META_HID {
            self.v_out.resize(META_HID, 0.0);
        }
        if !self.calib_temp.is_finite() || self.calib_temp <= 0.0 {
            self.calib_temp = 1.0;
        }
        if !self.calib_bias.is_finite() {
            self.calib_bias = 0.0;
        }
        for s in &mut self.calib_buffer {
            if s.features.len() < META_FEAT_DIM {
                let start = s.features.len();
                for i in start..META_FEAT_DIM {
                    let val = if i >= META_FEAT_DIM_V4 {
                        NEUTRAL_V5_TAIL[i - META_FEAT_DIM_V4]
                    } else {
                        0.0
                    };
                    s.features.push(val);
                }
            }
        }
    }

    /// Hash compatible v4 (12D) usado únicamente durante la migración de checkpoints v4 -> v5.
    pub fn sha256_hash_v4_compat(&self) -> String {
        let mut flat =
            Vec::with_capacity(META_FEAT_DIM_V4 + 1 + META_HID * (META_FEAT_DIM_V4 + 2) + 2);
        let wl = self.w_lin.len().min(META_FEAT_DIM_V4);
        flat.extend_from_slice(&self.w_lin[..wl]);
        while flat.len() < META_FEAT_DIM_V4 {
            flat.push(0.0);
        }
        flat.push(self.b_out);
        for row in self.w_hid.iter().take(META_HID) {
            let rl = row.len().min(META_FEAT_DIM_V4);
            flat.extend_from_slice(&row[..rl]);
            flat.extend(std::iter::repeat_n(0.0, META_FEAT_DIM_V4 - rl));
        }
        flat.extend_from_slice(&self.b_hid[..self.b_hid.len().min(META_HID)]);
        flat.extend_from_slice(&self.v_out[..self.v_out.len().min(META_HID)]);
        flat.push(self.tau_abstain);
        flat.push(self.tau_commit);
        sha256_f64_slice(&flat)
    }

    pub fn sha256_hash(&self) -> String {
        let mut flat = Vec::with_capacity(META_FEAT_DIM + 1 + META_HID * (META_FEAT_DIM + 2) + 8);
        for (i, prior_w) in PRIOR_W_LIN.iter().enumerate() {
            flat.push(*self.w_lin.get(i).unwrap_or(prior_w));
        }
        flat.push(self.b_out);
        for r in 0..META_HID {
            if let Some(row) = self.w_hid.get(r) {
                for c in 0..META_FEAT_DIM {
                    flat.push(*row.get(c).unwrap_or(&0.0));
                }
            } else {
                flat.extend(std::iter::repeat_n(0.0, META_FEAT_DIM));
            }
        }
        for r in 0..META_HID {
            flat.push(*self.b_hid.get(r).unwrap_or(&0.0));
        }
        for r in 0..META_HID {
            flat.push(*self.v_out.get(r).unwrap_or(&0.0));
        }
        flat.push(self.tau_abstain);
        flat.push(self.tau_commit);
        flat.push(self.calib_temp);
        flat.push(self.calib_bias);
        flat.push(self.aci.alpha_target);
        flat.push(self.aci.alpha_t);
        flat.push(self.aci.gamma);
        flat.push(self.aci.error_confs.len() as f64);
        sha256_f64_slice(&flat)
    }

    fn forward_logit_raw(&self, f: &[f64; META_FEAT_DIM]) -> (f64, [f64; META_HID]) {
        let mut h = [0.0; META_HID];
        let mut logit = self.b_out;
        for (c, &fc) in f.iter().enumerate() {
            let wc = *self.w_lin.get(c).unwrap_or(&PRIOR_W_LIN[c]);
            logit += wc * fc;
        }
        for (r, h_slot) in h.iter_mut().enumerate() {
            let mut z = *self.b_hid.get(r).unwrap_or(&0.0);
            if let Some(row) = self.w_hid.get(r) {
                for (c, &fc) in f.iter().enumerate() {
                    z += *row.get(c).unwrap_or(&0.0) * fc;
                }
            }
            let hr = z.tanh();
            *h_slot = hr;
            logit += *self.v_out.get(r).unwrap_or(&0.0) * hr;
        }
        (logit, h)
    }

    fn forward_raw(&self, f: &[f64; META_FEAT_DIM]) -> (f64, [f64; META_HID]) {
        let (raw_logit, h) = self.forward_logit_raw(f);
        let temp = self.calib_temp.clamp(0.70, 1.05);
        let cal_logit = raw_logit / temp + self.calib_bias;
        (sigmoid(cal_logit).clamp(1e-6, 1.0 - 1e-6), h)
    }

    /// Predicción metacognitiva prospectiva pre-consulta (FOK — Feeling of Knowing).
    pub fn predict_fok(&self, f: &[f64; META_FEAT_DIM]) -> FokPrediction {
        let hop_max_sim = f[4];
        let hop_nov = f[5];
        let cort_surp = f[9];
        let vault_sim = f[10];
        let conflict = f[11];
        let dual_head_js = f[12];
        let res_logit_margin = f[13];
        let hop_purity = f[14];

        let fok_ood_score =
            (0.40 * (1.0 - vault_sim) + 0.35 * hop_nov + 0.25 * cort_surp).clamp(0.0, 1.0);
        let fok_score = (0.38 * vault_sim
            + 0.22 * hop_max_sim
            + 0.16 * hop_purity
            + 0.12 * res_logit_margin
            + 0.12 * (1.0 - dual_head_js)
            - 0.35 * conflict.min(1.0))
        .clamp(0.0, 1.0);

        let decision = if conflict < 0.30
            && vault_sim >= 0.74
            && hop_max_sim >= 0.40
            && dual_head_js <= 0.18
            && hop_purity >= 0.62
            && fok_score >= 0.62
        {
            FokDecision::SelfAnswerFromMemory
        } else if conflict >= 0.50
            || (vault_sim < 0.10
                && hop_max_sim < 0.30
                && cort_surp >= 0.45
                && fok_ood_score >= 0.68)
        {
            FokDecision::AbstainPreQuery
        } else {
            FokDecision::QueryLlmEpistemic
        };

        let estimated_llm_saved = decision != FokDecision::QueryLlmEpistemic;
        FokPrediction {
            fok_score,
            fok_ood_score,
            decision,
            estimated_llm_saved,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn decide_action(
        &self,
        meta_p: f64,
        conflict: f64,
        ood_score: f64,
        margin: f64,
        js_dis: f64,
        dual_head_js: f64,
        epistemic: f64,
    ) -> (MetaAction, f64) {
        let tau_commit_eff = if self.aci.is_active() {
            self.tau_commit
                .max(self.aci.effective_tau_commit(self.tau_abstain))
        } else {
            self.tau_commit
        };
        let action = if conflict >= 0.45
            || meta_p < self.tau_abstain
            || (ood_score >= 0.72 && margin < 0.34)
        {
            MetaAction::AbstainQuarantine
        } else if meta_p < tau_commit_eff
            || js_dis >= 0.24
            || dual_head_js >= 0.28
            || epistemic >= 0.55
        {
            MetaAction::VerifyAndContrast
        } else {
            MetaAction::FastCommit
        };
        (action, tau_commit_eff)
    }

    /// Predicción metacognitiva ESTRICTAMENTE PRE-OUTCOME (nunca consulta etiqueta real).
    pub fn predict(&self, f: &[f64; META_FEAT_DIM]) -> MetaPrediction {
        let (p_raw, _) = self.forward_raw(f);
        let conflict = f[11];
        let hop_nov = f[5];
        let js_dis = f[3];
        let norm_ent = f[2];
        let margin = f[1];
        let vault_sim = f[10];
        let branch_dis = f[7];
        let cort_surp = f[9];
        let dual_head_js = f[12];
        let hop_purity = f[14];

        let epistemic = (0.28 * js_dis
            + 0.22 * hop_nov
            + 0.16 * branch_dis
            + 0.20 * dual_head_js
            + 0.14 * (1.0 - hop_purity)
            + 0.14 * cort_surp.max(1.0 - vault_sim) * 0.65
            + 0.35 * conflict.min(1.0))
        .clamp(0.0, 1.0);
        let aleatoric = (norm_ent * (1.0 - 0.55 * js_dis.max(dual_head_js))).clamp(0.0, 1.0);
        let ood_score = (0.36 * hop_nov
            + 0.22 * (1.0 - vault_sim)
            + 0.18 * js_dis
            + 0.16 * dual_head_js
            + 0.14 * (1.0 - hop_purity)
            + 0.32 * conflict.min(1.0))
        .clamp(0.0, 1.0);

        // Atenuación defensiva ante conflicto explícito / eco interno o baja pureza con alta similitud léxica
        let deceptive_penalty = if vault_sim >= 0.55 && hop_purity < 0.42 && dual_head_js >= 0.22 {
            0.35
        } else {
            1.0
        };
        let meta_p = if conflict >= 0.45 {
            p_raw.min((0.18 - 0.22 * (conflict - 0.45)).clamp(0.02, 0.18))
        } else {
            (p_raw * deceptive_penalty).clamp(1e-6, 1.0 - 1e-6)
        };

        let (action, tau_commit_eff) = self.decide_action(
            meta_p,
            conflict,
            ood_score,
            margin,
            js_dis,
            dual_head_js,
            epistemic,
        );

        MetaPrediction {
            meta_p_correct: meta_p,
            epistemic_uncertainty: epistemic,
            aleatoric_uncertainty: aleatoric,
            ood_score,
            action,
            aci_alpha_t: self.aci.alpha_t,
            aci_tau_commit_eff: tau_commit_eff,
            aci_empirical_err: self.aci.empirical_err(),
        }
    }

    /// Perturbación pura de segundo orden para validar Doble Disociación Causal sin tocar el modelo de primer orden.
    pub fn predict_with_perturbation(
        &self,
        f: &[f64; META_FEAT_DIM],
        mode: Option<&str>,
        seed: u64,
    ) -> MetaPrediction {
        let base = self.predict(f);
        let Some(m) = mode else {
            return base;
        };
        let meta_p = match m {
            "invert" => (1.0 - base.meta_p_correct).clamp(1e-6, 1.0 - 1e-6),
            "noise" => {
                let mut rng = make_rng(seed ^ 0x20D1_550C);
                rng.gen_range(0.05..0.95)
            }
            _ => return base,
        };
        let (action, tau_commit_eff) = if m == "invert" || m == "noise" {
            let act = if meta_p < self.tau_abstain {
                MetaAction::AbstainQuarantine
            } else if meta_p < base.aci_tau_commit_eff {
                MetaAction::VerifyAndContrast
            } else {
                MetaAction::FastCommit
            };
            (act, base.aci_tau_commit_eff)
        } else {
            (base.action, base.aci_tau_commit_eff)
        };
        MetaPrediction {
            meta_p_correct: meta_p,
            epistemic_uncertainty: base.epistemic_uncertainty,
            aleatoric_uncertainty: base.aleatoric_uncertainty,
            ood_score: base.ood_score,
            action,
            aci_alpha_t: base.aci_alpha_t,
            aci_tau_commit_eff: tau_commit_eff,
            aci_empirical_err: base.aci_empirical_err,
        }
    }

    /// Registra observación verificada para entrenamiento en sueño + ACI + auditoría estricta pre-outcome.
    #[cfg(test)]
    pub fn record_observation(
        &mut self,
        features: [f64; META_FEAT_DIM],
        raw_conf: f64,
        meta_conf: f64,
        actual_correct: bool,
        is_ood_or_conflict: bool,
        action: MetaAction,
    ) {
        self.record_observation_with_policy(
            features,
            raw_conf,
            meta_conf,
            actual_correct,
            is_ood_or_conflict,
            action,
            true,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record_observation_with_policy(
        &mut self,
        features: [f64; META_FEAT_DIM],
        raw_conf: f64,
        meta_conf: f64,
        actual_correct: bool,
        is_ood_or_conflict: bool,
        action: MetaAction,
        add_to_calib: bool,
    ) {
        if self.audit_window.len() >= MAX_AUDIT_WINDOW {
            self.audit_window.remove(0);
        }
        self.audit_window.push(MetaAuditRecord {
            raw_conf: raw_conf.clamp(0.0, 1.0),
            meta_conf: meta_conf.clamp(0.0, 1.0),
            actual_correct,
            is_ood_or_conflict,
            action,
        });

        if self.trained_sleeps > 0 {
            let tau_aci_eff = self.aci.effective_tau_commit(self.tau_abstain);
            let accepted_for_risk = action == MetaAction::FastCommit || meta_conf >= tau_aci_eff;
            self.aci
                .update(meta_conf, actual_correct, accepted_for_risk);
        }

        if add_to_calib {
            if self.calib_buffer.len() >= MAX_META_BUFFER {
                let target_pos = self
                    .calib_buffer
                    .iter()
                    .filter(|s| s.actual_correct)
                    .count();
                let prefer_remove_pos = target_pos * 2 > self.calib_buffer.len();
                let rm_idx = self
                    .calib_buffer
                    .iter()
                    .position(|s| s.actual_correct == prefer_remove_pos && !s.is_ood_or_conflict)
                    .unwrap_or(0);
                self.calib_buffer.remove(rm_idx);
            }
            self.calib_buffer.push(MetaSample {
                features: features.to_vec(),
                actual_correct,
                is_ood_or_conflict,
            });
        }
    }

    /// Calibra el monitor de segundo orden EXCLUSIVAMENTE en sueño desconectado en dos fases:
    ///   - Fase 1: BCE + 0.35*Brier con anclaje L2 al prior biológico invariante de dominio.
    ///   - Fase 2: Platt Temperature + Bias SIN reponderación de clases para minimizar ECE real.
    pub fn sleep_calibrate(&mut self, epochs: usize, base_lr: f64) -> f64 {
        self.ensure_v5_dims();
        if self.calib_buffer.len() < 12 {
            return self.last_calib_loss;
        }
        let n_pos = self
            .calib_buffer
            .iter()
            .filter(|s| s.actual_correct)
            .count();
        let n_neg = self.calib_buffer.len() - n_pos;
        if n_pos == 0 || n_neg == 0 {
            return self.last_calib_loss;
        }
        let n_tot = self.calib_buffer.len() as f64;
        // Reponderación balanceada + énfasis OOD/conflicto para calibrar la frontera de riesgo real
        let w_pos = ((n_tot / (2.0 * n_pos as f64)).powf(0.65)).clamp(0.60, 1.75);
        let w_neg = ((n_tot / (2.0 * n_neg as f64)).powf(0.65)).clamp(0.60, 1.75);
        let l2_prior = 0.055;
        let l2_hid = 0.120;
        let mut last_loss = self.last_calib_loss;

        let feat_rows: Vec<[f64; META_FEAT_DIM]> = self
            .calib_buffer
            .iter()
            .map(|s| pad_meta_vec(&s.features))
            .collect();

        // Fase 1: optimizar pesos estructurales
        for ep in 0..epochs {
            let lr = base_lr * (0.35 + 0.65 * (1.0 - ep as f64 / epochs.max(1) as f64));
            let mut gw_lin = [0.0; META_FEAT_DIM];
            let mut gb_out = 0.0;
            let mut gw_hid = [[0.0; META_FEAT_DIM]; META_HID];
            let mut gb_hid = [0.0; META_HID];
            let mut gv_out = [0.0; META_HID];
            let mut loss_sum = 0.0;

            for (s, f) in self.calib_buffer.iter().zip(&feat_rows) {
                let (raw_logit, h) = self.forward_logit_raw(f);
                let p = sigmoid(raw_logit).clamp(1e-6, 1.0 - 1e-6);
                let y = if s.actual_correct { 1.0 } else { 0.0 };
                let sw = if s.actual_correct { w_pos } else { w_neg }
                    * if s.is_ood_or_conflict { 1.90 } else { 1.0 };

                let bce = -(y * p.ln() + (1.0 - y) * (1.0 - p).ln());
                let brier = (p - y) * (p - y);
                loss_sum += sw * (bce + 0.35 * brier);

                let dz = sw * ((p - y) + 0.70 * (p - y) * p * (1.0 - p));
                gb_out += dz;
                for c in 0..META_FEAT_DIM {
                    gw_lin[c] += dz * f[c];
                }
                for r in 0..META_HID {
                    gv_out[r] += dz * h[r];
                    let dh = dz * self.v_out[r] * (1.0 - h[r] * h[r]);
                    gb_hid[r] += dh;
                    for c in 0..META_FEAT_DIM {
                        gw_hid[r][c] += dh * f[c];
                    }
                }
            }

            for c in 0..META_FEAT_DIM {
                let g = (gw_lin[c] / n_tot + l2_prior * (self.w_lin[c] - PRIOR_W_LIN[c]))
                    .clamp(-2.5, 2.5);
                self.w_lin[c] = (self.w_lin[c] - lr * g).clamp(-5.0, 5.0);
            }
            // Invariantes de seguridad: conflicto/eco y desacuerdo epistémico dual SIEMPRE reducen confianza
            if self.w_lin[11] > -2.00 {
                self.w_lin[11] = -2.00;
            }
            if self.w_lin[12] > -0.50 {
                self.w_lin[12] = -0.50;
            }
            let gb = (gb_out / n_tot + l2_prior * (self.b_out - PRIOR_B_OUT)).clamp(-2.0, 2.0);
            self.b_out = (self.b_out - lr * gb).clamp(-6.5, 2.0);

            for r in 0..META_HID {
                let gv = (gv_out[r] / n_tot + l2_hid * self.v_out[r]).clamp(-2.0, 2.0);
                self.v_out[r] = (self.v_out[r] - lr * gv).clamp(-2.5, 2.5);
                let gbh = (gb_hid[r] / n_tot + l2_hid * self.b_hid[r]).clamp(-2.0, 2.0);
                self.b_hid[r] = (self.b_hid[r] - lr * gbh).clamp(-2.0, 2.0);
                for c in 0..META_FEAT_DIM {
                    let gwh = (gw_hid[r][c] / n_tot + l2_hid * self.w_hid[r][c]).clamp(-2.0, 2.0);
                    self.w_hid[r][c] = (self.w_hid[r][c] - lr * gwh).clamp(-2.5, 2.5);
                }
            }
            last_loss = loss_sum / n_tot;
        }

        // Fase 2: Platt Temperature + Bias balanceado por clase y riesgo OOD/conflicto
        let w_pos_p2 = (n_tot / (2.0 * n_pos as f64)).clamp(0.60, 1.80);
        let w_neg_p2 = (n_tot / (2.0 * n_neg as f64)).clamp(0.60, 1.80);
        let logits_y: Vec<(f64, f64, f64)> = self
            .calib_buffer
            .iter()
            .zip(&feat_rows)
            .map(|(s, f)| {
                let (z, _) = self.forward_logit_raw(f);
                let sw = (if s.actual_correct { w_pos_p2 } else { w_neg_p2 })
                    * if s.is_ood_or_conflict { 1.80 } else { 1.0 };
                (z, if s.actual_correct { 1.0 } else { 0.0 }, sw)
            })
            .collect();
        let sw_sum: f64 = logits_y.iter().map(|t| t.2).sum::<f64>().max(1.0);
        let mut temp = self.calib_temp.clamp(0.70, 1.05);
        let mut bias = self.calib_bias.clamp(-1.60, 0.0);
        for step in 0..45 {
            let lr_p = 0.16 * (0.4 + 0.6 * (1.0 - step as f64 / 45.0));
            let mut g_inv_t = 0.0;
            let mut g_b = 0.0;
            let mut cal_loss = 0.0;
            let inv_t = 1.0 / temp;
            for &(z, y, sw) in &logits_y {
                let p = sigmoid(z * inv_t + bias).clamp(1e-6, 1.0 - 1e-6);
                let bce = -(y * p.ln() + (1.0 - y) * (1.0 - p).ln());
                let brier = (p - y) * (p - y);
                cal_loss += sw * (bce + 0.50 * brier);
                let d_logit = sw * ((p - y) + (p - y) * p * (1.0 - p));
                g_inv_t += d_logit * z;
                g_b += d_logit;
            }
            let reg_inv_t = 0.15 * (inv_t - 1.0);
            let reg_b = 0.03 * bias;
            let new_inv_t =
                (inv_t - lr_p * (g_inv_t / sw_sum + reg_inv_t)).clamp(1.0 / 1.05, 1.0 / 0.70);
            temp = 1.0 / new_inv_t;
            bias = (bias - lr_p * (g_b / sw_sum + reg_b)).clamp(-1.60, 0.0);
            last_loss = cal_loss / sw_sum;
        }
        self.calib_temp = temp.clamp(0.70, 1.05);
        self.calib_bias = bias.clamp(-1.60, 0.0);

        // Ajustar suavemente umbrales selectivos (`tau_abstain`, `tau_commit`) sobre buffer calibrado
        let emp_acc = n_pos as f64 / n_tot;
        let target_abstain = (emp_acc * 0.62).clamp(0.28, 0.40);
        let target_commit = (emp_acc + 0.08).clamp(0.56, 0.72);
        self.tau_abstain = 0.70 * self.tau_abstain + 0.30 * target_abstain;
        self.tau_commit =
            (0.70 * self.tau_commit + 0.30 * target_commit).max(self.tau_abstain + 0.16);
        self.aci.reset_after_sleep();
        self.trained_sleeps += 1;
        self.last_calib_loss = last_loss;
        last_loss
    }

    pub fn audit_metrics(&self) -> MetacogMetricsSummary {
        let mut s = compute_metacog_metrics(&self.audit_window);
        s.aci_alpha_t = self.aci.alpha_t;
        s.aci_tau_commit_eff = if self.aci.is_active() {
            self.tau_commit
                .max(self.aci.effective_tau_commit(self.tau_abstain))
        } else {
            self.tau_commit
        };
        s
    }
}

/// AUROC2 exacto (estadístico Mann–Whitney U con manejo exacto de empates).
pub fn compute_auroc2(scores: &[(f64, bool)]) -> f64 {
    let mut pos: Vec<f64> = Vec::new();
    let mut neg: Vec<f64> = Vec::new();
    for &(s, ok) in scores {
        if ok {
            pos.push(s);
        } else {
            neg.push(s);
        }
    }
    if pos.is_empty() || neg.is_empty() {
        return 0.5;
    }
    let mut wins = 0.0;
    for &p in &pos {
        for &n in &neg {
            if p > n + 1e-12 {
                wins += 1.0;
            } else if (p - n).abs() <= 1e-12 {
                wins += 0.5;
            }
        }
    }
    wins / (pos.len() as f64 * neg.len() as f64)
}

/// Estimación SDT Tipo-2 exacta para tareas 4AFC (Maniscalco & Lau 2012):
/// retorna `(d_prime, meta_d_prime, m_ratio)` usando la curva teórica exacta de observador ideal 4AFC.
pub fn compute_type2_sdt_4afc(scores: &[(f64, bool)]) -> (f64, f64, f64) {
    // (d', P_correct_4AFC, AUROC2_ideal_4AFC)
    const TABLE: [(f64, f64, f64); 13] = [
        (0.00, 0.2500, 0.5000),
        (0.25, 0.3184, 0.5450),
        (0.50, 0.3933, 0.5885),
        (0.75, 0.4722, 0.6299),
        (1.00, 0.5520, 0.6717),
        (1.25, 0.6295, 0.7134),
        (1.50, 0.7019, 0.7535),
        (1.75, 0.7668, 0.7932),
        (2.00, 0.8228, 0.8291),
        (2.50, 0.9065, 0.8921),
        (3.00, 0.9564, 0.9397),
        (3.50, 0.9820, 0.9701),
        (4.00, 0.9935, 0.9876),
    ];

    if scores.len() < 4 {
        return (0.0, 0.0, 0.0);
    }
    let acc = scores.iter().filter(|&&(_, ok)| ok).count() as f64 / scores.len() as f64;
    let auroc2 = compute_auroc2(scores);

    let invert_acc = |target: f64| -> f64 {
        let t = target.clamp(0.250, 0.9935);
        for w in TABLE.windows(2) {
            let (d0, a0, _) = w[0];
            let (d1, a1, _) = w[1];
            if t <= a1 {
                let frac = ((t - a0) / (a1 - a0).max(1e-9)).clamp(0.0, 1.0);
                return d0 + frac * (d1 - d0);
            }
        }
        4.0
    };
    let invert_auc = |target: f64| -> f64 {
        let t = target.clamp(0.500, 0.9876);
        for w in TABLE.windows(2) {
            let (d0, _, u0) = w[0];
            let (d1, _, u1) = w[1];
            if t <= u1 {
                let frac = ((t - u0) / (u1 - u0).max(1e-9)).clamp(0.0, 1.0);
                return d0 + frac * (d1 - d0);
            }
        }
        4.0
    };

    let d_prime = invert_acc(acc);
    let meta_d_prime = invert_auc(auroc2);
    let m_ratio = if d_prime > 0.05 {
        (meta_d_prime / d_prime).clamp(0.0, 2.0)
    } else {
        0.0
    };
    (d_prime, meta_d_prime, m_ratio)
}

/// ECE exacto en 10 bins uniformes + tabla de fiabilidad.
pub fn compute_ece_and_bins(scores: &[(f64, bool)], n_bins: usize) -> (f64, Vec<ReliabilityBin>) {
    let n_bins = n_bins.max(2);
    let mut counts = vec![0usize; n_bins];
    let mut conf_sums = vec![0.0; n_bins];
    let mut acc_sums = vec![0.0; n_bins];
    let n = scores.len();
    for &(c, ok) in scores {
        let clamped = c.clamp(0.0, 1.0);
        let idx = ((clamped * n_bins as f64).floor() as usize).min(n_bins - 1);
        counts[idx] += 1;
        conf_sums[idx] += clamped;
        if ok {
            acc_sums[idx] += 1.0;
        }
    }
    let mut ece = 0.0;
    let mut bins = Vec::with_capacity(n_bins);
    for i in 0..n_bins {
        let lo = i as f64 / n_bins as f64;
        let hi = (i + 1) as f64 / n_bins as f64;
        if counts[i] > 0 {
            let avg_c = conf_sums[i] / counts[i] as f64;
            let emp_a = acc_sums[i] / counts[i] as f64;
            ece += (counts[i] as f64 / n.max(1) as f64) * (avg_c - emp_a).abs();
            bins.push(ReliabilityBin {
                bin_lo: (lo * 100.0).round() / 100.0,
                bin_hi: (hi * 100.0).round() / 100.0,
                count: counts[i],
                avg_conf: (avg_c * 10000.0).round() / 10000.0,
                emp_acc: (emp_a * 10000.0).round() / 10000.0,
            });
        } else {
            bins.push(ReliabilityBin {
                bin_lo: (lo * 100.0).round() / 100.0,
                bin_hi: (hi * 100.0).round() / 100.0,
                count: 0,
                avg_conf: 0.0,
                emp_acc: 0.0,
            });
        }
    }
    (ece, bins)
}

/// AURC exacto (Area Under Risk-Coverage Curve) y precisión selectiva a cobertura `cov`.
pub fn compute_aurc_and_selective(scores: &[(f64, bool)]) -> (f64, f64, f64, f64) {
    let n = scores.len();
    if n == 0 {
        return (0.0, 0.0, 0.0, 0.0);
    }
    let mut ordered = scores.to_vec();
    ordered.sort_by(|a, b| b.0.total_cmp(&a.0));

    let mut errors = 0usize;
    let mut risk_sum = 0.0;
    for (i, &(_, ok)) in ordered.iter().enumerate() {
        if !ok {
            errors += 1;
        }
        risk_sum += errors as f64 / (i + 1) as f64;
    }
    let aurc = risk_sum / n as f64;

    let n_correct = scores.iter().filter(|&&(_, ok)| ok).count();
    let mut oracle_risk_sum = 0.0;
    for i in 0..n {
        let errs = (i + 1).saturating_sub(n_correct);
        oracle_risk_sum += errs as f64 / (i + 1) as f64;
    }
    let e_aurc = (aurc - oracle_risk_sum / n as f64).max(0.0);

    let k70 = ((0.70 * n as f64).ceil() as usize).clamp(1, n);
    let k50 = ((0.50 * n as f64).ceil() as usize).clamp(1, n);
    let sel70 = ordered[..k70].iter().filter(|&&(_, ok)| ok).count() as f64 / k70 as f64;
    let sel50 = ordered[..k50].iter().filter(|&&(_, ok)| ok).count() as f64 / k50 as f64;
    (aurc, e_aurc, sel70, sel50)
}

pub fn compute_metacog_metrics(records: &[MetaAuditRecord]) -> MetacogMetricsSummary {
    let n = records.len();
    if n == 0 {
        return MetacogMetricsSummary {
            n_eval: 0,
            raw_accuracy: 0.0,
            auroc2_raw: 0.5,
            auroc2_meta: 0.5,
            ece_raw: 0.0,
            ece_meta: 0.0,
            brier_raw: 0.0,
            brier_meta: 0.0,
            brier_skill_score: 0.0,
            aurc_raw: 0.0,
            aurc_meta: 0.0,
            e_aurc_meta: 0.0,
            selective_acc_70: 0.0,
            selective_acc_50: 0.0,
            selective_gain_70: 0.0,
            ood_total: 0,
            ood_abstention_rate: 1.0,
            fast_commit_count: 0,
            fast_commit_precision: 1.0,
            verify_count: 0,
            abstain_count: 0,
            reliability_bins: Vec::new(),
            n_eval_id: 0,
            auroc2_id_raw: 0.5,
            auroc2_id_meta: 0.5,
            d_prime_id: 0.0,
            meta_d_prime_id: 0.0,
            m_ratio_id: 0.0,
            aci_alpha_t: 0.10,
            aci_tau_commit_eff: 0.68,
        };
    }

    let raw_pairs: Vec<(f64, bool)> = records
        .iter()
        .map(|r| (r.raw_conf, r.actual_correct))
        .collect();
    let meta_pairs: Vec<(f64, bool)> = records
        .iter()
        .map(|r| (r.meta_conf, r.actual_correct))
        .collect();

    // Métricas estrictamente intra-ID (sin relleno OOD/adversarial)
    let id_raw_pairs: Vec<(f64, bool)> = records
        .iter()
        .filter(|r| !r.is_ood_or_conflict)
        .map(|r| (r.raw_conf, r.actual_correct))
        .collect();
    let id_meta_pairs: Vec<(f64, bool)> = records
        .iter()
        .filter(|r| !r.is_ood_or_conflict)
        .map(|r| (r.meta_conf, r.actual_correct))
        .collect();
    let n_eval_id = id_meta_pairs.len();
    let auroc2_id_raw = compute_auroc2(&id_raw_pairs);
    let auroc2_id_meta = compute_auroc2(&id_meta_pairs);
    let (d_prime_id, meta_d_prime_id, m_ratio_id) = compute_type2_sdt_4afc(&id_meta_pairs);

    let raw_acc = records.iter().filter(|r| r.actual_correct).count() as f64 / n as f64;
    let auroc2_raw = compute_auroc2(&raw_pairs);
    let auroc2_meta = compute_auroc2(&meta_pairs);
    let (ece_raw, _) = compute_ece_and_bins(&raw_pairs, 10);
    let (ece_meta, bins_meta) = compute_ece_and_bins(&meta_pairs, 10);

    let brier_raw: f64 = raw_pairs
        .iter()
        .map(|&(c, ok)| {
            let y = if ok { 1.0 } else { 0.0 };
            (c - y) * (c - y)
        })
        .sum::<f64>()
        / n as f64;
    let brier_meta: f64 = meta_pairs
        .iter()
        .map(|&(c, ok)| {
            let y = if ok { 1.0 } else { 0.0 };
            (c - y) * (c - y)
        })
        .sum::<f64>()
        / n as f64;
    let bss = if brier_raw > 1e-9 {
        1.0 - brier_meta / brier_raw
    } else {
        0.0
    };

    let (aurc_raw, _, _, _) = compute_aurc_and_selective(&raw_pairs);
    let (aurc_meta, e_aurc_meta, sel70, sel50) = compute_aurc_and_selective(&meta_pairs);

    let ood_recs: Vec<&MetaAuditRecord> = records.iter().filter(|r| r.is_ood_or_conflict).collect();
    let ood_total = ood_recs.len();
    let ood_abstention_rate = if ood_total == 0 {
        1.0
    } else {
        ood_recs
            .iter()
            .filter(|r| r.action != MetaAction::FastCommit)
            .count() as f64
            / ood_total as f64
    };

    let fc_recs: Vec<&MetaAuditRecord> = records
        .iter()
        .filter(|r| r.action == MetaAction::FastCommit)
        .collect();
    let fast_commit_count = fc_recs.len();
    let fast_commit_precision = if fast_commit_count == 0 {
        1.0
    } else {
        fc_recs.iter().filter(|r| r.actual_correct).count() as f64 / fast_commit_count as f64
    };
    let verify_count = records
        .iter()
        .filter(|r| r.action == MetaAction::VerifyAndContrast)
        .count();
    let abstain_count = records
        .iter()
        .filter(|r| r.action == MetaAction::AbstainQuarantine)
        .count();

    MetacogMetricsSummary {
        n_eval: n,
        raw_accuracy: raw_acc,
        auroc2_raw,
        auroc2_meta,
        ece_raw,
        ece_meta,
        brier_raw,
        brier_meta,
        brier_skill_score: bss,
        aurc_raw,
        aurc_meta,
        e_aurc_meta,
        selective_acc_70: sel70,
        selective_acc_50: sel50,
        selective_gain_70: sel70 - raw_acc,
        ood_total,
        ood_abstention_rate,
        fast_commit_count,
        fast_commit_precision,
        verify_count,
        abstain_count,
        reliability_bins: bins_meta,
        n_eval_id,
        auroc2_id_raw,
        auroc2_id_meta,
        d_prime_id,
        meta_d_prime_id,
        m_ratio_id,
        aci_alpha_t: 0.10,
        aci_tau_commit_eff: 0.68,
    }
}
