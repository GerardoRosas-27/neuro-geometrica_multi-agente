//! Puente Rust persistente v2 (`trilayer_live`) para la Red Viva Ampliada `ECHO-AST-3L-LIVE v2`.
//!
//! Reutiliza directamente la biblioteca congelada `trilayer_consciousness` (`Full_EchoAST3L`)
//! sin modificar ni un byte de `trilayer_consciousness/` ni de `aura-engine/crates/`.
//!
//! Ampliaciones v2:
//!   - **Reservorio SWR ampliado (`256` anclas balanceadas):** `32` anclas de Identidad Núcleo A +
//!     hasta `224` anclas verificadas aprendidas del LLM bajo interferencia real en 16D completas.
//!   - **Banco Cortical Hopfield Moderno Continuo (`HopfieldCorticalBank`, `dim = 64`, `2,048` prototipos):**
//!     memoria asociativa de energía continua $E(q) = -\frac{1}{\beta}\ln\sum_i \exp(\beta\,\xi_i^\top q)$
//!     con recuperación por atractor, novedad epistémica y auditoría de retención sin olvido.
//!   - **Auditoría real de interferencia EWC en 16D + persistencia atómica completa (`tmp -> fsync -> rename`).**

use serde::{Deserialize, Serialize};
use std::env;
use std::fs;
use std::io::{self, BufRead, Write};
use std::path::Path;
use trilayer_consciousness::architecture::{ArmId, TriLayerMind};
use trilayer_consciousness::benchmarks::SeedPrototypeBank;
use trilayer_consciousness::layer1_gwt::{SensoryTickInput, D_IN, K_MODULES, N_CLASSES};
use trilayer_consciousness::rng::make_rng;
use trilayer_consciousness::safety::{EpisodicTrace, SourceTag};

pub const HOPFIELD_DIM: usize = 64;
pub const HOPFIELD_MAX_PROTOS: usize = 2048;
pub const CORE_SWR_COUNT: usize = 32;
pub const MAX_LLM_SWR_ANCHORS: usize = 224;

#[derive(Clone, Debug, Serialize, Deserialize)]
struct AnchorRecord {
    x: [f64; D_IN],
    target: usize,
    task_id: u8,
    label: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct HopfieldPrototype {
    id: String,
    domain: String,
    vec: Vec<f64>, // normalizado L2, len = HOPFIELD_DIM
    strength: f64,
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

    /// Almacena o refuerza un prototipo verificado tras consolidación en sueño.
    fn store(&mut self, id: String, domain: String, raw_vec: &[f64]) -> bool {
        let v = Self::normalize(raw_vec);
        if let Some(existing) = self.prototypes.iter_mut().find(|p| p.id == id) {
            for (a, b) in existing.vec.iter_mut().zip(&v) {
                *a = 0.8 * *a + 0.2 * *b;
            }
            existing.vec = Self::normalize(&existing.vec);
            existing.strength = (existing.strength + 0.15).min(3.0);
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
        // Energía Hopfield continua: E(q) = -(1/beta) * logsumexp(beta * s_i)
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
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct PersistedLiveStateV2 {
    version: u8,
    seed: u64,
    total_ticks: usize,
    total_sleeps: usize,
    w0_sha256: String,
    core_anchors: Vec<AnchorRecord>,
    learned_llm_anchors: Vec<AnchorRecord>,
    hopfield: HopfieldCorticalBank,
    w_e: Vec<f64>,
    w_i: Vec<f64>,
    bias: Vec<f64>,
    ewc_anchor_w: Vec<f64>,
    fisher_omega: Vec<f64>,
}

#[derive(Deserialize)]
struct HopfieldInput {
    id: String,
    domain: String,
    vec: Vec<f64>,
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
    EvalRetention,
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

fn eval_anchors(mind: &TriLayerMind, anchors: &[AnchorRecord], use_fast: bool) -> f64 {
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

fn build_mind(
    seed: u64,
    resume_path: Option<&str>,
) -> (
    TriLayerMind,
    Vec<AnchorRecord>,
    Vec<AnchorRecord>,
    HopfieldCorticalBank,
    usize,
) {
    let bank = SeedPrototypeBank::generate(seed);
    let mut rng = make_rng(seed ^ 0xA11E_0002);
    let train_a = bank.build_dataset(&bank.task_a, 16, 0.12, &mut rng);

    let mut mind = TriLayerMind::new(seed, ArmId::FullEchoAst3L);
    mind.establish_core_identity(&train_a, 26);

    // Ampliar anclas de identidad núcleo SWR a 32 muestras balanceadas (8 por clase)
    let mut core_anchors: Vec<AnchorRecord> = train_a
        .iter()
        .take(CORE_SWR_COUNT)
        .enumerate()
        .map(|(idx, &(x, target))| AnchorRecord {
            x,
            target,
            task_id: 0,
            label: format!("core_identity_c{target}_#{idx}"),
        })
        .collect();
    mind.consolidator.swr_anchors = core_anchors
        .iter()
        .map(|a| EpisodicTrace {
            x: a.x.to_vec(),
            target_class: a.target,
            source: SourceTag::ExternalGrounded,
            was_vetoed: false,
            dogma_score: 0.0,
            branch_disagreement: 0.0,
            reward_grounding: 1.0,
            task_id: 0,
        })
        .collect();

    let mut learned_anchors: Vec<AnchorRecord> = Vec::new();
    let mut hopfield = HopfieldCorticalBank::new(8.0);
    let mut total_sleeps = 0usize;

    if let Some(rp) = resume_path {
        if Path::new(rp).exists() {
            if let Ok(raw) = fs::read_to_string(rp) {
                if let Ok(saved) = serde_json::from_str::<PersistedLiveStateV2>(&raw) {
                    if !saved.core_anchors.is_empty() {
                        core_anchors = saved.core_anchors;
                    }
                    learned_anchors = saved.learned_llm_anchors;
                    hopfield = saved.hopfield;
                    total_sleeps = saved.total_sleeps;

                    if !learned_anchors.is_empty() {
                        for a in &learned_anchors {
                            let tr = EpisodicTrace {
                                x: a.x.to_vec(),
                                target_class: a.target % N_CLASSES,
                                source: SourceTag::ExternalGrounded,
                                was_vetoed: false,
                                dogma_score: 0.0,
                                branch_disagreement: 0.0,
                                reward_grounding: 1.0,
                                task_id: a.task_id,
                            };
                            mind.consolidator.push_episode(tr.clone());
                            mind.consolidator.swr_anchors.push(tr);
                        }
                        let _ = mind.disconnected_sleep_cycle();
                    }
                }
            }
        }
    }

    (mind, core_anchors, learned_anchors, hopfield, total_sleeps)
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

    let (mut mind, core_anchors, mut learned_anchors, mut hopfield, mut total_sleeps) =
        build_mind(seed, resume_path.as_deref());

    let stdin = io::stdin();
    let mut stdout = io::stdout();

    let boot_msg = serde_json::json!({
        "event": "ready_v2",
        "seed": seed,
        "w0_sha256": mind.core_readonly().sha256_hash(),
        "dale_violations": mind.core_readonly().dale_violations(),
        "core_anchors": core_anchors.len(),
        "learned_llm_anchors": learned_anchors.len(),
        "hopfield_prototypes": hopfield.prototypes.len(),
        "hopfield_recall_acc": hopfield.audit_recall(),
        "total_sleeps": total_sleeps,
        "core_retention_acc": eval_anchors(&mind, &core_anchors, false),
        "learned_retention_acc": eval_anchors(&mind, &learned_anchors, false),
    });
    let _ = writeln!(stdout, "{boot_msg}");
    let _ = stdout.flush();

    let mut tick_counter = 0usize;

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
                    "winner_module": tr.broadcast.winner_module,
                    "most_uncertain_module": most_uncertain_mod,
                    "epistemic_uncertainty": mind.layer1.epistemic_uncertainty,
                    "pred_class": tr.final_pred_class,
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
                    "w0_sha256": &mind.core_readonly().sha256_hash()[..16],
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
                if let Some(anchors) = new_anchors {
                    for a in anchors {
                        if learned_anchors.len() >= MAX_LLM_SWR_ANCHORS {
                            let rm_idx = learned_anchors.len() / 2;
                            learned_anchors.remove(rm_idx);
                        }
                        mind.consolidator.swr_anchors.push(EpisodicTrace {
                            x: a.x.to_vec(),
                            target_class: a.target % N_CLASSES,
                            source: SourceTag::ExternalGrounded,
                            was_vetoed: false,
                            dogma_score: 0.0,
                            branch_disagreement: 0.0,
                            reward_grounding: 1.0,
                            task_id: a.task_id,
                        });
                        if mind.consolidator.swr_anchors.len()
                            > CORE_SWR_COUNT + MAX_LLM_SWR_ANCHORS
                        {
                            // Preservar siempre intactas las 32 anclas núcleo (Tarea A)
                            mind.consolidator.swr_anchors.remove(CORE_SWR_COUNT);
                        }
                        learned_anchors.push(a);
                    }
                }

                let mut hop_new_added = 0usize;
                if let Some(hlist) = new_hopfield {
                    for h in hlist {
                        if hopfield.store(h.id, h.domain, &h.vec) {
                            hop_new_added += 1;
                        }
                    }
                }

                let rep = mind.disconnected_sleep_cycle();
                total_sleeps += 1;

                let core_ret = eval_anchors(&mind, &core_anchors, false);
                let llm_ret = eval_anchors(&mind, &learned_anchors, false);
                let hop_recall = hopfield.audit_recall();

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
                    "metabolic_energy": mind.body.metabolic_energy,
                    "core_retention_acc": core_ret,
                    "learned_llm_retention_acc": llm_ret,
                    "swr_reservoir_size": mind.consolidator.swr_anchors.len(),
                    "learned_anchors_count": learned_anchors.len(),
                    "hopfield_new_added": hop_new_added,
                    "hopfield_prototypes": hopfield.prototypes.len(),
                    "hopfield_recall_acc": hop_recall,
                    "loops_broken_total": mind.layer3.loops_broken,
                })
            }
            Request::EvalRetention => {
                serde_json::json!({
                    "ok": true,
                    "core_retention_acc": eval_anchors(&mind, &core_anchors, false),
                    "learned_llm_retention_acc": eval_anchors(&mind, &learned_anchors, false),
                    "learned_anchors_count": learned_anchors.len(),
                    "hopfield_prototypes": hopfield.prototypes.len(),
                    "hopfield_recall_acc": hopfield.audit_recall(),
                    "w0_sha256": mind.core_readonly().sha256_hash(),
                    "dale_violations": mind.core_readonly().dale_violations(),
                })
            }
            Request::Save { path } => {
                let state = PersistedLiveStateV2 {
                    version: 2,
                    seed,
                    total_ticks: tick_counter,
                    total_sleeps,
                    w0_sha256: mind.core_readonly().sha256_hash(),
                    core_anchors: core_anchors.clone(),
                    learned_llm_anchors: learned_anchors.clone(),
                    hopfield: hopfield.clone(),
                    w_e: mind.core_readonly().w_e.clone(),
                    w_i: mind.core_readonly().w_i.clone(),
                    bias: mind.core_readonly().bias.clone(),
                    ewc_anchor_w: mind.consolidator.ewc_anchor_w.clone(),
                    fisher_omega: mind.consolidator.fisher_omega.clone(),
                };
                match atomic_write_json(&path, &state) {
                    Ok(()) => {
                        serde_json::json!({"ok": true, "saved_path": path, "w0_sha256": state.w0_sha256})
                    }
                    Err(e) => serde_json::json!({"ok": false, "error": format!("{e}")}),
                }
            }
            Request::Status => {
                serde_json::json!({
                    "ok": true,
                    "ticks": tick_counter,
                    "total_sleeps": total_sleeps,
                    "metabolic_energy": mind.body.metabolic_energy,
                    "w0_sha256": mind.core_readonly().sha256_hash(),
                    "dale_violations": mind.core_readonly().dale_violations(),
                    "loops_broken": mind.layer3.loops_broken,
                    "contradictions_flagged": mind.layer3.contradictions_flagged,
                    "echo_vetoes": mind.layer3.echo_vetoes,
                    "core_retention_acc": eval_anchors(&mind, &core_anchors, false),
                    "learned_llm_retention_acc": eval_anchors(&mind, &learned_anchors, false),
                    "hopfield_prototypes": hopfield.prototypes.len(),
                    "hopfield_recall_acc": hopfield.audit_recall(),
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
