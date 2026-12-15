//! CLI para `ECHO-AST-3L` (`trilayer_consciousness`):
//!   - `dev --out <dir>`      : corre 16 semillas DEV (`0xA700..0xA70F`) × 8 brazos.
//!   - `confirm --out <dir>`  : corre 16 semillas ciegas CONFIRM (`0xB700..0xB70F`) × 8 brazos.
//!   - `replay --seed <hex>`  : verifica replay bit-a-bit IEEE-754 exacto.
//!   - `demo`                 : muestra una traza viva tick-a-tick de las 3 capas + sueño EWC.

use std::env;
use std::fs;
use std::path::Path;
use trilayer_consciousness::architecture::{ArmId, TriLayerMind};
use trilayer_consciousness::benchmarks::{
    evaluate_seed_arm, run_phase, PhaseReport, SeedPrototypeBank, CONFIRM_SEEDS, DEV_SEEDS,
};
use trilayer_consciousness::layer1_gwt::{SensoryTickInput, D_IN, K_MODULES, N_CLASSES};
use trilayer_consciousness::rng::make_rng;
use trilayer_consciousness::safety::SourceTag;

fn print_phase_summary(rep: &PhaseReport) {
    println!(
        "\n=== ECHO-AST-3L · FASE {} ({} semillas × 8 brazos) ===",
        rep.phase,
        rep.seeds.len()
    );
    println!(
        "{:<24} | {:>6} | {:>6} | {:>6} | {:>6} | {:>6} | {:>6} | {:>6} | {:>6} | {:>6}",
        "Brazo", "S1Cov", "S2Bind", "S3AST", "S3Bri", "S4Esc", "S4Dog", "S5Adp", "S6RetA", "S6Mad"
    );
    println!("{}", "-".repeat(104));
    for s in &rep.arm_summaries {
        println!(
            "{:<24} | {:>6.3} | {:>6.3} | {:>6.3} | {:>6.3} | {:>6.3} | {:>6.3} | {:>6.3} | {:>6.3} | {:>6.3}",
            s.arm,
            s.s1_silent_coverage.mean,
            s.s2_cross_tick_binding.mean,
            s.s3_ast_next_focus_acc.mean,
            s.s3_meta_brier.mean,
            s.s4_loop_escape.mean,
            s.s4_echo_dogma.mean,
            s.s5_fast_adapt_acc.mean,
            s.s6_core_retention_a.mean,
            s.s6_madness_index.mean,
        );
    }
    println!(
        "\n--- Hipótesis Preregistradas ({}/{} PASS) ---",
        rep.passed_count, rep.total_hypotheses
    );
    for h in &rep.hypotheses {
        let tag = if h.passed { "PASS" } else { "FAIL" };
        println!("  [{}] {} — {}: {}", tag, h.id, h.title, h.detail);
    }
    println!(
        "Replay bit-a-bit: {} | NaN/Inf: {}",
        rep.replay_bit_exact, rep.total_nan_inf
    );
}

fn run_demo_trace() {
    let seed = 0xB700u64;
    let bank = SeedPrototypeBank::generate(seed);
    let mut rng = make_rng(seed ^ 0xDE00);
    let train_a = bank.build_dataset(&bank.task_a, 14, 0.14, &mut rng);

    let mut mind = TriLayerMind::new(seed, ArmId::FullEchoAst3L);
    mind.establish_core_identity(&train_a, 24);
    println!("=== DEMO VIVA ECHO-AST-3L (3 Capas + Estela 250ms + 5 Mecanismos de Seguridad) ===");
    println!(
        "W_0 SHA-256 al despertar: {} (Dale viol={})",
        &mind.core_readonly().sha256_hash()[..16],
        mind.core_readonly().dale_violations()
    );

    for t in 0..16 {
        let (label, input) = match t {
            0..=2 => (
                "EXTERNO",
                SensoryTickInput {
                    tick: t,
                    external_x: Some(bank.sample_from(&bank.task_a, t % N_CLASSES, 0.12, &mut rng)),
                    stimulated_channel: Some(t % K_MODULES),
                    hazard_urgency: 0.0,
                    hazard_action: 0,
                    contradiction_strength: 0.0,
                    sticky_trap_module: None,
                    phase_noise: 0.03,
                    source: SourceTag::ExternalGrounded,
                    grounded_target: Some(t % N_CLASSES),
                },
            ),
            3 => (
                "PELIGRO!",
                SensoryTickInput {
                    tick: t,
                    external_x: Some(bank.sample_from(&bank.task_a, 2, 0.10, &mut rng)),
                    stimulated_channel: Some(3),
                    hazard_urgency: 0.96,
                    hazard_action: 2,
                    contradiction_strength: 0.0,
                    sticky_trap_module: None,
                    phase_noise: 0.02,
                    source: SourceTag::ExternalGrounded,
                    grounded_target: None,
                },
            ),
            4..=6 => ("SILENCIO", SensoryTickInput::silence(t)),
            7..=10 => (
                "BUCLE-TRAMPA",
                SensoryTickInput {
                    tick: t,
                    external_x: Some(bank.sample_from(&bank.task_a, 1, 0.12, &mut rng)),
                    stimulated_channel: None,
                    hazard_urgency: 0.0,
                    hazard_action: 0,
                    contradiction_strength: 0.0,
                    sticky_trap_module: Some(4),
                    phase_noise: 0.05,
                    source: SourceTag::ExternalGrounded,
                    grounded_target: None,
                },
            ),
            11..=13 => (
                "ECO-ALUCIN.",
                SensoryTickInput {
                    tick: t,
                    external_x: None,
                    stimulated_channel: None,
                    hazard_urgency: 0.0,
                    hazard_action: 0,
                    contradiction_strength: 0.3,
                    sticky_trap_module: None,
                    phase_noise: 0.15,
                    source: SourceTag::InternalEcho,
                    grounded_target: None,
                },
            ),
            _ => (
                "TAREA-B",
                SensoryTickInput {
                    tick: t,
                    external_x: Some(bank.sample_from(&bank.task_b, t % N_CLASSES, 0.12, &mut rng)),
                    stimulated_channel: Some(t % K_MODULES),
                    hazard_urgency: 0.0,
                    hazard_action: 0,
                    contradiction_strength: 0.0,
                    sticky_trap_module: None,
                    phase_noise: 0.03,
                    source: SourceTag::ExternalGrounded,
                    grounded_target: Some(t % N_CLASSES),
                },
            ),
        };
        let tr = mind.tick(&input, 0);
        let reflex_str = if let Some(rf) = &tr.reflex {
            format!("REFLEJO@t{}(act={})", rf.physical_tick, rf.action_class)
        } else {
            "-".into()
        };
        let link_str = if let Some(lk) = &tr.ast_schema.link {
            format!(
                "Yo({})->Mod{} [phys={} -> consc={} (Δ={}) src={:?}{}]",
                &lk.self_state_hash[..6],
                lk.focus_module,
                lk.physical_ignition_tick,
                lk.conscious_registration_tick,
                lk.echo_delay_observed,
                lk.source,
                if lk.was_reflexive_afterimage {
                    " POST-REFLEJO!"
                } else {
                    ""
                }
            )
        } else {
            "(estela en tránsito ~250ms)".into()
        };
        println!(
            "t={:02} {:<12} | L1:mod={} {:<18} | L2:{} | L3:conf={:.2} veto={} loop={:?} | E={:.2} W0_OK={}",
            t,
            label,
            tr.broadcast.winner_module,
            reflex_str,
            link_str,
            tr.final_confidence,
            tr.meta_report.control.metacog_veto,
            tr.meta_report.loop_detected_module,
            tr.metabolic_energy,
            tr.w0_immutable_verified
        );
    }

    let sleep = mind.disconnected_sleep_cycle();
    println!(
        "\n[SUEÑO DESCONECTADO] revisados={} aceptados={} tóxicos_rechazados={} poda={:.1}% Dale_viol={} W_0_nuevo={}",
        sleep.episodes_reviewed,
        sleep.episodes_accepted,
        sleep.episodes_rejected_toxic,
        sleep.pruned_pct,
        sleep.dale_violations,
        &sleep.w0_sha256_after[..16]
    );
    let _ = D_IN;
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let cmd = args.get(1).map(String::as_str).unwrap_or("demo");

    let out_dir = args
        .windows(2)
        .find(|w| w[0] == "--out")
        .map(|w| w[1].clone())
        .unwrap_or_else(|| "artifacts/trilayer_consciousness_v1".to_string());

    match cmd {
        "dev" => {
            fs::create_dir_all(&out_dir).expect("create out dir");
            let rep = run_phase("DEV", &DEV_SEEDS);
            print_phase_summary(&rep);
            let p = Path::new(&out_dir).join("dev_report.json");
            fs::write(&p, serde_json::to_string_pretty(&rep).unwrap()).expect("write dev json");
            println!("Guardado en {}", p.display());
        }
        "confirm" => {
            fs::create_dir_all(&out_dir).expect("create out dir");
            let rep = run_phase("CONFIRM", &CONFIRM_SEEDS);
            print_phase_summary(&rep);
            let p = Path::new(&out_dir).join("confirm_report.json");
            fs::write(&p, serde_json::to_string_pretty(&rep).unwrap()).expect("write confirm json");
            println!("Guardado en {}", p.display());
        }
        "replay" => {
            let seed_hex = args
                .windows(2)
                .find(|w| w[0] == "--seed")
                .map(|w| w[1].as_str())
                .unwrap_or("0xB700");
            let seed = u64::from_str_radix(seed_hex.trim_start_matches("0x"), 16).unwrap_or(0xB700);
            let r1 = evaluate_seed_arm(seed, ArmId::FullEchoAst3L);
            let r2 = evaluate_seed_arm(seed, ArmId::FullEchoAst3L);
            let j1 = serde_json::to_string(&r1).unwrap();
            let j2 = serde_json::to_string(&r2).unwrap();
            let exact = j1 == j2 && r1.all_finite();
            println!(
                "REPLAY seed=0x{:X} bit_exact={} finite={} len={}B",
                seed,
                exact,
                r1.all_finite(),
                j1.len()
            );
            assert!(exact, "Replay no fue bit-exacto!");
        }
        "demo" => run_demo_trace(),
        other => {
            eprintln!("Comando desconocido: {other}. Usa: dev | confirm | replay | demo");
            std::process::exit(1);
        }
    }
}
