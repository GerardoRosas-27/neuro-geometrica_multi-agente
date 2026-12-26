use quantum_metacog::config::{ArbiterParams, BoundaryConfig, EngineConfig};
use quantum_metacog::runtime::QuantumMetacogEngine;
use std::env;

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut ticks: usize = 64;
    let mut sites: usize = 6;
    let mut chi_max: usize = 8;
    let mut alpha: f64 = 0.45;
    let mut beta: f64 = 0.30;
    let mut gamma: f64 = 0.25;
    let mut decay: f64 = 0.15;
    let mut seed: u64 = 0xC0DE_2026_0801;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--ticks" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    ticks = v.parse().unwrap_or(ticks);
                }
            }
            "--sites" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    sites = v.parse().unwrap_or(sites);
                }
            }
            "--chi-max" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    chi_max = v.parse().unwrap_or(chi_max);
                }
            }
            "--alpha" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    alpha = v.parse().unwrap_or(alpha);
                }
            }
            "--beta" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    beta = v.parse().unwrap_or(beta);
                }
            }
            "--gamma" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    gamma = v.parse().unwrap_or(gamma);
                }
            }
            "--decay" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    decay = v.parse().unwrap_or(decay);
                }
            }
            "--seed" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    seed = v.parse().unwrap_or(seed);
                }
            }
            _ => {}
        }
        i += 1;
    }

    let cfg = EngineConfig {
        initial_sites: sites,
        max_bond_dim: chi_max,
        arbiter: ArbiterParams {
            alpha,
            beta,
            gamma,
            decay,
        },
        boundary: BoundaryConfig {
            min_sites: sites.saturating_sub(2).max(2),
            max_sites: sites + 2,
            ..BoundaryConfig::default()
        },
        seed,
        ..EngineConfig::default()
    };

    let mut engine = QuantumMetacogEngine::new(cfg).expect("failed to init engine");
    for _ in 0..ticks {
        let rec = engine.step().expect("step failed");
        println!("{}", serde_json::to_string(&rec).expect("serialize failed"));
    }
}
