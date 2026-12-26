pub mod arbiter;
pub mod config;
pub mod observation;
pub mod runtime;
pub mod state;
pub mod substrate;

pub use arbiter::{MeasurementDecision, MetacognitiveArbiter, ZenoArbiter, ZenoRegime};
pub use config::{ArbiterParams, BoundaryConfig, EngineConfig, NodeId, StateError};
pub use observation::{
    BoundaryEvent, CausalRecord, DynamicBoundary, MeasurementOutcome, RetrodictionBuffer,
    RetrodictionReport, WeakPovm,
};
pub use runtime::{QuantumMetacogEngine, TelemetryRecord};
pub use state::{MpoSite, MpoState, QuantumState};
pub use substrate::{CausalGraph, EnvNode};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::substrate::unitary_qca::{heisenberg_xxz_gate, rx, unitarity_error};
    use num_complex::Complex64;
    use rand::Rng;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    fn dense_conj_two_site(
        rho: &[Complex64],
        n: usize,
        a: usize,
        b: usize,
        gate: &[Complex64],
    ) -> Vec<Complex64> {
        let dim = 1usize << n;
        let mut u_full = vec![Complex64::new(0.0, 0.0); dim * dim];
        let shift_a = n - 1 - a;
        let shift_b = n - 1 - b;
        let mask_ab = (1usize << shift_a) | (1usize << shift_b);

        for col in 0..dim {
            let ca = (col >> shift_a) & 1;
            let cb = (col >> shift_b) & 1;
            let g_col = ca * 2 + cb;
            let base = col & !mask_ab;
            for g_row in 0..4 {
                let ra = (g_row >> 1) & 1;
                let rb = g_row & 1;
                let row = base | (ra << shift_a) | (rb << shift_b);
                u_full[row * dim + col] = gate[g_row * 4 + g_col];
            }
        }
        let mut tmp = vec![Complex64::new(0.0, 0.0); dim * dim];
        for i in 0..dim {
            for j in 0..dim {
                let mut acc = Complex64::new(0.0, 0.0);
                for k in 0..dim {
                    acc += rho[i * dim + k] * u_full[j * dim + k].conj();
                }
                tmp[i * dim + j] = acc;
            }
        }
        let mut out = vec![Complex64::new(0.0, 0.0); dim * dim];
        for i in 0..dim {
            for j in 0..dim {
                let mut acc = Complex64::new(0.0, 0.0);
                for k in 0..dim {
                    acc += u_full[i * dim + k] * tmp[k * dim + j];
                }
                out[i * dim + j] = acc;
            }
        }
        out
    }

    fn frob_diff(a: &[Complex64], b: &[Complex64]) -> f64 {
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (*x - *y).norm_sqr())
            .sum::<f64>()
            .sqrt()
    }

    fn hermiticity_err(rho: &[Complex64], dim: usize) -> f64 {
        let mut err2 = 0.0_f64;
        for i in 0..dim {
            for j in 0..dim {
                err2 += (rho[i * dim + j] - rho[j * dim + i].conj()).norm_sqr();
            }
        }
        err2.sqrt()
    }

    #[test]
    fn test_povm_completeness() {
        for i in 0..=100 {
            let lambda = (i as f64) / 100.0;
            let povm = WeakPovm::new(lambda);
            let err = povm.completeness_error();
            assert!(
                err < 1e-12,
                "POVM completeness violated for lambda={lambda}: err={err}"
            );
        }
        let g = heisenberg_xxz_gate(0.37, 0.55);
        assert!(unitarity_error(&g, 4) < 1e-13);
    }

    #[test]
    fn test_mpo_trace_and_hermiticity() {
        for n in [3usize, 4usize] {
            let mut mpo = MpoState::new_product_zero(n, 2, 8, 1e-10).unwrap();
            let mut rng = ChaCha8Rng::seed_from_u64(0xABCD_0000 + n as u64);
            for _tick in 0..100 {
                let k = rng.gen_range(0..(n - 1));
                let th = rng.gen_range(-0.6..0.6);
                let jz = rng.gen_range(0.1..1.0);
                let g = heisenberg_xxz_gate(th, jz);
                mpo.apply_local_unitary(k, k + 1, &g);

                let target = rng.gen_range(0..n);
                let lam = rng.gen_range(0.05..0.90);
                let povm = WeakPovm::new(lam);
                let _ = povm.measure_site(&mut mpo, target, &mut rng).unwrap();

                let tr_err = (mpo.trace() - Complex64::new(1.0, 0.0)).norm();
                assert!(tr_err < 1e-7, "trace error {tr_err} at n={n}");
            }
            let dim = 1usize << n;
            let dense = mpo.to_dense().unwrap();
            let herm_err = hermiticity_err(&dense, dim);
            assert!(herm_err < 1e-7, "hermiticity error {herm_err} at n={n}");
            for i in 0..dim {
                assert!(
                    dense[i * dim + i].re > -1e-6,
                    "negative diagonal population at n={n}, i={i}: {}",
                    dense[i * dim + i].re
                );
            }
        }
    }

    #[test]
    fn test_zeno_freezing_regime() {
        // Un qubit bajo rotación continua R_x(theta) con gamma=0 y lambda=0.95 debe congelarse en |0>
        let theta = 0.20_f64;
        let steps = 16usize; // Libre: theta * steps = 3.2 rad ~ pi -> P(|0>) < 0.05

        let mut free_state = MpoState::new_product_zero(1, 2, 4, 1e-12).unwrap();
        let u_rot = rx(theta);
        for _ in 0..steps {
            free_state.apply_single_site_unitary(0, &u_rot).unwrap();
        }
        let p0_free = free_state.reduced_site_density(0).unwrap()[0].re;

        // Régimen Zenón (promediado sobre 40 trayectorias deterministas con lambda fuerte = 0.95, gamma = 0)
        let mut mean_p0_zeno = 0.0_f64;
        let trials = 40usize;
        let povm = WeakPovm::new(0.95);
        for seed in 0..trials {
            let mut zeno_state = MpoState::new_product_zero(1, 2, 4, 1e-12).unwrap();
            let mut rng = ChaCha8Rng::seed_from_u64(9000 + seed as u64);
            for _ in 0..steps {
                zeno_state.apply_single_site_unitary(0, &u_rot).unwrap();
                let _ = povm.measure_site(&mut zeno_state, 0, &mut rng).unwrap();
            }
            // Evaluar fidelidad con estado inicial congelado |0> en la mayoría de trayectorias
            mean_p0_zeno += zeno_state.reduced_site_density(0).unwrap()[0].re;
        }
        mean_p0_zeno /= trials as f64;
        assert!(
            p0_free < 0.05,
            "expected free rotation to leave |0>, got p0_free={p0_free}"
        );
        // Bajo efecto Zenón cuántico real la transición se suprime: en el caso sin post-selección
        // la mezcla permanece muy por encima de la inversión libre, y con medición proyectiva
        // continua la probabilidad de supervivencia por paso es cos^2(theta/2) ≈ 0.99 -> 0.85^1? no: 0.99^16 ≈ 0.85!
        let mut p_survive_all = 0usize;
        for seed in 0..200 {
            let mut st = MpoState::new_product_zero(1, 2, 4, 1e-12).unwrap();
            let mut rng = ChaCha8Rng::seed_from_u64(12000 + seed as u64);
            let mut stayed = true;
            for _ in 0..steps {
                st.apply_single_site_unitary(0, &u_rot).unwrap();
                let out = povm.measure_site(&mut st, 0, &mut rng).unwrap();
                if out.outcome_m != 0 {
                    stayed = false;
                    break;
                }
            }
            if stayed {
                p_survive_all += 1;
            }
        }
        let zeno_rate = (p_survive_all as f64) / 200.0;
        // Sin medición, la probabilidad de seguir en |0> tras 16 pasos es p0_free (< 0.05).
        // Con medición fuerte frecuente, la supervivencia de Zeno supera ampliamente p0_free.
        assert!(
            mean_p0_zeno > 0.35 && zeno_rate > p0_free * 5.0,
            "expected Zeno suppression: p0_free={p0_free:.4}, mean_p0_zeno={mean_p0_zeno:.4}, zeno_rate={zeno_rate:.4}"
        );
    }

    #[test]
    fn test_antizeno_escape_regime() {
        let cfg_frozen = EngineConfig {
            initial_sites: 4,
            max_bond_dim: 6,
            arbiter: ArbiterParams {
                alpha: 0.15,
                beta: 0.65,
                gamma: 0.0,
                decay: 0.15,
            },
            boundary: BoundaryConfig {
                eval_interval: 10_000,
                ..BoundaryConfig::default()
            },
            seed: 42,
            ..EngineConfig::default()
        };
        let cfg_escape = EngineConfig {
            initial_sites: 4,
            max_bond_dim: 6,
            arbiter: ArbiterParams {
                alpha: 0.35,
                beta: 0.35,
                gamma: 0.45,
                decay: 0.12,
            },
            boundary: BoundaryConfig {
                eval_interval: 10_000,
                ..BoundaryConfig::default()
            },
            seed: 42,
            ..EngineConfig::default()
        };

        let mut eng_f = QuantumMetacogEngine::new(cfg_frozen).unwrap();
        let mut eng_e = QuantumMetacogEngine::new(cfg_escape).unwrap();
        let mut ent_e = Vec::new();
        for _ in 0..40 {
            let _ = eng_f.step().unwrap();
            let rec = eng_e.step().unwrap();
            ent_e.push(rec.entanglement_entropy);
        }
        let visited_f = eng_f
            .arbiter
            .visit_counts
            .iter()
            .filter(|&&c| c > 0)
            .count();
        let visited_e = eng_e
            .arbiter
            .visit_counts
            .iter()
            .filter(|&&c| c > 0)
            .count();
        let mean_ent_e: f64 = ent_e.iter().sum::<f64>() / ent_e.len() as f64;
        assert!(
            visited_e >= 3 && visited_e > visited_f,
            "Anti-Zeno must visit more sites than frozen Zeno: escape={visited_e}, frozen={visited_f}"
        );
        assert!(
            mean_ent_e > 0.05 && mean_ent_e < (4.0_f64).ln() * 2.0,
            "entropy should remain in non-trivial intermediate band: {mean_ent_e}"
        );
    }

    #[test]
    fn test_svd_truncation_bound() {
        let mut mpo = MpoState::new_product_zero(6, 2, 3, 1e-12).unwrap();
        // Inclinar cada sitio fuera de |0> (|000000> es autoestado exacto de XXZ y tendría chi=1)
        for k in 0..6 {
            let tilt = rx(0.75 + 0.18 * (k as f64));
            mpo.apply_single_site_unitary(k, &tilt).unwrap();
        }
        for step in 0..24 {
            let g = heisenberg_xxz_gate(0.42 + 0.03 * (step as f64), 0.7);
            let start = step % 2;
            let mut k = start;
            while k + 1 < 6 {
                mpo.apply_local_unitary(k, k + 1, &g);
                assert!(
                    mpo.current_max_bond_dim() <= 3,
                    "bond dim exceeded max_bond_dim=3: {}",
                    mpo.current_max_bond_dim()
                );
                k += 2;
            }
        }
        assert!(
            mpo.cumulative_truncation_error > 0.0,
            "expected non-zero truncation error under tight chi_max=3"
        );
    }

    #[test]
    fn test_retrodiction_determinism() {
        let cfg = EngineConfig {
            initial_sites: 4,
            max_bond_dim: 6,
            seed: 0xDEAD_BEEF_1234,
            ..EngineConfig::default()
        };
        let mut a = QuantumMetacogEngine::new(cfg.clone()).unwrap();
        let mut b = QuantumMetacogEngine::new(cfg).unwrap();
        for _ in 0..30 {
            let ra = a.step().unwrap();
            let rb = b.step().unwrap();
            assert_eq!(
                serde_json::to_string(&ra).unwrap(),
                serde_json::to_string(&rb).unwrap()
            );
        }
        assert_eq!(a.sha256_hash(), b.sha256_hash());
    }

    #[test]
    fn test_mpo_vs_dense_exact_equivalence() {
        let n = 3usize;
        let dim = 1usize << n;
        let mut mpo = MpoState::new_product_zero(n, 2, 16, 1e-14).unwrap();
        let mut dense = vec![Complex64::new(0.0, 0.0); dim * dim];
        dense[0] = Complex64::new(1.0, 0.0);

        let g01 = heisenberg_xxz_gate(0.31, 0.65);
        let g12 = heisenberg_xxz_gate(0.47, 0.40);
        mpo.apply_local_unitary(0, 1, &g01);
        dense = dense_conj_two_site(&dense, n, 0, 1, &g01);
        mpo.apply_local_unitary(1, 2, &g12);
        dense = dense_conj_two_site(&dense, n, 1, 2, &g12);

        let err = frob_diff(&mpo.to_dense().unwrap(), &dense);
        assert!(err < 1e-12, "MPO vs dense mismatch: {err}");

        // Verificar traza parcial del sitio 2
        let mut reduced_dense = vec![Complex64::new(0.0, 0.0); 4 * 4];
        for r in 0..4 {
            for c in 0..4 {
                reduced_dense[r * 4 + c] =
                    dense[(r * 2) * dim + (c * 2)] + dense[(r * 2 + 1) * dim + (c * 2 + 1)];
            }
        }
        mpo.partial_trace_site(2).unwrap();
        let err_pt = frob_diff(&mpo.to_dense().unwrap(), &reduced_dense);
        assert!(err_pt < 1e-12, "partial_trace_site mismatch: {err_pt}");
    }

    #[test]
    fn test_dynamic_boundary_absorb_and_expel() {
        let cfg = EngineConfig {
            initial_sites: 4,
            max_bond_dim: 6,
            boundary: BoundaryConfig {
                eval_interval: 1,
                min_sites: 3,
                max_sites: 6,
                absorb_threshold: 0.10,
                expel_coherence_threshold: 1.1,
                expel_entropy_threshold: 1.1,
            },
            ..EngineConfig::default()
        };
        let mut eng = QuantumMetacogEngine::new(cfg).unwrap();
        eng.tick = 1;
        let ev_abs = eng
            .boundary
            .evaluate(&mut eng.state, &mut eng.graph, &mut eng.arbiter, 1, 0, 1.0)
            .unwrap();
        assert!(matches!(ev_abs, BoundaryEvent::Absorbed { .. }));
        assert_eq!(eng.state.n_sites(), 5);
        assert!((eng.state.trace() - Complex64::new(1.0, 0.0)).norm() < 1e-10);

        // Forzar expulsión al estar ya en max_sites
        eng.boundary.config.absorb_threshold = 99.0;
        let ev_exp = eng
            .boundary
            .evaluate(&mut eng.state, &mut eng.graph, &mut eng.arbiter, 2, 0, 0.0)
            .unwrap();
        assert!(matches!(ev_exp, BoundaryEvent::Expelled { .. }));
        assert_eq!(eng.state.n_sites(), 4);
        assert!((eng.state.trace() - Complex64::new(1.0, 0.0)).norm() < 1e-10);
    }

    #[test]
    fn test_checkpoint_roundtrip_sha256() {
        let mut eng = QuantumMetacogEngine::new(EngineConfig::default()).unwrap();
        for _ in 0..15 {
            let _ = eng.step().unwrap();
        }
        let h_before = eng.sha256_hash();
        let json = serde_json::to_string(&eng).unwrap();
        let mut restored: QuantumMetacogEngine = serde_json::from_str(&json).unwrap();
        assert_eq!(h_before, restored.sha256_hash());

        for _ in 0..10 {
            let r1 = eng.step().unwrap();
            let r2 = restored.step().unwrap();
            assert_eq!(
                serde_json::to_string(&r1).unwrap(),
                serde_json::to_string(&r2).unwrap()
            );
        }
        assert_eq!(eng.sha256_hash(), restored.sha256_hash());
    }

    #[test]
    fn test_causal_light_cone_locality() {
        let n = 4usize;
        let mut a = MpoState::new_product_zero(n, 2, 8, 1e-12).unwrap();
        let mut b = a.clone();
        // Perturbación local en sitio 0
        let kick = rx(1.25);
        b.apply_single_site_unitary(0, &kick).unwrap();

        let gate = heisenberg_xxz_gate(0.35, 0.5);
        let g = CausalGraph::new(n, 2);
        // En 2 ticks brickwork (capas (0,1),(2,3) y luego (1,2)), el cono de luz desde 0
        // aún NO alcanza el sitio 3 (distancia 3 > 2 ticks).
        for tick in 0..2 {
            for (i, j) in g.brickwork_layer(tick) {
                a.apply_local_unitary(i, j, &gate);
                b.apply_local_unitary(i, j, &gate);
            }
        }
        let diff_before = frob_diff(
            &a.reduced_site_density(3).unwrap(),
            &b.reduced_site_density(3).unwrap(),
        );
        assert!(
            diff_before < 1e-12,
            "causal light cone violated at tick 2: diff={diff_before}"
        );
    }
}
