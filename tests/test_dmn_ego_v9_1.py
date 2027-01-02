"""Tests unitarios e integración de Arquitectura V9.1 — Ego Falsable."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from dmn_ego_v9 import (  # noqa: E402
    AutobiographicalMemory,
    ContextSignal,
    EgoDriftMonitor,
    EgoFalsificationEngine,
    EgoRevisionGate,
    EpisodeRecord,
    FalsifiableEgoLoop,
    FepMarcusMetacogAdapter,
    MetacogSnapshot,
    SelfModelState,
    V9_1_VARIANTS,
    audit_llm_narrative,
    build_tagged_ego_claims,
    compute_decision_and_prediction_metrics,
    compute_identity_metrics,
    holm_bonferroni_adjust,
    paired_stats_with_ci95,
    predict_own_response,
    update_self_model,
)
from dmn_ego_v9.live_bridge import LiveDmnEgoV91Bridge  # noqa: E402


def _make_ctx(tick: int, regime: int = 0) -> ContextSignal:
    nut = [0.85 if regime == 0 else 0.08] * 6
    front = [0.85 if regime == 1 else 0.08] * 6
    tox = [0.85 if regime == 2 else 0.04] * 6
    vein = [0.75 if regime == 3 else 0.12] * 6
    er = 0.25 if regime == 3 else 0.88
    return ContextSignal(
        tick=tick,
        regime_hint=regime,
        nut=nut,
        tox=tox,
        front=front,
        vein=vein,
        energy_ratio=er,
        phase_label="TEST",
    )


def _make_ep(tick: int, regime: int, action: int, conf: float = 0.8, rew: float = 0.9) -> EpisodeRecord:
    feats = [1.0, 0.8 if regime == 0 else 0.1, 0.8 if regime == 1 else 0.1, 0.8 if regime == 2 else 0.05, 0.7 if regime == 3 else 0.1, conf, 0.35, 0.1]
    probs = [0.05] * 4
    probs[action] = 0.85
    return EpisodeRecord(
        tick=tick,
        episode_id=tick + 1,
        regime_idx=regime,
        phase_label="TEST",
        features=feats,
        predicted_action=0,
        actual_action=action,
        predicted_confidence=0.75,
        actual_confidence=conf,
        actual_policy_probs=probs,
        observed_reward=rew,
        eps_self=0.12 if action == 0 else 0.58,
        action_hit=1.0 if action == 0 else 0.0,
        action_nll=0.2 if action == 0 else 1.8,
        js_div=0.05 if action == 0 else 0.65,
        conf_err=abs(conf - 0.75),
    )


class TestDmnEgoV91(unittest.TestCase):
    def test_metrics_and_stats_helpers(self) -> None:
        # Verificar Holm–Bonferroni
        adj = holm_bonferroni_adjust([0.01, 0.04, 0.03, 0.20])
        self.assertAlmostEqual(adj[0], 0.04, places=6)
        self.assertAlmostEqual(adj[2], 0.09, places=6)
        self.assertAlmostEqual(adj[1], 0.09, places=6)
        self.assertAlmostEqual(adj[3], 0.20, places=6)

        # Verificar paired stats con IC95
        a = [0.10, 0.12, 0.11, 0.13, 0.09, 0.10]
        b = [0.30, 0.32, 0.29, 0.31, 0.33, 0.28]
        st = paired_stats_with_ci95(a, b, lower_is_better=True)
        self.assertEqual(st["better_count"], 6)
        self.assertLess(st["p_value"], 1e-4)
        self.assertLess(st["ci95_hi"], 0.0)

        # Verificar métricas desacopladas autopredicción vs decisión
        recs = [
            {
                "regime_idx": 0,
                "phase_label": "A",
                "predicted_action": 0,
                "actual_action": 0,
                "pred_action_probs": [0.8, 0.1, 0.05, 0.05],
                "actual_confidence": 0.85,
                "observed_reward": 0.9,
                "optimal_reward": 1.0,
                "eps_self": 0.10,
                "conf_err": 0.05,
            },
            {
                "regime_idx": 1,
                "phase_label": "A",
                "predicted_action": 1,
                "actual_action": 1,
                "pred_action_probs": [0.1, 0.7, 0.1, 0.1],
                "actual_confidence": 0.7,
                "observed_reward": 0.8,
                "optimal_reward": 1.0,
                "eps_self": 0.18,
                "conf_err": 0.08,
            },
        ]
        m = compute_decision_and_prediction_metrics(recs)
        self.assertEqual(m["global"]["action_accuracy"], 1.0)
        self.assertGreater(m["global"]["action_entropy_norm"], 0.4)
        self.assertAlmostEqual(m["global"]["mean_regret"], 0.15, places=4)

        # Verificar que identidad euclidiana detecta cambio de magnitud aunque coseno=1.0
        id_m = compute_identity_metrics([0.2, 0.2, 0.2, 0.2], [0.8, 0.8, 0.8, 0.8])
        self.assertAlmostEqual(id_m["cosine_similarity"], 1.0, places=4)
        self.assertGreater(id_m["normalized_euclidean_distance"], 0.5)

    def test_drift_monitor_ignores_isolated_outlier_and_detects_shift_and_calibrator(self) -> None:
        mon = EgoDriftMonitor(baseline_window=30, recent_window=12, min_baseline_samples=10)
        # Base nominal estable
        for i in range(18):
            diag = mon.update(
                regime_idx=0, action_nll=0.22 + 0.02 * (i % 3), eps_self=0.10, action_hit=1.0,
                actual_confidence=0.85, observed_reward=0.88,
            )
        self.assertEqual(diag["state"], "nominal")

        # 1 pico aislado NO debe disparar revisión
        diag_iso = mon.update(
            regime_idx=0, action_nll=2.8, eps_self=0.85, action_hit=0.0,
            actual_confidence=0.85, observed_reward=0.88,
        )
        self.assertFalse(diag_iso["should_consider_revision"])
        self.assertIn(diag_iso["state"], ("isolated_error", "nominal"))

        # Degradación sostenida del calibrador (sin cambio de acción)
        mon_cal = EgoDriftMonitor(baseline_window=30, recent_window=12, min_baseline_samples=10, cal_abs_threshold=0.22)
        for _ in range(16):
            mon_cal.update(
                regime_idx=0, action_nll=0.22, eps_self=0.10, action_hit=1.0,
                actual_confidence=0.85, observed_reward=0.86,
            )
        for _ in range(10):
            d_cal = mon_cal.update(
                regime_idx=0, action_nll=0.22, eps_self=0.10, action_hit=1.0,
                actual_confidence=0.95, observed_reward=0.25,
            )
        self.assertTrue(d_cal["calibrator_suspect"])
        self.assertEqual(d_cal["state"], "calibrator_degradation")

        # Shift sostenido en régimen 0
        for _ in range(8):
            d_sh = mon.update(
                regime_idx=0, action_nll=2.1, eps_self=0.68, action_hit=0.0,
                actual_confidence=0.85, observed_reward=0.88,
            )
        self.assertTrue(d_sh["should_consider_revision"])
        self.assertIn(0, d_sh["shifted_regimes"])
        self.assertIn(d_sh["state"], ("regime_shift", "persistent_model_failure", "progressive_drift"))

        # Serialización exacta
        restored = EgoDriftMonitor.load_state_dict(mon.save_state_dict())
        self.assertEqual(restored.diagnose()["state"], d_sh["state"])

    def test_falsification_and_revision_gate_accept_reject_defer(self) -> None:
        model = SelfModelState(agent_id="test_fals")
        # Entrenar ligeramente hacia acción 0 en régimen 0
        ctx0 = _make_ctx(0, regime=0)
        snap = MetacogSnapshot(confidence=0.85, temperature=0.4, pred_error_ema=0.1, retro_or_anomaly=0.0)
        for t in range(12):
            p = predict_own_response(model, ctx0, snap)
            update_self_model(model, p, 0, 0.85, 0.90)

        eng = EgoFalsificationEngine(evidence_threshold=0.40)
        mon = EgoDriftMonitor(min_baseline_samples=8, recent_window=12)
        gate = EgoRevisionGate(min_val_episodes=4, min_evidence_strength=0.40, min_steps_between_revisions=5)

        for t in range(10):
            rec = eng.register_prediction(episode_id=t + 1, tick=t, context=ctx0, pred=predict_own_response(model, ctx0, snap), self_model=model)
            eng.observe_outcome(rec, actual_action=0, actual_confidence=0.85, observed_reward=0.9)
            mon.update(regime_idx=0, action_nll=rec.action_nll, eps_self=rec.eps_self, action_hit=rec.action_hit, actual_confidence=0.85, observed_reward=0.9)

        # Defer por pocos episodios de validación
        ev_low = eng.compute_falsification_evidence(mon)
        dec_defer = gate.evaluate(
            tick=10, current_model=model, candidate_model=model.clone(),
            val_episodes=[_make_ep(10, 0, 1)], anchor_episodes=[], shifted_regimes=[0],
            evidence_strength=0.80,
        )
        self.assertEqual(dec_defer.decision, "defer")

        # Introducir shift real hacia acción 1 en régimen 0
        train_eps = [_make_ep(20 + i, 0, 1, conf=0.82, rew=0.92) for i in range(8)]
        val_eps = [_make_ep(30 + i, 0, 1, conf=0.82, rew=0.92) for i in range(6)]
        for i, ep in enumerate(train_eps):
            rec = eng.register_prediction(episode_id=20 + i, tick=20 + i, context=ctx0, pred=predict_own_response(model, ctx0, snap), self_model=model)
            eng.observe_outcome(rec, actual_action=ep.actual_action, actual_confidence=ep.actual_confidence, observed_reward=ep.observed_reward)
            mon.update(regime_idx=0, action_nll=rec.action_nll, eps_self=rec.eps_self, action_hit=rec.action_hit, actual_confidence=ep.actual_confidence, observed_reward=ep.observed_reward)

        ev = eng.compute_falsification_evidence(mon)
        self.assertTrue(ev.should_propose_revision)
        prop = eng.propose_model_revision(
            tick=35, self_model=model, evidence=ev, train_episodes=train_eps, val_episodes=val_eps, calibrator_trusted=False,
        )
        self.assertIsNotNone(prop)
        assert prop is not None
        # Verificar aislamiento del calibrador cuando calibrator_trusted=False
        self.assertTrue(np.allclose(prop.candidate_model.conf_weights, model.conf_weights))
        dec_acc = eng.evaluate_revision(
            proposal=prop, current_model=model, val_episodes=val_eps, anchor_episodes=[], revision_gate=gate,
        )
        self.assertEqual(dec_acc.decision, "accept")

        # Reject cuando el candidato NO mejora validación (se pasa un modelo sin cambios)
        dec_rej = gate.evaluate(
            tick=60, current_model=model, candidate_model=model.clone(),
            val_episodes=val_eps, anchor_episodes=[], shifted_regimes=[0], evidence_strength=0.9,
        )
        self.assertEqual(dec_rej.decision, "reject")

        # Roundtrip de EgoFalsificationEngine y EgoRevisionGate
        self.assertEqual(EgoRevisionGate.load_state_dict(gate.save_state_dict()).counts, gate.counts)
        self.assertEqual(EgoFalsificationEngine.load_state_dict(eng.save_state_dict()).total_refutations, eng.total_refutations)

    def test_autobiographical_memory_v9_1_replay_and_versioning(self) -> None:
        mem = AutobiographicalMemory(max_recent=32, max_anchor_episodes=16)
        model = SelfModelState(agent_id="mem_v9_1")
        snap0 = mem.save_model_snapshot(model, reason="init")
        for i in range(18):
            mem.record_episode(_make_ep(i, i % 2, 1 if i % 2 == 0 else 0, conf=0.80, rew=0.88))
        out = mem.consolidate_idle_cycle_v9_1(model, heldout_ratio=0.30, n_replay_steps=16, rng=np.random.default_rng(7))
        self.assertIn("replay_val_err_before", out)
        self.assertIn("replay_val_err_after", out)
        self.assertIn("contradiction_drop_error_rise", out)
        self.assertGreater(len(mem.heldout_eval_episodes), 0)
        restored_m = mem.restore_model_version(snap0)
        self.assertIsNotNone(restored_m)
        assert restored_m is not None
        self.assertEqual(restored_m.sha256()[:16], snap0)

        # Verificar persistencia de contradicciones no resueltas y separación de narraciones
        mem.record_narrative({"sleep_id": 1, "llm_narrative": "texto"})
        mem2 = AutobiographicalMemory.load_state_dict(mem.save_state_dict())
        self.assertEqual(len(mem2.narrative_records), 1)
        self.assertEqual(len(mem2.heldout_eval_episodes), len(mem.heldout_eval_episodes))
        self.assertEqual(len(mem2.model_snapshots), len(mem.model_snapshots))

    def test_claim_audit_tags_and_slip_detection(self) -> None:
        obs = {"eps_self_mean": 0.145, "action_hit_rate": 0.875}
        traits = {"risk_aversion": 0.62, "exploration_drive": 0.51}
        claims = build_tagged_ego_claims(
            observed_metrics=obs,
            inferred_traits=traits,
            drift_diagnosis={"state": "nominal", "drift_score": 0.12},
            unresolved_contradictions_count=2,
            llm_narrative="Prueba.",
        )
        self.assertIn("observed", claims)
        self.assertIn("inferred", claims)
        self.assertIn("hypothesis", claims)
        self.assertIn("llm_narrative", claims)

        bad = audit_llm_narrative(
            "Siento emociones y ansiedad, pero no tengo contradicciones, error cero",
            obs, traits, unresolved_contradictions_count=2,
        )
        self.assertFalse(bad["audit_passed"])
        self.assertGreater(bad["slip_count"], 0)
        self.assertGreater(bad["contradiction_count"], 0)
        self.assertTrue(bad["truncated"])

        good = audit_llm_narrative(
            "Mi error eps_self medio es 0.145 y la exactitud alcanza 0.875 con aversión al riesgo de 0.62. "
            "No implica experiencia subjetiva ni qualia.",
            obs, traits, unresolved_contradictions_count=2,
        )
        self.assertTrue(good["audit_passed"])
        self.assertGreaterEqual(good["grounding_numeric_hits"], 3)

    def test_all_8_variants_run_cleanly_on_fep_marcus(self) -> None:
        for var in V9_1_VARIANTS:
            adapter = FepMarcusMetacogAdapter(window_size=40)
            loop = FalsifiableEgoLoop(adapter, variant=var, seed=42, idle_interval=10, replay_steps_per_idle=8)
            loop.reset(42)
            for t in range(16):
                ctx = _make_ctx(t, regime=t % 4)
                rews = [0.2, 0.2, 0.2, 0.2]
                rews[t % 4] = 0.95
                out = loop.step(ctx, rews, t % 4)
                self.assertIn("eps_self", out)
                self.assertIn("drift_state", out)
            self.assertEqual(len(loop.step_records), 16)

    def test_live_v9_1_bridge_roundtrip_and_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            live_dir = Path(td) / "live"
            art_dir = Path(td) / "artifacts"
            bridge = LiveDmnEgoV91Bridge(live_dir=live_dir, artifacts_dir=art_dir, seed=1234)
            for i in range(6):
                pre = bridge.before_step(
                    tick=i, turn=i, most_uncertain=i % 6, unc_vec=[0.3] * 6,
                    recall_sim=0.6, fok_score=0.2, surprise_bpb=2.6, cort_js=0.1,
                    is_fok_candidate=(i == 4), prev_energy=0.85,
                    prev_mpo_conf=0.75, prev_mpo_temp=0.45, prev_mpo_pred_err=0.12, prev_mpo_retro_err=0.05,
                )
                bridge.after_step(
                    pre, concept_id=f"c_{i}", domain="Test", turn_mode="LIVE_LLM_HTTP",
                    actual_action_name="nutrientes" if i % 2 == 0 else "explorar",
                    actual_confidence=0.80, actual_temperature=0.45, observed_reward=0.90,
                    mpo_expected_reward=0.75, mpo_regime="CriticalEdge", mpo_lambda=0.45,
                    mpo_entanglement_entropy=0.25, mpo_coherence=0.40,
                    mpo_trace_err=1e-16, mpo_povm_err=1e-16, mpo_bond_dim=4,
                    oracle_rewards=[1.0, 0.8, 0.15, 0.25], severe_hazard=False,
                )
            sleep_out = bridge.on_sleep_cycle(
                sleep_id=1,
                sleep_summary={"metacog_auroc2_meta": 0.92, "metacog_ece_meta": 0.05, "metacog_brier_meta": 0.04, "rust_core_retention_acc": 1.0, "llm_unseen_heldout_bpb": 1.38, "vault_total_concepts": 50, "total_dale_violations": 0},
                recent_concepts=["concepto_prueba"],
                llm_call_fn=lambda _s, _u: ("En el sueño #1 mi eps_self es 0.25 y la exactitud es 0.50 con entropia de 0.50.", 12.0),
            )
            self.assertEqual(sleep_out["version"], "v9.1-ego-falsable")
            for fname in ("initial_self_model.json", "final_self_model.json", "turns.jsonl", "predictions.jsonl", "sleep_cycles.jsonl"):
                self.assertTrue((art_dir / fname).exists(), f"falta {fname}")

            # Roundtrip exacto del checkpoint V9.1
            sha1 = bridge.self_model.sha256()
            reloaded = LiveDmnEgoV91Bridge(live_dir=live_dir, artifacts_dir=art_dir, seed=1234)
            self.assertTrue(reloaded.restored_from_checkpoint)
            self.assertEqual(reloaded.self_model.sha256(), sha1)
            self.assertEqual(reloaded.total_turns, 6)
            self.assertEqual(reloaded.total_sleeps, 1)


if __name__ == "__main__":
    unittest.main()
