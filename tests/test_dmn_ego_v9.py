"""Suite de pruebas unitarias e integración determinista para Arquitectura v9 (Fase 1).

Compatible tanto con `python3 -m unittest discover -s tests -v` (entorno local sin pytest)
como con `pytest -v tests/test_dmn_ego_v9.py` (GitHub Actions CI).

Nota epistemológica:
    Estas pruebas verifican propiedades de **conciencia funcional / de acceso**
    (autopredicción causal, reducción de eps_self, resolución de disonancia en reposo,
    fricción intersubjetiva, determinismo e invariantes numéricos), no *qualia*.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from dmn_ego_v9.autobiographical_memory import AutobiographicalMemory  # noqa: E402
from dmn_ego_v9.dmn_loop import (  # noqa: E402
    DMNLoop,
    FepMarcusMetacogAdapter,
    MetacogDMNBridge,
    TrilayerMpoAdapter,
)
from dmn_ego_v9.interfaces import ContextSignal, EpisodeRecord, MetacogSnapshot, PhaseHooks  # noqa: E402
from dmn_ego_v9.run_dmn_ego_experiment import make_v9_ego_episode  # noqa: E402
from dmn_ego_v9.self_model import (  # noqa: E402
    SelfModelState,
    compute_causal_ego_modulation,
    compute_self_prediction_error,
    predict_own_response,
    update_self_model,
)
from dmn_ego_v9.social_ego_friction import SocialEgoFrictionEngine  # noqa: E402


class TestDmnEgoV9(unittest.TestCase):
    def test_self_model_sha256_roundtrip_and_determinism(self) -> None:
        m = SelfModelState(agent_id="unit_test_ego")
        ctx = ContextSignal(
            tick=0,
            regime_hint=0,
            nut=[1.2, 0.1, 0.0, 0.0, 0.0, 0.0],
            tox=[0.02] * 6,
            front=[0.1] * 6,
            vein=[0.1] * 6,
            energy_ratio=0.9,
        )
        snap = MetacogSnapshot(confidence=0.8, temperature=0.4, pred_error_ema=0.1, retro_or_anomaly=0.05)
        pred = predict_own_response(m, ctx, snap)
        update_self_model(m, pred, 0, 0.85, 1.0, actual_policy_probs=[0.7, 0.1, 0.1, 0.1])

        h1 = m.sha256()
        restored = SelfModelState.from_dict(m.to_dict())
        self.assertEqual(h1, restored.sha256())
        self.assertEqual(m.total_updates, restored.total_updates)

        # Determinismo al clonar y repetir paso
        m_a = restored.clone()
        m_b = restored.clone()
        pa = predict_own_response(m_a, ctx, snap)
        pb = predict_own_response(m_b, ctx, snap)
        self.assertEqual(pa.to_dict(), pb.to_dict())

    def test_self_prediction_error_causal_reduction(self) -> None:
        m = SelfModelState(agent_id="eps_reduction")
        rng = np.random.default_rng(123)
        early_errs = []
        late_errs = []
        snap = MetacogSnapshot(confidence=0.82, temperature=0.42, pred_error_ema=0.08, retro_or_anomaly=0.05)

        for t in range(80):
            ctx, rewards, opt = make_v9_ego_episode(rng, t, 80)
            pred = predict_own_response(m, ctx, snap)
            # Política consistente que sigue la señal óptima del régimen
            probs = [0.05, 0.05, 0.05, 0.05]
            probs[opt] = 0.85
            upd = update_self_model(
                m,
                pred,
                actual_action=opt,
                actual_confidence=0.84,
                observed_reward=rewards[opt],
                actual_policy_probs=probs,
            )
            if t < 20:
                early_errs.append(upd["eps_self"])
            elif t >= 60:
                late_errs.append(upd["eps_self"])

        self.assertLess(float(np.mean(late_errs)), float(np.mean(early_errs)) * 0.55)
        self.assertLess(float(np.mean(late_errs)), 0.25)

    def test_autobiographical_memory_contradiction_detection_and_idle_resolution(self) -> None:
        m = SelfModelState(agent_id="memory_idle")
        mem = AutobiographicalMemory(max_recent=32, max_anchor_episodes=16, contradiction_threshold=0.35)

        # Inyectar episodios consistentes que contradicen un auto-modelo inicial sin entrenar
        for t in range(16):
            r = t % 4
            feats = [1.0, 0.0, 0.0, 0.0, 0.0, 0.78, 0.30, 0.05]
            if r < 3:
                feats[1 + r] = 0.85
            else:
                feats[4] = 0.80
            probs = [0.04, 0.04, 0.04, 0.04]
            probs[r] = 0.88
            ep = EpisodeRecord(
                tick=t,
                episode_id=t + 1,
                regime_idx=r,
                phase_label="A",
                features=feats,
                predicted_action=(r + 1) % 4,
                actual_action=r,
                predicted_confidence=0.45,
                actual_confidence=0.86,
                actual_policy_probs=probs,
                observed_reward=1.0,
                eps_self=0.62,
                action_hit=0.0,
                action_nll=1.4,
                js_div=0.45,
                conf_err=0.41,
            )
            mem.record_episode(ep)

        n_before, err_before, _ = mem.detect_historical_contradictions(m)
        self.assertGreater(n_before, 0)

        summary = mem.consolidate_idle_cycle(m, n_replay_steps=48, ewc_lambda=0.12, rng=np.random.default_rng(7))
        self.assertLess(summary.replay_err_after, err_before)
        self.assertLessEqual(summary.contradictions_after, summary.contradictions_before)
        self.assertGreater(summary.dissonance_resolution_rate, 0.0)
        self.assertIsNotNone(m.identity_baseline_traits)
        self.assertGreater(mem.identity_retention_score(m), 0.90)

    def test_social_ego_friction_updates_tom_and_accelerates_convergence(self) -> None:
        soc = SocialEgoFrictionEngine(seed=42, n_peers=3)
        m = SelfModelState(agent_id="social_test")
        rng = np.random.default_rng(42)

        eps_early = []
        eps_late = []
        tom_vals = []
        for t in range(64):
            ctx, rewards, opt = make_v9_ego_episode(rng, t, 320)  # siempre en Fase A estacionaria
            probs = [0.04, 0.04, 0.04, 0.04]
            probs[opt] = 0.88
            fb = soc.evaluate_social_friction(ctx, opt, 0.85, probs, rewards[opt], m)
            self.assertGreaterEqual(fb.eps_social, 0.0)
            self.assertLessEqual(fb.eps_social, 1.0)
            self.assertEqual(len(fb.per_peer_errors), 3)
            tom_vals.append(fb.tom_prediction_error)
            if t < 16:
                eps_early.append(fb.eps_social)
            elif t >= 48:
                eps_late.append(fb.eps_social)

        self.assertLess(float(np.mean(eps_late)), float(np.mean(eps_early)))
        self.assertLess(float(np.mean(tom_vals[-16:])), 0.10)
        self.assertEqual(soc.total_interactions, 64)

    def test_phase_2_to_5_hooks_noop_compatibility(self) -> None:
        m = SelfModelState(agent_id="hooks_test")
        ctx = ContextSignal(
            tick=1,
            regime_hint=2,
            nut=[0.2] * 6,
            tox=[0.9, 0.1, 0.1, 0.1, 0.1, 0.1],
            front=[0.1] * 6,
            vein=[0.1] * 6,
            energy_ratio=0.75,
        )
        snap = MetacogSnapshot(
            confidence=0.8,
            temperature=0.4,
            pred_error_ema=0.1,
            retro_or_anomaly=0.1,
            expected_rewards=[0.1, 0.2, 0.9, 0.2],
            policy_probs=[0.05, 0.05, 0.85, 0.05],
            action_idx=2,
        )
        hooks = PhaseHooks(
            affective_signal=-0.4,
            viability_stress=0.3,
            workspace_broadcast={"dmn": 0.6, "metacog": 0.4},
            efference_copy=[0.0, 0.0, 1.0, 0.0],
            agency_attribution=0.85,
            modulator_gain=1.2,
            arousal_level=0.65,
        )
        p_none = predict_own_response(m, ctx, snap)
        p_hook = predict_own_response(m, ctx, snap, hooks=hooks)
        self.assertEqual(len(p_hook.action_probs), 4)
        self.assertAlmostEqual(sum(p_hook.action_probs), 1.0, places=6)
        self.assertGreaterEqual(p_hook.action_probs[2], p_none.action_probs[2])

        mod = compute_causal_ego_modulation(m, p_hook, snap, hooks=hooks)
        self.assertAlmostEqual(sum(mod["modulated_probs"]), 1.0, places=6)
        upd = update_self_model(m, p_hook, 2, 0.85, 1.0, snap.policy_probs, hooks=hooks)
        self.assertGreaterEqual(upd["eps_self"], 0.0)

    def test_fep_marcus_adapter_integration(self) -> None:
        adapter = FepMarcusMetacogAdapter(window_size=64)
        bridge = MetacogDMNBridge(
            adapter=adapter,
            condition="dmn_social",
            social_engine=SocialEgoFrictionEngine(seed=777, n_peers=3),
            idle_interval=12,
            seed=777,
        )
        bridge.reset(777)
        loop = DMNLoop(bridge)
        rng = np.random.default_rng(777)
        outcomes = [loop.step(*make_v9_ego_episode(rng, t, 36)) for t in range(36)]
        loop.finalize_idle()

        self.assertEqual(len(outcomes), 36)
        self.assertGreaterEqual(len(bridge.memory.summaries), 3)
        self.assertGreater(bridge.memory.autobiographical_coherence_score(bridge.self_model), 0.70)
        self.assertGreater(float(np.mean([o.observed_reward for o in outcomes])), 0.50)

    def test_rust_mpo_adapter_and_3_condition_deterministic_smoke(self) -> None:
        from validate_micelio_hybrid_metacog import RUST_BIN, TrilayerClient

        if not Path(RUST_BIN).exists():
            self.skipTest(f"Binario trilayer_live no compilado: {RUST_BIN}")

        client = TrilayerClient(seed=0x9099)
        try:
            def run_once(cond: str, seed: int = 9200):
                adapter = TrilayerMpoAdapter(client, deterministic=True)
                social = SocialEgoFrictionEngine(seed=seed, n_peers=3) if cond == "dmn_social" else None
                bridge = MetacogDMNBridge(
                    adapter=adapter,
                    condition=cond,
                    social_engine=social,
                    idle_interval=16,
                    seed=seed,
                )
                bridge.reset(seed)
                loop = DMNLoop(bridge)
                rng = np.random.default_rng(seed)
                outs = [loop.step(*make_v9_ego_episode(rng, t, 48)) for t in range(48)]
                loop.finalize_idle()
                return outs, bridge

            out_b, _ = run_once("baseline_metacog")
            out_i1, br_i1 = run_once("dmn_isolated")
            out_i2, br_i2 = run_once("dmn_isolated")
            out_s, br_s = run_once("dmn_social")

            # Determinismo bit-a-bit en Rust + Python
            self.assertEqual(br_i1.self_model.sha256(), br_i2.self_model.sha256())
            self.assertEqual([o.actual_action for o in out_i1], [o.actual_action for o in out_i2])

            # Invariantes físicos MPO v8.1
            for outs in (out_b, out_i1, out_s):
                self.assertLess(max(o.mpo_trace_err for o in outs), 1e-7)
                self.assertLess(max(o.mpo_povm_err for o in outs), 1e-12)
                self.assertLessEqual(max(o.mpo_bond_dim for o in outs), 8)

            # Reducción de eps_self frente a baseline
            eps_b = float(np.mean([o.eps_self for o in out_b]))
            eps_i = float(np.mean([o.eps_self for o in out_i1]))
            eps_s = float(np.mean([o.eps_self for o in out_s]))
            self.assertLess(eps_i, eps_b)
            self.assertLess(eps_s, eps_b)
            self.assertGreater(br_s.memory.autobiographical_coherence_score(br_s.self_model), 0.75)
        finally:
            client.close()


if __name__ == "__main__":
    unittest.main()
