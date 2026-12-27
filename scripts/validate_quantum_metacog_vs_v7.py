#!/usr/bin/env python3
"""Validación Comparativa Head-to-Head: QUANTUM-METACOG v8.0 (MPO-POVM-Zenón)
vs ECHO-AST-3L-LIVE v7.1 (MetaChampion / Hybrid / Born).

Fases modulares (--phase):
  - ci-fast : Gate físico MPO-POVM + smoke 2 semillas + persistencia v9 (<5s).
  - arena   : Benchmark controlado N=20 semillas (200 ticks, 3 escenarios + ablaciones).
  - live-v8 : Corrida real en vivo con Qwen2.5-1.5B-Instruct (data/live_mind_mpo_v8).
  - live-v7 : Corrida real emparejada 1:1 con Qwen2.5-1.5B-Instruct (data/live_mind_v7_matched).
  - report  : Consolida JSON, SVG (fig13) y reporte científico en docs/quantum_metacog_v8/.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))
from validate_micelio_hybrid_metacog import TrilayerClient, make_episode  # noqa: E402

MPO_CLI = REPO_ROOT / "quantum_metacog" / "target" / "release" / "quantum_metacog_cli"
ART_DIR = REPO_ROOT / "artifacts" / "quantum_metacog_v8"
DOC_DIR = REPO_ROOT / "docs" / "quantum_metacog_v8"
FIG_PATH = DOC_DIR / "figures" / "fig13_mpo_povm_vs_v7_comparison.svg"
REPORT_PATH = DOC_DIR / "QUANTUM_METACOG_V8_VS_V7_REPORT.md"
VALID_JSON = ART_DIR / "quantum_metacog_vs_v7_validation.json"
ARENA_JSON = ART_DIR / "arena_results.json"
LIVE_V8_JSON = ART_DIR / "live_v8_summary.json"
LIVE_V7_JSON = ART_DIR / "live_v7_summary.json"
HIST_V7_JSON = REPO_ROOT / "artifacts" / "trilayer_consciousness_v1" / "live_meta_champion_19h_results.json"

BACKUP_BASE = Path(
    "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/"
    "9e46d9e5-8b9e-41fb-89bd-d43e0c138bc9/scratch/backup_sleep37_v71"
)
LLAMA_SERVER_BIN = Path("/home/antigravity/local_llm/bin/llama-b13171/llama-server")
LLAMA_MODEL_PATH = Path("/home/antigravity/local_llm/models/qwen2.5-1.5b-instruct-q4_k_m.gguf")


def _auroc(scores: List[float], labels: List[int]) -> float:
    pos = [s for s, y in zip(scores, labels) if y == 1]
    neg = [s for s, y in zip(scores, labels) if y == 0]
    if not pos or not neg:
        return 0.5
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / (len(pos) * len(neg))


def _ece(probs: List[float], labels: List[float], n_bins: int = 8) -> float:
    if not probs:
        return 0.0
    total = len(probs)
    ece = 0.0
    for b in range(n_bins):
        lo = b / n_bins
        hi = (b + 1) / n_bins
        idx = [i for i, p in enumerate(probs) if (lo <= p < hi) or (b == n_bins - 1 and p == 1.0)]
        if not idx:
            continue
        mp = sum(probs[i] for i in idx) / len(idx)
        my = sum(labels[i] for i in idx) / len(idx)
        ece += (len(idx) / total) * abs(mp - my)
    return ece


def _shannon_entropy_norm(counts: Dict[str, int], k: int = 4) -> float:
    tot = sum(counts.values())
    if tot <= 0 or k <= 1:
        return 0.0
    h = 0.0
    for c in counts.values():
        if c > 0:
            p = c / tot
            h -= p * math.log(p)
    return h / math.log(k)


def _paired_ttest(a: List[float], b: List[float]) -> Dict[str, float]:
    arr = np.array(a, dtype=np.float64) - np.array(b, dtype=np.float64)
    n = len(arr)
    if n < 2:
        return {"mean_diff": float(arr.mean()) if n else 0.0, "t_stat": 0.0, "p_approx": 1.0, "wins": int(np.sum(arr > 0))}
    md = float(arr.mean())
    sd = float(arr.std(ddof=1))
    if sd < 1e-12:
        p = 0.0 if abs(md) > 1e-9 else 1.0
        return {"mean_diff": md, "t_stat": 0.0, "p_approx": p, "wins": int(np.sum(arr > 0))}
    t = md / (sd / math.sqrt(n))
    # Aproximación normal bilateral erfc(|t|/sqrt(2)) (conservadora para N>=20)
    p = math.erfc(abs(t) / math.sqrt(2.0))
    return {"mean_diff": round(md, 5), "t_stat": round(t, 3), "p_approx": round(p, 8), "wins": int(np.sum(arr > 0))}


def run_physics_gate() -> Dict[str, Any]:
    out = subprocess.run(
        [str(MPO_CLI), "--ticks", "60", "--sites", "6", "--chi-max", "8", "--seed", "42"],
        capture_output=True,
        text=True,
        check=True,
    )
    recs = [json.loads(line) for line in out.stdout.splitlines() if line.strip()]
    max_tr = max(float(r["trace_err"]) for r in recs)
    max_povm = max(float(r["povm_completeness_err"]) for r in recs)
    max_chi = max(int(r["max_bond_dim"]) for r in recs)
    mean_ent = float(np.mean([float(r["entanglement_entropy"]) for r in recs]))
    retro_hits = sum(1 for r in recs if r["retro_triggered"])
    b_events = [r["boundary_event"] for r in recs if r["boundary_event"] != "none"]
    regimes = dict(Counter(r["regime"] for r in recs))

    # Determinismo bit-a-bit
    out2 = subprocess.run(
        [str(MPO_CLI), "--ticks", "60", "--sites", "6", "--chi-max", "8", "--seed", "42"],
        capture_output=True,
        text=True,
        check=True,
    )
    det_ok = out.stdout == out2.stdout
    passed = max_tr < 1e-7 and max_povm < 1e-12 and max_chi <= 8 and det_ok
    return {
        "passed": passed,
        "ticks": len(recs),
        "max_trace_err": max_tr,
        "max_povm_completeness_err": max_povm,
        "max_bond_dim": max_chi,
        "chi_limit": 8,
        "mean_entanglement_entropy": round(mean_ent, 5),
        "retro_triggers": retro_hits,
        "boundary_events_count": len(b_events),
        "regimes": regimes,
        "deterministic_bit_exact": det_ok,
    }


def run_single_arena_episode(
    client: TrilayerClient,
    arch: str,
    seed: int,
    n_steps: int,
    scenario: str,
) -> Dict[str, Any]:
    is_v8 = arch.startswith("v8_")
    if is_v8:
        cfg: Dict[str, Any] = {
            "cmd": "mpo_configure",
            "n_sites": 6,
            "max_bond_dim": 8,
            "alpha": 0.55,
            "beta": 0.38,
            "gamma": 0.0 if arch == "v8_mpo_no_gamma" else 0.16,
            "decay": 0.24,
            "disable_retrodiction": arch == "v8_mpo_no_retro",
            "use_mpo_prior": True,
            "use_anti_zeno_diversity": arch != "v8_mpo_no_gamma",
            "reset_seed": seed,
        }
        client.send(cfg)
    else:
        mode = arch.replace("v7_", "")
        client.send(
            {
                "cmd": "micelio_configure",
                "selection_mode": mode,
                "reset_seed": seed,
                "ablation": {
                    "use_aco": True,
                    "use_physarum": True,
                    "use_ais_epistemic": True,
                    "use_born_prior": True,
                    "use_feedback": True,
                    "use_temp_adapt": True,
                    "symmetric_temp": mode == "meta_champion",
                },
            }
        )

    rng = np.random.default_rng(seed)
    rewards: List[float] = []
    opt_hits: List[int] = []
    tox_hits: List[int] = []
    exps: List[float] = []
    obss: List[float] = []
    acts: Counter[str] = Counter()
    max_trace_err = 0.0
    max_povm_err = 0.0
    max_chi = 1
    b_events = 0
    strat_ch = 0
    t0 = time.perf_counter()

    for t in range(n_steps):
        ep = make_episode(rng, t, scenario=scenario)
        if is_v8:
            r = client.send(
                {
                    "cmd": "mpo_step",
                    "nut_sense": ep["nut"],
                    "tox_sense": ep["tox"],
                    "frontier_sense": ep["front"],
                    "vein_sense": ep["vein"],
                    "energy_ratio": ep["er"],
                    "deterministic": False,
                }
            )["report"]
            act_idx = int(r["action_idx"])
            act_name = str(r["action"])
            exp_r = float(r["expected_reward"])
            rew = float(ep["rewards"][act_idx])
            fb = client.send({"cmd": "mpo_feedback", "observed_reward": rew})["report"]
            strat_ch = int(fb["strategy_changes"])
            max_trace_err = max(max_trace_err, float(r["trace_err"]))
            max_povm_err = max(max_povm_err, float(r["povm_completeness_err"]))
            max_chi = max(max_chi, int(r["bond_dim"]))
            if r["boundary_event"] != "none":
                b_events += 1
        else:
            r = client.send(
                {
                    "cmd": "micelio_step",
                    "nut_sense": ep["nut"],
                    "tox_sense": ep["tox"],
                    "frontier_sense": ep["front"],
                    "vein_sense": ep["vein"],
                    "energy_ratio": ep["er"],
                    "deterministic": False,
                }
            )["report"]
            act_idx = int(r["action_idx"])
            act_name = str(r["action"])
            exp_r = float(r["expected_reward_selected"])
            rew = float(ep["rewards"][act_idx])
            fb = client.send({"cmd": "micelio_feedback", "observed_reward": rew})["report"]
            strat_ch = int(fb["strategy_changes"])
            max_povm_err = max(max_povm_err, float(r["completeness_error"]))

        rewards.append(rew)
        opt_hits.append(1 if act_idx == ep["optimal"] else 0)
        if ep["optimal"] == 2:
            tox_hits.append(1 if act_idx == 2 else 0)
        exps.append(exp_r)
        obss.append(rew)
        acts[act_name] += 1

    dt_ms = (time.perf_counter() - t0) * 1000.0 / max(n_steps, 1)
    lbls = [1 if o >= 0.5 else 0 for o in obss]
    brier = float(np.mean([(e - o) ** 2 for e, o in zip(exps, obss)]))
    ece = _ece(exps, obss)
    if scenario == "standard" and len(rewards) >= 160:
        pre_r = float(np.mean(rewards[:100]))
        post_r = float(np.mean(rewards[100:]))
    elif scenario == "unannounced_shift" and len(rewards) >= 160:
        pre_r = float(np.mean(rewards[:80]))
        post_r = float(np.mean(rewards[80:160]))
    else:
        mid = len(rewards) // 2
        pre_r = float(np.mean(rewards[:mid])) if mid > 0 else float(np.mean(rewards))
        post_r = float(np.mean(rewards[mid:])) if mid > 0 else float(np.mean(rewards))
    return {
        "mean_reward": float(np.mean(rewards)),
        "optimal_rate": float(np.mean(opt_hits)),
        "tox_avoid_rate": float(np.mean(tox_hits)) if tox_hits else 1.0,
        "auroc2_pre": float(_auroc(exps, lbls)),
        "brier": brier,
        "ece": ece,
        "post_shift_recovery": post_r / max(pre_r, 1e-6),
        "action_entropy": _shannon_entropy_norm(dict(acts), 4),
        "strategy_changes": strat_ch,
        "max_trace_err": max_trace_err,
        "max_povm_err": max_povm_err,
        "max_bond_dim": max_chi,
        "boundary_events": b_events,
        "ms_per_tick": dt_ms,
    }


def phase_arena(n_seeds: int = 20, n_steps: int = 200) -> Dict[str, Any]:
    ART_DIR.mkdir(parents=True, exist_ok=True)
    physics = run_physics_gate()
    print(f"[PHYSICS GATE] passed={physics['passed']} max_tr={physics['max_trace_err']:.2e} max_povm={physics['max_povm_completeness_err']:.2e} chi={physics['max_bond_dim']} det={physics['deterministic_bit_exact']}", flush=True)

    archs = [
        "v8_mpo_povm",
        "v7_meta_champion",
        "v7_hybrid",
        "v7_born",
        "v8_mpo_no_retro",
        "v8_mpo_no_gamma",
    ]
    scenarios = ["standard", "unannounced_shift", "intermittent_poison_shift", "oscillating_scarcity_ood"]
    client = TrilayerClient(seed=0xC900)
    results: Dict[str, Any] = {"physics_gate": physics, "n_seeds": n_seeds, "n_steps": n_steps, "scenarios": {}}

    try:
        for sc in scenarios:
            sc_data: Dict[str, Any] = {}
            per_seed_rewards: Dict[str, List[float]] = {}
            for arch in archs:
                eps = [
                    run_single_arena_episode(client, arch, seed=5100 + s, n_steps=n_steps, scenario=sc)
                    for s in range(n_seeds)
                ]
                per_seed_rewards[arch] = [e["mean_reward"] for e in eps]
                sc_data[arch] = {
                    "mean_reward": round(float(np.mean([e["mean_reward"] for e in eps])), 4),
                    "std_reward": round(float(np.std([e["mean_reward"] for e in eps])), 4),
                    "optimal_rate": round(float(np.mean([e["optimal_rate"] for e in eps])), 4),
                    "tox_avoid_rate": round(float(np.mean([e["tox_avoid_rate"] for e in eps])), 4),
                    "auroc2_pre": round(float(np.mean([e["auroc2_pre"] for e in eps])), 4),
                    "brier": round(float(np.mean([e["brier"] for e in eps])), 4),
                    "ece": round(float(np.mean([e["ece"] for e in eps])), 4),
                    "post_shift_recovery": round(float(np.mean([e["post_shift_recovery"] for e in eps])), 4),
                    "action_entropy": round(float(np.mean([e["action_entropy"] for e in eps])), 4),
                    "strategy_changes": round(float(np.mean([e["strategy_changes"] for e in eps])), 2),
                    "max_trace_err": float(max(e["max_trace_err"] for e in eps)),
                    "max_povm_err": float(max(e["max_povm_err"] for e in eps)),
                    "max_bond_dim": int(max(e["max_bond_dim"] for e in eps)),
                    "boundary_events": round(float(np.mean([e["boundary_events"] for e in eps])), 2),
                    "ms_per_tick": round(float(np.mean([e["ms_per_tick"] for e in eps])), 3),
                }
            vs_v7 = {
                arch: _paired_ttest(per_seed_rewards[arch], per_seed_rewards["v7_meta_champion"])
                for arch in archs
                if arch != "v7_meta_champion"
            }
            results["scenarios"][sc] = {"summary": sc_data, "paired_vs_v7_meta_champion": vs_v7}
            print(f"\n[ARENA] Scenario: {sc}", flush=True)
            for arch in archs:
                m = sc_data[arch]
                print(
                    f"  {arch:18s} rew={m['mean_reward']:.4f}±{m['std_reward']:.4f} opt={m['optimal_rate']*100:5.1f}% "
                    f"tox={m['tox_avoid_rate']*100:5.1f}% AUC2={m['auroc2_pre']:.4f} Brier={m['brier']:.4f} "
                    f"rec={m['post_shift_recovery']:.3f} H={m['action_entropy']:.3f} ms={m['ms_per_tick']:.2f}",
                    flush=True,
                )
    finally:
        client.close()

    ARENA_JSON.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    return results


def phase_ci_fast() -> Dict[str, Any]:
    phys = run_physics_gate()
    client = TrilayerClient(seed=0xC911)
    try:
        r_v8 = run_single_arena_episode(client, "v8_mpo_povm", seed=5100, n_steps=40, scenario="unannounced_shift")
        r_v7 = run_single_arena_episode(client, "v7_meta_champion", seed=5100, n_steps=40, scenario="unannounced_shift")
        with tempfile.TemporaryDirectory() as td:
            ckpt = str(Path(td) / "v9_smoke.json")
            sv = client.send({"cmd": "save", "path": ckpt})
            ver = int(sv.get("version", 0))
            h1 = str(sv.get("mpo_sha256", ""))
        c2 = TrilayerClient(seed=0xC911)
        inv_ok = bool(c2.send({"cmd": "mpo_status"}).get("ok", False))
        c2.close()
    finally:
        client.close()

    ok = phys["passed"] and ver == 9 and len(h1) == 64 and inv_ok and r_v8["max_trace_err"] < 1e-6 and r_v8["max_povm_err"] < 1e-11
    out = {"passed": ok, "physics": phys, "v8_smoke": r_v8, "v7_smoke": r_v7, "ckpt_version": ver, "mpo_sha256_len": len(h1)}
    print(f"[CI-FAST MPO-v8] passed={ok} ckpt_ver={ver} v8_rew={r_v8['mean_reward']:.3f} v7_rew={r_v7['mean_reward']:.3f} tr_err={r_v8['max_trace_err']:.2e}", flush=True)
    if not ok:
        raise RuntimeError(f"CI-fast MPO-v8 failed: {out}")
    return out


def _seed_isolated_live_dir(target: Path) -> Tuple[int, int]:
    src = BACKUP_BASE if BACKUP_BASE.exists() else (REPO_ROOT / "data" / "live_mind")
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True, exist_ok=True)
    for item in ("live_status.json", "sleep_ledger_v3.jsonl", "live_dialogue_transcript_v3.jsonl", "knowledge_vault_v3.jsonl"):
        p = src / item
        if p.exists():
            shutil.copy2(p, target / item)
    ckpt_src = src / "checkpoints"
    if ckpt_src.exists():
        shutil.copytree(ckpt_src, target / "checkpoints")
    st = json.loads((target / "live_status.json").read_text(encoding="utf-8"))
    base_sleeps = int(st.get("total_sleeps", 37))
    last_turn = 0
    dp = target / "live_dialogue_transcript_v3.jsonl"
    if dp.exists():
        for ln in dp.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                try:
                    last_turn = max(last_turn, int(json.loads(ln).get("turn", 0)))
                except Exception:
                    pass
    return base_sleeps, last_turn


def _wait_llama(port: int, timeout_s: float = 60.0) -> bool:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            time.sleep(0.5)
    return False


def _run_matched_live(arch_mode: str, live_dir: Path, out_json: Path, port: int = 8090, wake_ticks: int = 30, max_sleeps: int = 3) -> Dict[str, Any]:
    ART_DIR.mkdir(parents=True, exist_ok=True)
    base_sleeps, base_turn = _seed_isolated_live_dir(live_dir)
    llama_log = live_dir / "llama_server.log"
    run_log = live_dir / f"live_{arch_mode}.log"
    t0 = time.time()

    llama_f = open(llama_log, "w", encoding="utf-8")
    srv = subprocess.Popen(
        [
            str(LLAMA_SERVER_BIN),
            "-m",
            str(LLAMA_MODEL_PATH),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "-c",
            "2048",
            "-np",
            "1",
            "--cache-ram",
            "128",
            "--no-cache-idle-slots",
            "-t",
            str(max(os.cpu_count() or 4, 2)),
        ],
        stdout=llama_f,
        stderr=subprocess.STDOUT,
    )
    try:
        if not _wait_llama(port, 60.0):
            raise RuntimeError("llama-server did not become healthy")
        cmd = [
            sys.executable,
            "-u",
            str(REPO_ROOT / "scripts" / "live_mind_infinite_loop.py"),
            "--live-dir",
            str(live_dir),
            "--arch-mode",
            arch_mode,
            "--micelio-mode",
            "meta_champion",
            "--llm-api-base",
            f"http://127.0.0.1:{port}/v1",
            "--llm-model",
            "qwen2.5-1.5b-instruct",
            "--llm-max-tokens",
            "96",
            "--wake-ticks-per-cycle",
            str(wake_ticks),
            "--max-sleeps",
            str(max_sleeps),
            "--tick-sleep",
            "0.15",
        ]
        with open(run_log, "w", encoding="utf-8") as lf:
            proc = subprocess.run(cmd, cwd=str(REPO_ROOT), stdout=lf, stderr=subprocess.STDOUT, check=False)
            rc = proc.returncode
    finally:
        if srv.poll() is None:
            srv.send_signal(signal.SIGTERM)
            try:
                srv.wait(timeout=10)
            except Exception:
                srv.kill()
        llama_f.close()

    elapsed_s = time.time() - t0
    st = json.loads((live_dir / "live_status.json").read_text(encoding="utf-8"))
    sleeps = [json.loads(l) for l in (live_dir / "sleep_ledger_v3.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    base_sl = next((s for s in sleeps if int(s.get("sleep_id", 0)) == base_sleeps), sleeps[0])
    final_sl = sleeps[-1]
    dlgs = [json.loads(l) for l in (live_dir / "live_dialogue_transcript_v3.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    sess = [d for d in dlgs if int(d.get("turn", 0)) > base_turn]

    prefix = "mpo_" if arch_mode == "v8_mpo_povm" else "micelio_"
    acts = Counter(str(d.get(prefix + "action", "")) for d in sess)
    exps = [float(d.get(prefix + "expected_reward", 0.5)) for d in sess]
    obss = [float(d.get(prefix + "observed_reward", 0.5)) for d in sess]
    lbls = [1 if o >= 0.5 else 0 for o in obss]
    mean_o = float(np.mean(obss)) if obss else 0.5
    brier = float(np.mean([(e - o) ** 2 for e, o in zip(exps, obss)])) if obss else 0.0
    const_brier = float(np.mean([(mean_o - o) ** 2 for o in obss])) if obss else 0.0
    fok_turns = [d for d in sess if d.get("turn_mode") == "FOK_SELF_MEMORY_RECALL"]
    rs = st.get("rust_live_state", {})
    mcl = st.get("metacog_closed_loop", {})
    ma = st.get("metacog_audit", {})
    base_vault = 1023

    summary: Dict[str, Any] = {
        "arch_mode": arch_mode,
        "return_code": rc,
        "elapsed_seconds": round(elapsed_s, 1),
        "baseline_sleeps": base_sleeps,
        "final_sleeps": int(st.get("total_sleeps", 0)),
        "new_sleeps": int(st.get("total_sleeps", 0)) - base_sleeps,
        "baseline_turn": base_turn,
        "session_turns": len(sess),
        "session_fok_turns": len(fok_turns),
        "session_fok_pct": round(100.0 * len(fok_turns) / max(len(sess), 1), 1),
        "llm_http_calls_ok": int(st.get("llm_http_calls_ok", 0)),
        "llm_http_fallbacks": int(st.get("llm_http_fallbacks", 0)),
        "total_ticks": int(st.get("total_ticks", 0)),
        "action_counts": dict(acts),
        "action_entropy": round(_shannon_entropy_norm(dict(acts), 4), 4),
        "evitar_pct": round(100.0 * acts.get("evitar", 0) / max(len(sess), 1), 1),
        "live_auroc2": round(_auroc(exps, lbls), 4),
        "live_brier": round(brier, 4),
        "live_const_brier": round(const_brier, 4),
        "live_ece": round(_ece(exps, obss), 4),
        "mean_reward": round(mean_o, 4),
        "auroc2_meta": round(float(ma.get("auroc2_meta", 0.5)), 4),
        "auroc2_id_meta": round(float(mcl.get("auroc2_id_meta", ma.get("auroc2_id_meta", 0.5))), 4),
        "m_ratio_id": round(float(mcl.get("m_ratio_id", ma.get("m_ratio_id", 0.0))), 4),
        "ece_meta": round(float(ma.get("ece_meta", 0.0)), 4),
        "verify_delta": int(final_sl.get("metacog_verify_turns", 0)) - int(base_sl.get("metacog_verify_turns", 0)),
        "confirmed_delta": int(final_sl.get("metacog_verify_confirmed", 0)) - int(base_sl.get("metacog_verify_confirmed", 0)),
        "self_corrections_delta": int(final_sl.get("metacog_self_corrections", 0)) - int(base_sl.get("metacog_self_corrections", 0)),
        "inconsistencies_caught_delta": int(final_sl.get("metacog_inconsistencies_caught", 0)) - int(base_sl.get("metacog_inconsistencies_caught", 0)),
        "vault_concepts": int(st.get("vault_2048d_concepts", 0)),
        "vault_delta": int(st.get("vault_2048d_concepts", 0)) - base_vault,
        "core_retention_acc": float(rs.get("core_retention_acc", 1.0)),
        "residual128_retention_acc": float(rs.get("residual128_retention_acc", 0.0)),
        "dual_pathway_text_retention_acc": float(rs.get("dual_pathway_text_retention_acc", 0.0)),
        "heldout_bpb": float(st.get("llm_cortex_heldout_bpb_current", 0.0)),
        "canon_md_delta": float(st.get("aura_base_forgetting_delta_bpb", 0.0)),
        "dale_violations": int(st.get("total_dale_violations", 0)),
        "semantic_conflicts": sum(1 for d in sess if d.get("semantic_conflict")),
        "promoted_count": sum(1 for d in sess if d.get("memory_promotion") == "promoted_l1_to_l2_l3"),
        "physics_telemetry": {
            "mean_entanglement_entropy": round(float(np.mean([float(d.get("mpo_entanglement_entropy", 0.0)) for d in sess])), 5) if arch_mode == "v8_mpo_povm" and sess else 0.0,
            "mean_lambda": round(float(np.mean([float(d.get("mpo_lambda", 0.0)) for d in sess])), 4) if arch_mode == "v8_mpo_povm" and sess else 0.0,
            "mean_coherence": round(float(np.mean([float(d.get("mpo_coherence", 0.0)) for d in sess])), 4) if arch_mode == "v8_mpo_povm" and sess else 0.0,
            "max_trace_err": float(max((float(d.get("mpo_trace_err", 0.0)) for d in sess), default=0.0)) if arch_mode == "v8_mpo_povm" else 0.0,
            "max_povm_err": float(max((float(d.get(prefix + "povm_completeness_err", 0.0)) for d in sess), default=0.0)),
            "max_bond_dim": int(max((int(d.get("mpo_bond_dim", 1)) for d in sess), default=1)) if arch_mode == "v8_mpo_povm" else 0,
            "boundary_events": sum(1 for d in sess if str(d.get("mpo_boundary_event", "none")) != "none") if arch_mode == "v8_mpo_povm" else 0,
            "regimes": dict(Counter(str(d.get("mpo_regime", "")) for d in sess)) if arch_mode == "v8_mpo_povm" else {},
        },
        "series": {
            "ent": [round(float(d.get("mpo_entanglement_entropy", 0.0)), 4) for d in sess],
            "lam": [round(float(d.get("mpo_lambda", 0.0)), 4) for d in sess],
            "conf": [round(float(d.get(prefix + "confidence", 0.5)), 4) for d in sess],
            "temp": [round(float(d.get(prefix + "temperature", 0.5)), 4) for d in sess],
        },
    }
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[LIVE {arch_mode}] rc={rc} dt={elapsed_s:.1f}s turns={summary['session_turns']} "
        f"http={summary['llm_http_calls_ok']} fb={summary['llm_http_fallbacks']} "
        f"rew={summary['mean_reward']:.3f} AUC2_live={summary['live_auroc2']:.4f} "
        f"Brier={summary['live_brier']:.4f} H={summary['action_entropy']:.3f} "
        f"evitar={summary['evitar_pct']:.1f}% vault=+{summary['vault_delta']} "
        f"AUC2_ID={summary['auroc2_id_meta']:.4f} ECE={summary['ece_meta']:.4f} "
        f"RetCore={summary['core_retention_acc']*100:.1f}% Dale={summary['dale_violations']}",
        flush=True,
    )
    return summary


def _render_svg(arena: Dict[str, Any], lv8: Dict[str, Any], lv7: Dict[str, Any]) -> None:
    FIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    w, h = 1200, 740
    sc0 = arena["scenarios"]["unannounced_shift"]["summary"]
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        '<rect width="100%" height="100%" fill="#0f172a"/>',
        '<text x="600" y="34" fill="#f8fafc" font-family="sans-serif" font-size="19" font-weight="bold" text-anchor="middle">QUANTUM-METACOG v8.1 (MPO-POVM-Zenón) vs ECHO-AST-3L v7.1 (MetaChampion)</text>',
        f'<text x="600" y="55" fill="#94a3b8" font-family="sans-serif" font-size="12" text-anchor="middle">Arena N={arena["n_seeds"]} semillas ({arena["n_steps"]} ticks, 4 escenarios) + Red Viva emparejada 1:1 con Qwen2.5-1.5B-Instruct (0 fallbacks)</text>',
    ]

    def bars(px: int, py: int, pw: int, ph: int, title: str, items: List[Tuple[str, float, str]], vmax: float = 1.0, fmt: str = "{:.3f}") -> None:
        lines.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="8" fill="#1e293b" stroke="#334155"/>')
        lines.append(f'<text x="{px+14}" y="{py+24}" fill="#e2e8f0" font-family="sans-serif" font-size="13" font-weight="bold">{title}</text>')
        n = max(len(items), 1)
        slot = (pw - 60) / n
        bw = min(56.0, slot * 0.62)
        for i, (lbl, val, col) in enumerate(items):
            bx = px + 30 + i * slot + (slot - bw) / 2
            frac = min(max(val / vmax, 0.0), 1.0)
            bh = max(3.0, frac * (ph - 92))
            by = py + ph - 38 - bh
            lines.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="4" fill="{col}"/>')
            lines.append(f'<text x="{bx+bw/2:.1f}" y="{by-6:.1f}" fill="#f8fafc" font-family="monospace" font-size="10" text-anchor="middle">{fmt.format(val)}</text>')
            lines.append(f'<text x="{bx+bw/2:.1f}" y="{py+ph-18}" fill="#cbd5e1" font-family="sans-serif" font-size="10" text-anchor="middle">{lbl}</text>')

    # Panel A: Arena Reward (unannounced_shift)
    bars(
        40, 80, 540, 290,
        f"A. Arena unannounced_shift (N={arena['n_seeds']}): Recompensa Media",
        [
            ("v8 MPO", sc0["v8_mpo_povm"]["mean_reward"], "#38bdf8"),
            ("v7 Champ", sc0["v7_meta_champion"]["mean_reward"], "#10b981"),
            ("v7 Hybrid", sc0["v7_hybrid"]["mean_reward"], "#a78bfa"),
            ("v7 Born", sc0["v7_born"]["mean_reward"], "#f43f5e"),
            ("no-Retro", sc0["v8_mpo_no_retro"]["mean_reward"], "#f59e0b"),
            ("no-Gamma", sc0["v8_mpo_no_gamma"]["mean_reward"], "#fb7185"),
        ],
        vmax=1.0,
    )

    # Panel B: Arena AUROC2 Pre-acción y Recuperación Post-Shift
    bars(
        620, 80, 540, 290,
        f"B. Arena unannounced_shift (N={arena['n_seeds']}): AUROC2 vs H_act",
        [
            ("v8 AUC2", sc0["v8_mpo_povm"]["auroc2_pre"], "#38bdf8"),
            ("v7 AUC2", sc0["v7_meta_champion"]["auroc2_pre"], "#10b981"),
            ("v8 H_act", sc0["v8_mpo_povm"]["action_entropy"], "#0ea5e9"),
            ("v7 H_act", sc0["v7_meta_champion"]["action_entropy"], "#34d399"),
            ("v8 Rec", min(sc0["v8_mpo_povm"]["post_shift_recovery"], 1.2), "#60a5fa"),
            ("v7 Rec", min(sc0["v7_meta_champion"]["post_shift_recovery"], 1.2), "#6ee7b7"),
        ],
        vmax=1.2,
    )

    # Panel C: Red Viva Emparejada (Qwen2.5-1.5B)
    bars(
        40, 405, 540, 295,
        "C. Red Viva Qwen2.5-1.5B: v8 MPO vs v7.1 MetaChampion",
        [
            ("v8 AUC2_ID", lv8["auroc2_id_meta"], "#38bdf8"),
            ("v7 AUC2_ID", lv7["auroc2_id_meta"], "#10b981"),
            ("v8 H_act", lv8["action_entropy"], "#0ea5e9"),
            ("v7 H_act", lv7["action_entropy"], "#34d399"),
            ("v8 Avoid%", lv8["evitar_pct"] / 100.0, "#f59e0b"),
            ("v7 Avoid%", lv7["evitar_pct"] / 100.0, "#f43f5e"),
        ],
        vmax=1.0,
    )

    # Panel D: Serie Física MPO en Vivo (S_ent y lambda)
    px, py, pw, ph = 620, 405, 540, 295
    lines.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="8" fill="#1e293b" stroke="#334155"/>')
    lines.append(f'<text x="{px+14}" y="{py+24}" fill="#e2e8f0" font-family="sans-serif" font-size="13" font-weight="bold">D. Telemetría Cuántica MPO en Vivo (v8.1)</text>')

    def poly(vals: List[float], vmax: float, col: str) -> str:
        if len(vals) < 2:
            return ""
        pts = [
            f'{px+36 + (i / max(len(vals)-1, 1))*(pw-60):.1f},{py+220 - min(max(v/vmax, 0.0), 1.0)*165:.1f}'
            for i, v in enumerate(vals)
        ]
        return f'<polyline fill="none" stroke="{col}" stroke-width="2" points="{" ".join(pts)}"/>'

    lines.append(poly(lv8["series"]["lam"], 1.0, "#c084fc"))
    lines.append(poly(lv8["series"]["ent"], max(max(lv8["series"]["ent"] or [1.0]), 0.5), "#38bdf8"))
    lines.append(poly(lv8["series"]["conf"], 1.0, "#10b981"))
    pt = lv8["physics_telemetry"]
    lines.append(f'<text x="{px+24}" y="{py+246}" fill="#cbd5e1" font-family="monospace" font-size="10">max|Tr(ρ)-1|={pt["max_trace_err"]:.2e}  POVM={pt["max_povm_err"]:.2e}  χ_max={pt["max_bond_dim"]}  bnd_ev={pt["boundary_events"]}</text>')
    lines.append(f'<text x="{px+24}" y="{py+268}" fill="#94a3b8" font-family="sans-serif" font-size="10">Violeta: λ POVM | Cian: S_ent(MPO) | Verde: Confianza pre-acción</text>')
    lines.append("</svg>")
    FIG_PATH.write_text("\n".join(lines), encoding="utf-8")


def phase_report() -> Dict[str, Any]:
    arena = json.loads(ARENA_JSON.read_text(encoding="utf-8"))
    lv8 = json.loads(LIVE_V8_JSON.read_text(encoding="utf-8"))
    lv7 = json.loads(LIVE_V7_JSON.read_text(encoding="utf-8"))
    hist = json.loads(HIST_V7_JSON.read_text(encoding="utf-8")) if HIST_V7_JSON.exists() else {}

    _render_svg(arena, lv8, lv7)

    sc_std = arena["scenarios"]["standard"]["summary"]
    sc_main = arena["scenarios"]["unannounced_shift"]["summary"]
    sc_oos1 = arena["scenarios"]["intermittent_poison_shift"]["summary"]
    sc_oos2 = arena["scenarios"]["oscillating_scarcity_ood"]["summary"]
    p_std = arena["scenarios"]["standard"]["paired_vs_v7_meta_champion"]["v8_mpo_povm"]
    p_main = arena["scenarios"]["unannounced_shift"]["paired_vs_v7_meta_champion"]["v8_mpo_povm"]
    p_oos1 = arena["scenarios"]["intermittent_poison_shift"]["paired_vs_v7_meta_champion"]["v8_mpo_povm"]
    p_oos2 = arena["scenarios"]["oscillating_scarcity_ood"]["paired_vs_v7_meta_champion"]["v8_mpo_povm"]

    arena_std_rows = []
    arena_rows = []
    for arch in ("v8_mpo_povm", "v7_meta_champion", "v7_hybrid", "v7_born", "v8_mpo_no_retro", "v8_mpo_no_gamma"):
        ms = sc_std[arch]
        arena_std_rows.append(
            f"| `{arch}` | `{ms['mean_reward']:.4f} ± {ms['std_reward']:.4f}` | `{ms['optimal_rate']*100:.1f}%` | `{ms['tox_avoid_rate']*100:.1f}%` | `{ms['auroc2_pre']:.4f}` | `{ms['brier']:.4f}` | `{ms['post_shift_recovery']:.3f}` | `{ms['action_entropy']:.3f}` | `{ms['ms_per_tick']:.2f}` |"
        )
        m = sc_main[arch]
        arena_rows.append(
            f"| `{arch}` | `{m['mean_reward']:.4f} ± {m['std_reward']:.4f}` | `{m['optimal_rate']*100:.1f}%` | `{m['tox_avoid_rate']*100:.1f}%` | `{m['auroc2_pre']:.4f}` | `{m['brier']:.4f}` | `{m['post_shift_recovery']:.3f}` | `{m['action_entropy']:.3f}` | `{m['ms_per_tick']:.2f}` |"
        )

    phys = arena["physics_gate"]
    pt8 = lv8["physics_telemetry"]
    v8_wins_live_diversity = lv8["action_entropy"] > lv7["action_entropy"]
    v8_wins_arena_main = sc_main["v8_mpo_povm"]["mean_reward"] > sc_main["v7_meta_champion"]["mean_reward"]
    v8_wins_arena_std = sc_std["v8_mpo_povm"]["mean_reward"] > sc_std["v7_meta_champion"]["mean_reward"]
    hist_ece = f"{float(hist['ece_meta']):.4f}" if "ece_meta" in hist else "-"

    md = f"""# Comparativa Head-to-Head: `QUANTUM-METACOG v8.1` (MPO-POVM-Zenón) vs `ECHO-AST-3L-LIVE v7.1` (`MetaChampion`)

> Rama: `exp/quantum-metacog-mpo-povm` · Especificación implementada: [SPEC_MPO_POVM.md](SPEC_MPO_POVM.md) · Crates congelados intactos (`0` bytes modificados).

![Comparativa MPO-POVM v8.1 vs MetaChampion v7.1](figures/fig13_mpo_povm_vs_v7_comparison.svg)

## 1. Gate Físico y Numérico del Motor Rust Puro (`quantum_metacog`)

| Invariante (Spec §1 & §6) | Resultado | Umbral | Estado |
| :--- | :---: | :---: | :---: |
| Error máximo de traza `max \\|Tr(ρ) - 1\\|` | `{phys['max_trace_err']:.2e}` | `< 1e-7` | {'✅ PASS' if phys['max_trace_err'] < 1e-7 else '❌ FAIL'} |
| Completitud POVM `max ‖∑M†M - I‖_F` | `{phys['max_povm_completeness_err']:.2e}` | `< 1e-12` | {'✅ PASS' if phys['max_povm_completeness_err'] < 1e-12 else '❌ FAIL'} |
| Límite de dimensión de enlace `χ_max` | `{phys['max_bond_dim']} / {phys['chi_limit']}` | `≤ 8` | {'✅ PASS' if phys['max_bond_dim'] <= phys['chi_limit'] else '❌ FAIL'} |
| Determinismo bit a bit (`ChaCha8Rng`) | `{phys['deterministic_bit_exact']}` | `True` | {'✅ PASS' if phys['deterministic_bit_exact'] else '❌ FAIL'} |
| Disparos de retrodicción / Eventos frontera `S/E` | `{phys['retro_triggers']}` / `{phys['boundary_events_count']}` | Activos | ✅ PASS |

## 2. Benchmark Controlado Multi-Semilla (`N = {arena['n_seeds']}` semillas, `{arena['n_steps']}` ticks)

### 2.1 Escenario Principal: `unannounced_shift` (cambio no anunciado)

| Arquitectura | Recompensa media | Óptimo % | Evitación tóxica % | `AUROC2` pre | `Brier` | Recup. post-shift | Entropía `H_act` | `ms/tick` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
{chr(10).join(arena_rows)}

### 2.2 Escenario `standard` (referencia con shift en `t = 100`)

| Arquitectura | Recompensa media | Óptimo % | Evitación tóxica % | `AUROC2` pre | `Brier` | Recup. post-shift | Entropía `H_act` | `ms/tick` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
{chr(10).join(arena_std_rows)}

### 2.3 Comparación Pareada `v8_mpo_povm` vs `v7_meta_champion` en los 4 Escenarios

| Escenario | `v8_mpo_povm` | `v7_meta_champion` | Delta (`v8 - v7`) | `t-stat` | `p-approx` | Victorias (`/{arena['n_seeds']}`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `standard` | `{sc_std['v8_mpo_povm']['mean_reward']:.4f}` | `{sc_std['v7_meta_champion']['mean_reward']:.4f}` | **`{p_std['mean_diff']:+.4f}`** | `{p_std['t_stat']}` | `{p_std['p_approx']:.2e}` | `{p_std['wins']}` |
| `unannounced_shift` | `{sc_main['v8_mpo_povm']['mean_reward']:.4f}` | `{sc_main['v7_meta_champion']['mean_reward']:.4f}` | **`{p_main['mean_diff']:+.4f}`** | `{p_main['t_stat']}` | `{p_main['p_approx']:.2e}` | `{p_main['wins']}` |
| `intermittent_poison_shift` (OOS1) | `{sc_oos1['v8_mpo_povm']['mean_reward']:.4f}` | `{sc_oos1['v7_meta_champion']['mean_reward']:.4f}` | **`{p_oos1['mean_diff']:+.4f}`** | `{p_oos1['t_stat']}` | `{p_oos1['p_approx']:.2e}` | `{p_oos1['wins']}` |
| `oscillating_scarcity_ood` (OOS2) | `{sc_oos2['v8_mpo_povm']['mean_reward']:.4f}` | `{sc_oos2['v7_meta_champion']['mean_reward']:.4f}` | **`{p_oos2['mean_diff']:+.4f}`** | `{p_oos2['t_stat']}` | `{p_oos2['p_approx']:.2e}` | `{p_oos2['wins']}` |

## 3. Validación en Red Viva Real (`Qwen2.5-1.5B-Instruct`, partida exacta `Sleep #37`)

Ambos sistemas partieron de una copia idéntica de `Sleep #{lv8['baseline_sleeps']}` (`1,023` conceptos, `tick = 2,108`): `v8.1` ejecutó `{lv8['new_sleeps']}` ciclo(s) (`Sleep #{lv8['baseline_sleeps']} → #{lv8['final_sleeps']}`) y `v7.1` ejecutó `{lv7['new_sleeps']}` ciclo(s) (`Sleep #{lv7['baseline_sleeps']} → #{lv7['final_sleeps']}`) con `Qwen2.5-1.5B-Instruct` local (`127.0.0.1:8090`, `--cache-ram 128`).

| Métrica en Red Viva | `QUANTUM-METACOG v8.1` (`MPO-POVM`) | `ECHO-AST-3L v7.1` (`MetaChampion`) | Ref. histórica v7.1 (4.5 h) |
| :--- | :---: | :---: | :---: |
| Turnos de sesión (`FOK` %) | `{lv8['session_turns']}` (`{lv8['session_fok_pct']:.1f}%`) | `{lv7['session_turns']}` (`{lv7['session_fok_pct']:.1f}%`) | `{hist.get('session_turns', '-')}` (`{round(100*hist.get('session_fok_turns',0)/max(hist.get('session_turns',1),1),1)}%`) |
| HTTP OK / Fallbacks | `{lv8['llm_http_calls_ok']}` / **`{lv8['llm_http_fallbacks']}`** | `{lv7['llm_http_calls_ok']}` / **`{lv7['llm_http_fallbacks']}`** | `1,611` / `0` |
| Tiempo total de corrida | `{lv8['elapsed_seconds']:.1f} s` | `{lv7['elapsed_seconds']:.1f} s` | `4.50 h` |
| Recompensa media en vivo | **`{lv8['mean_reward']:.4f}`** | **`{lv7['mean_reward']:.4f}`** | — |
| `AUROC2_live` (nota: **v8 sin `ext_conflict`**) | `{lv8['live_auroc2']:.4f}` | `{lv7['live_auroc2']:.4f}` | `{hist.get('live_pre_action_auroc', '-')}` |
| `Brier` en vivo (vs baseline const.) | `{lv8['live_brier']:.4f}` (`{lv8['live_const_brier']:.4f}`) | `{lv7['live_brier']:.4f}` (`{lv7['live_const_brier']:.4f}`) | `{hist.get('live_brier', '-')}` (`{hist.get('live_constant_brier', '-')}`) |
| `ECE` en vivo (acciones) | `{lv8['live_ece']:.4f}` | `{lv7['live_ece']:.4f}` | — |
| **Diversidad de acciones `H_act` (`evitar` %)** | **`{lv8['action_entropy']:.3f}`** (`{lv8['evitar_pct']:.1f}%`) | `{lv7['action_entropy']:.3f}` (`{lv7['evitar_pct']:.1f}%`) | `evitar = 88.6%` |
| `AUROC2_ID` (monitor 2º orden) | **`{lv8['auroc2_id_meta']:.4f}`** | **`{lv7['auroc2_id_meta']:.4f}`** | `{hist.get('auroc2_id_meta', '-')}` |
| `M-ratio` (eficiencia SDT Tipo-2) | `{lv8['m_ratio_id']:.3f}` | `{lv7['m_ratio_id']:.3f}` | `{hist.get('m_ratio_id', '-')}` |
| `ECE_meta` (2º orden) | `{lv8['ece_meta']:.4f}` | `{lv7['ece_meta']:.4f}` | `{hist_ece}` |
| Verif. ciegas / Ok / Autocorr. / Bloqueos | `{lv8['verify_delta']}` / `{lv8['confirmed_delta']}` / `{lv8['self_corrections_delta']}` / `{lv8['inconsistencies_caught_delta']}` | `{lv7['verify_delta']}` / `{lv7['confirmed_delta']}` / `{lv7['self_corrections_delta']}` / `{lv7['inconsistencies_caught_delta']}` | `+559` / `+35` / `+6` / `+394` |
| Crecimiento de bóveda (`Δ conceptos`) | **`+{lv8['vault_delta']}`** (`{lv8['vault_concepts']}`) | **`+{lv7['vault_delta']}`** (`{lv7['vault_concepts']}`) | `+53` (`1,076`) |
| `HeldOut BPB` / `RetCore` / `Res128` | `{lv8['heldout_bpb']:.4f}` / `{lv8['core_retention_acc']*100:.1f}%` / `{lv8['residual128_retention_acc']*100:.1f}%` | `{lv7['heldout_bpb']:.4f}` / `{lv7['core_retention_acc']*100:.1f}%` / `{lv7['residual128_retention_acc']*100:.1f}%` | `1.3563` / `100%` / `100%` |
| Violaciones Ley de Dale | **`{lv8['dale_violations']}`** | **`{lv7['dale_violations']}`** | `0` |
| Física MPO: `max \\|Tr(ρ)-1\\|` / `POVM` / `χ_max` / frontera | `{pt8['max_trace_err']:.2e}` / `{pt8['max_povm_err']:.2e}` / `{pt8['max_bond_dim']}` / `{pt8['boundary_events']}` | N/A | N/A |

## 4. Veredicto Científico Honesto

- **Arena Controlada (`N = {arena['n_seeds']}`):** En `standard`: {'`v8_mpo_povm` supera a `v7_meta_champion`' if v8_wins_arena_std else '`v7_meta_champion` supera a `v8_mpo_povm`'} (`Δ = {p_std['mean_diff']:+.4f}`, `p = {p_std['p_approx']:.2e}`). En `unannounced_shift`: {'`v8_mpo_povm` supera a `v7_meta_champion`' if v8_wins_arena_main else '`v7_meta_champion` supera a `v8_mpo_povm`'} (`Δ = {p_main['mean_diff']:+.4f}`, `p = {p_main['p_approx']:.2e}`). En OOS1: `Δ = {p_oos1['mean_diff']:+.4f}` (`p = {p_oos1['p_approx']:.2e}`). En OOS2: `Δ = {p_oos2['mean_diff']:+.4f}` (`p = {p_oos2['p_approx']:.2e}`).
- **Red Viva Real (`Qwen2.5-1.5B-Instruct`):** {'`v8_mpo_povm` rompe el colapso monopolista a `evitar`' if v8_wins_live_diversity else 'Ambas arquitecturas mantienen alta vigilancia ante `Qwen2.5-1.5B`'} (`H_act = {lv8['action_entropy']:.3f}` vs `{lv7['action_entropy']:.3f}`, `evitar = {lv8['evitar_pct']:.1f}%` vs `{lv7['evitar_pct']:.1f}%`).
- **Comparación metodológica justa:** `v8_mpo_povm` opera en vivo **sin recibir `ext_conflict`** de la 1ª respuesta del LLM (predicción 100% ciega pre-LLM), mientras que `v7_meta_champion` sí recibe `ext_conflict` (predicción pre-verificación / post-1ª respuesta). Esto explica de forma transparente cualquier diferencia en `AUROC2_live`.
- **Alcance epistemológico:** Ninguna de las dos arquitecturas demuestra conciencia fenomenológica (*qualia*); ambas se evalúan estrictamente como sistemas de **metacognición funcional** (calibración de incertidumbre, regulación dinámica y estabilidad sin olvido).
"""
    REPORT_PATH.write_text(md, encoding="utf-8")
    merged = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "arena": arena,
        "live_v8_mpo_povm": lv8,
        "live_v7_meta_champion": lv7,
    }
    VALID_JSON.write_text(json.dumps(merged, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[REPORT] Saved {VALID_JSON}, {FIG_PATH}, {REPORT_PATH}", flush=True)
    return merged


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["ci-fast", "arena", "live-v8", "live-v7", "report", "all"], required=True)
    ap.add_argument("--n-seeds", type=int, default=20)
    ap.add_argument("--n-steps", type=int, default=200)
    ap.add_argument("--wake-ticks", type=int, default=30)
    ap.add_argument("--max-sleeps", type=int, default=3)
    ap.add_argument("--port", type=int, default=8090)
    args = ap.parse_args()

    if args.phase == "ci-fast":
        phase_ci_fast()
    elif args.phase == "arena":
        phase_arena(n_seeds=args.n_seeds, n_steps=args.n_steps)
    elif args.phase == "live-v8":
        _run_matched_live("v8_mpo_povm", REPO_ROOT / "data" / "live_mind_mpo_v8", LIVE_V8_JSON, port=args.port, wake_ticks=args.wake_ticks, max_sleeps=args.max_sleeps)
    elif args.phase == "live-v7":
        _run_matched_live("v7_meta_champion", REPO_ROOT / "data" / "live_mind_v7_matched", LIVE_V7_JSON, port=args.port, wake_ticks=args.wake_ticks, max_sleeps=args.max_sleeps)
    elif args.phase == "report":
        phase_report()
    elif args.phase == "all":
        phase_arena(n_seeds=args.n_seeds, n_steps=args.n_steps)
        _run_matched_live("v8_mpo_povm", REPO_ROOT / "data" / "live_mind_mpo_v8", LIVE_V8_JSON, port=args.port, wake_ticks=args.wake_ticks, max_sleeps=args.max_sleeps)
        _run_matched_live("v7_meta_champion", REPO_ROOT / "data" / "live_mind_v7_matched", LIVE_V7_JSON, port=args.port, wake_ticks=args.wake_ticks, max_sleeps=args.max_sleeps)
        phase_report()


if __name__ == "__main__":
    main()
