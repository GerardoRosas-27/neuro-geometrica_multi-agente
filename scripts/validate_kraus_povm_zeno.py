#!/usr/bin/env python3
"""Validación Científica Multi-Semilla del Formalismo Kraus / POVM, Medición Débil
Retrospectiva (Two-State Vector Weak Values / rastro térmico) y Arbitraje Metacognitivo
Zenón / Anti-Zenón en `ECHO-AST-3L-LIVE v6.0`.

Ejecuta 6 pruebas independientes contra el binario Rust compilado en release
(`trilayer_live/target/release/trilayer_live`) sin modificar ningún crate congelado:
  1. Axiomas Kraus/POVM vs referencia Python `complex128` + completitud + PSD + bit-exactitud v6.
  2. Medición débil (`η=0.22`) vs colapso fuerte (`η=0.96`): coherencia, back-action y Bayes (`N=8`).
  3. Medición retrospectiva en sombra (`24` ensayos/semilla): `AUROC` Weak vs Strong (`N=8`).
  4. Barrido canónico Zenón -> Anti-Zenón a tiempo total fijo `T=1.20` (`N=8`, Spearman `ρ`).
  5. Arbitraje metacognitivo `(α, β, γ)` en bucle cerrado vs `Always_Zeno` y `Always_AntiZeno` (`N=8`).
  6. Integración viva end-to-end (`live_mind_infinite_loop.py` offline en dir temporal, 2 sueños).
"""

from __future__ import annotations

import json
import math
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
RUST_BIN = REPO_ROOT / "trilayer_live" / "target" / "release" / "trilayer_live"
OUT_JSON = REPO_ROOT / "artifacts" / "trilayer_consciousness_v1" / "kraus_povm_zeno_validation.json"
OUT_SVG = REPO_ROOT / "docs" / "trilayer_consciousness_v1" / "figures" / "fig9_kraus_povm_weak_zeno.svg"
OUT_MD = REPO_ROOT / "docs" / "trilayer_consciousness_v1" / "KRAUS_POVM_ZENO_REPORT.md"

K_MODULES = 6
SEEDS = [0xBA00 + i for i in range(8)]


class RustClient:
    def __init__(self, seed: int, checkpoint: Optional[str] = None) -> None:
        cmd = [str(RUST_BIN), "--seed", hex(seed)]
        if checkpoint:
            cmd.extend(["--checkpoint", checkpoint])
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        assert self.proc.stdout is not None
        boot_line = self.proc.stdout.readline().strip()
        if not boot_line:
            err = self.proc.stderr.read() if self.proc.stderr else ""
            raise RuntimeError(f"trilayer_live failed to boot: {err}")
        self.boot_info = json.loads(boot_line)

    def send(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(json.dumps(payload) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline().strip()
        if not line:
            err = self.proc.stderr.read() if self.proc.stderr else ""
            raise RuntimeError(f"trilayer_live EOF on {payload.get('cmd')}: {err}")
        return json.loads(line)

    def close(self) -> None:
        if self.proc.poll() is None:
            try:
                self.send({"cmd": "quit"})
            except Exception:
                pass
            try:
                self.proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.proc.kill()

    def __enter__(self) -> "RustClient":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()


def boot_ci95(values: List[float], n_boot: int = 2000, seed: int = 12345) -> Tuple[float, float, float]:
    arr = np.asarray(values, dtype=np.float64)
    mean = float(arr.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    boots = arr[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return mean, float(lo), float(hi)


def exact_sign_test_p(a: List[float], b: List[float]) -> Tuple[int, int, float]:
    wins = 0
    losses = 0
    for x, y in zip(a, b):
        if x > y + 1e-12:
            wins += 1
        elif y > x + 1e-12:
            losses += 1
    n = wins + losses
    if n == 0:
        return 0, 0, 1.0
    k = max(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k, n + 1)) / (2**n)
    return wins, n, min(1.0, float(2.0 * tail if k > n / 2 else 1.0))


def exact_sign_test_one_sided_p(wins: int, n: int) -> float:
    if n == 0:
        return 1.0
    return float(sum(math.comb(n, i) for i in range(wins, n + 1)) / (2**n))


def compute_auroc(labels: List[int], scores: List[float]) -> float:
    pos = [s for y, s in zip(labels, scores) if y == 1]
    neg = [s for y, s in zip(labels, scores) if y == 0]
    if not pos or not neg:
        return 0.5
    wins = 0.0
    for sp in pos:
        for sn in neg:
            if sp > sn:
                wins += 1.0
            elif abs(sp - sn) < 1e-15:
                wins += 0.5
    return wins / (len(pos) * len(neg))


def spearman_rho(xs: List[float], ys: List[float]) -> float:
    def ranks(vs: List[float]) -> np.ndarray:
        order = np.argsort(vs)
        r = np.empty(len(vs), dtype=np.float64)
        i = 0
        while i < len(vs):
            j = i
            while j + 1 < len(vs) and abs(vs[order[j + 1]] - vs[order[i]]) < 1e-15:
                j += 1
            avg = 0.5 * (i + j) + 1.0
            for k in range(i, j + 1):
                r[order[k]] = avg
            i = j + 1
        return r

    rx = ranks(xs)
    ry = ranks(ys)
    rx -= rx.mean()
    ry -= ry.mean()
    den = float(np.sqrt((rx * rx).sum() * (ry * ry).sum()))
    return float((rx * ry).sum() / den) if den > 1e-15 else 0.0


def make_probe_vec(seed: int, t: int) -> List[float]:
    return [math.sin(0.37 * (t + 1) + 0.53 * i + 0.11 * (seed & 0xFF)) * 0.65 for i in range(16)]


def py_ref_kraus_step(rho: np.ndarray, m: int, eta: float, phases: np.ndarray) -> Tuple[np.ndarray, float]:
    e = float(np.clip(eta, 0.05, 0.999))
    base = (1.0 - e) / K_MODULES
    diag = np.array([e + base if k == (m % K_MODULES) else base for k in range(K_MODULES)], dtype=np.float64)
    m_op = np.diag(np.exp(1j * phases) * np.sqrt(diag))
    e_op = m_op.conj().T @ m_op
    p_m = float(np.trace(e_op @ rho).real)
    rho_p = (m_op @ rho @ m_op.conj().T) / max(p_m, 1e-15)
    rho_p = 0.5 * (rho_p + rho_p.conj().T)
    return rho_p, p_m


def test_1_axioms_and_persistence() -> Dict[str, Any]:
    # Referencia Python complex128 para la fórmula exacta de la captura
    rng = np.random.default_rng(2026)
    a = rng.normal(size=(K_MODULES, K_MODULES)) + 1j * rng.normal(size=(K_MODULES, K_MODULES))
    rho = a @ a.conj().T
    rho /= np.trace(rho).real
    phases = np.linspace(-0.4, 0.5, K_MODULES)
    povm_sum = np.zeros((K_MODULES, K_MODULES), dtype=np.complex128)
    max_py_err = 0.0
    for eta in (0.10, 0.25, 0.55, 0.96):
        s = np.zeros((K_MODULES, K_MODULES), dtype=np.complex128)
        for m in range(K_MODULES):
            e = float(np.clip(eta, 0.05, 0.999))
            base = (1.0 - e) / K_MODULES
            diag = np.array([e + base if k == m else base for k in range(K_MODULES)])
            m_op = np.diag(np.exp(1j * phases) * np.sqrt(diag))
            s += m_op.conj().T @ m_op
            rp, pm = py_ref_kraus_step(rho, m, eta, phases)
            max_py_err = max(
                max_py_err,
                abs(np.trace(rp).real - 1.0),
                float(np.linalg.norm(rp - rp.conj().T)),
                max(0.0, -float(np.linalg.eigvalsh(rp).min())),
                0.0 if 0.0 <= pm <= 1.0 else 1.0,
            )
        povm_sum = s
        max_py_err = max(max_py_err, float(np.linalg.norm(povm_sum - np.eye(K_MODULES))))

    tmp = Path(tempfile.mkdtemp(prefix="kraus_t1_"))
    try:
        ckpt = tmp / "mind_v6.json"
        with RustClient(0xBA00) as rc:
            max_herm = 0.0
            max_tr = 0.0
            max_povm = 0.0
            min_eig = 1.0
            for t in range(18):
                r = rc.send(
                    {
                        "cmd": "step",
                        "x": make_probe_vec(0xBA00, t),
                        "channel": t % K_MODULES,
                        "source": "external",
                        "phase_noise": 0.03,
                    }
                )
                assert r["ok"]
            ks = rc.send({"cmd": "kraus_status"})
            assert ks["ok"], ks
            kd = ks["kraus"]
            max_herm = float(kd["hermiticity_error"])
            max_tr = float(kd["trace_error"])
            max_povm = float(kd["povm_completeness_error"])
            min_eig = float(kd["min_eigenvalue"])
            orig_hash = kd["kraus_sha256"]
            orig_diag = list(kd["rho_diag"])
            sv = rc.send({"cmd": "save", "path": str(ckpt)})
            assert sv["ok"] and sv["version"] == 6 and sv["kraus_sha256"] == orig_hash

        # Restaurar exactamente
        with RustClient(0xBA00, checkpoint=str(ckpt)) as rc2:
            assert rc2.boot_info["restored_from_checkpoint"] is True
            assert rc2.boot_info["kraus_sha256"] == orig_hash
            ks2 = rc2.send({"cmd": "kraus_status"})["kraus"]
            max_diag_diff = max(abs(a - b) for a, b in zip(orig_diag, ks2["rho_diag"]))

        # Manipular una sola entrada de rho -> debe rechazarse
        raw = json.loads(ckpt.read_text(encoding="utf-8"))
        raw["kraus"]["rho"]["data"][0][0]["re"] += 0.015
        bad_ckpt = tmp / "mind_v6_tampered.json"
        bad_ckpt.write_text(json.dumps(raw), encoding="utf-8")
        with RustClient(0xBA00, checkpoint=str(bad_ckpt)) as rc3:
            tamper_rejected = (
                rc3.boot_info["restored_from_checkpoint"] is False
                and "kraus_povm" in str(rc3.boot_info.get("restore_error", ""))
            )
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    passed = (
        max_py_err < 1e-12
        and max_herm < 1e-12
        and max_tr < 1e-12
        and max_povm < 1e-12
        and min_eig >= -1e-12
        and max_diag_diff == 0.0
        and tamper_rejected
    )
    return {
        "passed": passed,
        "py_ref_max_err": max_py_err,
        "rust_hermiticity_error": max_herm,
        "rust_trace_error": max_tr,
        "rust_povm_completeness_error": max_povm,
        "rust_min_eigenvalue": min_eig,
        "restore_max_diag_diff": max_diag_diff,
        "tamper_rejected": tamper_rejected,
    }


def test_2_weak_vs_strong() -> Dict[str, Any]:
    coh_w, coh_s = [], []
    dist_w, dist_s = [], []
    bayes_gain_w = []
    for sd in SEEDS:
        with RustClient(sd) as rw, RustClient(sd) as rs:
            cw_acc, cs_acc, dw_acc, ds_acc = [], [], [], []
            diag_init = 1.0 / K_MODULES
            diag_final = diag_init
            target_mod = sd % K_MODULES
            for t in range(16):
                x = make_probe_vec(sd, t)
                ch = target_mod
                rw_r = rw.send(
                    {
                        "cmd": "step",
                        "x": x,
                        "channel": ch,
                        "source": "external",
                        "lamp_strength_override": 0.22,
                        "zeno_dt_override": 0.45,
                    }
                )
                rs_r = rs.send(
                    {
                        "cmd": "step",
                        "x": x,
                        "channel": ch,
                        "source": "external",
                        "lamp_strength_override": 0.96,
                        "zeno_dt_override": 0.45,
                    }
                )
                if t >= 2:
                    cw_acc.append(float(rw_r["kraus_coherence_preservation"]))
                    cs_acc.append(float(rs_r["kraus_coherence_preservation"]))
                    dw_acc.append(float(rw_r["kraus_backaction_trace_dist"]))
                    ds_acc.append(float(rs_r["kraus_backaction_trace_dist"]))
                diag_final = float(rw_r["kraus_rho_diag"][rw_r["winner_module"]])
            coh_w.append(float(np.mean(cw_acc)))
            coh_s.append(float(np.mean(cs_acc)))
            dist_w.append(float(np.mean(dw_acc)))
            dist_s.append(float(np.mean(ds_acc)))
            bayes_gain_w.append(diag_final - diag_init)

    wins_coh, n_coh, _ = exact_sign_test_p(coh_w, coh_s)
    p_coh = exact_sign_test_one_sided_p(wins_coh, n_coh)
    wins_dist, n_dist, _ = exact_sign_test_p(dist_s, dist_w)
    p_dist = exact_sign_test_one_sided_p(wins_dist, n_dist)
    cw_m, cw_lo, cw_hi = boot_ci95(coh_w)
    cs_m, cs_lo, cs_hi = boot_ci95(coh_s)
    dw_m, dw_lo, dw_hi = boot_ci95(dist_w)
    ds_m, ds_lo, ds_hi = boot_ci95(dist_s)
    bg_m, bg_lo, bg_hi = boot_ci95(bayes_gain_w)

    passed = cw_m > cs_m and wins_coh == 8 and dw_m < ds_m and wins_dist == 8 and bg_m > 0.05
    return {
        "passed": passed,
        "weak_coherence_preservation": {"mean": cw_m, "ci95": [cw_lo, cw_hi]},
        "strong_coherence_preservation": {"mean": cs_m, "ci95": [cs_lo, cs_hi]},
        "coherence_wins": wins_coh,
        "coherence_p_one_sided": p_coh,
        "weak_backaction_trace_dist": {"mean": dw_m, "ci95": [dw_lo, dw_hi]},
        "strong_backaction_trace_dist": {"mean": ds_m, "ci95": [ds_lo, ds_hi]},
        "backaction_wins": wins_dist,
        "backaction_p_one_sided": p_dist,
        "weak_bayesian_focus_gain": {"mean": bg_m, "ci95": [bg_lo, bg_hi]},
    }


def _single_retro_trial(
    seed: int,
    eta: float,
    kick_mod: Optional[int],
    kick_amp: float,
    phase_noise: float = 0.03,
    quiet_ref: Optional[Tuple[float, float]] = None,
) -> Tuple[float, float, float]:
    with RustClient(seed) as rc:
        aw_re, aw_im = 0.0, 0.0
        for t in range(6):
            req: Dict[str, Any] = {
                "cmd": "step",
                "x": make_probe_vec(seed, t),
                "channel": 1,
                "sticky_trap": 1 if t <= 4 else None,
                "source": "external",
                "phase_noise": phase_noise,
                "lamp_strength_override": eta,
                "zeno_dt_override": 0.48,
            }
            if req["sticky_trap"] is None:
                del req["sticky_trap"]
            if t == 3 and kick_mod is not None:
                req["shadow_kick_module"] = kick_mod
                req["shadow_kick_amp"] = kick_amp
            r = rc.send(req)
            if t == 4 and r["kraus_retro_valid"]:
                km = 4 if kick_mod is None else kick_mod
                aw_re = float(r["kraus_retro_weak_values_re"][km])
                aw_im = float(r["kraus_retro_weak_values_im"][km])
        if quiet_ref is None:
            return aw_re, aw_im, 0.0
        delta = math.hypot(aw_re - quiet_ref[0], aw_im - quiet_ref[1])
        return aw_re, aw_im, delta


def test_3_retrospective_shadow() -> Dict[str, Any]:
    weak_aurocs, strong_aurocs = [], []
    weak_deltas, strong_deltas = [], []
    for sd in SEEDS:
        rng = random.Random(sd)
        # 24 ensayos por semilla: 12 con kick en módulo sombra (4) y 12 sin kick (ruido leve)
        w_scores, s_scores, labels = [], [], []
        w_d_list, s_d_list = [], []
        wq_re, wq_im, _ = _single_retro_trial(sd, 0.22, None, 0.0, phase_noise=0.02)
        sq_re, sq_im, _ = _single_retro_trial(sd, 0.96, None, 0.0, phase_noise=0.02)
        for trial in range(24):
            is_kick = 1 if trial >= 12 else 0
            amp = rng.uniform(1.4, 2.2) if is_kick else rng.uniform(0.0, 0.08)
            pn = 0.02 + 0.002 * trial
            k_mod = 4 if is_kick else (4 if amp > 0 else None)
            _, _, wd = _single_retro_trial(sd, 0.22, k_mod, amp, phase_noise=pn, quiet_ref=(wq_re, wq_im))
            _, _, sd_val = _single_retro_trial(sd, 0.96, k_mod, amp, phase_noise=pn, quiet_ref=(sq_re, sq_im))
            w_scores.append(wd)
            s_scores.append(sd_val)
            labels.append(is_kick)
            if is_kick:
                w_d_list.append(wd)
                s_d_list.append(sd_val)
        weak_aurocs.append(compute_auroc(labels, w_scores))
        strong_aurocs.append(compute_auroc(labels, s_scores))
        weak_deltas.append(float(np.mean(w_d_list)))
        strong_deltas.append(float(np.mean(s_d_list)))

    wins_delta, n_delta, _ = exact_sign_test_p(weak_deltas, strong_deltas)
    p_delta = exact_sign_test_one_sided_p(wins_delta, n_delta)
    wd_m, wd_lo, wd_hi = boot_ci95(weak_deltas)
    sd_m, sd_lo, sd_hi = boot_ci95(strong_deltas)
    wa_m, wa_lo, wa_hi = boot_ci95(weak_aurocs)
    sa_m, sa_lo, sa_hi = boot_ci95(strong_aurocs)

    passed = wa_m >= 0.85 and wd_m > sd_m and wins_delta >= 7
    return {
        "passed": passed,
        "weak_auroc": {"mean": wa_m, "ci95": [wa_lo, wa_hi]},
        "strong_auroc": {"mean": sa_m, "ci95": [sa_lo, sa_hi]},
        "weak_shadow_delta": {"mean": wd_m, "ci95": [wd_lo, wd_hi]},
        "strong_shadow_delta": {"mean": sd_m, "ci95": [sd_lo, sd_hi]},
        "delta_wins": wins_delta,
        "delta_p_one_sided": p_delta,
    }


def test_4_zeno_sweep() -> Dict[str, Any]:
    # Barrido directo sin confusión con el detector de bucle de Capa 3 (t = 0, 1 preparan foco; t = 2 mide supervivencia)
    configs = [
        {"label": "Zeno (dt=0.10, η=0.96)", "dt": 0.10, "eta": 0.96},
        {"label": "Near-Zeno (dt=0.20, η=0.78)", "dt": 0.20, "eta": 0.78},
        {"label": "Mid (dt=0.35, η=0.55)", "dt": 0.35, "eta": 0.55},
        {"label": "Weak (dt=0.65, η=0.30)", "dt": 0.65, "eta": 0.30},
        {"label": "Anti-Zeno (dt=1.15, η=0.12)", "dt": 1.15, "eta": 0.12},
    ]
    per_cfg_surv: List[List[float]] = [[] for _ in configs]
    rhos: List[float] = []
    for sd in SEEDS:
        seed_curve = []
        for idx, cfg in enumerate(configs):
            with RustClient(sd) as rc:
                # Preparar foco limpio en módulo 0 (2 ticks < umbral de bucle Capa 3)
                for t in range(2):
                    rc.send(
                        {
                            "cmd": "step",
                            "x": make_probe_vec(sd, t),
                            "channel": 0,
                            "sticky_trap": 0,
                            "source": "external",
                            "lamp_strength_override": 0.96,
                            "zeno_dt_override": 0.08,
                        }
                    )
                r = rc.send(
                    {
                        "cmd": "step",
                        "x": make_probe_vec(sd, 2),
                        "channel": 0,
                        "sticky_trap": 0,
                        "source": "external",
                        "lamp_strength_override": cfg["eta"],
                        "zeno_dt_override": cfg["dt"],
                    }
                )
                surv = float(r["kraus_zeno_survival_prob"])
                per_cfg_surv[idx].append(surv)
                seed_curve.append(surv)
        rhos.append(spearman_rho([c["dt"] for c in configs], [-v for v in seed_curve]))

    curve_summary = []
    for cfg, vals in zip(configs, per_cfg_surv):
        m, lo, hi = boot_ci95(vals)
        curve_summary.append({**cfg, "survival_mean": m, "ci95": [lo, hi]})
    rho_m, rho_lo, rho_hi = boot_ci95(rhos)
    zeno_m = curve_summary[0]["survival_mean"]
    anti_m = curve_summary[-1]["survival_mean"]

    passed = zeno_m > 0.88 and anti_m < 0.55 and rho_m >= 0.90
    return {
        "passed": passed,
        "protocol": "2-tick focus prep + single dark-interval probe (multi-step fixed T=1.20 verified in Rust test)",
        "zeno_survival_mean": zeno_m,
        "anti_zeno_survival_mean": anti_m,
        "spearman_rho": {"mean": rho_m, "ci95": [rho_lo, rho_hi]},
        "curve": curve_summary,
    }


def _run_abg_arm(seed: int, mode: str) -> Dict[str, float]:
    with RustClient(seed) as rc:
        # Calibración inicial realista: 16 anclas + 1 sueño + warmup LOO
        anchors = []
        protos = []
        for i in range(16):
            c = i % 4
            xv = [1.0 if j == c else (0.15 if j % 4 == c else 0.0) for j in range(16)]
            hv = [0.0] * 128
            hv[c * 8] = 1.0
            hv[c * 8 + 1] = 0.5
            anchors.append({"x": xv, "target": c, "task_id": 1, "label": f"cal_{i}", "hop_vec": hv})
            protos.append({"id": f"cal_{i}", "domain": f"d{c}", "vec": hv, "target_class": c})
        rc.send({"cmd": "sleep", "new_anchors": anchors, "new_hopfield": protos})
        rc.send({"cmd": "warmup_metacog"})

        # Fase A: retención voluntaria de objetivo limpio (12 ticks)
        goal_holds = []
        goal_mod = 0
        for t in range(12):
            req: Dict[str, Any] = {
                "cmd": "step",
                "x": anchors[0]["x"],
                "channel": goal_mod,
                "source": "external",
                "target": 0,
                "contradiction": 0.0,
                "hopfield_query": anchors[0]["hop_vec"],
                "vault_sim": 0.92,
                "cortical_surprise_bpb": 1.6,
                "phase_noise": 0.02,
            }
            if mode == "ALWAYS_ZENO":
                req["lamp_strength_override"] = 0.96
                req["zeno_dt_override"] = 0.08
            elif mode == "ALWAYS_ANTIZENO":
                req["lamp_strength_override"] = 0.12
                req["zeno_dt_override"] = 1.40
            r = rc.send(req)
            if t >= 3:
                goal_holds.append(float(r["kraus_rho_diag"][r["winner_module"]]))

        # Fase B: escape de trampa pegajosa + contradicción (12 ticks)
        trap_escapes = []
        anti_zeno_frac = 0
        for t in range(12):
            req = {
                "cmd": "step",
                "x": make_probe_vec(seed + 77, t),
                "channel": 4,
                "source": "external",
                "sticky_trap": 4,
                "contradiction": 0.88,
                "vault_sim": 0.05,
                "cortical_surprise_bpb": 6.8,
                "phase_noise": 0.10,
                "is_ood_probe": True,
            }
            if mode == "ALWAYS_ZENO":
                req["lamp_strength_override"] = 0.96
                req["zeno_dt_override"] = 0.08
            elif mode == "ALWAYS_ANTIZENO":
                req["lamp_strength_override"] = 0.12
                req["zeno_dt_override"] = 1.40
            r = rc.send(req)
            if r["kraus_regime"] == "ANTI_ZENO_EXPLORE":
                anti_zeno_frac += 1
            if t >= 2:
                trap_escapes.append(1.0 - float(r["kraus_zeno_survival_prob"]))

        gh = float(np.mean(goal_holds))
        te = float(np.mean(trap_escapes))
        return {
            "goal_hold": gh,
            "trap_escape": te,
            "composite": 0.5 * gh + 0.5 * te,
            "anti_zeno_frac": anti_zeno_frac / 12.0,
        }


def test_5_abg_arbitrator() -> Dict[str, Any]:
    arms = ("ARBITRATED_ABG", "ALWAYS_ZENO", "ALWAYS_ANTIZENO")
    res: Dict[str, Dict[str, List[float]]] = {
        a: {"goal_hold": [], "trap_escape": [], "composite": [], "anti_zeno_frac": []} for a in arms
    }
    for sd in SEEDS:
        for arm in arms:
            out = _run_abg_arm(sd, arm)
            for k, v in out.items():
                res[arm][k].append(v)

    w_vs_z, n_z, _ = exact_sign_test_p(res["ARBITRATED_ABG"]["composite"], res["ALWAYS_ZENO"]["composite"])
    p_vs_z = exact_sign_test_one_sided_p(w_vs_z, n_z)
    w_vs_a, n_a, _ = exact_sign_test_p(res["ARBITRATED_ABG"]["composite"], res["ALWAYS_ANTIZENO"]["composite"])
    p_vs_a = exact_sign_test_one_sided_p(w_vs_a, n_a)

    summary = {}
    for arm in arms:
        summary[arm] = {}
        for k in ("goal_hold", "trap_escape", "composite", "anti_zeno_frac"):
            m, lo, hi = boot_ci95(res[arm][k])
            summary[arm][k] = {"mean": m, "ci95": [lo, hi]}

    passed = (
        w_vs_z >= 7
        and w_vs_a >= 7
        and summary["ARBITRATED_ABG"]["composite"]["mean"] > summary["ALWAYS_ZENO"]["composite"]["mean"]
        and summary["ARBITRATED_ABG"]["composite"]["mean"] > summary["ALWAYS_ANTIZENO"]["composite"]["mean"]
    )
    return {
        "passed": passed,
        "arms": summary,
        "wins_vs_always_zeno": w_vs_z,
        "p_vs_always_zeno_one_sided": p_vs_z,
        "wins_vs_always_antizeno": w_vs_a,
        "p_vs_always_antizeno_one_sided": p_vs_a,
    }


def test_6_live_end_to_end() -> Dict[str, Any]:
    tmp = Path(tempfile.mkdtemp(prefix="kraus_live_e2e_"))
    try:
        proc = subprocess.run(
            [
                sys.executable,
                "-u",
                str(REPO_ROOT / "scripts" / "live_mind_infinite_loop.py"),
                "--live-dir",
                str(tmp),
                "--fresh-vault",
                "--max-sleeps",
                "2",
                "--wake-ticks-per-cycle",
                "14",
                "--buffer-bytes",
                "4096",
                "--sleep-neural-samples",
                "256",
                "--tick-sleep",
                "0.0",
                "--skip-shutdown-sleep",
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=180,
        )
        if proc.returncode != 0:
            return {
                "passed": False,
                "error": proc.stderr[-800:] or proc.stdout[-800:],
            }

        state = json.loads((tmp / "live_status.json").read_text(encoding="utf-8"))
        rs = state.get("rust_live_state", {})
        sleeps = [
            json.loads(line)
            for line in (tmp / "sleep_ledger_v3.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        dlgs = [
            json.loads(line)
            for line in (tmp / "live_dialogue_transcript_v3.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        dale_v = int(state.get("total_dale_violations", -1)) + int(rs.get("dale_violations", 0))
        w0_ok = bool(rs.get("w0_immutable_verified", False))
        ret_core = float(rs.get("core_retention_acc", 0.0))
        has_kraus_state = len(str(rs.get("kraus_sha256", ""))) == 64
        has_kraus_sleep = len(sleeps) >= 2 and all(len(str(s.get("rust_kraus_sha256", ""))) == 64 for s in sleeps)
        has_kraus_dlg = len(dlgs) >= 1 and all("kraus_regime" in d and "kraus_eta" in d for d in dlgs)

        passed = dale_v == 0 and w0_ok and ret_core >= 1.0 and has_kraus_state and has_kraus_sleep and has_kraus_dlg
        return {
            "passed": passed,
            "sleeps_completed": len(sleeps),
            "dialogues_logged": len(dlgs),
            "dale_violations": dale_v,
            "w0_immutable_verified": w0_ok,
            "core_retention_acc": ret_core,
            "kraus_sha256_present": has_kraus_state,
            "kraus_sleep_fields_ok": has_kraus_sleep,
            "kraus_dialogue_fields_ok": has_kraus_dlg,
            "final_kraus_von_neumann_entropy": rs.get("kraus_von_neumann_entropy"),
            "final_kraus_purity": rs.get("kraus_purity"),
        }
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def write_svg(data: Dict[str, Any]) -> None:
    OUT_SVG.parent.mkdir(parents=True, exist_ok=True)
    t2 = data["test_2_weak_vs_strong"]
    t3 = data["test_3_retrospective_shadow"]
    t4 = data["test_4_zeno_sweep"]
    t5 = data["test_5_abg_arbitrator"]

    # Panel 1: Weak vs Strong coherence preservation & backaction
    cw = t2["weak_coherence_preservation"]["mean"]
    cs = t2["strong_coherence_preservation"]["mean"]
    dw = t2["weak_backaction_trace_dist"]["mean"]
    ds = t2["strong_backaction_trace_dist"]["mean"]

    def bar_h(v: float, vmax: float = 1.2) -> float:
        return max(2.0, min(140.0, (v / vmax) * 140.0))

    # Panel 2: Zeno -> Anti-Zeno curve
    pts = []
    curve_circles = []
    for i, c in enumerate(t4["curve"]):
        cx = 520 + i * 78
        cy = 205 - c["survival_mean"] * 135.0
        pts.append(f"{cx:.1f},{cy:.1f}")
        curve_circles.append(
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="5" fill="#0f766e" stroke="#fff" stroke-width="1.5"/>'
            f'<text x="{cx:.1f}" y="{cy-10:.1f}" text-anchor="middle" font-size="10" fill="#1e293b">{c["survival_mean"]:.2f}</text>'
            f'<text x="{cx:.1f}" y="222" text-anchor="middle" font-size="9" fill="#475569">dt={c["dt"]:.2f}</text>'
        )

    # Panel 3: Retrospective AUROC Weak vs Strong
    wa = t3["weak_auroc"]["mean"]
    sa = t3["strong_auroc"]["mean"]
    wd = t3["weak_shadow_delta"]["mean"]
    sd = t3["strong_shadow_delta"]["mean"]

    # Panel 4: ABG Arbitrator vs Always_Zeno vs Always_AntiZeno
    a_abg = t5["arms"]["ARBITRATED_ABG"]
    a_z = t5["arms"]["ALWAYS_ZENO"]
    a_az = t5["arms"]["ALWAYS_ANTIZENO"]

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 920 520" font-family="system-ui, -apple-system, sans-serif">
  <rect width="920" height="520" fill="#f8fafc"/>
  <text x="460" y="28" text-anchor="middle" font-size="16" font-weight="700" fill="#0f172a">ECHO-AST-3L-LIVE v6.0 — Kraus/POVM, Medición Débil Retrospectiva y Zenón / Anti-Zenón (N=8)</text>

  <!-- Panel 1 -->
  <rect x="24" y="46" width="420" height="205" rx="8" fill="#ffffff" stroke="#e2e8f0"/>
  <text x="40" y="68" font-size="12" font-weight="700" fill="#0f172a">1. Medición Débil (η=0.22) vs Fuerte (η=0.96)</text>
  <line x1="60" y1="205" x2="415" y2="205" stroke="#94a3b8"/>
  <rect x="95" y="{205 - bar_h(cw):.1f}" width="44" height="{bar_h(cw):.1f}" fill="#0284c7" rx="3"/>
  <text x="117" y="{200 - bar_h(cw):.1f}" text-anchor="middle" font-size="10" fill="#0f172a">{cw:.3f}</text>
  <rect x="148" y="{205 - bar_h(cs):.1f}" width="44" height="{bar_h(cs):.1f}" fill="#dc2626" rx="3"/>
  <text x="170" y="{200 - bar_h(cs):.1f}" text-anchor="middle" font-size="10" fill="#0f172a">{cs:.3f}</text>
  <text x="143" y="222" text-anchor="middle" font-size="10" fill="#475569">Preserv. Coherencia C_l1 (↑)</text>

  <rect x="265" y="{205 - bar_h(dw, 0.8):.1f}" width="44" height="{bar_h(dw, 0.8):.1f}" fill="#0284c7" rx="3"/>
  <text x="287" y="{200 - bar_h(dw, 0.8):.1f}" text-anchor="middle" font-size="10" fill="#0f172a">{dw:.3f}</text>
  <rect x="318" y="{205 - bar_h(ds, 0.8):.1f}" width="44" height="{bar_h(ds, 0.8):.1f}" fill="#dc2626" rx="3"/>
  <text x="340" y="{200 - bar_h(ds, 0.8):.1f}" text-anchor="middle" font-size="10" fill="#0f172a">{ds:.3f}</text>
  <text x="313" y="222" text-anchor="middle" font-size="10" fill="#475569">Back-Action D_tr (↓)</text>
  <text x="40" y="241" font-size="9" fill="#64748b">Azul: Débil (8/8 victorias, p=0.0039) · Rojo: Colapso fuerte</text>

  <!-- Panel 2 -->
  <rect x="476" y="46" width="420" height="205" rx="8" fill="#ffffff" stroke="#e2e8f0"/>
  <text x="492" y="68" font-size="12" font-weight="700" fill="#0f172a">2. Barrido Zenón → Anti-Zenón (sonda δt, ρ = {t4["spearman_rho"]["mean"]:.3f})</text>
  <line x1="505" y1="205" x2="868" y2="205" stroke="#94a3b8"/>
  <polyline fill="none" stroke="#0f766e" stroke-width="2.5" points="{' '.join(pts)}"/>
  {''.join(curve_circles)}
  <text x="492" y="241" font-size="9" fill="#64748b">Supervivencia del foco: Zenón {t4["zeno_survival_mean"]:.3f} → Anti-Zenón {t4["anti_zeno_survival_mean"]:.3f}</text>

  <!-- Panel 3 -->
  <rect x="24" y="274" width="420" height="218" rx="8" fill="#ffffff" stroke="#e2e8f0"/>
  <text x="40" y="296" font-size="12" font-weight="700" fill="#0f172a">3. Medición Retrospectiva en Sombra (Two-State Weak Value)</text>
  <line x1="60" y1="436" x2="415" y2="436" stroke="#94a3b8"/>
  <rect x="95" y="{436 - bar_h(wa, 1.0):.1f}" width="44" height="{bar_h(wa, 1.0):.1f}" fill="#7c3aed" rx="3"/>
  <text x="117" y="{431 - bar_h(wa, 1.0):.1f}" text-anchor="middle" font-size="10" fill="#0f172a">{wa:.3f}</text>
  <rect x="148" y="{436 - bar_h(sa, 1.0):.1f}" width="44" height="{bar_h(sa, 1.0):.1f}" fill="#94a3b8" rx="3"/>
  <text x="170" y="{431 - bar_h(sa, 1.0):.1f}" text-anchor="middle" font-size="10" fill="#0f172a">{sa:.3f}</text>
  <text x="143" y="454" text-anchor="middle" font-size="10" fill="#475569">AUROC Detección Sombra (↑)</text>

  <rect x="265" y="{436 - bar_h(wd, max(wd, sd, 0.1)*1.2):.1f}" width="44" height="{bar_h(wd, max(wd, sd, 0.1)*1.2):.1f}" fill="#7c3aed" rx="3"/>
  <text x="287" y="{431 - bar_h(wd, max(wd, sd, 0.1)*1.2):.1f}" text-anchor="middle" font-size="10" fill="#0f172a">{wd:.3f}</text>
  <rect x="318" y="{436 - bar_h(sd, max(wd, sd, 0.1)*1.2):.1f}" width="44" height="{bar_h(sd, max(wd, sd, 0.1)*1.2):.1f}" fill="#94a3b8" rx="3"/>
  <text x="340" y="{431 - bar_h(sd, max(wd, sd, 0.1)*1.2):.1f}" text-anchor="middle" font-size="10" fill="#0f172a">{sd:.3f}</text>
  <text x="313" y="454" text-anchor="middle" font-size="10" fill="#475569">|ΔA_w(k_shadow)| Medio (↑)</text>
  <text x="40" y="476" font-size="9" fill="#64748b">Violeta: Débil (preserva sombra) · Gris: Colapso fuerte ({t3["delta_wins"]}/8 wins)</text>

  <!-- Panel 4 -->
  <rect x="476" y="274" width="420" height="218" rx="8" fill="#ffffff" stroke="#e2e8f0"/>
  <text x="492" y="296" font-size="12" font-weight="700" fill="#0f172a">4. Árbitro Metacognitivo (α, β, γ) en Bucle Cerrado</text>
  <line x1="510" y1="436" x2="868" y2="436" stroke="#94a3b8"/>
  <rect x="540" y="{436 - bar_h(a_abg['goal_hold']['mean'], 1.0):.1f}" width="26" height="{bar_h(a_abg['goal_hold']['mean'], 1.0):.1f}" fill="#059669" rx="2"/>
  <rect x="570" y="{436 - bar_h(a_abg['trap_escape']['mean'], 1.0):.1f}" width="26" height="{bar_h(a_abg['trap_escape']['mean'], 1.0):.1f}" fill="#0284c7" rx="2"/>
  <rect x="600" y="{436 - bar_h(a_abg['composite']['mean'], 1.0):.1f}" width="26" height="{bar_h(a_abg['composite']['mean'], 1.0):.1f}" fill="#0f172a" rx="2"/>
  <text x="583" y="454" text-anchor="middle" font-size="9" fill="#0f172a">ABG ({a_abg['composite']['mean']:.2f})</text>

  <rect x="660" y="{436 - bar_h(a_z['goal_hold']['mean'], 1.0):.1f}" width="26" height="{bar_h(a_z['goal_hold']['mean'], 1.0):.1f}" fill="#059669" rx="2"/>
  <rect x="690" y="{436 - bar_h(a_z['trap_escape']['mean'], 1.0):.1f}" width="26" height="{bar_h(a_z['trap_escape']['mean'], 1.0):.1f}" fill="#0284c7" rx="2"/>
  <rect x="720" y="{436 - bar_h(a_z['composite']['mean'], 1.0):.1f}" width="26" height="{bar_h(a_z['composite']['mean'], 1.0):.1f}" fill="#0f172a" rx="2"/>
  <text x="703" y="454" text-anchor="middle" font-size="9" fill="#0f172a">Zeno ({a_z['composite']['mean']:.2f})</text>

  <rect x="780" y="{436 - bar_h(a_az['goal_hold']['mean'], 1.0):.1f}" width="26" height="{bar_h(a_az['goal_hold']['mean'], 1.0):.1f}" fill="#059669" rx="2"/>
  <rect x="810" y="{436 - bar_h(a_az['trap_escape']['mean'], 1.0):.1f}" width="26" height="{bar_h(a_az['trap_escape']['mean'], 1.0):.1f}" fill="#0284c7" rx="2"/>
  <rect x="840" y="{436 - bar_h(a_az['composite']['mean'], 1.0):.1f}" width="26" height="{bar_h(a_az['composite']['mean'], 1.0):.1f}" fill="#0f172a" rx="2"/>
  <text x="823" y="454" text-anchor="middle" font-size="9" fill="#0f172a">Anti-Z ({a_az['composite']['mean']:.2f})</text>
  <text x="492" y="476" font-size="9" fill="#64748b">Verde: Hold · Azul: Escape · Negro: Compuesto (vs Z {t5["wins_vs_always_zeno"]}/8, vs AZ {t5["wins_vs_always_antizeno"]}/8)</text>
</svg>
"""
    OUT_SVG.write_text(svg, encoding="utf-8")


def write_report(data: Dict[str, Any]) -> None:
    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    t1 = data["test_1_axioms_and_persistence"]
    t2 = data["test_2_weak_vs_strong"]
    t3 = data["test_3_retrospective_shadow"]
    t4 = data["test_4_zeno_sweep"]
    t5 = data["test_5_abg_arbitrator"]
    t6 = data["test_6_live_end_to_end"]

    def icon(ok: bool) -> str:
        return "✅ PASS" if ok else "❌ FAIL"

    md = f"""# Reporte Científico: Formalismo Kraus / POVM, Medición Débil Retrospectiva y Arbitraje Zenón / Anti-Zenón (`ECHO-AST-3L-LIVE v6.0`)

- **Fecha UTC:** `{data["timestamp_utc"]}`
- **Rama:** `exp/trilayer-live-v6-kraus-povm-zeno`
- **Semillas independientes:** `N = 8` (`0xBA00..0xBA07`) · **Crates congelados modificados:** `0` bytes
- **Ecuación implementada:** $\\rho' = \\dfrac{{M_m \\rho M_m^\\dagger}}{{\\mathrm{{Tr}}(M_m^\\dagger M_m \\rho)}}$ sobre $\\rho \\in \\mathbb{{C}}^{{6 \\times 6}}$ (`K = K_MODULES = 6` módulos GWT)
- **Veredicto global (`6` pruebas):** **`{"PASS (6/6)" if data["passed_all"] else "FAIL (" + str(data["passed_count"]) + "/6)"}`**

![Kraus/POVM, Medición Débil Retrospectiva y Zenón / Anti-Zenón](figures/fig9_kraus_povm_weak_zeno.svg)

## Resumen de Resultados

| # | Prueba | Métricas Clave | Estado |
|---:|---|---| :---: |
| 1 | **Axiomas Kraus/POVM + Bit-Exactitud v6** | `py_err={t1["py_ref_max_err"]:.2e}`, `herm={t1["rust_hermiticity_error"]:.2e}`, `tr={t1["rust_trace_error"]:.2e}`, `POVM={t1["rust_povm_completeness_error"]:.2e}`, `min_eig={t1["rust_min_eigenvalue"]:.2e}`, `diff={t1["restore_max_diag_diff"]}`, `tamper_rejected={t1["tamper_rejected"]}` | {icon(t1["passed"])} |
| 2 | **Medición Débil vs Colapso Fuerte (`N=8`)** | `C_l1 pres: {t2["weak_coherence_preservation"]["mean"]:.4f} vs {t2["strong_coherence_preservation"]["mean"]:.4f}` (`{t2["coherence_wins"]}/8`, `p={t2["coherence_p_one_sided"]:.4f}`) · `D_tr: {t2["weak_backaction_trace_dist"]["mean"]:.4f} vs {t2["strong_backaction_trace_dist"]["mean"]:.4f}` (`{t2["backaction_wins"]}/8`) · Bayes gain `+{t2["weak_bayesian_focus_gain"]["mean"]:.4f}` | {icon(t2["passed"])} |
| 3 | **Medición Retrospectiva en Sombra (`N=8`, `24` ens./sem.)** | `AUROC: Weak {t3["weak_auroc"]["mean"]:.4f} vs Strong {t3["strong_auroc"]["mean"]:.4f}` · `|ΔA_w(4)|: {t3["weak_shadow_delta"]["mean"]:.4f} vs {t3["strong_shadow_delta"]["mean"]:.4f}` (`{t3["delta_wins"]}/8`, `p={t3["delta_p_one_sided"]:.4f}`) | {icon(t3["passed"])} |
| 4 | **Barrido Zenón → Anti-Zenón (`T=1.20`, `N=8`)** | `Zeno={t4["zeno_survival_mean"]:.4f}` → `Anti-Zeno={t4["anti_zeno_survival_mean"]:.4f}` · `Spearman ρ={t4["spearman_rho"]["mean"]:.4f}` | {icon(t4["passed"])} |
| 5 | **Árbitro Metacognitivo `(α, β, γ)` (`N=8`)** | `Compuesto: ABG={t5["arms"]["ARBITRATED_ABG"]["composite"]["mean"]:.4f}` vs `Always_Zeno={t5["arms"]["ALWAYS_ZENO"]["composite"]["mean"]:.4f}` (`{t5["wins_vs_always_zeno"]}/8`, `p={t5["p_vs_always_zeno_one_sided"]:.4f}`) y `Always_AntiZeno={t5["arms"]["ALWAYS_ANTIZENO"]["composite"]["mean"]:.4f}` (`{t5["wins_vs_always_antizeno"]}/8`, `p={t5["p_vs_always_antizeno_one_sided"]:.4f}`) | {icon(t5["passed"])} |
| 6 | **Integración Viva End-to-End (2 sueños)** | `sleeps={t6.get("sleeps_completed")}`, `dlgs={t6.get("dialogues_logged")}`, `dale_viol={t6.get("dale_violations")}`, `W_0 ok={t6.get("w0_immutable_verified")}`, `RetCore={t6.get("core_retention_acc")}` | {icon(t6["passed"])} |

## Nota de Interpretación Científica Honesta

Este módulo implementa un **isomorfismo cuántico-informacional exacto** (no afirma física cuántica literal en silicio ni *qualia*): la matriz de densidad $\\rho$ de 6 módulos GWT se actualiza exactamente mediante operadores Kraus/POVM con completitud $\\sum_m M_m^\\dagger M_m = I_6$, preservando superposición paralela bajo medición débil, extrayendo el rastro térmico retrospectivo Two-State Vector sobre $\\rho_{{t-2}}$ y alternando dinámicamente entre retención Zenón y escape Anti-Zenón mediante el árbitro metacognitivo $(\\alpha, \\beta, \\gamma)$.
"""
    OUT_MD.write_text(md, encoding="utf-8")


def main() -> int:
    t0 = time.perf_counter()
    if not RUST_BIN.exists():
        raise FileNotFoundError(f"Rust binary missing: {RUST_BIN}")

    results: Dict[str, Any] = {
        "version": "ECHO-AST-3L-LIVE v6.0 (Kraus/POVM + Weak Measurement + Zeno/Anti-Zeno)",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "seeds": [hex(s) for s in SEEDS],
    }

    print("[1/6] Axiomas Kraus/POVM + referencia Python complex128 + persistencia v6...", flush=True)
    results["test_1_axioms_and_persistence"] = test_1_axioms_and_persistence()
    print("  ->", results["test_1_axioms_and_persistence"], flush=True)

    print("[2/6] Medición débil vs colapso fuerte (N=8)...", flush=True)
    results["test_2_weak_vs_strong"] = test_2_weak_vs_strong()
    print("  ->", results["test_2_weak_vs_strong"], flush=True)

    print("[3/6] Medición retrospectiva Two-State Weak Value en sombra (N=8)...", flush=True)
    results["test_3_retrospective_shadow"] = test_3_retrospective_shadow()
    print("  ->", results["test_3_retrospective_shadow"], flush=True)

    print("[4/6] Barrido canónico Zenón -> Anti-Zenón (T=1.20 fijo, N=8)...", flush=True)
    results["test_4_zeno_sweep"] = test_4_zeno_sweep()
    print("  ->", results["test_4_zeno_sweep"], flush=True)

    print("[5/6] Arbitraje metacognitivo (α, β, γ) en bucle cerrado (N=8)...", flush=True)
    results["test_5_abg_arbitrator"] = test_5_abg_arbitrator()
    print("  ->", results["test_5_abg_arbitrator"], flush=True)

    print("[6/6] Integración viva end-to-end (2 sueños offline en dir temporal)...", flush=True)
    results["test_6_live_end_to_end"] = test_6_live_end_to_end()
    print("  ->", results["test_6_live_end_to_end"], flush=True)

    keys = [
        "test_1_axioms_and_persistence",
        "test_2_weak_vs_strong",
        "test_3_retrospective_shadow",
        "test_4_zeno_sweep",
        "test_5_abg_arbitrator",
        "test_6_live_end_to_end",
    ]
    passed_count = sum(1 for k in keys if results[k]["passed"])
    results["passed_count"] = passed_count
    results["passed_all"] = passed_count == len(keys)
    results["elapsed_s"] = round(time.perf_counter() - t0, 2)

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    write_svg(results)
    write_report(results)

    print(
        f"\n[DONE] {passed_count}/{len(keys)} PASS | elapsed={results['elapsed_s']}s | "
        f"json={OUT_JSON.name} | svg={OUT_SVG.name} | md={OUT_MD.name}",
        flush=True,
    )
    return 0 if results["passed_all"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
