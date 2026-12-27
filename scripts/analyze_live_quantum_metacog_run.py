#!/usr/bin/env python3
"""Analizador longitudinal para corridas largas de `QUANTUM-METACOG v8.1 (MPO-POVM-Zenón)`.

Calcula métricas globales y por cuartiles (`Q1..Q4`) comparando contra las referencias
históricas de `ECHO-AST-3L-LIVE v7.1 (MetaChampion)`, y genera:
  - artifacts/quantum_metacog_v8/live_quantum_metacog_{tag}_results.json
  - docs/quantum_metacog_v8/figures/fig14_live_quantum_metacog_{tag}.svg
  - docs/quantum_metacog_v8/LIVE_QUANTUM_METACOG_{TAG}_REPORT.md
"""
from __future__ import annotations

import argparse
import json
import math
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
ART_DIR = REPO_ROOT / "artifacts" / "quantum_metacog_v8"
DOC_DIR = REPO_ROOT / "docs" / "quantum_metacog_v8"
FIG_DIR = DOC_DIR / "figures"
HIST_V7_19H_JSON = REPO_ROOT / "artifacts" / "trilayer_consciousness_v1" / "live_meta_champion_19h_results.json"
LIVE_V7_MATCHED_JSON = ART_DIR / "live_v7_summary.json"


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


def _entropy_norm(counts: Dict[str, int], k: int = 4) -> float:
    tot = sum(counts.values())
    if tot <= 0 or k <= 1:
        return 0.0
    h = 0.0
    for c in counts.values():
        if c > 0:
            p = c / tot
            h -= p * math.log(p)
    return h / math.log(k)


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    rows: List[Dict[str, Any]] = []
    for ln in path.read_text(encoding="utf-8", errors="replace").splitlines():
        ln = ln.strip()
        if not ln:
            continue
        try:
            rows.append(json.loads(ln))
        except Exception:
            continue
    return rows


def _turn_metrics(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not rows:
        return {
            "n_turns": 0,
            "mean_reward": 0.0,
            "live_auroc2": 0.5,
            "live_brier": 0.0,
            "live_const_brier": 0.0,
            "live_ece": 0.0,
            "action_counts": {},
            "action_entropy": 0.0,
            "evitar_pct": 0.0,
            "fok_pct": 0.0,
            "semantic_conflict_pct": 0.0,
            "mean_ent": 0.0,
            "mean_lambda": 0.0,
            "mean_coherence": 0.0,
            "mean_retro_err": 0.0,
            "regimes": {},
        }
    acts = Counter(str(r.get("mpo_action", "")) for r in rows)
    exps = [float(r.get("mpo_expected_reward", 0.5)) for r in rows]
    obss = [float(r.get("mpo_observed_reward", 0.5)) for r in rows]
    lbls = [1 if o >= 0.5 else 0 for o in obss]
    mean_o = float(np.mean(obss))
    brier = float(np.mean([(e - o) ** 2 for e, o in zip(exps, obss)]))
    const_brier = float(np.mean([(mean_o - o) ** 2 for o in obss]))
    fok_n = sum(1 for r in rows if r.get("turn_mode") == "FOK_SELF_MEMORY_RECALL")
    confl_n = sum(1 for r in rows if r.get("semantic_conflict"))
    return {
        "n_turns": len(rows),
        "mean_reward": round(mean_o, 4),
        "live_auroc2": round(_auroc(exps, lbls), 4),
        "live_brier": round(brier, 4),
        "live_const_brier": round(const_brier, 4),
        "live_ece": round(_ece(exps, obss), 4),
        "action_counts": dict(acts),
        "action_entropy": round(_entropy_norm(dict(acts), 4), 4),
        "evitar_pct": round(100.0 * acts.get("evitar", 0) / len(rows), 1),
        "fok_pct": round(100.0 * fok_n / len(rows), 1),
        "semantic_conflict_pct": round(100.0 * confl_n / len(rows), 1),
        "mean_ent": round(float(np.mean([float(r.get("mpo_entanglement_entropy", 0.0)) for r in rows])), 4),
        "mean_lambda": round(float(np.mean([float(r.get("mpo_lambda", 0.44)) for r in rows])), 4),
        "mean_coherence": round(float(np.mean([float(r.get("mpo_coherence", 0.5)) for r in rows])), 4),
        "mean_retro_err": round(float(np.mean([float(r.get("mpo_retro_error", 0.0)) for r in rows])), 4),
        "regimes": dict(Counter(str(r.get("mpo_regime", "")) for r in rows)),
    }


def _quartiles(rows: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    n = len(rows)
    if n < 4:
        return {"Q1": _turn_metrics(rows)}
    out: Dict[str, Dict[str, Any]] = {}
    for q in range(4):
        lo = (q * n) // 4
        hi = ((q + 1) * n) // 4 if q < 3 else n
        out[f"Q{q+1}"] = _turn_metrics(rows[lo:hi])
    return out


def _render_svg(res: Dict[str, Any], fig_path: Path) -> None:
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    w, h = 1220, 740
    qs = res["quartiles"]
    q_keys = [k for k in ("Q1", "Q2", "Q3", "Q4") if k in qs]
    hrs = res["active_hours"]
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        '<rect width="100%" height="100%" fill="#0f172a"/>',
        f'<text x="610" y="34" fill="#f8fafc" font-family="sans-serif" font-size="19" font-weight="bold" text-anchor="middle">QUANTUM-METACOG v8.1 ({res["tag"].upper()}) — Evolución Longitudinal en Vivo (Qwen2.5-1.5B)</text>',
        f'<text x="610" y="55" fill="#94a3b8" font-family="sans-serif" font-size="12" text-anchor="middle">Cómputo activo: {hrs:.2f} h | Sueños: #{res["baseline_sleeps"]}→#{res["final_sleeps"]} (+{res["new_sleeps"]}) | Turnos: {res["session_turns"]} | HTTP OK: {res["llm_http_calls_ok"]} (fallbacks={res["llm_http_fallbacks"]})</text>',
    ]

    def bars(px: int, py: int, pw: int, ph: int, title: str, items: List[Tuple[str, float, str]], vmax: float = 1.0, fmt: str = "{:.3f}") -> None:
        lines.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="8" fill="#1e293b" stroke="#334155"/>')
        lines.append(f'<text x="{px+14}" y="{py+24}" fill="#e2e8f0" font-family="sans-serif" font-size="13" font-weight="bold">{title}</text>')
        n = max(len(items), 1)
        slot = (pw - 56) / n
        bw = min(56.0, slot * 0.62)
        for i, (lbl, val, col) in enumerate(items):
            bx = px + 28 + i * slot + (slot - bw) / 2
            frac = min(max(val / max(vmax, 1e-6), 0.0), 1.0)
            bh = max(3.0, frac * (ph - 92))
            by = py + ph - 38 - bh
            lines.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="4" fill="{col}"/>')
            lines.append(f'<text x="{bx+bw/2:.1f}" y="{by-6:.1f}" fill="#f8fafc" font-family="monospace" font-size="10" text-anchor="middle">{fmt.format(val)}</text>')
            lines.append(f'<text x="{bx+bw/2:.1f}" y="{py+ph-18}" fill="#cbd5e1" font-family="sans-serif" font-size="10" text-anchor="middle">{lbl}</text>')

    def poly_panel(px: int, py: int, pw: int, ph: int, title: str, series_list: List[Tuple[List[float], float, str, str]], footer: str) -> None:
        lines.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="8" fill="#1e293b" stroke="#334155"/>')
        lines.append(f'<text x="{px+14}" y="{py+24}" fill="#e2e8f0" font-family="sans-serif" font-size="13" font-weight="bold">{title}</text>')
        for vals, vmax, col, _lbl in series_list:
            if len(vals) < 2:
                continue
            pts = [
                f'{px+36 + (i / max(len(vals)-1, 1))*(pw-60):.1f},{py+218 - min(max(v/max(vmax, 1e-6), 0.0), 1.0)*162:.1f}'
                for i, v in enumerate(vals)
            ]
            lines.append(f'<polyline fill="none" stroke="{col}" stroke-width="2" points="{" ".join(pts)}"/>')
        lines.append(f'<text x="{px+20}" y="{py+ph-34}" fill="#cbd5e1" font-family="monospace" font-size="10">{footer}</text>')
        leg = " | ".join(lbl for _, _, _, lbl in series_list)
        lines.append(f'<text x="{px+20}" y="{py+ph-14}" fill="#94a3b8" font-family="sans-serif" font-size="10">{leg}</text>')

    # Panel A: Recompensa y AUROC2 por cuartil
    a_items: List[Tuple[str, float, str]] = []
    for k in q_keys:
        a_items.append((f"{k} Rew", qs[k]["mean_reward"], "#10b981"))
    for k in q_keys:
        a_items.append((f"{k} AUC2", qs[k]["live_auroc2"], "#38bdf8"))
    bars(40, 78, 550, 295, "A. Progresión por Cuartiles: Recompensa y AUROC2 (ciego pre-LLM)", a_items, vmax=1.0)

    # Panel B: Brier, Diversidad H_act y Evitar % por cuartil
    b_items: List[Tuple[str, float, str]] = []
    for k in q_keys:
        b_items.append((f"{k} H", qs[k]["action_entropy"], "#a78bfa"))
    for k in q_keys:
        b_items.append((f"{k} Ev%", qs[k]["evitar_pct"] / 100.0, "#f59e0b"))
    bars(630, 78, 550, 295, "B. Diversidad H_act y Tasa de Evitación por Cuartil", b_items, vmax=1.0)

    # Panel C: Serie de 2o orden por sueño
    sl = res["sleep_series"]
    poly_panel(
        40, 405, 550, 295,
        "C. Metacognición de 2º Orden por Ciclo de Sueño",
        [
            (sl["auroc2_meta"], 1.0, "#38bdf8", "Cian: AUROC2_meta"),
            (sl["auroc2_id"], 1.0, "#10b981", "Verde: AUROC2_ID"),
            (sl["ece_meta"], 0.4, "#f43f5e", "Rojo: ECE_meta (×2.5)"),
        ],
        f'Último: AUC2_meta={res["auroc2_meta"]:.4f}  ID={res["auroc2_id_meta"]:.4f}  M={res["m_ratio_id"]:.3f}  ECE={res["ece_meta"]:.4f}',
    )

    # Panel D: Telemetría física MPO en vivo
    pt = res["physics_telemetry"]
    ts = res["turn_series"]
    poly_panel(
        630, 405, 550, 295,
        "D. Telemetría Cuántica MPO-POVM-Zenón en Vivo",
        [
            (ts["lam"], 1.0, "#c084fc", "Violeta: λ POVM"),
            (ts["ent"], max(max(ts["ent"] or [1.0]), 0.5), "#38bdf8", "Cian: S_ent(MPO)"),
            (ts["conf"], 1.0, "#10b981", "Verde: Confianza"),
        ],
        f'max|Tr-1|={pt["max_trace_err"]:.2e}  POVM={pt["max_povm_err"]:.2e}  χ={pt["max_bond_dim"]}  bnd={pt["boundary_events"]}',
    )

    lines.append("</svg>")
    fig_path.write_text("\n".join(lines), encoding="utf-8")


def analyze(
    live_dir: Path,
    start_epoch: float,
    baseline_sleeps: int,
    baseline_turns: int,
    active_seconds: float,
    tag: str,
) -> Dict[str, Any]:
    ART_DIR.mkdir(parents=True, exist_ok=True)
    DOC_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    st = json.loads((live_dir / "live_status.json").read_text(encoding="utf-8")) if (live_dir / "live_status.json").exists() else {}
    sleeps = _load_jsonl(live_dir / "sleep_ledger_v3.jsonl")
    dlgs = _load_jsonl(live_dir / "live_dialogue_transcript_v3.jsonl")
    hb_path = live_dir / f"run_{tag}_heartbeat.json"
    hb = json.loads(hb_path.read_text(encoding="utf-8")) if hb_path.exists() else {}

    sess = [d for d in dlgs if int(d.get("turn", 0)) > baseline_turns and "mpo_action" in d]
    sess_sleeps = [s for s in sleeps if int(s.get("sleep_id", 0)) > baseline_sleeps]
    base_sl = next((s for s in sleeps if int(s.get("sleep_id", 0)) == baseline_sleeps), sleeps[0] if sleeps else {})
    final_sl = sleeps[-1] if sleeps else {}

    tm = _turn_metrics(sess)
    qs = _quartiles(sess)
    rs = st.get("rust_live_state", {})
    mcl = st.get("metacog_closed_loop", {})
    ma = st.get("metacog_audit", {})
    mpo_st = rs.get("mpo_status", {}) if isinstance(rs.get("mpo_status"), dict) else {}

    hist19 = json.loads(HIST_V7_19H_JSON.read_text(encoding="utf-8")) if HIST_V7_19H_JSON.exists() else {}
    lv7_m = json.loads(LIVE_V7_MATCHED_JSON.read_text(encoding="utf-8")) if LIVE_V7_MATCHED_JSON.exists() else {}

    # Submuestreo de series largas para SVG compacto
    stride = max(1, len(sess) // 240)
    sampled = sess[::stride]

    base_vault = int(base_sl.get("vault_total_concepts", 1023))
    cur_vault = int(st.get("vault_2048d_concepts", base_vault))
    final_sleeps = int(st.get("total_sleeps", int(final_sl.get("sleep_id", baseline_sleeps))))

    max_tr = max((float(d.get("mpo_trace_err", 0.0)) for d in sess), default=0.0)
    max_povm = max((float(d.get("mpo_povm_completeness_err", 0.0)) for d in sess), default=0.0)
    max_chi = max((int(d.get("mpo_bond_dim", 1)) for d in sess), default=1)
    bnd_events = sum(1 for d in sess if str(d.get("mpo_boundary_event", "none")) != "none")
    retro_hits = int(rs.get("mpo_retrodiction_triggers", mpo_st.get("retrodiction_triggers", sum(1 for d in sess if float(d.get("mpo_retro_error", 0.0)) > 0.0))))

    res: Dict[str, Any] = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "tag": tag,
        "arch_mode": "v8_mpo_povm",
        "version": "QUANTUM-METACOG v8.1 (MPO-POVM-Zeno)",
        "start_epoch": start_epoch,
        "active_seconds": round(active_seconds, 1),
        "active_hours": round(active_seconds / 3600.0, 3),
        "wall_elapsed_seconds": round(max(time.time() - start_epoch, active_seconds), 1),
        "baseline_sleeps": baseline_sleeps,
        "final_sleeps": final_sleeps,
        "new_sleeps": max(0, final_sleeps - baseline_sleeps),
        "baseline_turns": baseline_turns,
        "session_turns": tm["n_turns"],
        "llm_http_calls_ok": int(st.get("llm_http_calls_ok", 0)),
        "llm_http_fallbacks": int(st.get("llm_http_fallbacks", 0)),
        "total_ticks": int(st.get("total_ticks", 0)),
        "watchdog_restarts": hb.get("watchdog_restarts", {"llama": 0, "live": 0}),
        "global_metrics": tm,
        "quartiles": qs,
        "auroc2_meta": round(float(ma.get("auroc2_meta", 0.5)), 4),
        "auroc2_id_meta": round(float(mcl.get("auroc2_id_meta", ma.get("auroc2_id_meta", 0.5))), 4),
        "m_ratio_id": round(float(mcl.get("m_ratio_id", ma.get("m_ratio_id", 0.0))), 4),
        "ece_meta": round(float(ma.get("ece_meta", 0.0)), 4),
        "brier_meta": round(float(ma.get("brier_meta", 0.0)), 4),
        "verify_delta": int(final_sl.get("metacog_verify_turns", 0)) - int(base_sl.get("metacog_verify_turns", 0)),
        "confirmed_delta": int(final_sl.get("metacog_verify_confirmed", 0)) - int(base_sl.get("metacog_verify_confirmed", 0)),
        "self_corrections_delta": int(final_sl.get("metacog_self_corrections", 0)) - int(base_sl.get("metacog_self_corrections", 0)),
        "inconsistencies_caught_delta": int(final_sl.get("metacog_inconsistencies_caught", 0)) - int(base_sl.get("metacog_inconsistencies_caught", 0)),
        "vault_concepts": cur_vault,
        "vault_delta": cur_vault - base_vault,
        "core_retention_acc": float(rs.get("core_retention_acc", 1.0)),
        "residual128_retention_acc": float(rs.get("residual128_retention_acc", 0.0)),
        "dual_pathway_text_retention_acc": float(rs.get("dual_pathway_text_retention_acc", 0.0)),
        "heldout_bpb": float(st.get("llm_cortex_heldout_bpb_current", 0.0)),
        "canon_md_delta": float(st.get("aura_base_forgetting_delta_bpb", 0.0)),
        "dale_violations": int(st.get("total_dale_violations", 0)),
        "physics_telemetry": {
            "max_trace_err": max_tr,
            "max_povm_err": max_povm,
            "max_bond_dim": max_chi,
            "boundary_events": bnd_events,
            "retro_triggers": retro_hits,
            "mean_entanglement_entropy": tm["mean_ent"],
            "mean_lambda": tm["mean_lambda"],
            "mean_coherence": tm["mean_coherence"],
            "regimes": tm["regimes"],
            "alpha": float(mpo_st.get("alpha", rs.get("mpo_alpha", 0.55))),
            "beta": float(mpo_st.get("beta", rs.get("mpo_beta", 0.38))),
            "gamma": float(mpo_st.get("gamma", rs.get("mpo_gamma", 0.16))),
            "mpo_sha256": str(rs.get("mpo_sha256", "")),
        },
        "sleep_series": {
            "sleep_id": [int(s.get("sleep_id", 0)) for s in sess_sleeps],
            "auroc2_meta": [round(float(s.get("metacog_auroc2_meta", 0.5)), 4) for s in sess_sleeps],
            "auroc2_id": [round(float(s.get("metacog_auroc2_id_meta", 0.5)), 4) for s in sess_sleeps],
            "ece_meta": [round(float(s.get("metacog_ece_meta", 0.0)), 4) for s in sess_sleeps],
            "heldout_bpb": [round(float(s.get("llm_cortex_heldout_bpb", 0.0)), 4) for s in sess_sleeps],
        },
        "turn_series": {
            "ent": [round(float(d.get("mpo_entanglement_entropy", 0.0)), 4) for d in sampled],
            "lam": [round(float(d.get("mpo_lambda", 0.44)), 4) for d in sampled],
            "conf": [round(float(d.get("mpo_confidence", 0.85)), 4) for d in sampled],
        },
        "references": {
            "v7_19h_auroc2_meta": hist19.get("auroc2_meta"),
            "v7_19h_auroc2_id": hist19.get("auroc2_id_meta"),
            "v7_19h_ece_meta": hist19.get("ece_meta"),
            "v7_19h_m_ratio": hist19.get("m_ratio_id"),
            "v7_matched_reward": lv7_m.get("mean_reward"),
            "v7_matched_evitar_pct": lv7_m.get("evitar_pct"),
            "v7_matched_h_act": lv7_m.get("action_entropy"),
        },
    }

    out_json = ART_DIR / f"live_quantum_metacog_{tag}_results.json"
    fig_path = FIG_DIR / f"fig14_live_quantum_metacog_{tag}.svg"
    md_path = DOC_DIR / f"LIVE_QUANTUM_METACOG_{tag.upper()}_REPORT.md"

    out_json.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    _render_svg(res, fig_path)

    q_rows = []
    for k in ("Q1", "Q2", "Q3", "Q4"):
        if k in qs:
            q = qs[k]
            q_rows.append(
                f"| `{k}` | `{q['n_turns']}` | `{q['mean_reward']:.4f}` | `{q['live_auroc2']:.4f}` | `{q['live_brier']:.4f}` | `{q['action_entropy']:.3f}` | `{q['evitar_pct']:.1f}%` | `{q['mean_ent']:.4f}` | `{q['mean_lambda']:.3f}` |"
            )

    pt = res["physics_telemetry"]
    v7_ref_rew = f"{lv7_m['mean_reward']:.4f}" if "mean_reward" in lv7_m else "-"
    v7_ref_ev = f"{lv7_m['evitar_pct']:.1f}%" if "evitar_pct" in lv7_m else "-"
    v7_ref_h = f"{lv7_m['action_entropy']:.3f}" if "action_entropy" in lv7_m else "-"
    v7_19_id = f"{hist19['auroc2_id_meta']:.4f}" if "auroc2_id_meta" in hist19 else "-"
    v7_19_ece = f"{hist19['ece_meta']:.4f}" if "ece_meta" in hist19 else "-"
    v7_19_mr = f"{hist19['m_ratio_id']:.3f}" if "m_ratio_id" in hist19 else "-"

    md = f"""# Reporte Longitudinal en Vivo: `QUANTUM-METACOG v8.1` (`MPO-POVM-Zenón`, `{tag}`)

> Rama: `exp/quantum-metacog-mpo-povm` · Interlocutor: `Qwen2.5-1.5B-Instruct` local (`127.0.0.1:8090`, `--cache-ram 128`) · Predicción 100% ciega pre-LLM (**sin `ext_conflict`**).

![Evolución longitudinal QUANTUM-METACOG v8.1](figures/{fig_path.name})

## 1. Resumen Global de la Corrida

| Métrica | `QUANTUM-METACOG v8.1` (`{tag}`) | Ref. `v7.1` emparejada (1 ciclo) | Ref. `v7.1` histórica (4.5 h) |
| :--- | :---: | :---: | :---: |
| Cómputo activo / Tiempo de pared | `{res['active_hours']:.2f} h` / `{res['wall_elapsed_seconds']/3600.0:.2f} h` | `0.12 h` | `4.50 h` |
| Sueños (`inicio → fin`) / Turnos | `#{res['baseline_sleeps']} → #{res['final_sleeps']}` (`+{res['new_sleeps']}`) / `{res['session_turns']}` | `+1` / `18` | `+21` / `725` |
| HTTP OK / Fallbacks / Watchdog | `{res['llm_http_calls_ok']}` / **`{res['llm_http_fallbacks']}`** / `{res['watchdog_restarts']}` | `38` / `0` | `1,611` / `0` |
| Recompensa media en vivo | **`{tm['mean_reward']:.4f}`** | `{v7_ref_rew}` | — |
| `AUROC2_live` (ciego pre-LLM en `v8.1`) | `{tm['live_auroc2']:.4f}` | `0.9464` | `0.8566` |
| `Brier` en vivo (vs const.) | `{tm['live_brier']:.4f}` (`{tm['live_const_brier']:.4f}`) | `0.0649` (`0.0913`) | `0.0715` (`0.0833`) |
| `ECE` en vivo (acciones) | `{tm['live_ece']:.4f}` | `0.1590` | — |
| Diversidad `H_act` (`evitar` %) | **`{tm['action_entropy']:.3f}`** (`{tm['evitar_pct']:.1f}%`) | `{v7_ref_h}` (`{v7_ref_ev}`) | `evitar = 88.6%` |
| `AUROC2_meta` / `AUROC2_ID` | `{res['auroc2_meta']:.4f}` / **`{res['auroc2_id_meta']:.4f}`** | `0.8744` / `0.8214` | `0.9173` / `{v7_19_id}` |
| `M-ratio` / `ECE_meta` | `{res['m_ratio_id']:.3f}` / `{res['ece_meta']:.4f}` | `1.497` / `0.1330` | `{v7_19_mr}` / `{v7_19_ece}` |
| Verif. ciegas / Ok / Autocorr. / Bloqueos | `{res['verify_delta']}` / `{res['confirmed_delta']}` / `{res['self_corrections_delta']}` / `{res['inconsistencies_caught_delta']}` | `13` / `2` / `0` / `10` | `+559` / `+35` / `+6` / `+394` |
| Bóveda (`Δ conceptos`) / `HeldOut BPB` | **`+{res['vault_delta']}`** (`{res['vault_concepts']}`) / `{res['heldout_bpb']:.4f}` | `+3` / `1.3766` | `+53` / `1.3563` |
| `RetCore` / `Res128` / `Tri128D` / `Dale` | **`{res['core_retention_acc']*100:.1f}%`** / `{res['residual128_retention_acc']*100:.1f}%` / `{res['dual_pathway_text_retention_acc']*100:.1f}%` / **`{res['dale_violations']}`** | `100.0%` / `97.8%` / `100.0%` / `0` | `100%` / `100%` / `100%` / `0` |

## 2. Evolución por Cuartiles (`Q1 → Q4`)

| Cuartil | Turnos | Recompensa | `AUROC2_live` | `Brier` | `H_act` | `evitar %` | `S_ent` | `λ` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
{chr(10).join(q_rows)}

## 3. Invariantes Físicos y Dinámica Cuántica `MPO-POVM-Zenón`

- `max |Tr(ρ) - 1|`: `{pt['max_trace_err']:.2e}`
- `max ‖∑M†M - I‖_F`: `{pt['max_povm_err']:.2e}`
- `χ_max` observado: `{pt['max_bond_dim']}`
- Eventos de frontera `S/E`: `{pt['boundary_events']}`
- Disparos de retrodicción: `{pt['retro_triggers']}`
- Parámetros finales del árbitro: `α = {pt['alpha']:.4f}`, `β = {pt['beta']:.4f}`, `γ = {pt['gamma']:.4f}`
- Distribución de regímenes: `{pt['regimes']}`
- Distribución de acciones: `{tm['action_counts']}`

## 4. Nota Epistemológica

Este reporte evalúa estrictamente **metacognición funcional** (calibración de incertidumbre, autorregulación Zenón/Anti-Zenón, verificación independiente y estabilidad sin olvido). No afirma la existencia de conciencia fenomenológica (*qualia*).
"""
    md_path.write_text(md, encoding="utf-8")
    print(
        f"[ANALYZE MPO-v8.1 {tag}] h={res['active_hours']:.2f} sleeps={res['baseline_sleeps']}->{res['final_sleeps']} "
        f"turns={tm['n_turns']} rew={tm['mean_reward']:.3f} AUC2={tm['live_auroc2']:.4f} Brier={tm['live_brier']:.4f} "
        f"H={tm['action_entropy']:.3f} evitar={tm['evitar_pct']:.1f}% AUC2_ID={res['auroc2_id_meta']:.4f} "
        f"RetCore={res['core_retention_acc']*100:.1f}% Dale={res['dale_violations']}",
        flush=True,
    )
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--live-dir", type=str, required=True)
    ap.add_argument("--start-epoch", type=float, default=time.time())
    ap.add_argument("--baseline-sleeps", type=int, default=37)
    ap.add_argument("--baseline-turns", type=int, default=1282)
    ap.add_argument("--active-seconds", type=float, default=0.0)
    ap.add_argument("--tag", type=str, default="10h")
    args = ap.parse_args()
    analyze(
        Path(args.live_dir),
        start_epoch=args.start_epoch,
        baseline_sleeps=args.baseline_sleeps,
        baseline_turns=args.baseline_turns,
        active_seconds=args.active_seconds,
        tag=args.tag,
    )


if __name__ == "__main__":
    main()
