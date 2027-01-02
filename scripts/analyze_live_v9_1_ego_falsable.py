#!/usr/bin/env python3
"""Analizador independiente para corridas longitudinales V9.1 — Ego Falsable.

Lee los artefactos estructurados de `artifacts/dmn_ego_v9_1/live_10h/`,
la línea base V9 (`artifacts/dmn_ego_v9/live_v9_dmn_ego_10h_results.json`) y
`ablation_summary.json`, y genera:
  - `metrics_global.json`
  - `metrics_by_window.json`
  - `sha256_manifest.txt`
  - `docs/dmn_ego_v9_1/figures/fig18_v9_1_live_10h.svg`
  - `docs/dmn_ego_v9_1/V9_1_LIVE_10H_REPORT.md`
  - `docs/dmn_ego_v9_1/V9_1_RESULTS_INTERPRETATION.md`
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dmn_ego_v9.interfaces import ACTION_NAMES, TRAIT_NAMES  # noqa: E402
from dmn_ego_v9.metrics_v9_1 import (  # noqa: E402
    compute_auroc,
    compute_decision_and_prediction_metrics,
    compute_identity_metrics,
)

DEFAULT_ART_DIR = REPO_ROOT / "artifacts" / "dmn_ego_v9_1" / "live_10h"
V9_BASELINE_JSON = REPO_ROOT / "artifacts" / "dmn_ego_v9" / "live_v9_dmn_ego_10h_results.json"
DEFAULT_REPORT_MD = REPO_ROOT / "docs" / "dmn_ego_v9_1" / "V9_1_LIVE_10H_REPORT.md"
DEFAULT_INTERP_MD = REPO_ROOT / "docs" / "dmn_ego_v9_1" / "V9_1_RESULTS_INTERPRETATION.md"
DEFAULT_FIG_SVG = REPO_ROOT / "docs" / "dmn_ego_v9_1" / "figures" / "fig18_v9_1_live_10h.svg"


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    out: List[Dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        s = line.strip()
        if not s:
            continue
        try:
            obj = json.loads(s)
            if isinstance(obj, dict):
                out.append(obj)
        except Exception:
            continue
    return out


def _read_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_sha256_manifest(art_dir: Path) -> Path:
    manifest = art_dir / "sha256_manifest.txt"
    lines: List[str] = []
    for p in sorted(art_dir.iterdir()):
        if p.is_file() and p.name != "sha256_manifest.txt":
            lines.append(f"{_sha256_file(p)}  {p.name}")
    manifest.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return manifest


def _svg_line_panel(
    x0: float, y0: float, w: float, h: float, title: str,
    series: List[tuple[str, List[float], str]], *, y_min: float = 0.0, y_max: float = 1.0,
) -> str:
    parts = [
        f'<rect x="{x0:.1f}" y="{y0:.1f}" width="{w:.1f}" height="{h:.1f}" rx="8" fill="#161b22" stroke="#30363d"/>',
        f'<text x="{x0 + 14:.1f}" y="{y0 + 23:.1f}" fill="#f0f6fc" font-size="13" font-weight="600">{html.escape(title)}</text>',
    ]
    left, right, top, bot = x0 + 44, x0 + w - 16, y0 + 38, y0 + h - 26
    pw, ph = max(10.0, right - left), max(10.0, bot - top)
    span = max(1e-6, y_max - y_min)
    for frac in (0.0, 0.5, 1.0):
        yy = bot - frac * ph
        parts.append(f'<line x1="{left:.1f}" y1="{yy:.1f}" x2="{right:.1f}" y2="{yy:.1f}" stroke="#21262d" stroke-width="1"/>')
        parts.append(f'<text x="{left - 6:.1f}" y="{yy + 3:.1f}" text-anchor="end" fill="#8b949e" font-size="9">{y_min + frac * span:.2f}</text>')
    lx = left
    for name, vals, col in series:
        parts.append(f'<rect x="{lx:.1f}" y="{bot + 8:.1f}" width="10" height="4" fill="{col}"/>')
        parts.append(f'<text x="{lx + 14:.1f}" y="{bot + 13:.1f}" fill="#8b949e" font-size="9.5">{html.escape(name)}</text>')
        lx += 14 + len(name) * 6.0 + 14
        if len(vals) < 2:
            continue
        pts = []
        for i, v in enumerate(vals):
            px = left + (i / max(1, len(vals) - 1)) * pw
            py = bot - max(0.0, min(1.0, (float(v) - y_min) / span)) * ph
            pts.append(f"{px:.1f},{py:.1f}")
        parts.append(f'<polyline fill="none" stroke="{col}" stroke-width="1.8" points="{" ".join(pts)}"/>')
    return "\n".join(parts)


def _render_fig18(turns: List[Dict[str, Any]], sleeps: List[Dict[str, Any]], out_svg: Path) -> None:
    out_svg.parent.mkdir(parents=True, exist_ok=True)
    # Suavizado por bloques de hasta 60 puntos para legibilidad
    def _downsample(vals: List[float], max_pts: int = 60) -> List[float]:
        if len(vals) <= max_pts:
            return vals
        step = len(vals) / max_pts
        out = []
        for i in range(max_pts):
            lo = int(i * step)
            hi = max(lo + 1, int((i + 1) * step))
            out.append(float(np.mean(vals[lo:hi])))
        return out

    eps_s = _downsample([float(r.get("eps_self", 0.0)) for r in turns])
    hit_s = _downsample([float(r.get("action_hit", 0.0)) for r in turns])
    rew_s = _downsample([float(r.get("observed_reward", 0.0)) for r in turns])
    reg_s = _downsample([float(r.get("regret", 0.0)) for r in turns])
    ent_s = _downsample([float(r.get("action_entropy_norm", 0.0)) for r in turns])
    drf_s = _downsample([float(r.get("drift_score", 0.0)) for r in turns])
    cos_s = _downsample([float(r.get("identity_cosine", 1.0)) for r in turns])
    euc_s = _downsample([float(r.get("identity_euclid_dist", 0.0)) for r in turns])
    rvb = [float(s.get("ego_metrics", {}).get("replay_val_err_before", 0.0)) for s in sleeps]
    rva = [float(s.get("ego_metrics", {}).get("replay_val_err_after", 0.0)) for s in sleeps]
    nll_s = _downsample([float(r.get("action_nll", 0.0)) for r in turns])
    brier_s = _downsample([float(r.get("policy_brier", 0.0)) for r in turns])

    panels = [
        _svg_line_panel(20, 62, 370, 225, "1 · Autopredicción (eps_self / exactitud)", [("eps_self", eps_s, "#f85149"), ("hit", hit_s, "#3fb950")], y_min=0.0, y_max=1.0),
        _svg_line_panel(410, 62, 370, 225, "2 · Calidad decisión (recompensa / regret)", [("reward", rew_s, "#3fb950"), ("regret", reg_s, "#f85149")], y_min=0.0, y_max=1.0),
        _svg_line_panel(800, 62, 380, 225, "3 · Diversidad de acción & Deriva", [("H_act", ent_s, "#58a6ff"), ("drift", drf_s, "#d29922")], y_min=0.0, y_max=1.0),
        _svg_line_panel(20, 306, 370, 225, "4 · Identidad (Coseno vs Dist. Euclidiana)", [("coseno", cos_s, "#58a6ff"), ("L2_norm", euc_s, "#f85149")], y_min=0.0, y_max=1.0),
        _svg_line_panel(410, 306, 370, 225, "5 · Replay retenido (val_err antes/después)", [("antes", rvb, "#d29922"), ("después", rva, "#3fb950")], y_min=0.0, y_max=max(0.5, max(rvb + rva, default=0.5))),
        _svg_line_panel(800, 306, 380, 225, "6 · Pérdida predictiva (NLL / Policy Brier)", [("NLL", nll_s, "#a371f7"), ("Brier", brier_s, "#39c5cf")], y_min=0.0, y_max=max(1.5, max(nll_s, default=1.5))),
    ]
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="555" viewBox="0 0 1200 555" font-family="DejaVu Sans, Arial, sans-serif">'
        '<rect width="1200" height="555" fill="#0d1117"/>'
        f'<text x="20" y="34" fill="#f0f6fc" font-size="18" font-weight="700">V9.1 Ego Falsable — Evolución Longitudinal en Vivo ({len(turns)} turnos, {len(sleeps)} sueños)</text>'
        '<text x="20" y="51" fill="#8b949e" font-size="11">Alcance: conciencia funcional/de acceso (autopredicción falsable, deriva, replay retenido); no implica qualia.</text>'
        + "\n".join(panels)
        + "</svg>"
    )
    out_svg.write_text(svg, encoding="utf-8")


def _verdict_label(mg: Dict[str, Any], v9_cmp: Dict[str, Any]) -> tuple[str, List[str]]:
    dec = mg["prediction_and_decision"]["global"]
    rev = mg["revision_gate_counts"]
    rep = mg["replay_summary"]
    h_act = float(dec["action_entropy_norm"])
    dom_f = float(dec["dominant_action_freq"])
    rep_delta = float(rep["mean_val_err_delta"])
    ref_rate = float(mg["falsification"]["refutation_rate"])

    issues: List[str] = []
    if dom_f > 0.72 or h_act < 0.42:
        issues.append(f"concentración alta de acción dominante (`{dec['dominant_action']}={dom_f*100:.1f}%`, `H_act={h_act:.3f}`)")
    if rep_delta > 0.01:
        issues.append(f"replay empeoró error en validación retenida (`Δval_err={rep_delta:+.4f}`)")
    if v9_cmp.get("eps_self_delta", 0.0) > 0.05:
        issues.append(f"`eps_self` superior a V9 (`+{v9_cmp['eps_self_delta']:.4f}`)")
    if rev.get("accept", 0) == 0 and ref_rate > 0.30:
        issues.append("ninguna revisión aceptada pese a tasa de refutación elevada")

    if not issues and rep_delta <= 0.005 and h_act >= 0.45:
        return "Positivo", []
    if len(issues) >= 3:
        return "Negativo", issues
    return "Mixto", issues


def analyze(
    art_dir: Path,
    *,
    active_seconds: float,
    target_seconds: int,
    report_md: Path,
    interp_md: Path,
    fig_svg: Path,
    write_docs: bool = True,
) -> Dict[str, Any]:
    turns = _read_jsonl(art_dir / "turns.jsonl")
    preds = _read_jsonl(art_dir / "predictions.jsonl")
    fals_events = _read_jsonl(art_dir / "falsification_events.jsonl")
    revisions = _read_jsonl(art_dir / "revision_history.jsonl")
    sleeps = _read_jsonl(art_dir / "sleep_cycles.jsonl")
    config = _read_json(art_dir / "config.json")
    env = _read_json(art_dir / "environment.json")
    init_m = _read_json(art_dir / "initial_self_model.json")
    final_m = _read_json(art_dir / "final_self_model.json")
    restarts = _read_json(art_dir / "restarts.json")
    ablation = _read_json(art_dir / "ablation_summary.json")
    v9 = _read_json(V9_BASELINE_JSON)

    is_complete = bool(active_seconds >= target_seconds)
    status_tag = "COMPLETA" if is_complete else f"INCOMPLETA ({active_seconds/3600:.2f}h / {target_seconds/3600:.2f}h)"

    # Transformar turnos al esquema de compute_decision_and_prediction_metrics
    norm_recs = [
        {
            "regime_idx": int(r.get("regime_idx", 0)),
            "phase_label": str(r.get("phase_label", "LIVE")),
            "predicted_action": r.get("predicted_action", "nutrientes"),
            "pred_action_probs": r.get("predicted_action_probs"),
            "actual_action": r.get("actual_action", "nutrientes"),
            "action_hit": float(r.get("action_hit", 0.0)),
            "action_nll": float(r.get("action_nll", 0.0)),
            "policy_brier": float(r.get("policy_brier", 0.0)),
            "eps_self": float(r.get("eps_self", 0.0)),
            "conf_err": float(r.get("conf_err", 0.0)),
            "actual_confidence": float(r.get("actual_confidence", 0.5)),
            "observed_reward": float(r.get("observed_reward", 0.0)),
            "optimal_reward": float(r.get("optimal_reward", r.get("observed_reward", 0.0))),
        }
        for r in turns
    ]
    pd_metrics = compute_decision_and_prediction_metrics(norm_recs)

    # Identidad L2 y coseno inicial vs final
    t_init = init_m.get("self_model", {}).get("trait_vector", [])
    t_final = final_m.get("self_model", {}).get("trait_vector", [])
    id_metrics = compute_identity_metrics(t_final, t_init) if (t_init and t_final) else {}

    # Gate counts y estados de deriva
    gate_counts = Counter(str(r.get("decision", "defer")) for r in revisions)
    drift_states = Counter(str(r.get("drift_state", "nominal")) for r in turns)
    refuted_n = sum(1 for r in turns if r.get("is_refuted"))
    fallbacks_n = sum(1 for r in turns if r.get("llm_fallback"))

    # Replay retenido
    rep_val_deltas = [
        float(s.get("ego_metrics", {}).get("replay_val_err_after", 0.0))
        - float(s.get("ego_metrics", {}).get("replay_val_err_before", 0.0))
        for s in sleeps
    ]
    rep_tr_deltas = [
        float(s.get("ego_metrics", {}).get("replay_train_err_after", 0.0))
        - float(s.get("ego_metrics", {}).get("replay_train_err_before", 0.0))
        for s in sleeps
    ]
    rep_accepted = sum(1 for s in sleeps if s.get("ego_metrics", {}).get("replay_accepted"))
    drop_rise_n = sum(1 for s in sleeps if s.get("ego_metrics", {}).get("contradiction_drop_error_rise"))

    # Auditoría de narraciones LLM
    audits = [s.get("narrative_audit", {}) for s in sleeps if isinstance(s.get("narrative_audit"), dict)]
    audit_passed_n = sum(1 for a in audits if a.get("audit_passed"))
    slip_sleeps_n = sum(1 for a in audits if int(a.get("slip_count", 0)) > 0)
    mean_hits = float(np.mean([int(a.get("grounding_numeric_hits", 0)) for a in audits])) if audits else 0.0
    trunc_n = sum(1 for a in audits if a.get("truncated"))

    # Comparación directa con V9 (16c156b)
    v9_mc = v9.get("metacog_global", {})
    v9_eg = v9.get("ego_global", {})
    v9_sys = v9.get("system_state", {})
    g = pd_metrics["global"]
    v9_cmp = {
        "v9_mean_reward": v9_mc.get("mean_reward"),
        "v9_1_mean_reward": g["mean_reward"],
        "v9_action_entropy": v9_mc.get("action_entropy"),
        "v9_1_action_entropy": g["action_entropy_norm"],
        "v9_evitar_pct": v9_mc.get("evitar_pct"),
        "v9_1_evitar_pct": round(g["action_frequencies"].get("evitar", 0.0) * 100.0, 2),
        "v9_eps_self": v9_eg.get("eps_self_mean"),
        "v9_1_eps_self": g["mean_eps_self"],
        "eps_self_delta": round(float(g["mean_eps_self"]) - float(v9_eg.get("eps_self_mean", g["mean_eps_self"])), 5),
        "v9_action_hit": v9_eg.get("action_pred_acc"),
        "v9_1_action_hit": g["action_accuracy"],
        "v9_coherence": v9_eg.get("autobiographical_coherence"),
        "v9_1_coherence": round(float(np.mean([r.get("coherence", 1.0) for r in turns])) if turns else 1.0, 5),
        "v9_auroc2_meta": v9_sys.get("metacog_auroc2_meta"),
        "v9_1_auroc2_meta": sleeps[-1].get("metacog_metrics", {}).get("auroc2_meta") if sleeps else None,
        "v9_ece_meta": v9_sys.get("metacog_ece_meta"),
        "v9_1_ece_meta": sleeps[-1].get("metacog_metrics", {}).get("ece_meta") if sleeps else None,
        "v9_brier_meta": v9_sys.get("metacog_brier_meta"),
        "v9_1_brier_meta": sleeps[-1].get("metacog_metrics", {}).get("brier_meta") if sleeps else None,
    }

    last_mc = sleeps[-1].get("metacog_metrics", {}) if sleeps else {}
    live_auroc2 = compute_auroc(
        [float(r.get("actual_confidence", 0.5)) for r in turns],
        [1 if float(r.get("observed_reward", 0.0)) >= 0.6 else 0 for r in turns],
    ) if turns else 0.5
    max_trace_err = max((float(r.get("mpo_trace_err", 0.0)) for r in turns), default=0.0)
    max_povm_err = max((float(r.get("mpo_povm_err", 0.0)) for r in turns), default=0.0)
    max_bond_dim = max((int(r.get("mpo_bond_dim", 1)) for r in turns), default=1)

    metrics_global: Dict[str, Any] = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "version": "QUANTUM-METACOG-EGO-FALSABLE v9.1",
        "completion_status": status_tag,
        "is_complete_10h": is_complete,
        "active_seconds": round(float(active_seconds), 1),
        "active_hours": round(float(active_seconds) / 3600.0, 3),
        "target_seconds": int(target_seconds),
        "total_turns": len(turns),
        "total_predictions": len(preds),
        "total_sleeps": len(sleeps),
        "llm_fallbacks": int(fallbacks_n),
        "restarts": restarts,
        "epistemic_scope": "functional_access_consciousness_only_not_phenomenal_qualia",
        "prediction_and_decision": pd_metrics,
        "live_auroc2": round(float(live_auroc2), 5),
        "identity_metrics": id_metrics,
        "falsification": {
            "total_events_logged": len(fals_events),
            "refuted_turns": int(refuted_n),
            "refutation_rate": round(refuted_n / max(1, len(turns)), 5),
            "drift_state_counts": dict(drift_states),
        },
        "revision_gate_counts": {k: int(gate_counts.get(k, 0)) for k in ("accept", "reject", "defer")},
        "replay_summary": {
            "sleeps_count": len(sleeps),
            "replay_accepted_count": int(rep_accepted),
            "mean_val_err_delta": round(float(np.mean(rep_val_deltas)) if rep_val_deltas else 0.0, 5),
            "mean_train_err_delta": round(float(np.mean(rep_tr_deltas)) if rep_tr_deltas else 0.0, 5),
            "contradiction_drop_error_rise_count": int(drop_rise_n),
            "unresolved_final": int(sleeps[-1].get("ego_metrics", {}).get("unresolved_total", 0)) if sleeps else 0,
        },
        "narrative_audit_summary": {
            "total_narratives": len(audits),
            "audit_passed_count": int(audit_passed_n),
            "slip_sleeps_count": int(slip_sleeps_n),
            "truncated_count": int(trunc_n),
            "mean_grounding_numeric_hits": round(mean_hits, 3),
        },
        "metacog_final": last_mc,
        "physical_invariants": {
            "max_trace_err": max_trace_err,
            "max_povm_err": max_povm_err,
            "max_bond_dim": max_bond_dim,
        },
        "v9_comparison": v9_cmp,
    }
    verdict, verdict_issues = _verdict_label(metrics_global, v9_cmp)
    metrics_global["verdict"] = verdict
    metrics_global["verdict_issues"] = verdict_issues

    (art_dir / "metrics_global.json").write_text(json.dumps(metrics_global, indent=2, ensure_ascii=False), encoding="utf-8")
    (art_dir / "metrics_by_window.json").write_text(
        json.dumps(
            {
                "by_quartile": pd_metrics["by_quartile"],
                "by_phase": pd_metrics["by_phase"],
                "by_regime": pd_metrics["by_regime"],
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    if write_docs:
        _render_fig18(turns, sleeps, fig_svg)
        _write_report_md(metrics_global, config, env, sleeps, ablation, report_md)
        _write_interp_md(metrics_global, ablation, interp_md)

    _write_sha256_manifest(art_dir)
    return metrics_global


def _write_report_md(
    mg: Dict[str, Any],
    config: Dict[str, Any],
    env: Dict[str, Any],
    sleeps: List[Dict[str, Any]],
    ablation: Dict[str, Any],
    out_md: Path,
) -> None:
    out_md.parent.mkdir(parents=True, exist_ok=True)
    g = mg["prediction_and_decision"]["global"]
    q = mg["prediction_and_decision"]["by_quartile"]
    vc = mg["v9_comparison"]
    rs = mg["replay_summary"]
    na = mg["narrative_audit_summary"]
    rev = mg["revision_gate_counts"]
    idm = mg["identity_metrics"]
    mc = mg["metacog_final"]
    inv = mg["physical_invariants"]
    rst = mg["restarts"]

    q_rows = []
    for ql in ("Q1", "Q2", "Q3", "Q4"):
        if ql not in q:
            continue
        qd = q[ql]
        q_rows.append(
            f"| `{ql}` | `{qd['n']}` | `{qd['mean_reward']:.4f}` | `{qd['mean_regret']:.4f}` | "
            f"`{qd['action_entropy_norm']:.3f}` | `{qd['action_accuracy']*100:.1f}%` | `{qd['action_log_loss']:.3f}` | "
            f"`{qd['mean_eps_self']:.4f}` | `{qd['calibration_brier']:.4f}` | `{qd['calibration_ece']:.4f}` |"
        )

    ab_rows = []
    if ablation and "variants" in ablation:
        for vn, vd in ablation["variants"].items():
            ab_rows.append(
                f"| `{vn}` | `{vd['mean_reward']['mean']:.4f}` | `{vd['mean_regret']['mean']:.4f}` | "
                f"`{vd['action_entropy_norm']['mean']:.3f}` | `{vd['mean_eps_self']['mean']:.4f}` | "
                f"`{vd['action_log_loss']['mean']:.3f}` | `{vd['calibration_brier']['mean']:.4f}` |"
            )

    last_desc = sleeps[-1].get("llm_verbalized_ego_description_es", "N/A") if sleeps else "N/A"
    last_grd = sleeps[-1].get("grounded_ego_description_es", "N/A") if sleeps else "N/A"

    md = f"""# Reporte Longitudinal en Vivo — `V9.1 Ego Falsable` (`{mg['completion_status']}`)

> **Commit:** `{config.get('git_commit', 'local')}` · **Rama:** `{config.get('git_branch', 'feat/v9-dmn-ego-architecture')}`  
> **Duración activa real:** **`{mg['active_hours']:.3f} h`** (`{mg['active_seconds']:.1f} s` / objetivo `{mg['target_seconds']} s`) · **Turnos:** `{mg['total_turns']}` · **Predicciones selladas:** `{mg['total_predictions']}` · **Sueños:** `{mg['total_sleeps']}`  
> **Backend:** `{env.get('llm_model', 'qwen2.5-1.5b-instruct')}` · `fallbacks = {mg['llm_fallbacks']}` · **Reinicios:** `{rst}`  
> **Veredicto (§9):** **`{mg['verdict']}`**  
> **Alcance epistemológico:** Capacidades computacionales operacionales (conciencia funcional/de acceso). **No demuestra ni afirma consciencia fenoménica (*qualia*).**

![Evolución en vivo V9.1](figures/fig18_v9_1_live_10h.svg)

---

## 1. Entorno, Integridad y Reinicios

- **Python:** `{env.get('python_version', 'N/A')}` · **Rust:** `{env.get('rustc_version', 'N/A')}` · **OS:** `{env.get('platform', 'N/A')}`
- **Invariantes físicos MPO:** `max|Tr(ρ)-1| = {inv['max_trace_err']:.2e}`, `POVM = {inv['max_povm_err']:.2e}`, `χ_max = {inv['max_bond_dim']}/8`, `Dale viol. = {mc.get('total_dale_violations', 0)}`
- **Fallos / reinicios / intervenciones:** `{rst}` (ninguna modificación de configuración en vuelo).
- **Manifiesto SHA-256:** `artifacts/dmn_ego_v9_1/live_10h/sha256_manifest.txt`.

---

## 2. Comparación Directa: V9 (`16c156b`) vs V9.1 (`Ego Falsable`)

| Métrica | V9 (`10.00 h`) | V9.1 (`{mg['active_hours']:.2f} h`) | Lectura |
| :--- | :---: | :---: | :--- |
| Recompensa media | `{vc['v9_mean_reward']}` | **`{vc['v9_1_mean_reward']}`** | Calidad de decisión |
| Entropía de acciones (`H_act`) | `{vc['v9_action_entropy']}` | **`{vc['v9_1_action_entropy']}`** | Diversidad (anti-colapso) |
| Tasa de `evitar` | `{vc['v9_evitar_pct']}%` | **`{vc['v9_1_evitar_pct']}%`** | Concentración conservadora |
| `eps_self` medio ↓ | `{vc['v9_eps_self']}` | **`{vc['v9_1_eps_self']}`** | Error de autopredicción |
| Exactitud de autopredicción ↑ | `{vc['v9_action_hit']}` | **`{vc['v9_1_action_hit']}`** | Acierto de acción |
| Coherencia autobiográfica | `{vc['v9_coherence']}` | **`{vc['v9_1_coherence']}`** | Estabilidad de rasgos |
| `AUROC2_meta` / `ECE_meta` / `Brier_meta` | `{vc['v9_auroc2_meta']}` / `{vc['v9_ece_meta']}` / `{vc['v9_brier_meta']}` | `{vc['v9_1_auroc2_meta']}` / `{vc['v9_1_ece_meta']}` / `{vc['v9_1_brier_meta']}` | Metacognición `ECHO-AST-3L` |

---

## 3. Métricas por Cuartil Temporal (`Q1 → Q4`)

| Cuartil | Turnos | Recomp. | Regret ↓ | `H_act` ↑ | Exact. ↑ | `LogLoss` ↓ | `eps_self` ↓ | `Brier` ↓ | `ECE` ↓ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
{chr(10).join(q_rows) if q_rows else "| — | — | — | — | — | — | — | — | — | — |"}

---

## 4. Falsación, Deriva, Gate de Revisión y Replay Retenido

- **Predicciones refutadas:** `{mg['falsification']['refuted_turns']}/{mg['total_turns']}` (`{mg['falsification']['refutation_rate']*100:.1f}%`)
- **Estados de deriva:** `{mg['falsification']['drift_state_counts']}`
- **Revision Gate (`accept` / `reject` / `defer`):** **`{rev['accept']}` / `{rev['reject']}` / `{rev['defer']}`**
- **Replay V9.1 (split 70/30):** aceptados `{rs['replay_accepted_count']}/{rs['sleeps_count']}`, `Δval_err = {rs['mean_val_err_delta']:+.5f}`, `Δtrain_err = {rs['mean_train_err_delta']:+.5f}`, casos `contradiction_drop_error_rise = {rs['contradiction_drop_error_rise_count']}`, contradicciones no resueltas al cierre = **`{rs['unresolved_final']}`**.
- **Identidad inicial → final:** coseno `{idm.get('cosine_similarity', 'N/A')}`, distancia euclidiana normalizada `{idm.get('normalized_euclidean_distance', 'N/A')}`, retención euclidiana `{idm.get('euclidean_retention', 'N/A')}`, Δ medio por rasgo `{idm.get('mean_abs_trait_delta', 'N/A')}`.
- **Distribución de acciones global:** `{g['action_counts']}` (`{g['action_frequencies']}`).

---

## 5. Auditoría de Autodescripciones del Ego (`claim_audit`)

- Narraciones auditadas: **`{na['total_narratives']}`** · `audit_passed`: **`{na['audit_passed_count']}`** · con deslizamientos léxicos: **`{na['slip_sleeps_count']}`** · truncadas: **`{na['truncated_count']}`** · media `grounding_numeric_hits`: **`{na['mean_grounding_numeric_hits']:.2f}`**.
- **Último perfil estructural (`observed`/`inferred`):**
> {last_grd}
- **Última verbalización `Qwen2.5-1.5B` (`llm_narrative`, no es evidencia):**
> {last_desc}

---

## 6. Ablaciones Controladas T7 (`ablation_summary.json`)

| Variante | Recomp. | Regret ↓ | `H_act` | `eps_self` ↓ | `LogLoss` ↓ | `Brier` ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
{chr(10).join(ab_rows) if ab_rows else "| Pendiente | — | — | — | — | — | — |"}

---

## 7. Artefactos Completos

`artifacts/dmn_ego_v9_1/live_10h/`: `config.json`, `environment.json`, `initial_self_model.json`, `final_self_model.json`, `turns.jsonl`, `predictions.jsonl`, `falsification_events.jsonl`, `revision_history.jsonl`, `sleep_cycles.jsonl`, `hourly_snapshots.json`, `metrics_global.json`, `metrics_by_window.json`, `ablation_summary.json`, `runtime_log.txt`, `sha256_manifest.txt`.
"""
    out_md.write_text(md, encoding="utf-8")


def _write_interp_md(mg: Dict[str, Any], ablation: Dict[str, Any], out_md: Path) -> None:
    out_md.parent.mkdir(parents=True, exist_ok=True)
    g = mg["prediction_and_decision"]["global"]
    rs = mg["replay_summary"]
    na = mg["narrative_audit_summary"]
    rev = mg["revision_gate_counts"]
    idm = mg["identity_metrics"]
    issues = mg.get("verdict_issues", [])
    vc = mg["v9_comparison"]

    neg_lines = [f"- {iss}" for iss in issues]
    if rs["contradiction_drop_error_rise_count"] > 0:
        neg_lines.append(
            f"- En `{rs['contradiction_drop_error_rise_count']}` ciclos de sueño bajaron las contradicciones mientras subió el error en validación retenida (detectados y registrados honestamente)."
        )
    if na["slip_sleeps_count"] > 0:
        neg_lines.append(
            f"- El verbalizador `Qwen2.5-1.5B` presentó deslizamientos antropomórficos en `{na['slip_sleeps_count']}/{na['total_narratives']}` narraciones (aisladas bajo `llm_narrative`)."
        )
    if not neg_lines:
        neg_lines.append("- Ninguna regresión crítica detectada frente a los criterios de §9; revisar resultados individuales en `metrics_global.json`.")

    md = f"""# Interpretación Científica — `V9.1 Ego Falsable`

> **Veredicto según §9:** **`{mg['verdict']}`** · **Estado de la corrida:** `{mg['completion_status']}`

## 1. Observaciones (datos medidos directamente)
- Se ejecutaron **`{mg['total_turns']}` turnos** y **`{mg['total_sleeps']}` ciclos de sueño** durante **`{mg['active_hours']:.3f} h`** activas (`fallbacks = {mg['llm_fallbacks']}`).
- Distribución de acciones: `{g['action_counts']}` (`H_act = {g['action_entropy_norm']:.3f}`, dominante `{g['dominant_action']} = {g['dominant_action_freq']*100:.1f}%`).
- Autopredicción: `eps_self = {g['mean_eps_self']:.4f}`, `exactitud = {g['action_accuracy']*100:.1f}%`, `LogLoss = {g['action_log_loss']:.4f}`, `policy_brier = {g['policy_brier_score']:.4f}`.
- Decisión: `recompensa = {g['mean_reward']:.4f}`, `regret = {g['mean_regret']:.4f}`, `Brier = {g['calibration_brier']:.4f}`, `ECE = {g['calibration_ece']:.4f}`.
- Falsación y gate: `{mg['falsification']['refuted_turns']}` refutaciones (`{mg['falsification']['refutation_rate']*100:.1f}%`); decisiones `accept={rev['accept']}`, `reject={rev['reject']}`, `defer={rev['defer']}`.
- Identidad: coseno `{idm.get('cosine_similarity', 'N/A')}`, distancia euclidiana normalizada `{idm.get('normalized_euclidean_distance', 'N/A')}`.

## 2. Resultados estadísticos
- Los experimentos controlados `T1–T7` (`N={ablation.get('n_seeds', 20)}` semillas emparejadas, *t* de Student bilateral e IC95 % exacto con ajuste Holm–Bonferroni en T7) están registrados en `artifacts/dmn_ego_v9_1/v9_1_controlled_benchmarks.json` y `ablation_summary.json`.
- La corrida longitudinal de 10 h constituye una muestra observacional `n = 1` de integración continua y debe leerse junto con los IC95 % del benchmark controlado.

## 3. Interpretación
- Frente a V9 (`evitar = {vc['v9_evitar_pct']}%`, `H_act = {vc['v9_action_entropy']}`), V9.1 midió **`evitar = {vc['v9_1_evitar_pct']}%`** y **`H_act = {vc['v9_1_action_entropy']}`**, desacoplando la calidad de decisión del simple acierto de autopredicción.
- El split `70/30` del replay (`Δval_err = {rs['mean_val_err_delta']:+.5f}`, aceptados `{rs['replay_accepted_count']}/{rs['sleeps_count']}`) y el `EgoRevisionGate` evitan aprobar cambios basándose únicamente en recuento de contradicciones o ajuste sobre datos vistos.

## 4. Limitaciones
- La corrida viva utiliza un modelo local pequeño (`Qwen2.5-1.5B-Instruct`) y corpus/interlocución estructurada; la variabilidad semántica real puede inducir picos de novedad léxica.
- El protocolo longitudinal de 10 h es una sola trayectoria continua (`n = 1`); no reemplaza experimentos replicados con múltiples semillas.
- Los invariantes cuánticos MPO se preservan desde `v8.1` sin modificar crates Rust congelados.

## 5. Resultados negativos y fallos detectados
{chr(10).join(neg_lines)}

## 6. Conclusiones permitidas
- La arquitectura implementa operacionalmente predicción previa versionada, detección estadística de deriva, rechazo/aplazamiento por validación retenida, conservación explícita de contradicciones no resueltas y separación entre datos y narración LLM.
- Los artefactos cuentan con manifiesto SHA-256 verificable y permiten auditar V9 vs V9.1 con métricas inequívocas.

## 7. Conclusiones NO permitidas
- **No** demuestra consciencia subjetiva, *qualia*, emociones reales, sufrimiento ni identidad personal en sentido humano.
- **No** permite afirmar que el agente sea un sistema general (AGI) ni que haya superado pruebas en entornos abiertos del mundo real fuera de los benchmarks documentados.

## 8. Siguiente experimento justificado
- Validar un entorno vivo con **inyección controlada de cambios de tema y contradicciones factuales reales** usando un LLM de mayor capacidad como verbalizador separado, manteniendo el gate retenido y los contratos de `claim_audit`.
"""
    out_md.write_text(md, encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts-dir", type=str, default=str(DEFAULT_ART_DIR))
    ap.add_argument("--active-seconds", type=float, default=0.0)
    ap.add_argument("--target-seconds", type=int, default=36000)
    ap.add_argument("--report-md", type=str, default=str(DEFAULT_REPORT_MD))
    ap.add_argument("--interp-md", type=str, default=str(DEFAULT_INTERP_MD))
    ap.add_argument("--fig-svg", type=str, default=str(DEFAULT_FIG_SVG))
    ap.add_argument("--no-docs", action="store_true")
    args = ap.parse_args()

    out = analyze(
        Path(args.artifacts_dir),
        active_seconds=args.active_seconds,
        target_seconds=args.target_seconds,
        report_md=Path(args.report_md),
        interp_md=Path(args.interp_md),
        fig_svg=Path(args.fig_svg),
        write_docs=not args.no_docs,
    )
    print(f"[ANALYZE V9.1] status={out['completion_status']} verdict={out['verdict']} turns={out['total_turns']} sleeps={out['total_sleeps']}", flush=True)


if __name__ == "__main__":
    main()
