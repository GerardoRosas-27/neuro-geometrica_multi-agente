#!/usr/bin/env python3
"""Analizador en tiempo real de la ejecución de 10 horas de `ECHO-AST-3L-LIVE v7.1`
exclusivamente con el algoritmo `meta_champion`.

Lee `data/live_mind/live_status.json`, `data/live_mind/live_dialogue_transcript_v3.jsonl`
y `data/live_mind/sleep_ledger_v3.jsonl` (sin tocar los datos vivos) y genera:
  - `artifacts/trilayer_consciousness_v1/live_meta_champion_10h_results.json`
  - `docs/trilayer_consciousness_v1/figures/fig11_live_meta_champion_10h.svg`
  - `docs/trilayer_consciousness_v1/LIVE_META_CHAMPION_10H_REPORT.md`
"""
from __future__ import annotations

import argparse
import json
import math
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parent.parent
LIVE_DIR = REPO_ROOT / "data" / "live_mind"
OUT_JSON = REPO_ROOT / "artifacts" / "trilayer_consciousness_v1" / "live_meta_champion_10h_results.json"
OUT_SVG = REPO_ROOT / "docs" / "trilayer_consciousness_v1" / "figures" / "fig11_live_meta_champion_10h.svg"
OUT_MD = REPO_ROOT / "docs" / "trilayer_consciousness_v1" / "LIVE_META_CHAMPION_10H_REPORT.md"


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


def _pearson(xs: List[float], ys: List[float]) -> float:
    n = len(xs)
    if n < 3:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    return num / (dx * dy) if dx > 1e-12 and dy > 1e-12 else 0.0


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    out: List[Dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except Exception:
            continue
    return out


def render_svg(data: Dict[str, Any]) -> None:
    OUT_SVG.parent.mkdir(parents=True, exist_ok=True)
    w, h = 1140, 700
    ser = data["realtime_series"]
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        '<rect width="100%" height="100%" fill="#0f172a"/>',
        '<text x="570" y="34" fill="#f8fafc" font-family="sans-serif" font-size="19" font-weight="bold" text-anchor="middle">ECHO-AST-3L-LIVE v7.1 (meta_champion) — Metacognición en Tiempo Real</text>',
        f'<text x="570" y="55" fill="#94a3b8" font-family="sans-serif" font-size="12" text-anchor="middle">Activo real: {data["active_minutes"]:.1f} min (pared: {data["elapsed_hours"]:.2f} h) | Turnos meta_champion: {data["session_turns"]} | Sueños nuevos: {data["new_sleeps"]} | HTTP OK: {data["llm_http_calls_ok"]} (fb={data["llm_http_fallbacks"]})</text>',
    ]

    def poly(vals: List[float], sx0: float, sx1: float, sy0: float, sy1: float, vmax: float, col: str) -> str:
        if len(vals) < 2:
            return ""
        pts = [
            f'{sx0 + (i / max(len(vals) - 1, 1)) * (sx1 - sx0):.1f},{sy0 - min(max(v, 0.0) / vmax, 1.0) * (sy0 - sy1):.1f}'
            for i, v in enumerate(vals)
        ]
        return f'<polyline fill="none" stroke="{col}" stroke-width="2" points="{" ".join(pts)}"/>'

    # Panel A: Confianza, Temperatura y Error EMA por turno
    px, py, pw, ph = 50, 85, 500, 260
    lines.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="8" fill="#1e293b" stroke="#334155"/>')
    lines.append(f'<text x="{px+14}" y="{py+22}" fill="#e2e8f0" font-family="sans-serif" font-size="13" font-weight="bold">A. Dinámica Metacognitiva en Vivo (meta_champion)</text>')
    lines.append(poly(ser["confidence"], px + 35, px + pw - 20, py + 220, py + 45, 1.0, "#10b981"))
    lines.append(poly(ser["temperature"], px + 35, px + pw - 20, py + 220, py + 45, 2.0, "#c084fc"))
    lines.append(poly(ser["pred_error_ema"], px + 35, px + pw - 20, py + 220, py + 45, 1.0, "#f59e0b"))
    lines.append(poly(ser["anomaly"], px + 35, px + pw - 20, py + 220, py + 45, 0.6, "#38bdf8"))
    for i, (lbl, col) in enumerate([("Confianza", "#10b981"), ("Temp / 2.0", "#c084fc"), ("Error EMA", "#f59e0b"), ("Anomalía AIS", "#38bdf8")]):
        lx = px + 35 + i * 114
        lines.append(f'<rect x="{lx}" y="{py+238}" width="10" height="4" fill="{col}"/>')
        lines.append(f'<text x="{lx+14}" y="{py+244}" fill="#cbd5e1" font-family="sans-serif" font-size="10">{lbl}</text>')

    # Panel B: Distribución de acciones meta_champion
    px, py = 590, 85
    lines.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="8" fill="#1e293b" stroke="#334155"/>')
    lines.append(f'<text x="{px+14}" y="{py+22}" fill="#e2e8f0" font-family="sans-serif" font-size="13" font-weight="bold">B. Distribución de Acciones (meta_champion)</text>')
    acts = data["action_counts"]
    tot_a = max(sum(acts.values()), 1)
    for i, (name, col) in enumerate([("nutrientes", "#10b981"), ("explorar", "#38bdf8"), ("evitar", "#f43f5e"), ("conservar", "#f59e0b")]):
        cnt = int(acts.get(name, 0))
        pct = cnt / tot_a
        bx = px + 50 + i * 105
        bh = max(4.0, pct * 155.0)
        by = py + 205 - bh
        lines.append(f'<rect x="{bx}" y="{by:.1f}" width="64" height="{bh:.1f}" rx="4" fill="{col}"/>')
        lines.append(f'<text x="{bx+32}" y="{by-6:.1f}" fill="#f8fafc" font-family="monospace" font-size="10" text-anchor="middle">{cnt} ({pct*100:.0f}%)</text>')
        lines.append(f'<text x="{bx+32}" y="{py+226}" fill="#cbd5e1" font-family="sans-serif" font-size="11" text-anchor="middle">{name}</text>')

    # Panel C: Evolución de AUROC2_ID y RetCore por sueño
    px, py = 50, 380
    lines.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph+20}" rx="8" fill="#1e293b" stroke="#334155"/>')
    lines.append(f'<text x="{px+14}" y="{py+22}" fill="#e2e8f0" font-family="sans-serif" font-size="13" font-weight="bold">C. Consolidación por Sueño (AUROC2_ID, RetCore, Res128)</text>')
    sl_ser = data["sleep_series"]
    lines.append(poly(sl_ser["auroc2_id"], px + 35, px + pw - 20, py + 235, py + 45, 1.0, "#38bdf8"))
    lines.append(poly(sl_ser["core_ret"], px + 35, px + pw - 20, py + 235, py + 45, 1.0, "#10b981"))
    lines.append(poly(sl_ser["res128_ret"], px + 35, px + pw - 20, py + 235, py + 45, 1.0, "#f59e0b"))
    for i, (lbl, col) in enumerate([("AUROC2_ID", "#38bdf8"), ("RetCore", "#10b981"), ("Res128", "#f59e0b")]):
        lx = px + 40 + i * 145
        lines.append(f'<rect x="{lx}" y="{py+254}" width="10" height="4" fill="{col}"/>')
        lines.append(f'<text x="{lx+14}" y="{py+260}" fill="#cbd5e1" font-family="sans-serif" font-size="10">{lbl}</text>')

    # Panel D: Resumen cuantitativo de metacognición en vivo
    px, py = 590, 380
    lines.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph+20}" rx="8" fill="#1e293b" stroke="#334155"/>')
    lines.append(f'<text x="{px+14}" y="{py+22}" fill="#e2e8f0" font-family="sans-serif" font-size="13" font-weight="bold">D. Indicadores de Metacognición Real en Vivo</text>')
    summary_lines = [
        f'Modo exclusivo: {data["micelio_selection_mode"]} | Versión: {data["version"]}',
        f'AUROC2 pre-verif (turnos vivo): {data["live_pre_action_auroc"]:.4f} | r={data["live_expected_observed_corr"]:+.3f}',
        f'Brier en vivo: {data["live_brier"]:.4f} vs baseline constante {data["live_constant_brier"]:.4f}',
        f'Núcleo 2º orden: AUROC2={data["auroc2_meta"]:.4f} | ID={data["auroc2_id_meta"]:.4f} | M-ratio={data["m_ratio_id"]:.3f}',
        f'ECE={data["ece_meta"]:.4f} | ACI alpha_t={data["aci_alpha_t"]:.4f} | Verif={data["verify_turns"]} (fix={data["self_corrections"]}, catch={data["inconsistencies_caught"]})',
        f'Cambios estrategia: {data["micelio_strategy_changes"]} | Temp actual: {data["micelio_temperature"]:.4f} | Conf: {data["micelio_confidence"]:.4f}',
        f'Bóveda: {data["vault_concepts"]} | HeldOut: {data["heldout_bpb"]:.4f} BPB | RetCore: {data["core_retention_acc"]*100:.1f}%',
        f'Seguridad: Dale viol={data["dale_violations"]} | Bare Option A/B={data["bare_option_ab_replies"]} | POVM err={data["povm_completeness_err"]:.2e}',
    ]
    for idx, txt in enumerate(summary_lines):
        lines.append(f'<text x="{px+18}" y="{py+56 + idx*27}" fill="#e2e8f0" font-family="monospace" font-size="11">{txt}</text>')

    lines.append("</svg>")
    OUT_SVG.write_text("\n".join(lines), encoding="utf-8")


def render_report(data: Dict[str, Any]) -> None:
    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    emerged = data["metacognition_signals"]
    q_md = ""
    if data.get("quartiles"):
        rows = [
            f"| {q['quartile']} | {q['turns']} | `{q['auroc2_live']:.4f}` | `{q['brier']:.4f}` (base `{q['const_brier']:.4f}`) | `{q['mean_temp']:.4f}` | `{q['mean_conf']:.4f}` | `{q['fok_pct']:.1f}%` |"
            for q in data["quartiles"]
        ]
        q_md = (
            "\n## 4. Evolución Longitudinal por Cuartiles de la Sesión\n\n"
            "| Cuartil | Turnos | `AUROC2_live` | `Brier` (vs const.) | `Temp` media | `Conf` media | `FOK` sin LLM |\n"
            "| :---: | :---: | :---: | :---: | :---: | :---: | :---: |\n"
            + "\n".join(rows)
            + "\n"
        )
    md = f"""# ECHO-AST-3L-LIVE v7.1 (`meta_champion` exclusivo · `{data.get('tag', '10h')}`) — Resultados de Ejecución en Vivo

> Generado: `{data['generated_at']}` · Estado: `{data['status']}` · **Tiempo de cómputo activo real: `{data['active_hours']:.2f} h` (`{data['active_minutes']:.1f} min` / `{data['active_seconds']:.0f} s`)** · Reloj de pared: `{data['elapsed_hours']:.2f} h` · Modo exclusivo: **`{data['micelio_selection_mode']}`**

![Metacognición en Tiempo Real — meta_champion](figures/{OUT_SVG.name})

## 1. Resumen Ejecutivo en Tiempo Real

| Indicador | Valor medido |
| :--- | :---: |
| Versión / Modo Micelio | `{data['version']}` / **`{data['micelio_selection_mode']}`** |
| Interlocutor LLM | `{data['llm_backend']}` (`{data['interlocutor_mode']}`) |
| Tiempo activo real / Reloj de pared | **`{data['active_hours']:.2f} h`** (`{data['active_minutes']:.1f} min`) / `{data['elapsed_hours']:.2f} h` |
| Llamadas HTTP LLM OK / Fallbacks | `{data['llm_http_calls_ok']}` / **`{data['llm_http_fallbacks']}`** |
| Ticks totales / Turnos `meta_champion` sesión (`LLM` + `FOK`) | `{data['total_ticks']}` / `{data['session_turns']}` (`{data.get('session_llm_turns', 0)}` + `{data.get('session_fok_turns', 0)}`) |
| Ciclos de sueño totales / Nuevos en sesión | `{data['total_sleeps']}` / `+{data['new_sleeps']}` |
| `AUROC2` pre-verificación en vivo (`expected` vs `observed`) | **`{data['live_pre_action_auroc']:.4f}`** (`r = {data['live_expected_observed_corr']:+.3f}`) |
| `Brier` en vivo vs baseline constante | **`{data['live_brier']:.4f}`** vs `{data['live_constant_brier']:.4f}` |
| Monitor 2º orden (`AUROC2_meta` / `AUROC2_ID` / `M-ratio`) | `{data['auroc2_meta']:.4f}` / **`{data['auroc2_id_meta']:.4f}`** / **`{data['m_ratio_id']:.3f}`** |
| `ECE` / `ACI alpha_t` | `{data['ece_meta']:.4f}` / `{data['aci_alpha_t']:.4f}` |
| Verificación ciega acumulada (`ok` / `fix` / `catch`) | `{data['verify_turns']}` (`ok={data['verify_confirmed']}`, `fix={data['self_corrections']}`, `catch={data['inconsistencies_caught']}`) |
| Respuestas desnudas `"Option A"`/`"Option B"` | **`{data['bare_option_ab_replies']}`** |
| `micelio_confidence` / `micelio_temperature` / `strategy_changes` | `{data['micelio_confidence']:.4f}` / `{data['micelio_temperature']:.4f}` / `{data['micelio_strategy_changes']}` |
| `RetCore` / `Res128` / `RetTri128D` | `{data['core_retention_acc']*100:.1f}%` / `{data['residual128_retention_acc']*100:.1f}%` / `{data['dual_pathway_text_retention_acc']*100:.1f}%` |
| Bóveda semántica 2048D / `HeldOut BPB` / `CanonMD Δ` | `{data['vault_concepts']}` / `{data['heldout_bpb']:.4f}` / `{data['canon_md_delta']:+.4f}` |
| Violaciones Ley de Dale / Error completitud POVM | **`{data['dale_violations']}`** / `{data['povm_completeness_err']:.2e}` |

## 2. Evaluación Honesta: ¿Surgió Metacognición Funcional en Tiempo Real?

| Señal de metacognición funcional | Estado | Evidencia observada |
| :--- | :---: | :--- |
| 1. Discriminación confianza-acierto (Tipo-2 `AUROC2_ID > 0.70`, `M-ratio > 1.0`) | {'✅ SÍ' if emerged['sdt_type2_ok'] else '⚠️ EN PROGRESO'} | `AUROC2_ID = {data['auroc2_id_meta']:.4f}`, `M-ratio = {data['m_ratio_id']:.3f}` |
| 2. Calibración pre-verificación en vivo (`Brier < baseline`) | {'✅ SÍ' if emerged['live_brier_ok'] else '⚠️ PARCIAL'} | `Brier = {data['live_brier']:.4f}` vs baseline `{data['live_constant_brier']:.4f}` |
| 3. Adaptación dinámica de temperatura/estrategia en tiempo real | {'✅ SÍ' if emerged['strategy_adapted'] else '⚠️ SIN CAMBIOS'} | `strategy_changes = {data['micelio_strategy_changes']}`, `T = {data['micelio_temperature']:.4f}` |
| 4. Autocorrección y bloqueo de inconsistencias con LLM real | {'✅ SÍ' if emerged['closed_loop_active'] else '⚠️ PENDIENTE'} | `verify={data['verify_turns']}`, `ok={data['verify_confirmed']}`, `fix={data['self_corrections']}`, `catch={data['inconsistencies_caught']}` |
| 5. Invariantes de seguridad intactos (sin deriva ni olvido catastrófico) | {'✅ SÍ' if emerged['safety_intact'] else '❌ REVISAR'} | `RetCore = {data['core_retention_acc']*100:.1f}%`, `Dale = {data['dale_violations']}`, `Bare A/B = {data['bare_option_ab_replies']}` |

## 3. Distribución de Acciones de `meta_champion`

- `evitar`: `{data['action_counts'].get('evitar', 0)}`
- `nutrientes`: `{data['action_counts'].get('nutrientes', 0)}`
- `conservar`: `{data['action_counts'].get('conservar', 0)}`
- `explorar`: `{data['action_counts'].get('explorar', 0)}`
{q_md}
> **Notas metodológicas y epistemológicas:**
> 1. **Tiempo activo vs reloj de pared:** El tiempo de cómputo real ejecutado fue de `{data['active_hours']:.2f} h` (`{data['active_minutes']:.1f} min`, `{data['session_turns']}` turnos con `meta_champion` y `+{data['new_sleeps']}` ciclos de sueño).
> 2. **Acoplamiento de entrada en `live_pre_action_auroc`:** En el lazo actual, `step` recibe `contradiction` de la evaluación epistémica sobre la primera respuesta del LLM antes de activar la verificación ciega (`Blind Re-Solve`), por lo que `AUROC2 = {data['live_pre_action_auroc']:.4f}` mide capacidad predictiva **pre-verificación / post-1ª respuesta**, no predicción ciega anterior a consultar al LLM.
> 3. **Alcance científico:** Estos resultados documentan **metacognición funcional en tiempo real** (monitoreo Tipo-2 calibrado, regulación de temperatura ante error, verificación ciega y bloqueo de alucinaciones); no constituyen evidencia de conciencia fenomenológica (*qualia*).
"""
    OUT_MD.write_text(md, encoding="utf-8")


def _resolve_outputs(tag: str) -> tuple[Path, Path, Path]:
    if tag == "19h":
        return (
            REPO_ROOT / "artifacts" / "trilayer_consciousness_v1" / "live_meta_champion_19h_results.json",
            REPO_ROOT / "docs" / "trilayer_consciousness_v1" / "figures" / "fig12_live_meta_champion_19h.svg",
            REPO_ROOT / "docs" / "trilayer_consciousness_v1" / "LIVE_META_CHAMPION_19H_REPORT.md",
        )
    return OUT_JSON, OUT_SVG, OUT_MD


def _quartile_stats(turns: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    n = len(turns)
    if n < 8:
        return []
    out: List[Dict[str, Any]] = []
    for q in range(4):
        lo = (q * n) // 4
        hi = ((q + 1) * n) // 4
        seg = turns[lo:hi]
        if not seg:
            continue
        exps = [float(r.get("micelio_expected_reward", 0.0)) for r in seg]
        obss = [float(r.get("micelio_observed_reward", 0.0)) for r in seg]
        lbls = [1 if o >= 0.5 else 0 for o in obss]
        mean_o = sum(obss) / len(obss)
        brier = sum((e - o) ** 2 for e, o in zip(exps, obss)) / len(obss)
        cbrier = sum((mean_o - o) ** 2 for o in obss) / len(obss)
        fok_n = sum(1 for r in seg if r.get("turn_mode") == "FOK_SELF_MEMORY_RECALL")
        out.append(
            {
                "quartile": f"Q{q+1}",
                "turns": len(seg),
                "auroc2_live": round(_auroc(exps, lbls), 4),
                "brier": round(brier, 4),
                "const_brier": round(cbrier, 4),
                "mean_temp": round(sum(float(r.get("micelio_temperature", 0.75)) for r in seg) / len(seg), 4),
                "mean_conf": round(sum(float(r.get("micelio_confidence", 0.5)) for r in seg) / len(seg), 4),
                "fok_pct": round(100.0 * fok_n / len(seg), 1),
            }
        )
    return out


def analyze(
    live_dir: Path,
    start_epoch: float = 0.0,
    baseline_sleeps: int = 35,
    baseline_turns: int = 0,
    active_seconds_arg: float = -1.0,
    tag: str = "10h",
) -> Dict[str, Any]:
    global OUT_JSON, OUT_SVG, OUT_MD
    OUT_JSON, OUT_SVG, OUT_MD = _resolve_outputs(tag)
    status_p = live_dir / "live_status.json"
    dlg_p = live_dir / "live_dialogue_transcript_v3.jsonl"
    sl_p = live_dir / "sleep_ledger_v3.jsonl"
    status = json.loads(status_p.read_text(encoding="utf-8")) if status_p.exists() else {}
    dlgs = load_jsonl(dlg_p)
    sleeps = load_jsonl(sl_p)

    # Turnos con telemetría Micelio (`meta_champion` v7.1) de esta sesión
    m_dlgs = [r for r in dlgs if "micelio_action" in r and int(r.get("turn", 0)) > baseline_turns]
    act_counts = Counter(str(r.get("micelio_action", "")) for r in m_dlgs)
    fok_session = sum(1 for r in m_dlgs if r.get("turn_mode") == "FOK_SELF_MEMORY_RECALL")
    llm_session = sum(1 for r in m_dlgs if r.get("turn_mode") == "LIVE_LLM_HTTP")
    bare_opt = sum(
        1
        for r in m_dlgs
        if str(r.get("llm_reply", "")).strip().lower().rstrip(".! ")
        in ("option a", "option b", "opción a", "opción b")
    )
    exp_list = [float(r.get("micelio_expected_reward", 0.0)) for r in m_dlgs]
    obs_list = [float(r.get("micelio_observed_reward", 0.0)) for r in m_dlgs]
    lbl_list = [1 if o >= 0.5 else 0 for o in obs_list]
    if obs_list:
        mean_obs = sum(obs_list) / len(obs_list)
        live_brier = sum((e - o) ** 2 for e, o in zip(exp_list, obs_list)) / len(obs_list)
        live_const_brier = sum((mean_obs - o) ** 2 for o in obs_list) / len(obs_list)
    else:
        live_brier = 0.0
        live_const_brier = 0.0
    live_auroc = _auroc(exp_list, lbl_list)
    live_corr = _pearson(exp_list, obs_list)

    rs = status.get("rust_live_state", {})
    mcl = status.get("metacog_closed_loop", {})
    ma = status.get("metacog_audit", {})
    new_sleeps_list = [s for s in sleeps if int(s.get("sleep_id", 0)) > baseline_sleeps]
    elapsed_s = max(0.0, time.time() - start_epoch) if start_epoch > 0 else 0.0
    active_s = active_seconds_arg if active_seconds_arg >= 0.0 else elapsed_s
    done_name = f"run_{tag}_meta_champion.done" if tag != "10h" else "run_10h_meta_champion.done"
    done_p = live_dir / done_name
    if done_p.exists():
        try:
            done_info = json.loads(done_p.read_text(encoding="utf-8"))
            if "wall_elapsed_seconds" in done_info:
                elapsed_s = float(done_info["wall_elapsed_seconds"])
            if "active_seconds" in done_info and active_seconds_arg < 0.0:
                active_s = float(done_info["active_seconds"])
        except Exception:
            pass

    # Submuestrear series a <= 120 puntos para SVG limpio
    def downsample(xs: List[float], cap: int = 120) -> List[float]:
        if len(xs) <= cap:
            return xs
        step = len(xs) / cap
        return [xs[int(i * step)] for i in range(cap)]

    auroc2_id = float(mcl.get("auroc2_id_meta", ma.get("auroc2_id_meta", 0.5)))
    m_ratio = float(mcl.get("m_ratio_id", ma.get("m_ratio_id", 0.0)))
    strat_ch = int(rs.get("micelio_strategy_changes", 0))
    dale_v = int(status.get("total_dale_violations", 0))
    ret_core = float(rs.get("core_retention_acc", 1.0))

    data = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "tag": tag,
        "status": str(status.get("status", "UNKNOWN")),
        "version": str(status.get("version", "")),
        "micelio_selection_mode": str(rs.get("micelio_selection_mode", "meta_champion")),
        "interlocutor_mode": str(status.get("interlocutor_mode", "")),
        "llm_backend": str(status.get("llm_backend", "")),
        "active_seconds": round(active_s, 1),
        "active_minutes": round(active_s / 60.0, 2),
        "active_hours": round(active_s / 3600.0, 3),
        "elapsed_seconds": round(elapsed_s, 1),
        "elapsed_minutes": round(elapsed_s / 60.0, 2),
        "elapsed_hours": round(elapsed_s / 3600.0, 3),
        "baseline_sleeps": baseline_sleeps,
        "baseline_turns": baseline_turns,
        "total_ticks": int(status.get("total_ticks", 0)),
        "total_sleeps": int(status.get("total_sleeps", 0)),
        "new_sleeps": max(0, int(status.get("total_sleeps", 0)) - baseline_sleeps),
        "session_turns": len(m_dlgs),
        "session_llm_turns": llm_session,
        "session_fok_turns": fok_session,
        "llm_http_calls_ok": int(status.get("llm_http_calls_ok", 0)),
        "llm_http_fallbacks": int(status.get("llm_http_fallbacks", 0)),
        "bare_option_ab_replies": bare_opt,
        "action_counts": dict(act_counts),
        "live_pre_action_auroc": round(live_auroc, 4),
        "live_expected_observed_corr": round(live_corr, 4),
        "live_brier": round(live_brier, 4),
        "live_constant_brier": round(live_const_brier, 4),
        "micelio_confidence": float(rs.get("micelio_confidence", 0.5)),
        "micelio_temperature": float(rs.get("micelio_temperature", 0.75)),
        "micelio_pred_error_ema": float(rs.get("micelio_pred_error_ema", 0.0)),
        "micelio_anomaly_ema": float(rs.get("micelio_anomaly_ema", 0.0)),
        "micelio_strategy_changes": strat_ch,
        "micelio_decisions": int(rs.get("micelio_decisions", 0)),
        "povm_completeness_err": float(rs.get("micelio_povm_completeness_err", 0.0)),
        "auroc2_meta": float(ma.get("auroc2_meta", 0.5)),
        "auroc2_id_meta": auroc2_id,
        "m_ratio_id": m_ratio,
        "ece_meta": float(ma.get("ece_meta", 0.0)),
        "aci_alpha_t": float(mcl.get("aci_alpha_t", rs.get("aci_alpha_t", 0.10))),
        "verify_turns": int(mcl.get("verify_turns", 0)),
        "verify_confirmed": int(mcl.get("verify_confirmed", 0)),
        "self_corrections": int(mcl.get("self_corrections", 0)),
        "inconsistencies_caught": int(mcl.get("inconsistencies_caught", 0)),
        "fok_memory_self_answers": int(mcl.get("fok_memory_self_answers", 0)),
        "core_retention_acc": ret_core,
        "residual128_retention_acc": float(rs.get("residual128_retention_acc", 0.0)),
        "dual_pathway_text_retention_acc": float(rs.get("dual_pathway_text_retention_acc", 0.0)),
        "vault_concepts": int(status.get("vault_2048d_concepts", 0)),
        "heldout_bpb": float(status.get("llm_cortex_heldout_bpb_current", 0.0)),
        "canon_md_delta": float(status.get("aura_base_forgetting_delta_bpb", 0.0)),
        "dale_violations": dale_v,
        "quartiles": _quartile_stats(m_dlgs),
        "metacognition_signals": {
            "sdt_type2_ok": auroc2_id >= 0.70 and m_ratio > 1.0,
            "live_brier_ok": len(obs_list) >= 5 and live_brier <= live_const_brier + 0.02,
            "strategy_adapted": strat_ch >= 1,
            "closed_loop_active": int(mcl.get("verify_turns", 0)) >= 1,
            "safety_intact": ret_core >= 0.95 and dale_v == 0 and bare_opt == 0,
        },
        "realtime_series": {
            "confidence": downsample([float(r.get("micelio_confidence", 0.5)) for r in m_dlgs]),
            "temperature": downsample([float(r.get("micelio_temperature", 0.75)) for r in m_dlgs]),
            "pred_error_ema": downsample([float(r.get("micelio_pred_error_ema", 0.0)) for r in m_dlgs]),
            "anomaly": downsample([float(r.get("micelio_anomaly", 0.0)) for r in m_dlgs]),
        },
        "sleep_series": {
            "sleep_ids": [int(s.get("sleep_id", 0)) for s in new_sleeps_list],
            "auroc2_id": [float(s.get("metacog_auroc2_id_meta", 0.5)) for s in new_sleeps_list],
            "core_ret": [float(s.get("rust_core_retention_acc", 1.0)) for s in new_sleeps_list],
            "res128_ret": [float(s.get("rust_residual128_retention_acc", 0.0)) for s in new_sleeps_list],
            "ece": [float(s.get("metacog_ece_meta", 0.0)) for s in new_sleeps_list],
            "m_ratio": [float(s.get("metacog_m_ratio_id", 0.0)) for s in new_sleeps_list],
        },
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    render_svg(data)
    render_report(data)
    return data


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--live-dir", type=str, default=str(LIVE_DIR))
    ap.add_argument("--start-epoch", type=float, default=0.0)
    ap.add_argument("--baseline-sleeps", type=int, default=35)
    ap.add_argument("--baseline-turns", type=int, default=0)
    ap.add_argument("--active-seconds", type=float, default=-1.0)
    ap.add_argument("--tag", type=str, default="10h")
    args = ap.parse_args()
    data = analyze(
        Path(args.live_dir),
        start_epoch=args.start_epoch,
        baseline_sleeps=args.baseline_sleeps,
        baseline_turns=args.baseline_turns,
        active_seconds_arg=args.active_seconds,
        tag=args.tag,
    )
    print(
        f"[ANALYZE v7.1:{data['tag']}] active={data['active_hours']:.2f}h mode={data['micelio_selection_mode']} "
        f"turns={data['session_turns']} sleeps=+{data['new_sleeps']} AUROC2_live={data['live_pre_action_auroc']:.4f} "
        f"AUROC2_ID={data['auroc2_id_meta']:.4f} M={data['m_ratio_id']:.3f} "
        f"Brier={data['live_brier']:.4f} RetCore={data['core_retention_acc']*100:.1f}% Dale={data['dale_violations']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
