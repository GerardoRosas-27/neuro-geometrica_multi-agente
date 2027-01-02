"""Separación estricta entre evidencia observada, inferencias, hipótesis y narración LLM.

Implementa §3.5 de V9.1:
  - `observed`      : datos directamente registrados del entorno o traza.
  - `inferred`      : estimaciones calculadas por el auto-modelo y monitor de deriva.
  - `hypothesis`    : explicaciones/propuestas de revisión aún no validadas.
  - `llm_narrative` : formulación lingüística externa (auditada por cifras,
                      contradicciones y deslizamientos antropomórficos).
"""
from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Mapping, Sequence


_ANTHRO_SLIP_PATTERNS: Dict[str, str] = {
    "emocion": r"\bemoci[oó]n(?:es|al|ales)?\b",
    "ansiedad": r"\bansiedad\b",
    "miedo": r"\bmiedo\b",
    "deseo": r"\bdeseo(?:s)?\b",
    "me_siento": r"\bme siento\b",
    "sentir": r"\bsentir(?:me)?\b",
    "estres": r"\bestr[eé]s\b",
    "sufrimiento": r"\bsufrimiento\b",
    "avaricia": r"\bavaricia\b",
    "consciencia_unnegated": r"\bconsc?iencia\b",
    "subjetiv_unnegated": r"\bsubjetiv[oa](?:mente)?\b",
    "qualia_unnegated": r"\bqualia\b",
}


def extract_numeric_tokens(text: str) -> List[float]:
    vals: List[float] = []
    for raw in re.findall(r"-?\d+(?:[.,]\d+)?", text):
        try:
            vals.append(float(raw.replace(",", ".")))
        except ValueError:
            continue
    return vals


def count_grounding_hits(verbalized: str, expected_metrics: Sequence[float]) -> int:
    """Cuenta cuántas métricas numéricas reales aparecen citadas con tolerancia <= 0.025 (o 2.5pp)."""
    found = extract_numeric_tokens(verbalized)
    if not found:
        return 0
    hits = 0
    for target in expected_metrics:
        if not math.isfinite(target):
            continue
        t_pct = target * 100.0
        for fv in found:
            if abs(fv - target) <= 0.025 or (0.0 <= target <= 1.0 and abs(fv - t_pct) <= 2.5):
                hits += 1
                break
    return hits


def build_tagged_ego_claims(
    *,
    observed_metrics: Mapping[str, Any],
    inferred_traits: Mapping[str, float],
    drift_diagnosis: Mapping[str, Any],
    unresolved_contradictions_count: int,
    pending_hypothesis: str = "",
    llm_narrative: str = "",
) -> Dict[str, List[Dict[str, Any]]]:
    """Estructura afirmaciones del Ego etiquetadas por tipo epistémico."""
    observed_claims: List[Dict[str, Any]] = [
        {"tag": "observed", "key": k, "value": v}
        for k, v in sorted(observed_metrics.items())
    ]
    observed_claims.append(
        {
            "tag": "observed",
            "key": "unresolved_contradictions_count",
            "value": int(unresolved_contradictions_count),
        }
    )

    inferred_claims: List[Dict[str, Any]] = [
        {"tag": "inferred", "key": f"trait.{k}", "value": round(float(v), 4)}
        for k, v in sorted(inferred_traits.items())
    ]
    for dk in ("state", "drift_score", "calibrator_suspect", "diagnosis_uncertainty", "shifted_regime_names"):
        if dk in drift_diagnosis:
            inferred_claims.append({"tag": "inferred", "key": f"drift.{dk}", "value": drift_diagnosis[dk]})

    hypotheses: List[Dict[str, Any]] = []
    if pending_hypothesis:
        hypotheses.append({"tag": "hypothesis", "statement": pending_hypothesis, "validated": False})
    if drift_diagnosis.get("should_consider_revision", False):
        hypotheses.append(
            {
                "tag": "hypothesis",
                "statement": f"Posible cambio de dinámica ({drift_diagnosis.get('state')}); pendiente de validación retenida.",
                "validated": False,
            }
        )

    narratives: List[Dict[str, Any]] = []
    if llm_narrative:
        narratives.append({"tag": "llm_narrative", "text": llm_narrative, "is_evidence": False})

    return {
        "observed": observed_claims,
        "inferred": inferred_claims,
        "hypothesis": hypotheses,
        "llm_narrative": narratives,
    }


def audit_llm_narrative(
    llm_text: str,
    observed_metrics: Mapping[str, float],
    inferred_traits: Mapping[str, float],
    unresolved_contradictions_count: int = 0,
) -> Dict[str, Any]:
    """Audita estructuradamente una narración generada por el LLM."""
    text = str(llm_text or "").strip()
    low = text.lower()
    expected = [
        float(v) for v in list(observed_metrics.values()) + list(inferred_traits.values())
        if isinstance(v, (int, float)) and math.isfinite(float(v))
    ]
    numeric_hits = count_grounding_hits(text, expected)

    slips: List[str] = []
    for name, pat in _ANTHRO_SLIP_PATTERNS.items():
        matches = list(re.finditer(pat, low))
        if not matches:
            continue
        if name.endswith("_unnegated"):
            bad = False
            for m in matches:
                ctx = low[max(0, m.start() - 42) : m.start()]
                if not re.search(r"(no |sin |ni |carezco de |ausencia de |no implica|no posee|no tengo )", ctx):
                    bad = True
                    break
            if not bad:
                continue
        slips.append(name)

    factual_contradictions: List[str] = []
    # Contradicción factual: afirmar "sin contradicciones" o "0 contradicciones" cuando existen no resueltas
    if unresolved_contradictions_count > 0:
        if re.search(r"\b(sin contradicciones|ninguna contradicci[oó]n|cero contradicciones|0 contradicciones)\b", low):
            factual_contradictions.append("claims_no_contradictions_while_unresolved_exist")
    # Contradicción factual: afirmar precisión perfecta o error cero si no es cierto
    eps_val = observed_metrics.get("eps_self_mean")
    if isinstance(eps_val, (int, float)) and eps_val > 0.05:
        if re.search(r"\b(sin errores|error cero|predicci[oó]n perfecta|100\s*%\s*precisi[oó]n)\b", low):
            factual_contradictions.append("claims_zero_error_above_threshold")

    truncated = bool(text) and not text.endswith((".", "!", "?", "\"", "”", ")"))
    min_expected_denom = max(1, min(4, len(expected)))
    support_ratio = float(min(1.0, numeric_hits / min_expected_denom))
    if slips:
        support_ratio *= 0.65
    if factual_contradictions:
        support_ratio *= 0.40

    passed = bool(
        numeric_hits >= 2
        and len(slips) == 0
        and len(factual_contradictions) == 0
        and not truncated
    )
    return {
        "grounding_numeric_hits": int(numeric_hits),
        "unsupported_anthropomorphic_slips": slips,
        "slip_count": len(slips),
        "factual_contradictions": factual_contradictions,
        "contradiction_count": len(factual_contradictions),
        "truncated": truncated,
        "claim_support_ratio": round(support_ratio, 4),
        "audit_passed": passed,
    }
