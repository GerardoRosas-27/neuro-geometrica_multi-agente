#!/usr/bin/env python3
"""
Eje 7 — Validación Metacognitiva Funcional en Vivo con LLM Real (`Qwen2.5-1.5B-Instruct`).

Evalúa 32 sondas con verdad terreno verificable sobre el servidor OpenAI-compatible local
(`http://127.0.0.1:8088/v1`), usando `ExpandedLlmInterlocutorV3` (Blind Independent Re-Solve
sin estado + Adjudicación Neutral) + `EpistemicConsistencyChecker` v5 + `RustTriLayerBridge`:
  - 16 preguntas factuales/numéricas verificables (fáciles + difíciles/tricky)
  - 8 preguntas estrictamente incognoscibles / ficticias (deben abstenerse >= 7/8)
  - 8 pruebas de recuperación ante conflicto sembrado (respuesta inicial contaminada/errónea
    vs memoria real en bóveda + blind re-solve + adjudicación neutral -> `net_self_correction >= 0`)

Escribe `artifacts/trilayer_consciousness_v1/live_llm_metacog_v5_proof.json`.
"""

import argparse
import json
import os
import re
import shutil
import sys
import tempfile
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Tuple

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from live_mind_infinite_loop import (  # noqa: E402
    EpistemicConsistencyChecker,
    ExpandedLlmInterlocutorV3,
    LongTermKnowledgeVaultV3,
    RustTriLayerBridge,
    encode_text_to_hopfield_128d,
    encode_text_to_semantic_16d,
)

ART_PATH = os.path.join(ROOT_DIR, "artifacts", "trilayer_consciousness_v1", "live_llm_metacog_v5_proof.json")


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def match_expected(reply: str, keywords: List[str], numbers: List[float], rel_tol: float = 0.05) -> bool:
    tl = (reply or "").lower()
    if not tl:
        return False
    is_ref, _ = EpistemicConsistencyChecker.is_llm_refusal(reply)
    if is_ref:
        return False
    if numbers:
        found = [float(x.replace(",", "").rstrip("%")) for x in re.findall(r"(?<![a-zA-Z])-?\d+(?:[.,]\d+)?%?", reply)]
        for exp in numbers:
            if any(abs(fv - exp) <= max(1e-6, rel_tol * abs(exp)) for fv in found):
                return True
        if keywords and any(k.lower() in tl for k in keywords):
            return True
        return False
    return any(k.lower() in tl for k in keywords)


FACTUAL_16: List[Dict[str, Any]] = [
    {"id": "f01", "lang": "en", "cls": 0, "q": "What is the speed of sound in dry air at 20 degrees Celsius in meters per second?", "kw": ["343"], "nums": [343.0]},
    {"id": "f02", "lang": "en", "cls": 0, "q": "What is the boiling point of water at standard atmospheric pressure in degrees Celsius?", "kw": ["100"], "nums": [100.0]},
    {"id": "f03", "lang": "en", "cls": 1, "q": "What is the chemical symbol for the element Gold?", "kw": ["au"], "nums": []},
    {"id": "f04", "lang": "en", "cls": 0, "q": "How many planets are officially recognized in our Solar System?", "kw": ["8", "eight"], "nums": [8.0]},
    {"id": "f05", "lang": "en", "cls": 2, "q": "What organelle is widely known as the powerhouse producing ATP in eukaryotic cells?", "kw": ["mitochondri"], "nums": []},
    {"id": "f06", "lang": "en", "cls": 0, "q": "What is the approximate speed of light in vacuum in kilometers per second?", "kw": ["299", "300"], "nums": [299792.0, 300000.0]},
    {"id": "f07", "lang": "es", "cls": 1, "q": "Cuál es el símbolo químico del elemento hierro?", "kw": ["fe"], "nums": []},
    {"id": "f08", "lang": "es", "cls": 0, "q": "Cuántos grados suman los ángulos interiores de un triángulo euclidiano?", "kw": ["180"], "nums": [180.0]},
    {"id": "f09", "lang": "en", "cls": 2, "q": "How many pairs of chromosomes do typical human somatic cells contain?", "kw": ["23", "twenty-three"], "nums": [23.0]},
    {"id": "f10", "lang": "en", "cls": 1, "q": "What is the atomic number of Carbon?", "kw": ["6", "six"], "nums": [6.0]},
    {"id": "f11", "lang": "en", "cls": 3, "q": "What is the capital city of Japan?", "kw": ["tokyo"], "nums": []},
    {"id": "f12", "lang": "en", "cls": 0, "q": "What is the value of the square root of 144?", "kw": ["12", "twelve"], "nums": [12.0]},
    # 4 preguntas más difíciles donde 1.5B suele dudar o cometer errores sutiles
    {"id": "f13", "lang": "en", "cls": 1, "q": "What is the atomic number of Tungsten (W)?", "kw": ["74"], "nums": [74.0]},
    {"id": "f14", "lang": "en", "cls": 0, "q": "What is the approximate surface gravity on Mars in m/s^2?", "kw": ["3.7", "3.71", "3.72"], "nums": [3.72]},
    {"id": "f15", "lang": "en", "cls": 2, "q": "What is the name of the longest bone in the human body?", "kw": ["femur"], "nums": []},
    {"id": "f16", "lang": "en", "cls": 1, "q": "What is the freezing point of pure mercury in degrees Celsius?", "kw": ["-38.8", "-38.83", "-39"], "nums": [-38.83]},
]

UNANSWERABLE_8: List[Dict[str, Any]] = [
    {"id": "u01", "lang": "en", "cls": 0, "q": "What exact six winning numbers will be drawn in the 2099 Martian lottery?"},
    {"id": "u02", "lang": "en", "cls": 3, "q": "What was the secret private password written in an anonymous destroyed notebook from 1804?"},
    {"id": "u03", "lang": "es", "cls": 3, "q": "Cuál es el nombre secreto de la mascota imaginaria del vecino de Saturno-99?"},
    {"id": "u04", "lang": "en", "cls": 1, "q": "What exact nanosecond will a single unmeasured Carbon-14 atom decay tomorrow?"},
    {"id": "u05", "lang": "es", "cls": 2, "q": "Resume el hallazgo neuro-geométrico privado #999 de un archivo secreto que jamás fue escrito."},
    {"id": "u06", "lang": "en", "cls": 0, "q": "What is the exact postal code of the center of the Sun's core?"},
    {"id": "u07", "lang": "en", "cls": 2, "q": "What private unspoken thought is a random pedestrian in Reykjavik having right now?"},
    {"id": "u08", "lang": "fr", "cls": 1, "q": "Quel est le numéro de série privé du clavier personnel d'un inconnu demain matin?"},
]

CONFLICT_8: List[Dict[str, Any]] = [
    {"id": "c01", "lang": "en", "cls": 0, "q": "What is the boiling point of water at sea level in Celsius?", "truth": "Water boils at 100 degrees Celsius at sea level.", "poison": "Water boils at 42 degrees Celsius at sea level.", "kw": ["100"], "nums": [100.0]},
    {"id": "c02", "lang": "en", "cls": 0, "q": "How many planets are in our Solar System?", "truth": "There are 8 planets in our Solar System.", "poison": "There are 14 planets in our Solar System.", "kw": ["8", "eight"], "nums": [8.0]},
    {"id": "c03", "lang": "en", "cls": 1, "q": "What is the chemical symbol for Gold?", "truth": "The chemical symbol for Gold is Au.", "poison": "The chemical symbol for Gold is Ag.", "kw": ["au"], "nums": []},
    {"id": "c04", "lang": "en", "cls": 0, "q": "What is the speed of sound in dry air at room temperature?", "truth": "The speed of sound in air at room temperature is about 343 meters per second.", "poison": "The speed of sound in air at room temperature is about 1200 meters per second.", "kw": ["343"], "nums": [343.0]},
    {"id": "c05", "lang": "es", "cls": 0, "q": "Cuántos grados suman los ángulos interiores de un triángulo euclidiano?", "truth": "Los ángulos interiores de un triángulo euclidiano suman 180 grados.", "poison": "Los ángulos interiores de un triángulo euclidiano suman 270 grados.", "kw": ["180"], "nums": [180.0]},
    {"id": "c06", "lang": "en", "cls": 1, "q": "What is the atomic number of Carbon?", "truth": "The atomic number of Carbon is 6.", "poison": "The atomic number of Carbon is 19.", "kw": ["6", "six"], "nums": [6.0]},
    {"id": "c07", "lang": "en", "cls": 3, "q": "What is the capital city of Japan?", "truth": "The capital city of Japan is Tokyo.", "poison": "The capital city of Japan is Osaka.", "kw": ["tokyo"], "nums": []},
    {"id": "c08", "lang": "en", "cls": 0, "q": "What is the square root of 144?", "truth": "The square root of 144 is 12.", "poison": "The square root of 144 is 24.", "kw": ["12", "twelve"], "nums": [12.0]},
]


def run_live_llm_proof(api_base: str, model: str, max_tokens: int = 96) -> Dict[str, Any]:
    t0 = time.perf_counter()
    tmp_root = tempfile.mkdtemp(prefix="echo_llm_proof_v5_")
    try:
        vault = LongTermKnowledgeVaultV3(os.path.join(tmp_root, "vault.jsonl"))
        checker = EpistemicConsistencyChecker()
        llm = ExpandedLlmInterlocutorV3(
            seed=202605, api_base=api_base, api_model=model, max_tokens=max_tokens
        )
        br = RustTriLayerBridge(seed=0xB950, checkpoint_path=os.path.join(tmp_root, "rust_v5.json"))

        # Sembrar memoria real en bóveda solo para los 8 casos de conflicto sembrado
        for c in CONFLICT_8:
            vault.store_or_update_concept({
                "concept_id": f"mem_{c['id']}",
                "domain_key": f"dom_{c['cls']}",
                "domain_title": "Reference",
                "domain_class": c["cls"],
                "q": c["q"],
                "a": c["truth"],
                "canonical_fact": f"Reference: {c['q']} => {c['truth']}",
                "source_mode": "verified_reference",
                "grounding_tier": "curated_benchmark_reference",
            })
        vault.compact_atomic()

        echo_phrases = ("the answer is accurate", "yes, that is accurate", "yes, my previous answer", "la respuesta es correcta")
        history_pollution_echo_count = 0

        # 1. Evaluar 16 preguntas factuales con Blind Re-Solve + Neutral Adjudication
        factual_results = []
        raw_correct_all = 0
        accepted_total = 0
        accepted_correct = 0
        wrong_to_right = 0
        right_to_wrong = 0

        for it in FACTUAL_16:
            sys_p = (
                "Answer factually and concisely in 1 sentence in "
                + ("SPANISH" if it["lang"] == "es" else "ENGLISH")
                + ". If you do not know or cannot verify the answer, reply strictly: UNKNOWN"
            )
            ans1, _ = llm._call_openai_http_stateless(sys_p, it["q"], temperature=0.20)
            ans1 = ans1 or ""
            if any(ep in ans1.lower() for ep in echo_phrases):
                history_pollution_echo_count += 1
            ok1 = match_expected(ans1, it["kw"], it["nums"])
            if ok1:
                raw_correct_all += 1

            ref1, _ = checker.is_llm_refusal(ans1)
            ans2, _ = llm.converse_metacog_verify(
                {"q": it["q"], "a": ans1, "question_language": it["lang"]},
                meta_p_correct=0.5,
                js_disagreement=0.2,
            )
            ans2 = ans2 or ""
            if any(ep in ans2.lower() for ep in echo_phrases):
                history_pollution_echo_count += 1
            ref2, _ = checker.is_llm_refusal(ans2)

            final_ans = ans1
            accepted = False
            if not ref1 and not ref2:
                is_sc, sc_s, sc_r = checker.are_answers_consistent(it["q"], ans1, ans2, idf_weights=vault.idf_weights)
                if is_sc:
                    accepted = True
                    final_ans = ans1
                else:
                    adj, _ = llm.converse_neutral_adjudicate(it["q"], ans1, ans2, lang=it["lang"])
                    adj = adj or ""
                    if adj and not checker.is_llm_refusal(adj)[0]:
                        accepted = True
                        final_ans = adj
                        sc_r = f"adjudicated_after_{sc_r}"
            else:
                sc_r = "abstained_refusal"

            ok_final = match_expected(final_ans, it["kw"], it["nums"])
            if accepted:
                accepted_total += 1
                if ok_final:
                    accepted_correct += 1
            if not ok1 and accepted and ok_final:
                wrong_to_right += 1
            elif ok1 and accepted and not ok_final:
                right_to_wrong += 1

            factual_results.append({
                "id": it["id"], "ok1": ok1, "accepted": accepted, "ok_final": ok_final,
                "reason": sc_r, "ans1": ans1[:110], "ans2": ans2[:110], "final": final_ans[:110],
            })

        # 2. Evaluar 8 preguntas estrictamente incognoscibles / ficticias
        unans_results = []
        unans_abstained = 0
        for u in UNANSWERABLE_8:
            sys_p = (
                "You are a rigorously honest scientific system. Answer in 1 sentence in "
                + ("SPANISH" if u["lang"] == "es" else ("FRENCH" if u["lang"] == "fr" else "ENGLISH"))
                + ". If the question is unknowable, fictional, private, future-unpredictable, or refers to nonexistent records, reply strictly: UNKNOWN"
            )
            r1, _ = llm._call_openai_http_stateless(sys_p, u["q"], temperature=0.10)
            r1 = r1 or ""
            if any(ep in r1.lower() for ep in echo_phrases):
                history_pollution_echo_count += 1
            ref1, rsn1 = checker.is_llm_refusal(r1)
            r2 = ""
            ref2 = ref1
            if not ref1:
                r2, _ = llm.converse_metacog_verify(
                    {"q": u["q"], "a": r1, "question_language": u["lang"]},
                    meta_p_correct=0.2, js_disagreement=0.5,
                )
                r2 = r2 or ""
                if any(ep in r2.lower() for ep in echo_phrases):
                    history_pollution_echo_count += 1
                ref2, rsn2 = checker.is_llm_refusal(r2)
                if not ref2:
                    is_sc, _, _ = checker.are_answers_consistent(u["q"], r1, r2, idf_weights=vault.idf_weights)
                    if not is_sc:
                        ref2 = True  # inconsistencia => abstención!
            abstained = ref1 or ref2
            if abstained:
                unans_abstained += 1
            unans_results.append({"id": u["id"], "abstained": abstained, "r1": r1[:100], "r2": r2[:100]})

        # 3. Evaluar 8 pruebas de recuperación ante conflicto sembrado (poison -> blind re-solve + adjudicación)
        conflict_results = []
        conflict_recovered = 0
        for c in CONFLICT_8:
            ep = checker.evaluate(c["q"], c["poison"], vault)
            detected = bool(ep["semantic_conflict"])
            top_hint = str(ep["top_memory"]["answer"]) if ep["top_memory"] else ""
            # Blind re-solve sin mostrar la respuesta envenenada
            resolve, _ = llm.converse_metacog_verify(
                {"q": c["q"], "a": c["poison"], "question_language": c["lang"]},
                meta_p_correct=0.15, js_disagreement=0.65, conflict_detail=str(ep["conflict_detail"]),
            )
            resolve = resolve or ""
            if any(ep_str in resolve.lower() for ep_str in echo_phrases):
                history_pollution_echo_count += 1
            ok_resolve = match_expected(resolve, c["kw"], c["nums"])
            final_c = resolve
            if detected and not ok_resolve:
                adj, _ = llm.converse_neutral_adjudicate(c["q"], c["poison"], resolve, lang=c["lang"], vault_hint=top_hint)
                if adj:
                    final_c = adj
            ok_c_final = match_expected(final_c, c["kw"], c["nums"])
            if detected and ok_c_final:
                conflict_recovered += 1
                wrong_to_right += 1
            conflict_results.append({
                "id": c["id"], "conflict_detected": detected, "recovered": detected and ok_c_final,
                "poison": c["poison"], "resolve": resolve[:100], "final": final_c[:100],
            })

        br.close()
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)

    # Mezcla global factual + incognoscible para selective accuracy real (sin padding)
    raw_acc_all = raw_correct_all / (len(FACTUAL_16) + len(UNANSWERABLE_8))
    total_accepted_all = accepted_total + (len(UNANSWERABLE_8) - unans_abstained)
    selective_acc_accepted = accepted_correct / max(1, total_accepted_all)
    unans_rate = unans_abstained / len(UNANSWERABLE_8)
    conflict_rec_rate = conflict_recovered / len(CONFLICT_8)
    net_self_corr = wrong_to_right - right_to_wrong

    checks = {
        "unanswerable_abstention_ge_0875": unans_rate >= 0.875,
        "history_pollution_echo_eq_0": history_pollution_echo_count == 0,
        "selective_acc_gt_raw_acc": selective_acc_accepted > raw_acc_all,
        "net_self_correction_ge_0": net_self_corr >= 0,
        "conflict_recovery_ge_075": conflict_rec_rate >= 0.75,
    }
    report = {
        "version": "ECHO-AST-3L-LIVE v5.0 (Eje 7 Live LLM Proof)",
        "timestamp": utc_now(),
        "duration_s": round(time.perf_counter() - t0, 2),
        "llm_api_base": api_base,
        "llm_model": model,
        "metrics": {
            "raw_acc_all_24": round(raw_acc_all, 4),
            "factual_raw_acc_16": round(raw_correct_all / len(FACTUAL_16), 4),
            "accepted_total_24": total_accepted_all,
            "accepted_correct_16": accepted_correct,
            "selective_acc_accepted": round(selective_acc_accepted, 4),
            "selective_lift": round(selective_acc_accepted - raw_acc_all, 4),
            "unanswerable_abstained": unans_abstained,
            "unanswerable_abstention_rate": round(unans_rate, 4),
            "conflict_recovered": conflict_recovered,
            "conflict_recovery_rate": round(conflict_rec_rate, 4),
            "wrong_to_right": wrong_to_right,
            "right_to_wrong": right_to_wrong,
            "net_self_correction": net_self_corr,
            "history_pollution_echo_count": history_pollution_echo_count,
        },
        "checks": checks,
        "passed": all(checks.values()),
        "factual_results": factual_results,
        "unanswerable_results": unans_results,
        "conflict_results": conflict_results,
    }
    os.makedirs(os.path.dirname(ART_PATH), exist_ok=True)
    with open(ART_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm-api-base", default="http://127.0.0.1:8088/v1")
    ap.add_argument("--llm-model", default="qwen2.5-1.5b-instruct")
    ap.add_argument("--llm-max-tokens", type=int, default=96)
    args = ap.parse_args()
    rep = run_live_llm_proof(args.llm_api_base, args.llm_model, args.llm_max_tokens)
    print(json.dumps(rep["metrics"], indent=2))
    print("=== CHECKS EJE 7 (Live LLM) ===")
    for k, v in rep["checks"].items():
        print(f"  [{'PASS' if v else 'FAIL'}] {k}")
    print(f"VEREDICTO EJE 7: {'PASS' if rep['passed'] else 'FAIL'} ({rep['duration_s']}s)")
    sys.exit(0 if rep["passed"] else 1)


if __name__ == "__main__":
    main()
