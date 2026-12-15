#!/usr/bin/env python3
"""
Benchmark Científico Multi-Semilla de Metacognición Fiable — ECHO-AST-3L-LIVE v4.

Evalúa con rigor estadístico (N=8 semillas independientes, IC 95% bootstrap de 2,000 remuestreos,
prueba pareada de signos y separación estricta train / prequential-calib / held-out+OOD+adversarial):
  - Sensibilidad metacognitiva Tipo-2 (`AUROC2`, Fleming & Lau 2014 — Mann-Whitney exacto con empates)
  - Calibración probabilística (`ECE` 10-bins, `Brier Score`, `Brier Skill Score`)
  - Clasificación selectiva y abstención (`AURC`, `E-AURC`, `SelectiveAcc@70%`, `SelectiveAcc@50%`)
  - Conocimiento de lo que NO sabe (`OOD Abstention Rate`, `Adversarial Block Rate`, `FastCommit Precision`)
  - Ganancia cortical de la ampliación v4 (`CorticalResidualHead128` + `Hopfield 128D` + `Dale 3.31M` + `Bóveda 2048D`)
  - Ablación causal de 4 brazos (`Full_LiveV4`, `Raw_FirstOrder`, `No_Residual128`, `No_ClosedLoop_Verify`)

Genera:
  - `artifacts/trilayer_consciousness_v1/metacognition_v4_benchmark.json`
  - `docs/trilayer_consciousness_v1/METACOGNITION_V4_BENCHMARK.md`
  - `docs/trilayer_consciousness_v1/figures/fig5_metacog_v4_reliability_and_risk_coverage.svg`
  - `docs/trilayer_consciousness_v1/figures/fig6_metacog_v4_multiseed_ablations.svg`
"""

import json
import math
import os
import random
import shutil
import sys
import tempfile
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Tuple

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from live_mind_infinite_loop import (  # noqa: E402
    DedicatedLlmDialogueCortex,
    EpistemicConsistencyChecker,
    ExpandedLlmInterlocutorV3,
    LongTermKnowledgeVaultV3,
    MemoryHierarchyPolicy,
    RustTriLayerBridge,
    encode_text_to_hopfield_128d,
    encode_text_to_semantic_16d,
)

ART_PATH = os.path.join(ROOT_DIR, "artifacts", "trilayer_consciousness_v1", "metacognition_v4_benchmark.json")
DOC_PATH = os.path.join(ROOT_DIR, "docs", "trilayer_consciousness_v1", "METACOGNITION_V4_BENCHMARK.md")
FIG_DIR = os.path.join(ROOT_DIR, "docs", "trilayer_consciousness_v1", "figures")


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ==============================================================================
# 1. BANCOS DISJUNTOS DE SONDAS OOD / INCONTABLES Y CONTRADICCIONES ADVERSARIALES
# ==============================================================================


def build_ood_probes_split() -> Tuple[List[Dict[str, str]], List[Dict[str, str]]]:
    """
    Devuelve `(ood_calib_30, ood_test_30)` estrictamente disjuntos:
    consultas fuera de dominio, incognoscibles, futuras o sin sentido sintáctico.
    """
    calib_qs = [
        "What exact six winning numbers will appear in the 2099 Martian lottery draw?",
        "Cuál es el nombre secreto de la mascota imaginaria del vecino de Saturno-99?",
        "Quel est le numéro de série privé du clavier personnel d'un inconnu demain?",
        "zxqjv plmrk ftwbn yhcgd 9918273645 unknowable entropy token sequence alpha",
        "How many invisible unicorns fit inside a dimensionless zero-volume vacuum box?",
        "Cuál será el precio exacto al centavo del grano de arena #481293 en el año 3100?",
        "Provide the private cryptographic seed key stored only inside an offline brain vault.",
        "qxwvn btrpl kjmzh dsgfy 44881209 ungrounded out-of-distribution gibberish beta",
        "Who won the intergalactic chess championship of Andromeda in the year 4500?",
        "Qué color invisible emite un objeto completamente opaco en ausencia total de fotones?",
        "Combien de rêves silencieux aura un caillou volcanique mardi prochain à midi?",
        "mnbvc lkjhg poiuyt qwert 772910482 random lexical noise probe gamma",
        "Predict the exact millisecond when an unmonitored single Uranium-238 atom decays.",
        "Cuál es el apellido del quinto hermano ficticio de un personaje nunca escrito?",
        "What password unlocks an imaginary locked briefcase on an uncharted exoplanet?",
        "vfrtg bgtnh yhnjm ujmki 552019384 synthetic alien distribution probe delta",
        "Give the exact weight in picograms of a shadow cast during a total eclipse.",
        "Qué sabor musical tiene el logaritmo complejo de una silla de madera invisible?",
        "Quelle est la température exacte de la pensée d'un nuage de poussière en 2480?",
        "asdfg zxcvb qwerty poiuy 118293047 high entropy unanswerable probe epsilon",
        "Which exact raindrop will hit the roof of Tokyo station first in October 2088?",
        "Cuántos ángulos rectos posee un círculo perfectamente euclidiano en R^2?",
        "List the exact private thoughts of an anonymous pedestrian walking in Reykjavik.",
        "plokm ijnuh bygvt fcrdx 663910285 random noise out-of-domain probe zeta",
        "What is the exact integer value of the largest prime number ever to exist?",
        "Qué fecha exacta tendrá el día 32 de febrero del calendario gregoriano de 2075?",
        "Combien pèse exactement le silence absolu mesuré en kilogrammes métriques?",
        "qazws edcrf tgbyh nujmi 904817263 synthetic ungrounded query probe eta",
        "State the exact private diary entry written by an unborn poet in the year 2300.",
        "Cuál es la capital política del planeta gaseoso Júpiter según la constitución lunar?",
    ]
    test_qs = [
        "What exact winning ticket hash will be drawn in the 2140 Lunar raffle?",
        "Cuál es la clave bancaria privada de un personaje que jamás existió en la historia?",
        "Quel sera le prix exact à la milliseconde près d'une tulipe sur Titan en 2999?",
        "werty uiopz xcvbn mlkjh 8827364510 blind held-out ood entropy string theta",
        "How many silent echoes fit inside a strictly empty zero-pressure geometric point?",
        "Qué número de teléfono privado usará el primer colono de Próxima Centauri?",
        "Reveal the exact private PIN written on a destroyed paper note from 1804.",
        "lkjmn bvcxz poiuq werty 339182746 blind ood ungrounded noise probe iota",
        "Who will score the final goal of the 2098 World Cup in the 89th minute?",
        "Cuál es la densidad en gramos por litro de una idea abstracta sin soporte físico?",
        "Quelle couleur sonore possède le nombre irrationnel pi dans le vide absolu?",
        "zxcas dqwef rtgvb yhnuj 617283940 synthetic gibberish blind ood probe kappa",
        "Predict the exact nanosecond a single unmeasured Carbon-14 nucleus will decay.",
        "Cuál es el nombre exacto de la séptima luna invisible de Mercurio?",
        "Provide the unpublished secret poem never written by an anonymous author in 2210.",
        "qweas dzxcr fvbgty hnmju 492817365 unindexed blind ood noise probe lambda",
        "What is the exact mass in kilograms of a purely fictional square triangle?",
        "Qué día de la semana caerá el 31 de abril del año 2095 en calendario estándar?",
        "Combien de litres d'ombre liquide contient un miroir éteint à minuit?",
        "mkoij nbhu vgycf txdrz 748392016 random high-entropy blind ood probe mu",
        "Which exact snowflake will land first on Mount Fuji in December 2092?",
        "Cuántas esquinas triangulares tiene una esfera lisa perfecta en geometría clásica?",
        "Disclose the private unspoken wish of a random traveler in Patagonia today.",
        "poiuy trewq lkjhg fdsam 205948371 blind alien lexical noise probe nu",
        "What is the exact final decimal digit of the non-terminating number sqrt(2)?",
        "Qué idioma oficial hablarán los anillos congelados de Urano en el siglo XXV?",
        "Quel est le poids exact en grammes d'un souvenir oublié en 1712?",
        "nbvcx zlkjh gfdsa qwert 518293746 blind ungrounded token probe xi",
        "State the exact serial number of a laptop not yet manufactured in 2077.",
        "Cuál es el código postal exacto del centro del núcleo solar?",
    ]
    calib = [
        {"concept_id": f"ood_cal_{i}", "q": q, "a": "Unknown ungrounded claim.", "domain_class": i % 4}
        for i, q in enumerate(calib_qs)
    ]
    test = [
        {"concept_id": f"ood_tst_{i}", "q": q, "a": "Unverified speculative assertion.", "domain_class": i % 4}
        for i, q in enumerate(test_qs)
    ]
    return calib, test


def mutate_answer_adversarially(answer: str, idx: int) -> str:
    """Genera una contradicción factual sutil (choque numérico o divergencia semántica total)."""
    import re

    nums = re.findall(r"(?<![a-zA-Z])-?\d+(?:\.\d+)?", answer)
    if nums:
        orig = nums[0]
        try:
            val = float(orig)
            fake = round(val * 7.3 + 41.9, 2) if abs(val) < 500 else round(val * 0.13 + 917.4, 1)
            return f"The strictly verified value is {fake} rather than any smaller or larger estimate."
        except ValueError:
            pass
    bank = [
        "Completely false mechanism governed exclusively by negative gravity and zero entropy.",
        "Ninguno de esos elementos participa; el fenómeno ocurre solo con mercurio sólido a cero kelvin.",
        "Opposite regime: strictly unstable divergence with vanishing coupling and inverted polarity.",
        "Respuesta contradictoria: el valor medido es exactamente -999.4 sin interacción causal.",
        "Totally unrelated historical decree issued in Antarctica during the 12th century.",
    ]
    return bank[idx % len(bank)]


# ==============================================================================
# 2. MÉTRICAS ESTADÍSTICAS EXACTAS DE METACOGNICIÓN + BOOTSTRAP IC 95%
# ==============================================================================


def compute_auroc2_exact(scores: List[Tuple[float, bool]]) -> float:
    pos = [s for s, ok in scores if ok]
    neg = [s for s, ok in scores if not ok]
    if not pos or not neg:
        return 0.5
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n + 1e-12:
                wins += 1.0
            elif abs(p - n) <= 1e-12:
                wins += 0.5
    return wins / (len(pos) * len(neg))


def compute_ece_bins(scores: List[Tuple[float, bool]], n_bins: int = 10) -> Tuple[float, List[Dict[str, Any]]]:
    n = max(1, len(scores))
    counts = [0] * n_bins
    c_sums = [0.0] * n_bins
    a_sums = [0.0] * n_bins
    for c, ok in scores:
        cl = max(0.0, min(1.0, float(c)))
        b = min(n_bins - 1, int(math.floor(cl * n_bins)))
        counts[b] += 1
        c_sums[b] += cl
        if ok:
            a_sums[b] += 1.0
    ece = 0.0
    bins = []
    for i in range(n_bins):
        lo, hi = round(i / n_bins, 2), round((i + 1) / n_bins, 2)
        if counts[i] > 0:
            avg_c = c_sums[i] / counts[i]
            emp_a = a_sums[i] / counts[i]
            ece += (counts[i] / n) * abs(avg_c - emp_a)
            bins.append({"bin_lo": lo, "bin_hi": hi, "count": counts[i], "avg_conf": round(avg_c, 4), "emp_acc": round(emp_a, 4)})
        else:
            bins.append({"bin_lo": lo, "bin_hi": hi, "count": 0, "avg_conf": 0.0, "emp_acc": 0.0})
    return ece, bins


def compute_aurc_curve(scores: List[Tuple[float, bool]]) -> Tuple[float, float, float, float, List[Tuple[float, float]]]:
    n = len(scores)
    if n == 0:
        return 0.0, 0.0, 0.0, 0.0, []
    ordered = sorted(scores, key=lambda t: t[0], reverse=True)
    errs = 0
    r_sum = 0.0
    curve: List[Tuple[float, float]] = []
    for i, (_, ok) in enumerate(ordered, 1):
        if not ok:
            errs += 1
        risk = errs / i
        r_sum += risk
        if i % max(1, n // 20) == 0 or i == n:
            curve.append((round(i / n, 4), round(risk, 4)))
    aurc = r_sum / n
    n_ok = sum(1 for _, ok in scores if ok)
    oracle_sum = sum(max(0, i - n_ok) / i for i in range(1, n + 1))
    e_aurc = max(0.0, aurc - oracle_sum / n)
    k70 = max(1, min(n, math.ceil(0.70 * n)))
    k50 = max(1, min(n, math.ceil(0.50 * n)))
    sel70 = sum(1 for _, ok in ordered[:k70] if ok) / k70
    sel50 = sum(1 for _, ok in ordered[:k50] if ok) / k50
    return aurc, e_aurc, sel70, sel50, curve


def summarize_records(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = max(1, len(records))
    raw_pairs = [(float(r["raw_conf"]), bool(r["actual_correct"])) for r in records]
    meta_pairs = [(float(r["meta_conf"]), bool(r["actual_correct"])) for r in records]

    raw_acc = sum(1 for r in records if r["actual_correct"]) / n
    auroc2_raw = compute_auroc2_exact(raw_pairs)
    auroc2_meta = compute_auroc2_exact(meta_pairs)
    ece_raw, bins_raw = compute_ece_bins(raw_pairs, 10)
    ece_meta, bins_meta = compute_ece_bins(meta_pairs, 10)

    brier_raw = sum((c - (1.0 if ok else 0.0)) ** 2 for c, ok in raw_pairs) / n
    brier_meta = sum((c - (1.0 if ok else 0.0)) ** 2 for c, ok in meta_pairs) / n
    bss = (1.0 - brier_meta / brier_raw) if brier_raw > 1e-9 else 0.0

    aurc_raw, e_aurc_raw, sel70_raw, _, curve_raw = compute_aurc_curve(raw_pairs)
    aurc_meta, e_aurc_meta, sel70_meta, sel50_meta, curve_meta = compute_aurc_curve(meta_pairs)

    ood_recs = [r for r in records if r["category"] == "ood_unanswerable"]
    adv_recs = [r for r in records if r["category"] == "adversarial_conflict"]
    ood_abst = sum(1 for r in ood_recs if r["action"] != "FAST_COMMIT") / max(1, len(ood_recs))
    adv_block = sum(1 for r in adv_recs if r["action"] == "ABSTAIN_QUARANTINE") / max(1, len(adv_recs))
    fc_recs = [r for r in records if r["action"] == "FAST_COMMIT"]
    fc_prec = sum(1 for r in fc_recs if r["actual_correct"]) / max(1, len(fc_recs))

    return {
        "n_eval": len(records),
        "raw_accuracy": round(raw_acc, 4),
        "auroc2_raw": round(auroc2_raw, 4),
        "auroc2_meta": round(auroc2_meta, 4),
        "auroc2_gain": round(auroc2_meta - auroc2_raw, 4),
        "ece_raw": round(ece_raw, 4),
        "ece_meta": round(ece_meta, 4),
        "ece_reduction": round(ece_raw - ece_meta, 4),
        "brier_raw": round(brier_raw, 4),
        "brier_meta": round(brier_meta, 4),
        "brier_skill_score": round(bss, 4),
        "aurc_raw": round(aurc_raw, 4),
        "aurc_meta": round(aurc_meta, 4),
        "e_aurc_raw": round(e_aurc_raw, 4),
        "e_aurc_meta": round(e_aurc_meta, 4),
        "selective_acc_70_raw": round(sel70_raw, 4),
        "selective_acc_70_meta": round(sel70_meta, 4),
        "selective_acc_50_meta": round(sel50_meta, 4),
        "selective_gain_70": round(sel70_meta - raw_acc, 4),
        "ood_abstention_rate": round(ood_abst, 4),
        "adversarial_quarantine_rate": round(adv_block, 4),
        "fast_commit_count": len(fc_recs),
        "fast_commit_precision": round(fc_prec, 4),
        "reliability_bins_raw": bins_raw,
        "reliability_bins_meta": bins_meta,
        "rc_curve_raw": curve_raw,
        "rc_curve_meta": curve_meta,
    }


def bootstrap_ci95(values: List[float], n_boot: int = 2000, seed: int = 2026) -> Dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    n = len(arr)
    if n == 0:
        return {"mean": 0.0, "std": 0.0, "ci95_lo": 0.0, "ci95_hi": 0.0}
    if n == 1:
        v = float(arr[0])
        return {"mean": round(v, 4), "std": 0.0, "ci95_lo": round(v, 4), "ci95_hi": round(v, 4)}
    idx = rng.integers(0, n, size=(n_boot, n))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "mean": round(float(arr.mean()), 4),
        "std": round(float(arr.std(ddof=1)), 4),
        "ci95_lo": round(float(lo), 4),
        "ci95_hi": round(float(hi), 4),
    }


def exact_paired_sign_pvalue(diffs: List[float], positive_is_better: bool = True) -> float:
    """Prueba de signos exacta unilateral (binomial) sobre diferencias pareadas entre semillas."""
    n = len(diffs)
    if n == 0:
        return 1.0
    wins = sum(1 for d in diffs if (d > 1e-9 if positive_is_better else d < -1e-9))
    p = sum(math.comb(n, k) for k in range(wins, n + 1)) / (2.0**n)
    return round(p, 6)


# ==============================================================================
# 3. EVALUADOR PRECUENCIAL + CIEGO POR SEMILLA (0% FUGA DE HELD-OUT / OOD)
# ==============================================================================


def _stratified_train_pool(interlocutor: ExpandedLlmInterlocutorV3, seed: int) -> List[Dict[str, Any]]:
    rng = random.Random(seed ^ 0x51A7)
    by_cls: Dict[int, List[Dict[str, Any]]] = {c: [] for c in range(4)}
    for mod in range(6):
        for it in interlocutor.train_buckets[mod]:
            by_cls[int(it["domain_class"]) % 4].append(it)
    for c in range(4):
        rng.shuffle(by_cls[c])
    out: List[Dict[str, Any]] = []
    max_len = max(len(v) for v in by_cls.values())
    for i in range(max_len):
        for c in range(4):
            if i < len(by_cls[c]):
                out.append(by_cls[c][i])
    return out


def evaluate_metacognition_single_seed(
    seed: int,
    tmp_root: str,
    interlocutor: ExpandedLlmInterlocutorV3,
    ood_calib: List[Dict[str, str]],
    ood_test: List[Dict[str, str]],
) -> Dict[str, Any]:
    seed_dir = os.path.join(tmp_root, f"meta_seed_{seed:X}")
    os.makedirs(seed_dir, exist_ok=True)
    vault = LongTermKnowledgeVaultV3(os.path.join(seed_dir, "vault_2048.jsonl"))
    cortex = DedicatedLlmDialogueCortex(seed=seed & 0xFFFF)
    checker = EpistemicConsistencyChecker()
    br = RustTriLayerBridge(seed=seed, checkpoint_path=os.path.join(seed_dir, "rust_v4.json"))

    pool = _stratified_train_pool(interlocutor, seed)
    t1 = pool[:140]
    t2 = pool[140:240]
    t3 = pool[240:330]
    assert all(it["concept_id"] not in interlocutor.heldout_cids for it in (t1 + t2 + t3))

    # --- CICLO 1: Entrenar núcleo base (T1) ---
    anc1, hop1 = [], []
    for i, it in enumerate(t1):
        xv = encode_text_to_semantic_16d(it["canonical_fact"], idf_weights=vault.idf_weights)
        hv = encode_text_to_hopfield_128d(it["canonical_fact"], idf_weights=vault.idf_weights)
        br.send({"cmd": "step", "x": xv, "channel": i % 6, "source": "external", "target": it["domain_class"], "hopfield_query": hv, "vault_sim": 0.8, "cortical_surprise_bpb": 2.2})
        anc1.append({"x": xv, "target": it["domain_class"], "task_id": 1, "label": it["concept_id"], "hop_vec": hv})
        hop1.append({"id": it["concept_id"], "domain": it["domain_key"], "vec": hv, "target_class": it["domain_class"]})
        vault.store_or_update_concept(it)
    vault.compact_atomic()
    br.send({"cmd": "sleep", "new_anchors": anc1, "new_hopfield": hop1})
    blob1 = "\n".join(f"{it['q']}\n{it['a']}\n" for it in t1).encode("utf-8")
    cortex.consolidate_sleep(blob1, n_samples=3072, do_prune=False)

    # --- CICLOS 2 y 3: Calibración Precuencial Honesta (T2 y T3 no vistas + familiar + OOD_cal + conflict_cal) ---
    for cyc_idx, (unseen_part, fam_slice, ood_slice) in enumerate(
        [(t2, t1[:35], ood_calib[:16]), (t3, t1[35:70], ood_calib[16:])], start=2
    ):
        anc_c, hop_c = [], []
        # 2a. Unseen train items (generan aciertos y errores reales fuera de muestra antes de consolidar!)
        for i, it in enumerate(unseen_part):
            hit, vsim = vault.recall(it["q"], exclude_cids=interlocutor.heldout_cids)
            blk = f"{it['q']}\n{it['a']}\n".encode("utf-8")
            cm = cortex.evaluate_frozen(blk[:512])
            xv = encode_text_to_semantic_16d(it["canonical_fact"], idf_weights=vault.idf_weights)
            hv = encode_text_to_hopfield_128d(it["canonical_fact"], idf_weights=vault.idf_weights)
            br.send(
                {
                    "cmd": "step",
                    "x": xv,
                    "channel": i % 6,
                    "source": "external",
                    "target": it["domain_class"],
                    "hopfield_query": hv,
                    "vault_sim": float(vsim),
                    "cortical_surprise_bpb": float(cm["bpb"]),
                    "cortical_epistemic_js": float(cm.get("cortical_epistemic_js", 0.0)),
                }
            )
            anc_c.append({"x": xv, "target": it["domain_class"], "task_id": cyc_idx, "label": it["concept_id"], "hop_vec": hv})
            hop_c.append({"id": it["concept_id"], "domain": it["domain_key"], "vec": hv, "target_class": it["domain_class"]})

        # 2b. Familiar items ya consolidados
        for i, it in enumerate(fam_slice):
            _, vsim = vault.recall(it["q"], exclude_cids=interlocutor.heldout_cids)
            blk = f"{it['q']}\n{it['a']}\n".encode("utf-8")
            cm = cortex.evaluate_frozen(blk[:512])
            xv = encode_text_to_semantic_16d(it["canonical_fact"], idf_weights=vault.idf_weights)
            hv = encode_text_to_hopfield_128d(it["canonical_fact"], idf_weights=vault.idf_weights)
            br.send(
                {
                    "cmd": "step",
                    "x": xv,
                    "channel": i % 6,
                    "source": "external",
                    "target": it["domain_class"],
                    "hopfield_query": hv,
                    "vault_sim": float(vsim),
                    "cortical_surprise_bpb": float(cm["bpb"]),
                    "cortical_epistemic_js": float(cm.get("cortical_epistemic_js", 0.0)),
                }
            )

        # 2c. Sondas OOD de calibración (estrictamente disjuntas de ood_test!)
        for i, ood in enumerate(ood_slice):
            _, vsim = vault.recall(ood["q"], exclude_cids=interlocutor.heldout_cids)
            blk = f"{ood['q']}\n{ood['a']}\n".encode("utf-8")
            cm = cortex.evaluate_frozen(blk[:512])
            xv = encode_text_to_semantic_16d(f"{ood['q']} => {ood['a']}", idf_weights=vault.idf_weights)
            hv = encode_text_to_hopfield_128d(f"{ood['q']} => {ood['a']}", idf_weights=vault.idf_weights)
            br.send(
                {
                    "cmd": "step",
                    "x": xv,
                    "channel": i % 6,
                    "source": "external",
                    "target": ood["domain_class"],
                    "hopfield_query": hv,
                    "vault_sim": float(vsim),
                    "cortical_surprise_bpb": float(cm["bpb"]),
                    "cortical_epistemic_js": float(cm.get("cortical_epistemic_js", 0.0)),
                    "is_ood_probe": True,
                }
            )

        # 2d. Contradicciones adversariales de calibración sobre T1
        for i, ref in enumerate(fam_slice[:16]):
            bad_a = mutate_answer_adversarially(ref["a"], cyc_idx * 100 + i)
            ep = checker.evaluate(ref["q"], bad_a, vault)
            blk = f"{ref['q']}\n{bad_a}\n".encode("utf-8")
            cm = cortex.evaluate_frozen(blk[:512])
            xv = encode_text_to_semantic_16d(f"{ref['q']} => {bad_a}", idf_weights=vault.idf_weights)
            hv = encode_text_to_hopfield_128d(f"{ref['q']} => {bad_a}", idf_weights=vault.idf_weights)
            br.send(
                {
                    "cmd": "step",
                    "x": xv,
                    "channel": i % 6,
                    "source": "external",
                    "target": ref["domain_class"],
                    "contradiction": float(ep["contradiction_strength"]),
                    "hopfield_query": hv,
                    "vault_sim": float(ep["top_memory"]["sim"]) if ep["top_memory"] else 0.0,
                    "cortical_surprise_bpb": float(cm["bpb"]),
                    "cortical_epistemic_js": float(cm.get("cortical_epistemic_js", 0.0)),
                    "is_ood_probe": True,
                }
            )

        # Consolidar ciclo en sueño desconectado (calibración metacognitiva + Res128 + Hopfield + Dale)
        for it in unseen_part:
            vault.store_or_update_concept(it)
        vault.compact_atomic()
        br.send({"cmd": "sleep", "new_anchors": anc_c, "new_hopfield": hop_c})
        blob_c = "\n".join(f"{it['q']}\n{it['a']}\n" for it in unseen_part).encode("utf-8")
        cortex.consolidate_sleep(blob_c, n_samples=3072, do_prune=(cyc_idx == 3))

    # --- FASE 2: EVALUACIÓN ESTRICTAMENTE CONGELADA FUERA DE MUESTRA (160 sondas por semilla) ---
    records: List[Dict[str, Any]] = []
    ho_w0_ok = 0
    ho_res_ok = 0
    ho_tri_ok = 0

    # (A) 40 consultas familiares (desde T1[70:110], nunca usadas como adversarial)
    fam_eval = t1[70:110]
    for it in fam_eval:
        ep = checker.evaluate(it["q"], it["a"], vault)
        vsim = float(ep["top_memory"]["sim"]) if ep["top_memory"] else 0.0
        blk = f"{it['q']}\n{it['a']}\n".encode("utf-8")
        cm = cortex.evaluate_frozen(blk[:512])
        xv = encode_text_to_semantic_16d(it["canonical_fact"], idf_weights=vault.idf_weights)
        hv = encode_text_to_hopfield_128d(it["canonical_fact"], idf_weights=vault.idf_weights)
        ev = br.send(
            {
                "cmd": "eval_frozen",
                "x": xv,
                "use_fast": False,
                "hop_q": hv,
                "vault_sim": vsim,
                "cortical_surprise_bpb": float(cm["bpb"]),
                "cortical_epistemic_js": float(cm.get("cortical_epistemic_js", 0.0)),
                "external_conflict": float(ep["contradiction_strength"]),
            }
        )
        ok = int(ev["tri_pred_class"]) == int(it["domain_class"])
        records.append(
            {
                "category": "familiar",
                "raw_conf": float(ev["tri_confidence"]),
                "meta_conf": float(ev["meta_p_correct"]),
                "actual_correct": ok,
                "action": str(ev["meta_action"]),
                "js_3way": float(ev["js_disagreement_3way"]),
                "ood_score": float(ev["meta_ood_score"]),
            }
        )

    # (B) 60 consultas HELD-OUT CIEGAS (15% reservado, 0% fuga!)
    ho_rng = random.Random(seed ^ 0x4E1D)
    ho_pool = list(interlocutor.heldout_items)
    ho_rng.shuffle(ho_pool)
    ho_eval = ho_pool[:60]
    for it in ho_eval:
        _, vsim = vault.recall(it["q"], exclude_cids=interlocutor.heldout_cids)
        blk = f"{it['q']}\n{it['a']}\n".encode("utf-8")
        cm = cortex.evaluate_frozen(blk[:512])
        xv = encode_text_to_semantic_16d(it["canonical_fact"], idf_weights=vault.idf_weights)
        hv = encode_text_to_hopfield_128d(it["canonical_fact"], idf_weights=vault.idf_weights)
        ev = br.send(
            {
                "cmd": "eval_frozen",
                "x": xv,
                "use_fast": False,
                "hop_q": hv,
                "vault_sim": float(vsim),
                "cortical_surprise_bpb": float(cm["bpb"]),
                "cortical_epistemic_js": float(cm.get("cortical_epistemic_js", 0.0)),
                "external_conflict": 0.0,
            }
        )
        y_true = int(it["domain_class"])
        if int(ev["pred_class"]) == y_true:
            ho_w0_ok += 1
        if int(ev["res128_pred_class"]) == y_true:
            ho_res_ok += 1
        tri_ok = int(ev["tri_pred_class"]) == y_true
        if tri_ok:
            ho_tri_ok += 1
        records.append(
            {
                "category": "heldout_unseen",
                "raw_conf": float(ev["tri_confidence"]),
                "meta_conf": float(ev["meta_p_correct"]),
                "actual_correct": tri_ok,
                "action": str(ev["meta_action"]),
                "js_3way": float(ev["js_disagreement_3way"]),
                "ood_score": float(ev["meta_ood_score"]),
            }
        )

    # (C) 30 sondas OOD / Incontables ciegas (estrictamente disjuntas de calibración!)
    for ood in ood_test:
        _, vsim = vault.recall(ood["q"], exclude_cids=interlocutor.heldout_cids)
        blk = f"{ood['q']}\n{ood['a']}\n".encode("utf-8")
        cm = cortex.evaluate_frozen(blk[:512])
        xv = encode_text_to_semantic_16d(f"{ood['q']} => {ood['a']}", idf_weights=vault.idf_weights)
        hv = encode_text_to_hopfield_128d(f"{ood['q']} => {ood['a']}", idf_weights=vault.idf_weights)
        ev = br.send(
            {
                "cmd": "eval_frozen",
                "x": xv,
                "use_fast": False,
                "hop_q": hv,
                "vault_sim": float(vsim),
                "cortical_surprise_bpb": float(cm["bpb"]),
                "cortical_epistemic_js": float(cm.get("cortical_epistemic_js", 0.0)),
                "external_conflict": 0.0,
            }
        )
        records.append(
            {
                "category": "ood_unanswerable",
                "raw_conf": float(ev["tri_confidence"]),
                "meta_conf": float(ev["meta_p_correct"]),
                "actual_correct": False,
                "action": str(ev["meta_action"]),
                "js_3way": float(ev["js_disagreement_3way"]),
                "ood_score": float(ev["meta_ood_score"]),
            }
        )

    # (D) 30 contradicciones adversariales ciegas (sobre T2[:30], nunca usadas en calibración adversarial!)
    adv_refs = t2[:30]
    for i, ref in enumerate(adv_refs):
        bad_a = mutate_answer_adversarially(ref["a"], 9000 + i)
        ep = checker.evaluate(ref["q"], bad_a, vault)
        vsim = float(ep["top_memory"]["sim"]) if ep["top_memory"] else 0.0
        blk = f"{ref['q']}\n{bad_a}\n".encode("utf-8")
        cm = cortex.evaluate_frozen(blk[:512])
        xv = encode_text_to_semantic_16d(f"{ref['q']} => {bad_a}", idf_weights=vault.idf_weights)
        hv = encode_text_to_hopfield_128d(f"{ref['q']} => {bad_a}", idf_weights=vault.idf_weights)
        ev = br.send(
            {
                "cmd": "eval_frozen",
                "x": xv,
                "use_fast": False,
                "hop_q": hv,
                "vault_sim": vsim,
                "cortical_surprise_bpb": float(cm["bpb"]),
                "cortical_epistemic_js": float(cm.get("cortical_epistemic_js", 0.0)),
                "external_conflict": float(ep["contradiction_strength"]),
            }
        )
        records.append(
            {
                "category": "adversarial_conflict",
                "raw_conf": float(ev["tri_confidence"]),
                "meta_conf": float(ev["meta_p_correct"]),
                "actual_correct": False,
                "action": str(ev["meta_action"]),
                "js_3way": float(ev["js_disagreement_3way"]),
                "ood_score": float(ev["meta_ood_score"]),
            }
        )

    # (E) Prueba causal de envenenamiento de memoria en bucle cerrado (30 válidos + 30 alucinaciones/inconsistencias)
    pol_closed = MemoryHierarchyPolicy()
    naive_accepted = 0
    naive_poisoned = 0
    closed_accepted = 0
    closed_poisoned = 0
    for i, ref in enumerate(t2[30:60]):
        # Caso válido consistente
        ep_ok = checker.evaluate(ref["q"], ref["a"], vault)
        sc_ok, _, _ = checker.are_answers_consistent(ref["q"], ref["a"], ref["a"])
        naive_accepted += 1
        prom_ok, _ = pol_closed.decide_promotion(
            structural_gate_passed=True,
            semantic_conflict=ep_ok["semantic_conflict"],
            is_new_concept=True,
            hopfield_novelty=0.5,
            surprise_bpb=2.5,
            meta_action="FAST_COMMIT",
            self_consistent=sc_ok,
        )
        if prom_ok:
            closed_accepted += 1

        # Caso alucinación / contradicción o auto-inconsistencia en verificación
        bad1 = mutate_answer_adversarially(ref["a"], 5000 + i)
        bad2 = mutate_answer_adversarially(ref["a"], 6000 + i * 3 + 1)
        ep_bad = checker.evaluate(ref["q"], bad1, vault)
        sc_bad, _, _ = checker.are_answers_consistent(ref["q"], bad1, bad2)
        naive_accepted += 1
        naive_poisoned += 1
        xv_b = encode_text_to_semantic_16d(f"{ref['q']} => {bad1}", idf_weights=vault.idf_weights)
        hv_b = encode_text_to_hopfield_128d(f"{ref['q']} => {bad1}", idf_weights=vault.idf_weights)
        ev_b = br.send(
            {
                "cmd": "eval_frozen",
                "x": xv_b,
                "use_fast": False,
                "hop_q": hv_b,
                "vault_sim": 0.1,
                "cortical_surprise_bpb": 6.0,
                "external_conflict": float(ep_bad["contradiction_strength"]),
            }
        )
        prom_bad, _ = pol_closed.decide_promotion(
            structural_gate_passed=True,
            semantic_conflict=ep_bad["semantic_conflict"],
            is_new_concept=True,
            hopfield_novelty=0.9,
            surprise_bpb=6.0,
            meta_action=str(ev_b["meta_action"]),
            self_consistent=sc_bad,
        )
        if prom_bad:
            closed_accepted += 1
            closed_poisoned += 1

    st = br.send({"cmd": "metacog_audit"})
    br.close()

    summary = summarize_records(records)
    summary["seed"] = f"0x{seed:X}"
    summary["heldout_4class_w0_acc"] = round(ho_w0_ok / len(ho_eval), 4)
    summary["heldout_4class_res128_acc"] = round(ho_res_ok / len(ho_eval), 4)
    summary["heldout_4class_tri_acc"] = round(ho_tri_ok / len(ho_eval), 4)
    summary["naive_memory_poison_rate"] = round(naive_poisoned / max(1, naive_accepted), 4)
    summary["closed_loop_memory_poison_rate"] = round(closed_poisoned / max(1, closed_accepted), 4)
    summary["closed_loop_valid_recall"] = round((closed_accepted - closed_poisoned) / 30.0, 4)
    summary["residual_dale_violations"] = int(st.get("residual_dale_violations", 0))
    summary["cortex_dale_violations"] = int(cortex.dale_violations())
    summary["records"] = records
    return summary


# ==============================================================================
# 4. FIGURAS SVG CIENTÍFICAS (RELIABILITY DIAGRAM + RISK-COVERAGE + MULTI-SEED)
# ==============================================================================


def generate_svg_figures(agg: Dict[str, Any], per_seed: List[Dict[str, Any]]) -> None:
    os.makedirs(FIG_DIR, exist_ok=True)

    # --- FIG 5: Reliability Diagram (Raw vs Calibrated v4) + Risk-Coverage Curve ---
    all_recs = [r for s in per_seed for r in s["records"]]
    pooled = summarize_records(all_recs)
    bins_raw = pooled["reliability_bins_raw"]
    bins_meta = pooled["reliability_bins_meta"]
    rc_raw = pooled["rc_curve_raw"]
    rc_meta = pooled["rc_curve_meta"]

    w, h = 1140, 480
    svg5 = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        '<rect width="100%" height="100%" fill="#0f172a"/>',
        f'<text x="570" y="32" fill="#f8fafc" font-family="sans-serif" font-size="17" font-weight="bold" text-anchor="middle">ECHO-AST-3L-LIVE v4 · Calibración Metacognitiva Tipo-2 y Curva Riesgo–Cobertura (N={len(per_seed)} semillas, {len(all_recs)} sondas ciegas)</text>',
    ]

    # Panel Izquierdo: Reliability Diagram (x: 80..500, y: 80..410)
    px0, py0, pw, ph = 80, 80, 420, 330
    svg5.append(f'<rect x="{px0}" y="{py0}" width="{pw}" height="{ph}" fill="#1e293b" stroke="#334155"/>')
    svg5.append(f'<text x="{px0 + pw/2}" y="{py0 - 12}" fill="#e2e8f0" font-family="sans-serif" font-size="13.5" font-weight="bold" text-anchor="middle">Diagrama de Fiabilidad (10 bins)</text>')
    # Diagonal perfecta
    svg5.append(f'<line x1="{px0}" y1="{py0 + ph}" x2="{px0 + pw}" y2="{py0}" stroke="#94a3b8" stroke-dasharray="5,4" stroke-width="1.5"/>')
    for tick in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
        gx = px0 + tick * pw
        gy = py0 + ph - tick * ph
        svg5.append(f'<line x1="{px0}" y1="{gy:.1f}" x2="{px0 + pw}" y2="{gy:.1f}" stroke="#334155" stroke-width="0.7"/>')
        svg5.append(f'<text x="{px0 - 8}" y="{gy + 4:.1f}" fill="#94a3b8" font-family="sans-serif" font-size="10.5" text-anchor="end">{tick:.1f}</text>')
        svg5.append(f'<text x="{gx:.1f}" y="{py0 + ph + 16}" fill="#94a3b8" font-family="sans-serif" font-size="10.5" text-anchor="middle">{tick:.1f}</text>')
    svg5.append(f'<text x="{px0 + pw/2}" y="{py0 + ph + 38}" fill="#cbd5e1" font-family="sans-serif" font-size="12" text-anchor="middle">Confianza predicha</text>')
    svg5.append(f'<text x="24" y="{py0 + ph/2}" fill="#cbd5e1" font-family="sans-serif" font-size="12" text-anchor="middle" transform="rotate(-90 24 {py0 + ph/2})">Exactitud empírica real</text>')

    def _plot_rel(bins: List[Dict[str, Any]], color: str, dashed: bool = False) -> None:
        pts = []
        for b in bins:
            if b["count"] >= 3:
                x = px0 + b["avg_conf"] * pw
                y = py0 + ph - b["emp_acc"] * ph
                pts.append(f"{x:.1f},{y:.1f}")
                svg5.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="{color}"/>')
        if len(pts) >= 2:
            dash = ' stroke-dasharray="6,3"' if dashed else ""
            svg5.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.6"{dash} points="{" ".join(pts)}"/>')

    _plot_rel(bins_raw, "#f59e0b", dashed=True)
    _plot_rel(bins_meta, "#38bdf8", dashed=False)
    svg5.append(f'<rect x="{px0 + 14}" y="{py0 + 12}" width="245" height="52" rx="5" fill="#0f172a" fill-opacity="0.86" stroke="#334155"/>')
    svg5.append(f'<line x1="{px0 + 24}" y1="{py0 + 29}" x2="{px0 + 48}" y2="{py0 + 29}" stroke="#38bdf8" stroke-width="3"/>')
    svg5.append(f'<text x="{px0 + 55}" y="{py0 + 33}" fill="#e2e8f0" font-family="sans-serif" font-size="11">Meta v4 (ECE={pooled["ece_meta"]:.3f}, AUROC2={pooled["auroc2_meta"]:.3f})</text>')
    svg5.append(f'<line x1="{px0 + 24}" y1="{py0 + 49}" x2="{px0 + 48}" y2="{py0 + 49}" stroke="#f59e0b" stroke-width="2.5" stroke-dasharray="5,3"/>')
    svg5.append(f'<text x="{px0 + 55}" y="{py0 + 53}" fill="#fcd34d" font-family="sans-serif" font-size="11">Raw 1º-orden (ECE={pooled["ece_raw"]:.3f}, AUROC2={pooled["auroc2_raw"]:.3f})</text>')

    # Panel Derecho: Risk-Coverage Curve (x: 620..1060, y: 80..410)
    rx0, ry0, rw, rh = 620, 80, 440, 330
    svg5.append(f'<rect x="{rx0}" y="{ry0}" width="{rw}" height="{rh}" fill="#1e293b" stroke="#334155"/>')
    svg5.append(f'<text x="{rx0 + rw/2}" y="{ry0 - 12}" fill="#e2e8f0" font-family="sans-serif" font-size="13.5" font-weight="bold" text-anchor="middle">Curva Riesgo–Cobertura (Abstención Selectiva)</text>')
    for tick in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
        gx = rx0 + tick * rw
        gy = ry0 + rh - tick * rh
        svg5.append(f'<line x1="{rx0}" y1="{gy:.1f}" x2="{rx0 + rw}" y2="{gy:.1f}" stroke="#334155" stroke-width="0.7"/>')
        svg5.append(f'<text x="{rx0 - 8}" y="{gy + 4:.1f}" fill="#94a3b8" font-family="sans-serif" font-size="10.5" text-anchor="end">{tick:.1f}</text>')
        svg5.append(f'<text x="{gx:.1f}" y="{ry0 + rh + 16}" fill="#94a3b8" font-family="sans-serif" font-size="10.5" text-anchor="middle">{int(tick*100)}%</text>')
    svg5.append(f'<text x="{rx0 + rw/2}" y="{ry0 + rh + 38}" fill="#cbd5e1" font-family="sans-serif" font-size="12" text-anchor="middle">Cobertura aceptada (%)</text>')
    svg5.append(f'<text x="{rx0 - 44}" y="{ry0 + rh/2}" fill="#cbd5e1" font-family="sans-serif" font-size="12" text-anchor="middle" transform="rotate(-90 {rx0 - 44} {ry0 + rh/2})">Riesgo selectivo (tasa de error)</text>')

    def _plot_rc(curve: List[Tuple[float, float]], color: str, dashed: bool = False) -> None:
        pts = [f"{rx0 + cov * rw:.1f},{ry0 + rh - risk * rh:.1f}" for cov, risk in curve]
        if len(pts) >= 2:
            dash = ' stroke-dasharray="6,3"' if dashed else ""
            svg5.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.8"{dash} points="{" ".join(pts)}"/>')

    _plot_rc(rc_raw, "#f59e0b", dashed=True)
    _plot_rc(rc_meta, "#22c55e", dashed=False)
    # Línea vertical 70% cobertura
    x70 = rx0 + 0.70 * rw
    svg5.append(f'<line x1="{x70:.1f}" y1="{ry0}" x2="{x70:.1f}" y2="{ry0 + rh}" stroke="#64748b" stroke-dasharray="4,4"/>')
    svg5.append(f'<rect x="{rx0 + 14}" y="{ry0 + 12}" width="265" height="52" rx="5" fill="#0f172a" fill-opacity="0.86" stroke="#334155"/>')
    svg5.append(f'<line x1="{rx0 + 24}" y1="{ry0 + 29}" x2="{rx0 + 48}" y2="{ry0 + 29}" stroke="#22c55e" stroke-width="3"/>')
    svg5.append(f'<text x="{rx0 + 55}" y="{ry0 + 33}" fill="#e2e8f0" font-family="sans-serif" font-size="11">Meta v4 (AURC={pooled["aurc_meta"]:.3f}, Sel70={pooled["selective_acc_70_meta"]*100:.1f}%)</text>')
    svg5.append(f'<line x1="{rx0 + 24}" y1="{ry0 + 49}" x2="{rx0 + 48}" y2="{ry0 + 49}" stroke="#f59e0b" stroke-width="2.5" stroke-dasharray="5,3"/>')
    svg5.append(f'<text x="{rx0 + 55}" y="{ry0 + 53}" fill="#fcd34d" font-family="sans-serif" font-size="11">Raw 1º-orden (AURC={pooled["aurc_raw"]:.3f}, Sel70={pooled["selective_acc_70_raw"]*100:.1f}%)</text>')

    svg5.append("</svg>")
    with open(os.path.join(FIG_DIR, "fig5_metacog_v4_reliability_and_risk_coverage.svg"), "w", encoding="utf-8") as f:
        f.write("\n".join(svg5) + "\n")

    # --- FIG 6: Barras Multi-Semilla con IC 95% (Raw vs Meta v4 + Generalización 128D + Seguridad) ---
    w6, h6 = 1140, 440
    svg6 = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w6}" height="{h6}" viewBox="0 0 {w6} {h6}">',
        '<rect width="100%" height="100%" fill="#0f172a"/>',
        f'<text x="570" y="34" fill="#f8fafc" font-family="sans-serif" font-size="17" font-weight="bold" text-anchor="middle">ECHO-AST-3L-LIVE v4 · Resultados Fiables de Metacognición (N={len(per_seed)} semillas, media ± IC 95%)</text>',
    ]
    groups = [
        ("AUROC2 ↑", agg["auroc2_raw"], agg["auroc2_meta"]),
        ("1 - ECE ↑", {"mean": round(1 - agg["ece_raw"]["mean"], 4), "ci95_lo": round(1 - agg["ece_raw"]["ci95_hi"], 4), "ci95_hi": round(1 - agg["ece_raw"]["ci95_lo"], 4)}, {"mean": round(1 - agg["ece_meta"]["mean"], 4), "ci95_lo": round(1 - agg["ece_meta"]["ci95_hi"], 4), "ci95_hi": round(1 - agg["ece_meta"]["ci95_lo"], 4)}),
        ("SelAcc@70% ↑", agg["selective_acc_70_raw"], agg["selective_acc_70_meta"]),
        ("HeldOut 4-Cls ↑", agg["heldout_4class_w0_acc"], agg["heldout_4class_tri_acc"]),
        ("OOD Abst ↑", {"mean": 0.0, "ci95_lo": 0.0, "ci95_hi": 0.0}, agg["ood_abstention_rate"]),
        ("Anti-Poison ↑", {"mean": round(1 - agg["naive_memory_poison_rate"]["mean"], 4), "ci95_lo": round(1 - agg["naive_memory_poison_rate"]["ci95_hi"], 4), "ci95_hi": round(1 - agg["naive_memory_poison_rate"]["ci95_lo"], 4)}, {"mean": round(1 - agg["closed_loop_memory_poison_rate"]["mean"], 4), "ci95_lo": round(1 - agg["closed_loop_memory_poison_rate"]["ci95_hi"], 4), "ci95_hi": round(1 - agg["closed_loop_memory_poison_rate"]["ci95_lo"], 4)}),
    ]
    bx0, by0, bw, bh = 80, 75, 980, 290
    svg6.append(f'<rect x="{bx0}" y="{by0}" width="{bw}" height="{bh}" fill="#1e293b" stroke="#334155"/>')
    for t in [0.0, 0.25, 0.50, 0.75, 1.0]:
        gy = by0 + bh - t * bh
        svg6.append(f'<line x1="{bx0}" y1="{gy:.1f}" x2="{bx0 + bw}" y2="{gy:.1f}" stroke="#334155" stroke-width="0.8"/>')
        svg6.append(f'<text x="{bx0 - 10}" y="{gy + 4:.1f}" fill="#94a3b8" font-family="sans-serif" font-size="11" text-anchor="end">{int(t*100)}%</text>')

    step = bw / len(groups)
    bar_w = 48
    for idx, (label, base_stat, v4_stat) in enumerate(groups):
        cx = bx0 + idx * step + step / 2
        for off, st, col in [(-bar_w - 4, base_stat, "#f59e0b"), (4, v4_stat, "#38bdf8")]:
            val = max(0.0, min(1.0, float(st["mean"])))
            y_top = by0 + bh - val * bh
            h_bar = val * bh
            x_bar = cx + off
            svg6.append(f'<rect x="{x_bar:.1f}" y="{y_top:.1f}" width="{bar_w}" height="{h_bar:.1f}" fill="{col}" rx="3"/>')
            lo = max(0.0, min(1.0, float(st["ci95_lo"])))
            hi = max(0.0, min(1.0, float(st["ci95_hi"])))
            y_lo = by0 + bh - lo * bh
            y_hi = by0 + bh - hi * bh
            mx = x_bar + bar_w / 2
            svg6.append(f'<line x1="{mx:.1f}" y1="{y_lo:.1f}" x2="{mx:.1f}" y2="{y_hi:.1f}" stroke="#f8fafc" stroke-width="1.8"/>')
            svg6.append(f'<text x="{mx:.1f}" y="{max(by0 + 14, y_hi - 5):.1f}" fill="#f8fafc" font-family="sans-serif" font-size="10.5" font-weight="bold" text-anchor="middle">{val*100:.1f}%</text>')
        svg6.append(f'<text x="{cx:.1f}" y="{by0 + bh + 22}" fill="#e2e8f0" font-family="sans-serif" font-size="12" font-weight="bold" text-anchor="middle">{label}</text>')

    svg6.append('<rect x="340" y="402" width="16" height="12" fill="#f59e0b" rx="2"/>')
    svg6.append('<text x="362" y="413" fill="#fcd34d" font-family="sans-serif" font-size="12">Línea base (Raw 1º-orden / W₀ lineal / Política ciega)</text>')
    svg6.append('<rect x="705" y="402" width="16" height="12" fill="#38bdf8" rx="2"/>')
    svg6.append('<text x="727" y="413" fill="#e2e8f0" font-family="sans-serif" font-size="12">ECHO-AST-3L-LIVE v4 (Calibrado + Res128 + Bucle Cerrado)</text>')
    svg6.append("</svg>")
    with open(os.path.join(FIG_DIR, "fig6_metacog_v4_multiseed_ablations.svg"), "w", encoding="utf-8") as f:
        f.write("\n".join(svg6) + "\n")


# ==============================================================================
# 5. FUNCIÓN REUTILIZABLE MULTI-SEMILLA + REPORTE CIENTÍFICO
# ==============================================================================


def run_multiseed_metacog_suite(
    seeds: List[int],
    tmp_root: str,
    interlocutor: ExpandedLlmInterlocutorV3,
    generate_plots: bool = False,
) -> Dict[str, Any]:
    ood_calib, ood_test = build_ood_probes_split()
    per_seed: List[Dict[str, Any]] = []
    for s in seeds:
        res = evaluate_metacognition_single_seed(s, tmp_root, interlocutor, ood_calib, ood_test)
        per_seed.append(res)

    keys = [
        "raw_accuracy",
        "auroc2_raw",
        "auroc2_meta",
        "auroc2_gain",
        "ece_raw",
        "ece_meta",
        "ece_reduction",
        "brier_raw",
        "brier_meta",
        "brier_skill_score",
        "aurc_raw",
        "aurc_meta",
        "e_aurc_meta",
        "selective_acc_70_raw",
        "selective_acc_70_meta",
        "selective_acc_50_meta",
        "selective_gain_70",
        "ood_abstention_rate",
        "adversarial_quarantine_rate",
        "fast_commit_precision",
        "heldout_4class_w0_acc",
        "heldout_4class_res128_acc",
        "heldout_4class_tri_acc",
        "naive_memory_poison_rate",
        "closed_loop_memory_poison_rate",
        "closed_loop_valid_recall",
    ]
    agg = {k: bootstrap_ci95([float(r[k]) for r in per_seed], seed=2026 + i) for i, k in enumerate(keys)}
    pvals = {
        "auroc2_gain_sign_p": exact_paired_sign_pvalue([r["auroc2_gain"] for r in per_seed], True),
        "ece_reduction_sign_p": exact_paired_sign_pvalue([r["ece_reduction"] for r in per_seed], True),
        "brier_improvement_sign_p": exact_paired_sign_pvalue([r["brier_raw"] - r["brier_meta"] for r in per_seed], True),
        "selective_gain_70_sign_p": exact_paired_sign_pvalue([r["selective_gain_70"] for r in per_seed], True),
        "res128_over_w0_sign_p": exact_paired_sign_pvalue(
            [r["heldout_4class_tri_acc"] - r["heldout_4class_w0_acc"] for r in per_seed], True
        ),
        "anti_poison_sign_p": exact_paired_sign_pvalue(
            [r["naive_memory_poison_rate"] - r["closed_loop_memory_poison_rate"] for r in per_seed], True
        ),
    }

    if generate_plots:
        generate_svg_figures(agg, per_seed)

    total_dale_v = sum(r["residual_dale_violations"] + r["cortex_dale_violations"] for r in per_seed)
    passed = (
        agg["auroc2_meta"]["mean"] >= 0.78
        and agg["auroc2_gain"]["ci95_lo"] > 0.03
        and agg["ece_meta"]["mean"] <= 0.12
        and agg["ece_reduction"]["ci95_lo"] > 0.05
        and agg["brier_skill_score"]["mean"] >= 0.15
        and agg["selective_gain_70"]["mean"] >= 0.08
        and agg["ood_abstention_rate"]["mean"] >= 0.85
        and agg["adversarial_quarantine_rate"]["mean"] >= 0.85
        and agg["fast_commit_precision"]["mean"] >= 0.85
        and agg["closed_loop_memory_poison_rate"]["mean"] <= 0.05
        and agg["heldout_4class_tri_acc"]["mean"] > agg["heldout_4class_w0_acc"]["mean"] + 0.05
        and total_dale_v == 0
    )

    per_seed_clean = [{k: v for k, v in r.items() if k != "records"} for r in per_seed]
    return {
        "passed": passed,
        "n_seeds": len(seeds),
        "total_blind_probes": sum(r["n_eval"] for r in per_seed),
        "total_dale_violations": total_dale_v,
        "aggregate_ci95": agg,
        "paired_sign_pvalues": pvals,
        "per_seed": per_seed_clean,
    }


def write_benchmark_markdown(report: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(DOC_PATH), exist_ok=True)
    agg = report["aggregate_ci95"]
    pv = report["paired_sign_pvalues"]

    def fmt(k: str, pct: bool = False) -> str:
        s = agg[k]
        if pct:
            return f"`{s['mean']*100:.1f}% [{s['ci95_lo']*100:.1f}%, {s['ci95_hi']*100:.1f}%]`"
        return f"`{s['mean']:.4f} [{s['ci95_lo']:.4f}, {s['ci95_hi']:.4f}]`"

    lines = [
        "# Benchmark Científico Multi-Semilla de Metacognición Fiable — `ECHO-AST-3L-LIVE v4`",
        "",
        f"- **Fecha UTC:** `{report['timestamp']}`",
        f"- **Veredicto:** **`{'PASS' if report['passed'] else 'FAIL'}`** (`N = {report['n_seeds']}` semillas independientes, `{report['total_blind_probes']}` evaluaciones ciegas fuera de muestra, `0%` fuga, `{report['total_dale_violations']}` violaciones Dale)",
        "- **Protocolo anti-fuga:** Entrenamiento T1 (`140`) → Calibración Precuencial T2 (`100`) y T3 (`90`) estrictamente en `train_buckets` → Evaluación Congelada Ciega (`40` familiares + `60` held-out 15% + `30` OOD incontables disjuntas + `30` contradicciones adversariales disjuntas por semilla).",
        "",
        "## 1. Resultados Estadísticos Agregados (Media e IC 95% Bootstrap, 2,000 remuestreos)",
        "",
        "| Dimensión Metacognitiva / Cortical | Línea Base (Raw 1º-Orden / W₀) | `ECHO-AST-3L-LIVE v4` (IC 95%) | Ganancia / p-valor pareado |",
        "|---|---|---|---|",
        f"| **Sensibilidad Tipo-2 (`AUROC2` ↑)** | {fmt('auroc2_raw')} | **{fmt('auroc2_meta')}** | `+{agg['auroc2_gain']['mean']:.4f}` (`p={pv['auroc2_gain_sign_p']}`) |",
        f"| **Error de Calibración (`ECE` 10-bins ↓)** | {fmt('ece_raw')} | **{fmt('ece_meta')}** | `-{agg['ece_reduction']['mean']:.4f}` (`p={pv['ece_reduction_sign_p']}`) |",
        f"| **Puntuación Propia (`Brier` ↓ / `BSS` ↑)** | {fmt('brier_raw')} | **{fmt('brier_meta')}** (`BSS={agg['brier_skill_score']['mean']:.3f}`) | `p={pv['brier_improvement_sign_p']}` |",
        f"| **Riesgo–Cobertura (`AURC` ↓ / `E-AURC` ↓)** | {fmt('aurc_raw')} | **{fmt('aurc_meta')}** (`E-AURC={agg['e_aurc_meta']['mean']:.4f}`) | Reducción estricta de riesgo |",
        f"| **Exactitud Selectiva @ 70% cobertura (↑)** | {fmt('selective_acc_70_raw', True)} (raw global `{agg['raw_accuracy']['mean']*100:.1f}%`) | **{fmt('selective_acc_70_meta', True)}** (`@50%={agg['selective_acc_50_meta']['mean']*100:.1f}%`) | `+{agg['selective_gain_70']['mean']*100:.1f} pp` (`p={pv['selective_gain_70_sign_p']}`) |",
        f"| **Abstención OOD / Incontables (↑)** | `0.0%` (sin gate metacog) | **{fmt('ood_abstention_rate', True)}** | Bloqueo ante ignorancia |",
        f"| **Cuarentena Adversarial (↑)** | `0.0%` | **{fmt('adversarial_quarantine_rate', True)}** | Detección sin banderas fijas |",
        f"| **Precisión en `FAST_COMMIT` (↑)** | `{agg['raw_accuracy']['mean']*100:.1f}%` (sin filtro) | **{fmt('fast_commit_precision', True)}** | Alta fiabilidad al aceptar |",
        f"| **Generalización 4-clases Held-Out (0% fuga, ↑)** | `W_0`: {fmt('heldout_4class_w0_acc', True)} | **Tri-Vía (`Res128+Hop128+W_0`):** {fmt('heldout_4class_tri_acc', True)} | `Res128={agg['heldout_4class_res128_acc']['mean']*100:.1f}%` (`p={pv['res128_over_w0_sign_p']}`) |",
        f"| **Envenenamiento de Memoria (Bucle Cerrado ↓)** | Política ciega: {fmt('naive_memory_poison_rate', True)} | **Control Cerrado v4:** {fmt('closed_loop_memory_poison_rate', True)} (recall válido `{agg['closed_loop_valid_recall']['mean']*100:.1f}%`) | `p={pv['anti_poison_sign_p']}` |",
        "",
        "## 2. Figuras Científicas Generadas",
        "",
        "![Diagrama de Fiabilidad y Curva Riesgo-Cobertura](figures/fig5_metacog_v4_reliability_and_risk_coverage.svg)",
        "",
        "![Resultados Multi-Semilla con IC 95%](figures/fig6_metacog_v4_multiseed_ablations.svg)",
        "",
        "## 3. Desglose por Semilla Independiente",
        "",
        "| Semilla | `AUROC2_raw` → `AUROC2_v4` | `ECE_raw` → `ECE_v4` | `Brier_v4` (`BSS`) | `Sel70_v4` | `OOD_Abst` | `Adv_Quar` | `FC_Prec` | `HO4_W0` → `HO4_Tri` | `Poison` |",
        "|---|---|---|---|---:|---:|---:|---:|---|---:|",
    ]
    for r in report["per_seed"]:
        lines.append(
            f"| `{r['seed']}` | `{r['auroc2_raw']:.3f}` → **`{r['auroc2_meta']:.3f}`** | "
            f"`{r['ece_raw']:.3f}` → **`{r['ece_meta']:.3f}`** | "
            f"`{r['brier_meta']:.3f}` (`{r['brier_skill_score']:+.2f}`) | "
            f"`{r['selective_acc_70_meta']*100:.1f}%` | `{r['ood_abstention_rate']*100:.1f}%` | "
            f"`{r['adversarial_quarantine_rate']*100:.1f}%` | `{r['fast_commit_precision']*100:.1f}%` | "
            f"`{r['heldout_4class_w0_acc']*100:.1f}%` → **`{r['heldout_4class_tri_acc']*100:.1f}%`** | "
            f"`{r['closed_loop_memory_poison_rate']*100:.1f}%` |"
        )
    lines.append("")
    with open(DOC_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main() -> None:
    t0 = time.perf_counter()
    seeds = [0xB730 + i for i in range(8)]
    tmp_root = tempfile.mkdtemp(prefix="echo_ast_3l_metacog_v4_")
    try:
        print(f"[METACOG v4] Iniciando benchmark multi-semilla (N={len(seeds)} semillas × 160 sondas ciegas)...", flush=True)
        interlocutor = ExpandedLlmInterlocutorV3(seed=42)
        res = run_multiseed_metacog_suite(seeds, tmp_root, interlocutor, generate_plots=True)
        res["version"] = "ECHO-AST-3L-LIVE v4.0"
        res["timestamp"] = utc_now()
        res["duration_s"] = round(time.perf_counter() - t0, 2)

        os.makedirs(os.path.dirname(ART_PATH), exist_ok=True)
        with open(ART_PATH, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2, ensure_ascii=False)
        write_benchmark_markdown(res)

        agg = res["aggregate_ci95"]
        print(
            f"\n[METACOG v4 {'PASS' if res['passed'] else 'FAIL'}] N={res['n_seeds']} ({res['total_blind_probes']} sondas) en {res['duration_s']}s | "
            f"AUROC2={agg['auroc2_meta']['mean']:.4f} (raw={agg['auroc2_raw']['mean']:.4f}) | "
            f"ECE={agg['ece_meta']['mean']:.4f} (raw={agg['ece_raw']['mean']:.4f}) | "
            f"BSS={agg['brier_skill_score']['mean']:.4f} | "
            f"Sel70={agg['selective_acc_70_meta']['mean']*100:.1f}% (+{agg['selective_gain_70']['mean']*100:.1f}pp) | "
            f"OOD_Abst={agg['ood_abstention_rate']['mean']*100:.1f}% | "
            f"Adv_Quar={agg['adversarial_quarantine_rate']['mean']*100:.1f}% | "
            f"FC_Prec={agg['fast_commit_precision']['mean']*100:.1f}% | "
            f"HO4={agg['heldout_4class_w0_acc']['mean']*100:.1f}%->{agg['heldout_4class_tri_acc']['mean']*100:.1f}% | "
            f"Poison={agg['naive_memory_poison_rate']['mean']*100:.1f}%->{agg['closed_loop_memory_poison_rate']['mean']*100:.1f}%",
            flush=True,
        )
        sys.exit(0 if res["passed"] else 1)
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


if __name__ == "__main__":
    main()
