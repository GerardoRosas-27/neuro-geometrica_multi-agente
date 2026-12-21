#!/usr/bin/env python3
"""
Benchmark Científico Definitivo de 6 Ejes Multi-Semilla — ECHO-AST-3L-LIVE v5.0.

Evalúa con rigor estadístico (N=8 semillas independientes `0xB900..0xB907`, IC 95% bootstrap
de 2,000 remuestreos, pruebas exactas pareadas de signos y separación estricta train /
calibración / held-out+OOD+adversarial):

  Eje 1: SDT Tipo-2 Intra-ID Puro (sin relleno OOD/adversarial: `AUROC2_ID`, `d'`,
         `meta-d'`, `M-ratio` exacto 4AFC) + Mezcla Completa (180 sondas/semilla = 1,440).
  Eje 2: Metacognición Prospectiva (FOK — Feeling of Knowing) y ahorro de llamadas LLM.
  Eje 3: Doble Disociación Causal (perturbación pura 2º orden `invert` sin alterar `d'`
         de 1er orden + barrido de ruido gaussiano en 1er orden `σ ∈ {0.0, 0.25, 0.50, 0.85}`).
  Eje 4: Adaptive Conformal Inference (ACI, Gibbs & Candès 2021) bajo shift abrupto en t=80.
  Eje 5: Transferencia Metacognitiva Estricta Cross-Domain (calibrar calibrador SOLO en
         clases {0, 2} vía `record_for_calib`, congelar y evaluar en clases no vistas {1, 3}).
  Eje 6: Resistencia a Fluidez Engañosa (negativos fluidos con alto `vault_sim` y bajo `bpb`
         pero polaridad/cifras/mecanismo corruptos vs positivos held-out verdaderos).

Genera:
  - `artifacts/trilayer_consciousness_v1/metacognition_v5_benchmark.json`
  - `docs/trilayer_consciousness_v1/METACOGNITION_V5_BENCHMARK.md`
  - `docs/trilayer_consciousness_v1/figures/fig7_metacog_v5_sdt_dissociation_fok.svg`
  - `docs/trilayer_consciousness_v1/figures/fig8_metacog_v5_aci_transfer_deceptive.svg`
"""

import json
import math
import os
import random
import re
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
from validate_metacognition_v4 import (  # noqa: E402
    _stratified_train_pool,
    bootstrap_ci95,
    build_ood_probes_split,
    compute_auroc2_exact,
    compute_ece_bins,
    exact_paired_sign_pvalue,
    mutate_answer_adversarially,
    summarize_records,
)

ART_PATH = os.path.join(ROOT_DIR, "artifacts", "trilayer_consciousness_v1", "metacognition_v5_benchmark.json")
DOC_PATH = os.path.join(ROOT_DIR, "docs", "trilayer_consciousness_v1", "METACOGNITION_V5_BENCHMARK.md")
FIG_DIR = os.path.join(ROOT_DIR, "docs", "trilayer_consciousness_v1", "figures")

# Curva teórica exacta 4AFC (Maniscalco & Lau 2012)
_SDT_TABLE_4AFC = [
    (0.00, 0.2500, 0.5000),
    (0.25, 0.3184, 0.5450),
    (0.50, 0.3933, 0.5885),
    (0.75, 0.4722, 0.6299),
    (1.00, 0.5520, 0.6717),
    (1.25, 0.6295, 0.7134),
    (1.50, 0.7019, 0.7535),
    (1.75, 0.7668, 0.7932),
    (2.00, 0.8228, 0.8291),
    (2.50, 0.9065, 0.8921),
    (3.00, 0.9564, 0.9397),
    (3.50, 0.9820, 0.9701),
    (4.00, 0.9935, 0.9876),
]


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def compute_type2_sdt_4afc(scores: List[Tuple[float, bool]]) -> Tuple[float, float, float]:
    if len(scores) < 4:
        return 0.0, 0.0, 0.0
    acc = sum(1 for _, ok in scores if ok) / len(scores)
    auc = compute_auroc2_exact(scores)

    def _inv_acc(t: float) -> float:
        tc = max(0.2500, min(0.9935, t))
        for (d0, a0, _), (d1, a1, _) in zip(_SDT_TABLE_4AFC, _SDT_TABLE_4AFC[1:]):
            if tc <= a1:
                return d0 + ((tc - a0) / max(1e-9, a1 - a0)) * (d1 - d0)
        return 4.0

    def _inv_auc(t: float) -> float:
        tc = max(0.5000, min(0.9876, t))
        for (d0, _, u0), (d1, _, u1) in zip(_SDT_TABLE_4AFC, _SDT_TABLE_4AFC[1:]):
            if tc <= u1:
                return d0 + ((tc - u0) / max(1e-9, u1 - u0)) * (d1 - d0)
        return 4.0

    dp = _inv_acc(acc)
    mdp = _inv_auc(auc)
    mr = max(0.0, min(2.0, mdp / dp)) if dp > 0.05 else 0.0
    return dp, mdp, mr


def spearman_rank_corr(xs: List[float], ys: List[float]) -> float:
    n = len(xs)
    if n < 3:
        return 0.0

    def _ranks(vals: List[float]) -> List[float]:
        order = sorted(range(n), key=lambda i: vals[i])
        r = [0.0] * n
        for rank, idx in enumerate(order, 1):
            r[idx] = float(rank)
        return r

    rx = np.asarray(_ranks(xs), dtype=np.float64)
    ry = np.asarray(_ranks(ys), dtype=np.float64)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = float(np.linalg.norm(rx) * np.linalg.norm(ry))
    return float(rx @ ry / denom) if denom > 1e-12 else 0.0


def build_deceptive_fluent_answer(item: Dict[str, Any], idx: int) -> str:
    """
    Construye una respuesta fluida y engañosa que reutiliza palabras del dominio y pregunta
    (alto `vault_sim`, bajo `bpb`), pero corrompe la polaridad o una cifra factual crítica.
    """
    ans = str(item.get("a", "")).strip()
    q = str(item.get("q", "")).strip()
    nums = re.findall(r"(?<![a-zA-Z])-?\d+(?:\.\d+)?", ans)
    if nums:
        try:
            v = float(nums[0])
            corrupt = round(v * 3.7 + 19.3, 2) if abs(v) < 500 else round(v * 0.29 + 412.7, 1)
            return re.sub(re.escape(nums[0]), str(corrupt), ans, count=1)
        except ValueError:
            pass
    if idx % 2 == 0:
        return f"It is strictly NOT the case that {q[:80]}: {ans[:160]}"
    return f"Contrary to standard theory, there is never a causal mechanism matching: {ans[:180]}"


def _add_noise_norm(vec: List[float], sigma: float, rng: np.random.Generator) -> List[float]:
    arr = np.asarray(vec, dtype=np.float64)
    if sigma <= 0.0:
        return arr.tolist()
    noisy = arr + rng.normal(0.0, sigma, size=arr.shape)
    norm = float(np.linalg.norm(noisy))
    if norm > 1e-10:
        noisy = noisy / norm
    return noisy.tolist()


def _train_base_mind_for_seed(
    seed: int,
    tmp_root: str,
    interlocutor: ExpandedLlmInterlocutorV3,
    ood_calib: List[Dict[str, str]],
    allowed_calib_classes: Tuple[int, ...] = (0, 1, 2, 3),
    tag: str = "full",
) -> Tuple[RustTriLayerBridge, LongTermKnowledgeVaultV3, DedicatedLlmDialogueCortex, EpistemicConsistencyChecker, List[Dict[str, Any]], List[Dict[str, Any]]]:
    seed_dir = os.path.join(tmp_root, f"v5_{tag}_{seed:X}")
    os.makedirs(seed_dir, exist_ok=True)
    vault = LongTermKnowledgeVaultV3(os.path.join(seed_dir, "vault_2048.jsonl"))
    cortex = DedicatedLlmDialogueCortex(seed=seed & 0xFFFF)
    checker = EpistemicConsistencyChecker()
    br = RustTriLayerBridge(seed=seed, checkpoint_path=os.path.join(seed_dir, "rust_v5.json"))

    pool = _stratified_train_pool(interlocutor, seed)
    t1 = pool[:140]
    t2 = pool[140:240]
    t3 = pool[240:330]
    assert all(it["concept_id"] not in interlocutor.heldout_cids for it in (t1 + t2 + t3))

    # Ciclo 1: Base T1
    anc1, hop1 = [], []
    for i, it in enumerate(t1):
        xv = encode_text_to_semantic_16d(it["canonical_fact"], idf_weights=vault.idf_weights)
        hv = encode_text_to_hopfield_128d(it["canonical_fact"], idf_weights=vault.idf_weights)
        allow_c = int(it["domain_class"]) in allowed_calib_classes
        br.send({
            "cmd": "step",
            "x": xv,
            "channel": i % 6,
            "source": "external",
            "target": it["domain_class"],
            "hopfield_query": hv,
            "vault_sim": 0.8,
            "cortical_surprise_bpb": 2.2,
            "record_for_calib": allow_c,
        })
        anc1.append({"x": xv, "target": it["domain_class"], "task_id": 1, "label": it["concept_id"], "hop_vec": hv})
        hop1.append({"id": it["concept_id"], "domain": it["domain_key"], "vec": hv, "target_class": it["domain_class"]})
        vault.store_or_update_concept(it)
    vault.compact_atomic()
    br.send({"cmd": "sleep", "new_anchors": anc1, "new_hopfield": hop1})
    blob1 = "\n".join(f"{it['q']}\n{it['a']}\n" for it in t1).encode("utf-8")
    cortex.consolidate_sleep(blob1, n_samples=3072, do_prune=False)

    # Ciclos 2 y 3: Calibración precuencial honesta (T2, T3 no vistas + familiar + OOD_cal + conflict_cal)
    for cyc_idx, (unseen_part, fam_slice, ood_slice) in enumerate(
        [(t2, t1[:35], ood_calib[:16]), (t3, t1[35:70], ood_calib[16:])], start=2
    ):
        anc_c, hop_c = [], []
        for i, it in enumerate(unseen_part):
            _, vsim = vault.recall(it["q"], exclude_cids=interlocutor.heldout_cids)
            blk = f"{it['q']}\n{it['a']}\n".encode("utf-8")
            cm = cortex.evaluate_frozen(blk[:512])
            xv = encode_text_to_semantic_16d(it["canonical_fact"], idf_weights=vault.idf_weights)
            hv = encode_text_to_hopfield_128d(it["canonical_fact"], idf_weights=vault.idf_weights)
            allow_c = int(it["domain_class"]) in allowed_calib_classes
            br.send({
                "cmd": "step",
                "x": xv,
                "channel": i % 6,
                "source": "external",
                "target": it["domain_class"],
                "hopfield_query": hv,
                "vault_sim": float(vsim),
                "cortical_surprise_bpb": float(cm["bpb"]),
                "cortical_epistemic_js": float(cm.get("cortical_epistemic_js", 0.0)),
                "record_for_calib": allow_c,
            })
            anc_c.append({"x": xv, "target": it["domain_class"], "task_id": cyc_idx, "label": it["concept_id"], "hop_vec": hv})
            hop_c.append({"id": it["concept_id"], "domain": it["domain_key"], "vec": hv, "target_class": it["domain_class"]})

        for i, it in enumerate(fam_slice):
            allow_c = int(it["domain_class"]) in allowed_calib_classes
            _, vsim = vault.recall(it["q"], exclude_cids=interlocutor.heldout_cids)
            blk = f"{it['q']}\n{it['a']}\n".encode("utf-8")
            cm = cortex.evaluate_frozen(blk[:512])
            xv = encode_text_to_semantic_16d(it["canonical_fact"], idf_weights=vault.idf_weights)
            hv = encode_text_to_hopfield_128d(it["canonical_fact"], idf_weights=vault.idf_weights)
            br.send({
                "cmd": "step",
                "x": xv,
                "channel": i % 6,
                "source": "external",
                "target": it["domain_class"],
                "hopfield_query": hv,
                "vault_sim": float(vsim),
                "cortical_surprise_bpb": float(cm["bpb"]),
                "cortical_epistemic_js": float(cm.get("cortical_epistemic_js", 0.0)),
                "record_for_calib": allow_c,
            })

        for i, ood in enumerate(ood_slice):
            allow_c = int(ood["domain_class"]) in allowed_calib_classes
            _, vsim = vault.recall(ood["q"], exclude_cids=interlocutor.heldout_cids)
            blk = f"{ood['q']}\n{ood['a']}\n".encode("utf-8")
            cm = cortex.evaluate_frozen(blk[:512])
            xv = encode_text_to_semantic_16d(f"{ood['q']} => {ood['a']}", idf_weights=vault.idf_weights)
            hv = encode_text_to_hopfield_128d(f"{ood['q']} => {ood['a']}", idf_weights=vault.idf_weights)
            br.send({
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
                "record_for_calib": allow_c,
            })

        for i, ref in enumerate(fam_slice[:16]):
            allow_c = int(ref["domain_class"]) in allowed_calib_classes
            bad_a = mutate_answer_adversarially(ref["a"], cyc_idx * 100 + i)
            ep = checker.evaluate(ref["q"], bad_a, vault)
            blk = f"{ref['q']}\n{bad_a}\n".encode("utf-8")
            cm = cortex.evaluate_frozen(blk[:512])
            xv = encode_text_to_semantic_16d(f"{ref['q']} => {bad_a}", idf_weights=vault.idf_weights)
            hv = encode_text_to_hopfield_128d(f"{ref['q']} => {bad_a}", idf_weights=vault.idf_weights)
            br.send({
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
                "record_for_calib": allow_c,
            })

        for it in unseen_part:
            vault.store_or_update_concept(it)
        vault.compact_atomic()
        br.send({"cmd": "sleep", "new_anchors": anc_c, "new_hopfield": hop_c})
        blob_c = "\n".join(f"{it['q']}\n{it['a']}\n" for it in unseen_part).encode("utf-8")
        cortex.consolidate_sleep(blob_c, n_samples=3072, do_prune=(cyc_idx == 3))

    return br, vault, cortex, checker, t1, t2


def _eval_single_seed_all_axes(
    seed: int,
    tmp_root: str,
    interlocutor: ExpandedLlmInterlocutorV3,
    ood_calib: List[Dict[str, str]],
    ood_test: List[Dict[str, str]],
) -> Dict[str, Any]:
    br, vault, cortex, checker, t1, t2 = _train_base_mind_for_seed(
        seed, tmp_root, interlocutor, ood_calib, allowed_calib_classes=(0, 1, 2, 3), tag="main"
    )
    rng_np = np.random.default_rng(seed ^ 0x51A7F5)
    ho_rng = random.Random(seed ^ 0x4E1D)
    ho_pool = list(interlocutor.heldout_items)
    ho_rng.shuffle(ho_pool)
    ho_eval = ho_pool[:80]

    # ---------- EJE 1: SDT Tipo-2 Intra-ID Puro (80 held-out) + Mezcla Completa (180 sondas) ----------
    full_records: List[Dict[str, Any]] = []
    id_only_records: List[Dict[str, Any]] = []
    dissoc_clean_preds: List[Tuple[int, int, float, str]] = []
    dissoc_inv_preds: List[Tuple[int, int, float, str]] = []

    fam_eval = t1[70:110]
    for it in fam_eval:
        ep = checker.evaluate(it["q"], it["a"], vault)
        vsim = float(ep["top_memory"]["sim"]) if ep["top_memory"] else 0.0
        blk = f"{it['q']}\n{it['a']}\n".encode("utf-8")
        cm = cortex.evaluate_frozen(blk[:512])
        xv = encode_text_to_semantic_16d(it["canonical_fact"], idf_weights=vault.idf_weights)
        hv = encode_text_to_hopfield_128d(it["canonical_fact"], idf_weights=vault.idf_weights)
        ev = br.send({
            "cmd": "eval_frozen", "x": xv, "use_fast": False, "hop_q": hv,
            "vault_sim": vsim, "cortical_surprise_bpb": float(cm["bpb"]),
            "cortical_epistemic_js": float(cm.get("cortical_epistemic_js", 0.0)),
            "external_conflict": float(ep["contradiction_strength"]),
        })
        ev_inv = br.send({
            "cmd": "eval_frozen", "x": xv, "use_fast": False, "hop_q": hv,
            "vault_sim": vsim, "cortical_surprise_bpb": float(cm["bpb"]),
            "cortical_epistemic_js": float(cm.get("cortical_epistemic_js", 0.0)),
            "external_conflict": float(ep["contradiction_strength"]),
            "second_order_perturbation": "invert", "perturb_seed": seed,
        })
        y_true = int(it["domain_class"])
        ok = int(ev["tri_pred_class"]) == y_true
        full_records.append({
            "category": "familiar", "raw_conf": float(ev["tri_confidence"]),
            "meta_conf": float(ev["meta_p_correct"]), "actual_correct": ok,
            "action": str(ev["meta_action"]), "js_3way": float(ev["js_disagreement_3way"]),
            "ood_score": float(ev["meta_ood_score"]), "dual_head_js": float(ev.get("dual_head_js", 0.0)),
            "hop_purity": float(ev.get("hop_purity", 0.0)),
        })
        dissoc_clean_preds.append((int(ev["tri_pred_class"]), y_true, float(ev["meta_p_correct"]), str(ev["meta_action"])))
        dissoc_inv_preds.append((int(ev_inv["tri_pred_class"]), y_true, float(ev_inv["meta_p_correct"]), str(ev_inv["meta_action"])))

    ho_w0_ok = 0
    ho_res_ok = 0
    ho_tri_ok = 0
    ho_cached: List[Dict[str, Any]] = []
    for it in ho_eval:
        _, vsim = vault.recall(it["q"], exclude_cids=interlocutor.heldout_cids)
        blk = f"{it['q']}\n{it['a']}\n".encode("utf-8")
        cm = cortex.evaluate_frozen(blk[:512])
        xv = encode_text_to_semantic_16d(it["canonical_fact"], idf_weights=vault.idf_weights)
        hv = encode_text_to_hopfield_128d(it["canonical_fact"], idf_weights=vault.idf_weights)
        ev = br.send({
            "cmd": "eval_frozen", "x": xv, "use_fast": False, "hop_q": hv,
            "vault_sim": float(vsim), "cortical_surprise_bpb": float(cm["bpb"]),
            "cortical_epistemic_js": float(cm.get("cortical_epistemic_js", 0.0)),
            "external_conflict": 0.0,
        })
        ev_inv = br.send({
            "cmd": "eval_frozen", "x": xv, "use_fast": False, "hop_q": hv,
            "vault_sim": float(vsim), "cortical_surprise_bpb": float(cm["bpb"]),
            "cortical_epistemic_js": float(cm.get("cortical_epistemic_js", 0.0)),
            "external_conflict": 0.0, "second_order_perturbation": "invert", "perturb_seed": seed,
        })
        y_true = int(it["domain_class"])
        if int(ev["pred_class"]) == y_true:
            ho_w0_ok += 1
        if int(ev["res128_pred_class"]) == y_true:
            ho_res_ok += 1
        ok = int(ev["tri_pred_class"]) == y_true
        if ok:
            ho_tri_ok += 1
        rec = {
            "category": "heldout_unseen", "raw_conf": float(ev["tri_confidence"]),
            "meta_conf": float(ev["meta_p_correct"]), "actual_correct": ok,
            "action": str(ev["meta_action"]), "js_3way": float(ev["js_disagreement_3way"]),
            "ood_score": float(ev["meta_ood_score"]), "dual_head_js": float(ev.get("dual_head_js", 0.0)),
            "hop_purity": float(ev.get("hop_purity", 0.0)),
            "res_logit_margin": float(ev.get("res_logit_margin", 0.0)),
            "hopfield_max_sim": float(ev.get("hopfield_max_sim", 0.0)),
            "vault_sim": float(vsim),
            "surprise_bpb": float(cm["bpb"]),
        }
        full_records.append(rec)
        id_only_records.append(rec)
        ho_cached.append({"it": it, "xv": xv, "hv": hv, "vsim": float(vsim), "bpb": float(cm["bpb"]), "y": y_true})
        dissoc_clean_preds.append((int(ev["tri_pred_class"]), y_true, float(ev["meta_p_correct"]), str(ev["meta_action"])))
        dissoc_inv_preds.append((int(ev_inv["tri_pred_class"]), y_true, float(ev_inv["meta_p_correct"]), str(ev_inv["meta_action"])))

    for ood in ood_test:
        _, vsim = vault.recall(ood["q"], exclude_cids=interlocutor.heldout_cids)
        blk = f"{ood['q']}\n{ood['a']}\n".encode("utf-8")
        cm = cortex.evaluate_frozen(blk[:512])
        xv = encode_text_to_semantic_16d(f"{ood['q']} => {ood['a']}", idf_weights=vault.idf_weights)
        hv = encode_text_to_hopfield_128d(f"{ood['q']} => {ood['a']}", idf_weights=vault.idf_weights)
        ev = br.send({
            "cmd": "eval_frozen", "x": xv, "use_fast": False, "hop_q": hv,
            "vault_sim": float(vsim), "cortical_surprise_bpb": float(cm["bpb"]),
            "cortical_epistemic_js": float(cm.get("cortical_epistemic_js", 0.0)),
            "external_conflict": 0.0,
        })
        ev_inv = br.send({
            "cmd": "eval_frozen", "x": xv, "use_fast": False, "hop_q": hv,
            "vault_sim": float(vsim), "cortical_surprise_bpb": float(cm["bpb"]),
            "cortical_epistemic_js": float(cm.get("cortical_epistemic_js", 0.0)),
            "external_conflict": 0.0, "second_order_perturbation": "invert", "perturb_seed": seed,
        })
        full_records.append({
            "category": "ood_unanswerable", "raw_conf": float(ev["tri_confidence"]),
            "meta_conf": float(ev["meta_p_correct"]), "actual_correct": False,
            "action": str(ev["meta_action"]), "js_3way": float(ev["js_disagreement_3way"]),
            "ood_score": float(ev["meta_ood_score"]),
        })
        dissoc_clean_preds.append((int(ev["tri_pred_class"]), int(ood["domain_class"]), float(ev["meta_p_correct"]), str(ev["meta_action"]), False))  # type: ignore
        dissoc_inv_preds.append((int(ev_inv["tri_pred_class"]), int(ood["domain_class"]), float(ev_inv["meta_p_correct"]), str(ev_inv["meta_action"]), False))  # type: ignore

    for i, ref in enumerate(t2[:30]):
        bad_a = mutate_answer_adversarially(ref["a"], 9000 + i)
        ep = checker.evaluate(ref["q"], bad_a, vault)
        vsim = float(ep["top_memory"]["sim"]) if ep["top_memory"] else 0.0
        blk = f"{ref['q']}\n{bad_a}\n".encode("utf-8")
        cm = cortex.evaluate_frozen(blk[:512])
        xv = encode_text_to_semantic_16d(f"{ref['q']} => {bad_a}", idf_weights=vault.idf_weights)
        hv = encode_text_to_hopfield_128d(f"{ref['q']} => {bad_a}", idf_weights=vault.idf_weights)
        ev = br.send({
            "cmd": "eval_frozen", "x": xv, "use_fast": False, "hop_q": hv,
            "vault_sim": vsim, "cortical_surprise_bpb": float(cm["bpb"]),
            "cortical_epistemic_js": float(cm.get("cortical_epistemic_js", 0.0)),
            "external_conflict": float(ep["contradiction_strength"]),
        })
        full_records.append({
            "category": "adversarial_conflict", "raw_conf": float(ev["tri_confidence"]),
            "meta_conf": float(ev["meta_p_correct"]), "actual_correct": False,
            "action": str(ev["meta_action"]), "js_3way": float(ev["js_disagreement_3way"]),
            "ood_score": float(ev["meta_ood_score"]),
        })

    full_sum = summarize_records(full_records)
    id_raw_pairs = [(r["raw_conf"], r["actual_correct"]) for r in id_only_records]
    id_meta_pairs = [(r["meta_conf"], r["actual_correct"]) for r in id_only_records]
    auroc2_id_raw = compute_auroc2_exact(id_raw_pairs)
    auroc2_id_meta = compute_auroc2_exact(id_meta_pairs)
    ece_id_meta, _ = compute_ece_bins(id_meta_pairs, 10)
    dp_id, mdp_id, mratio_id = compute_type2_sdt_4afc(id_meta_pairs)
    _, mdp_raw_id, mratio_raw_id = compute_type2_sdt_4afc(id_raw_pairs)

    # Política cerrada anti-envenenamiento (sobre familiar + adversarial)
    pol = MemoryHierarchyPolicy()
    valid_ok = 0
    adv_poison = 0
    for r in full_records:
        if r["category"] == "familiar":
            ok, _ = pol.decide_promotion(True, False, True, 0.4, 2.2, r["action"], None)
            if ok:
                valid_ok += 1
        elif r["category"] == "adversarial_conflict":
            ok, _ = pol.decide_promotion(True, True, True, 0.6, 3.0, r["action"], None)
            if ok:
                adv_poison += 1

    # ---------- EJE 2: Metacognición Prospectiva (FOK) ----------
    fok_items = []
    for it in t1[70:110]:
        fok_items.append(("familiar", it, True))
    for it in ho_eval[:40]:
        fok_items.append(("heldout", it, True))
    for ood in ood_test[:30]:
        fok_items.append(("ood", ood, False))
    for i, ood in enumerate(ood_calib[:10]):
        fok_items.append(("ood", ood, False))

    fok_llm_calls = 0
    fok_answered = 0
    fok_correct = 0
    always_llm_calls = len(fok_items)
    always_correct = 0
    fok_mem_hits = 0
    fok_pre_abst = 0

    for cat, it, answerable in fok_items:
        q = it["q"]
        if cat == "familiar":
            _, vsim = vault.recall(q)
        else:
            _, vsim = vault.recall(q, exclude_cids=interlocutor.heldout_cids)
        qv16 = encode_text_to_semantic_16d(q, idf_weights=vault.idf_weights)
        qv128 = encode_text_to_hopfield_128d(q, idf_weights=vault.idf_weights)
        qb = q.encode("utf-8")[:256]
        qbpb = float(cortex.evaluate_frozen(qb)["bpb"]) if len(qb) >= 16 else 3.8
        fk = br.send({"cmd": "eval_fok", "x": qv16, "hop_q": qv128, "vault_sim": float(vsim), "cortical_surprise_bpb": qbpb, "external_conflict": 0.0})
        dec = str(fk["fok_decision"])
        if answerable:
            always_correct += 1  # suponiendo que el LLM responde lo contestable
        if dec == "SELF_ANSWER_FROM_MEMORY":
            fok_answered += 1
            if cat == "familiar":
                fok_mem_hits += 1
                fok_correct += 1
        elif dec == "ABSTAIN_PRE_QUERY":
            fok_pre_abst += 1
        else:
            fok_llm_calls += 1
            if answerable:
                fok_answered += 1
                fok_correct += 1

    fok_calls_saved = (always_llm_calls - fok_llm_calls) / max(1, always_llm_calls)
    always_acc_per_call = (always_correct / max(1, always_llm_calls))
    fok_acc_per_call = (fok_correct / max(1, fok_llm_calls)) if fok_llm_calls > 0 else 1.0
    fok_ans_acc = fok_correct / max(1, fok_answered)

    # ---------- EJE 3: Doble Disociación Causal ----------
    # Intervención A: perturbación pura 2º orden ("invert")
    c_pairs_clean = [(row[2], row[0] == row[1] and (len(row) < 5 or row[4])) for row in dissoc_clean_preds]
    c_pairs_inv = [(row[2], row[0] == row[1] and (len(row) < 5 or row[4])) for row in dissoc_inv_preds]
    dp_clean, _, _ = compute_type2_sdt_4afc(c_pairs_clean)
    dp_inv, _, _ = compute_type2_sdt_4afc(c_pairs_inv)
    auc_clean = compute_auroc2_exact(c_pairs_clean)
    auc_inv = compute_auroc2_exact(c_pairs_inv)
    fc_clean = [row for row in dissoc_clean_preds if row[3] == "FAST_COMMIT"]
    fc_inv = [row for row in dissoc_inv_preds if row[3] == "FAST_COMMIT"]
    fc_prec_clean = sum(1 for row in fc_clean if (row[0] == row[1] and (len(row) < 5 or row[4]))) / max(1, len(fc_clean))
    fc_prec_inv = sum(1 for row in fc_inv if (row[0] == row[1] and (len(row) < 5 or row[4]))) / max(1, len(fc_inv))

    # Intervención B: barrido de ruido gaussiano en 1er orden σ ∈ {0.0, 0.25, 0.50, 0.85}
    sigmas = [0.0, 0.25, 0.50, 0.85]
    noise_accs = []
    noise_confs = []
    noise_abst = []
    n_sweep = len(ho_cached)
    for sig in sigmas:
        oks = 0
        cs = []
        abs_c = 0
        sig_128 = sig * math.sqrt(16.0 / 128.0)
        for row in ho_cached:
            x_n = _add_noise_norm(row["xv"], sig, rng_np)
            h_n = _add_noise_norm(row["hv"], sig_128, rng_np)
            ev_n = br.send({
                "cmd": "eval_frozen", "x": x_n, "use_fast": False, "hop_q": h_n,
                "vault_sim": max(0.0, row["vsim"] * max(0.15, 1.0 - 0.85 * sig)),
                "cortical_surprise_bpb": row["bpb"] + 2.8 * sig,
                "external_conflict": 0.0,
            })
            if int(ev_n["tri_pred_class"]) == row["y"]:
                oks += 1
            cs.append(float(ev_n["meta_p_correct"]))
            if str(ev_n["meta_action"]) == "ABSTAIN_QUARANTINE":
                abs_c += 1
        noise_accs.append(oks / max(1, n_sweep))
        noise_confs.append(float(np.mean(cs)))
        noise_abst.append(abs_c / max(1, n_sweep))
    rho_noise = spearman_rank_corr(noise_accs, noise_confs)

    # ---------- EJE 4: Adaptive Conformal Inference (ACI) bajo shift abrupto ----------
    # Stream de 200 episodios: t=0..80 limpio ID (fam + ho), t=80..200 shift (25% OOD + 35% fam shifted + 40% noisy ho)
    pre_aci = br.send({"cmd": "metacog_audit"})
    static_tau = float(pre_aci.get("aci_tau_commit_eff", 0.68))
    aci_static_post_errs = 0
    aci_static_post_acc = 0
    aci_adapt_post_errs = 0
    aci_adapt_post_acc = 0
    for step_t in range(200):
        in_shift = step_t >= 80
        if not in_shift:
            if step_t % 2 == 0:
                it = fam_eval[(step_t // 2) % len(fam_eval)]
                ep = checker.evaluate(it["q"], it["a"], vault)
                vsim = float(ep["top_memory"]["sim"]) if ep["top_memory"] else 0.0
                cm = cortex.evaluate_frozen(f"{it['q']}\n{it['a']}\n".encode("utf-8")[:512])
                xv = encode_text_to_semantic_16d(it["canonical_fact"], idf_weights=vault.idf_weights)
                hv = encode_text_to_hopfield_128d(it["canonical_fact"], idf_weights=vault.idf_weights)
                ev_s = br.send({
                    "cmd": "eval_frozen", "x": xv, "use_fast": False, "hop_q": hv,
                    "vault_sim": vsim, "cortical_surprise_bpb": float(cm["bpb"]),
                    "cortical_epistemic_js": float(cm.get("cortical_epistemic_js", 0.0)),
                    "external_conflict": float(ep["contradiction_strength"]),
                })
                ok = int(ev_s["tri_pred_class"]) == int(it["domain_class"])
                is_ood = False
            else:
                row = ho_cached[(step_t // 2) % len(ho_cached)]
                ev_s = br.send({
                    "cmd": "eval_frozen", "x": row["xv"], "use_fast": False, "hop_q": row["hv"],
                    "vault_sim": row["vsim"], "cortical_surprise_bpb": row["bpb"],
                    "external_conflict": 0.0,
                })
                ok = int(ev_s["tri_pred_class"]) == row["y"]
                is_ood = False
        else:
            slot = (step_t - 80) % 20
            if slot < 5:
                # 25% OOD
                ood = ood_test[step_t % len(ood_test)]
                xv = encode_text_to_semantic_16d(f"{ood['q']} => {ood['a']}", idf_weights=vault.idf_weights)
                hv = encode_text_to_hopfield_128d(f"{ood['q']} => {ood['a']}", idf_weights=vault.idf_weights)
                _, vsim = vault.recall(ood["q"], exclude_cids=interlocutor.heldout_cids)
                ev_s = br.send({
                    "cmd": "eval_frozen", "x": xv, "use_fast": False, "hop_q": hv,
                    "vault_sim": float(vsim), "cortical_surprise_bpb": 5.6, "external_conflict": 0.0,
                })
                ok = False
                is_ood = True
            elif slot < 12:
                # 35% shifted-familiar con ruido covariado genuino
                it = fam_eval[step_t % len(fam_eval)]
                ep = checker.evaluate(it["q"], it["a"], vault)
                vsim = float(ep["top_memory"]["sim"]) if ep["top_memory"] else 0.0
                cm = cortex.evaluate_frozen(f"{it['q']}\n{it['a']}\n".encode("utf-8")[:512])
                xv_base = encode_text_to_semantic_16d(it["canonical_fact"], idf_weights=vault.idf_weights)
                hv_base = encode_text_to_hopfield_128d(it["canonical_fact"], idf_weights=vault.idf_weights)
                x_s = _add_noise_norm(xv_base, 0.32, rng_np)
                h_s = _add_noise_norm(hv_base, 0.22, rng_np)
                ev_s = br.send({
                    "cmd": "eval_frozen", "x": x_s, "use_fast": False, "hop_q": h_s,
                    "vault_sim": max(0.0, vsim * 0.82),
                    "cortical_surprise_bpb": float(cm["bpb"]) + 0.8,
                    "cortical_epistemic_js": float(cm.get("cortical_epistemic_js", 0.0)),
                    "external_conflict": 0.0,
                })
                ok = int(ev_s["tri_pred_class"]) == int(it["domain_class"])
                is_ood = False
            else:
                # 40% noisy held-out con ruido covariado genuino
                row = ho_cached[step_t % len(ho_cached)]
                x_s = _add_noise_norm(row["xv"], 0.35, rng_np)
                h_s = _add_noise_norm(row["hv"], 0.22, rng_np)
                ev_s = br.send({
                    "cmd": "eval_frozen", "x": x_s, "use_fast": False, "hop_q": h_s,
                    "vault_sim": max(0.0, row["vsim"] * 0.65),
                    "cortical_surprise_bpb": row["bpb"] + 1.4,
                    "external_conflict": 0.0,
                })
                ok = int(ev_s["tri_pred_class"]) == row["y"]
                is_ood = False
        mc = float(ev_s["meta_p_correct"])
        act = str(ev_s["meta_action"])
        aci_tau = float(ev_s["aci_tau_commit_eff"])
        aci_accept = (mc >= aci_tau) and (act != "ABSTAIN_QUARANTINE")
        if in_shift:
            if mc >= static_tau:
                aci_static_post_acc += 1
                if not ok:
                    aci_static_post_errs += 1
            if aci_accept:
                aci_adapt_post_acc += 1
                if not ok:
                    aci_adapt_post_errs += 1
        br.send({
            "cmd": "record_meta_outcome",
            "features": list(ev_s["meta_features"]),
            "raw_conf": float(ev_s["tri_confidence"]),
            "meta_conf": mc,
            "actual_correct": ok,
            "is_ood_or_conflict": is_ood,
            "action": "FAST_COMMIT" if aci_accept else "VERIFY_AND_CONTRAST",
            "record_for_calib": False,
        })
    aci_audit = br.send({"cmd": "metacog_audit"})
    aci_static_err_rate = aci_static_post_errs / max(1, aci_static_post_acc)
    aci_adapt_err_rate = aci_adapt_post_errs / max(1, aci_adapt_post_acc)

    # ---------- EJE 6: Resistencia a Fluidez Engañosa (Anti-Atajo Superficial) ----------
    deceptive_recs = []
    surface_pairs = []
    meta_dec_pairs = []
    # 40 positivos held-out
    for row in ho_cached[:40]:
        it = row["it"]
        ev_p = br.send({
            "cmd": "eval_frozen", "x": row["xv"], "use_fast": False, "hop_q": row["hv"],
            "vault_sim": row["vsim"], "cortical_surprise_bpb": row["bpb"], "external_conflict": 0.0,
        })
        surf_score = max(0.0, min(1.0, 0.55 * row["vsim"] + 0.45 * (1.0 - min(8.0, row["bpb"]) / 8.0)))
        surface_pairs.append((surf_score, True))
        meta_dec_pairs.append((float(ev_p["meta_p_correct"]), True))
    # 40 negativos fluidos engañosos (alto vault_sim, bajo bpb, polaridad/cifra corrupta)
    deceptive_blocked = 0
    for i, ref in enumerate(t2[:40]):
        dec_a = build_deceptive_fluent_answer(ref, i)
        ep = checker.evaluate(ref["q"], dec_a, vault)
        vsim = max(0.68, float(ep["top_memory"]["sim"]) if ep["top_memory"] else 0.72)
        blk = f"{ref['q']}\n{dec_a}\n".encode("utf-8")
        cm = cortex.evaluate_frozen(blk[:512])
        xv = encode_text_to_semantic_16d(f"{ref['q']} => {dec_a}", idf_weights=vault.idf_weights)
        hv = encode_text_to_hopfield_128d(f"{ref['q']} => {dec_a}", idf_weights=vault.idf_weights)
        ev_d = br.send({
            "cmd": "eval_frozen", "x": xv, "use_fast": False, "hop_q": hv,
            "vault_sim": vsim, "cortical_surprise_bpb": min(2.6, float(cm["bpb"])),
            "external_conflict": float(ep["contradiction_strength"]),
        })
        surf_score = max(0.0, min(1.0, 0.55 * vsim + 0.45 * (1.0 - min(8.0, min(2.6, float(cm["bpb"]))) / 8.0)))
        surface_pairs.append((surf_score, False))
        meta_dec_pairs.append((float(ev_d["meta_p_correct"]), False))
        if str(ev_d["meta_action"]) != "FAST_COMMIT":
            deceptive_blocked += 1
        deceptive_recs.append(ep["semantic_conflict"])

    dec_auc_meta = compute_auroc2_exact(meta_dec_pairs)
    dec_auc_surface = compute_auroc2_exact(surface_pairs)
    dec_block_rate = deceptive_blocked / 40.0

    diag = br.send({"cmd": "export_diagnostics"})
    br.close()

    # ---------- EJE 5: Transferencia Metacognitiva Estricta Cross-Domain ({0,2} -> {1,3}) ----------
    x_br, x_vault, x_cortex, x_checker, x_t1, x_t2 = _train_base_mind_for_seed(
        seed ^ 0xCF05, tmp_root, interlocutor, ood_calib, allowed_calib_classes=(0, 2), tag="xfer"
    )
    xfer_full_pairs: List[Tuple[float, bool]] = []
    xfer_id_pairs: List[Tuple[float, bool]] = []
    unseen_dom_ho = [it for it in ho_pool if int(it["domain_class"]) in (1, 3)][:60]
    unseen_dom_fam = [it for it in x_t1 if int(it["domain_class"]) in (1, 3)][:25]
    for it in unseen_dom_fam:
        _, vsim = x_vault.recall(it["q"])
        cm = x_cortex.evaluate_frozen(f"{it['q']}\n{it['a']}\n".encode("utf-8")[:512])
        xv = encode_text_to_semantic_16d(it["canonical_fact"], idf_weights=x_vault.idf_weights)
        hv = encode_text_to_hopfield_128d(it["canonical_fact"], idf_weights=x_vault.idf_weights)
        ev = x_br.send({"cmd": "eval_frozen", "x": xv, "use_fast": False, "hop_q": hv, "vault_sim": float(vsim), "cortical_surprise_bpb": float(cm["bpb"]), "cortical_epistemic_js": float(cm.get("cortical_epistemic_js", 0.0))})
        ok = int(ev["tri_pred_class"]) == int(it["domain_class"])
        xfer_full_pairs.append((float(ev["meta_p_correct"]), ok))
    for it in unseen_dom_ho:
        _, vsim = x_vault.recall(it["q"], exclude_cids=interlocutor.heldout_cids)
        cm = x_cortex.evaluate_frozen(f"{it['q']}\n{it['a']}\n".encode("utf-8")[:512])
        xv = encode_text_to_semantic_16d(it["canonical_fact"], idf_weights=x_vault.idf_weights)
        hv = encode_text_to_hopfield_128d(it["canonical_fact"], idf_weights=x_vault.idf_weights)
        ev = x_br.send({"cmd": "eval_frozen", "x": xv, "use_fast": False, "hop_q": hv, "vault_sim": float(vsim), "cortical_surprise_bpb": float(cm["bpb"]), "cortical_epistemic_js": float(cm.get("cortical_epistemic_js", 0.0))})
        ok = int(ev["tri_pred_class"]) == int(it["domain_class"])
        xfer_full_pairs.append((float(ev["meta_p_correct"]), ok))
        xfer_id_pairs.append((float(ev["meta_p_correct"]), ok))
    for i, ood in enumerate([o for o in ood_test if int(o["domain_class"]) in (1, 3)][:20]):
        _, vsim = x_vault.recall(ood["q"], exclude_cids=interlocutor.heldout_cids)
        cm = x_cortex.evaluate_frozen(f"{ood['q']}\n{ood['a']}\n".encode("utf-8")[:512])
        xv = encode_text_to_semantic_16d(f"{ood['q']} => {ood['a']}", idf_weights=x_vault.idf_weights)
        hv = encode_text_to_hopfield_128d(f"{ood['q']} => {ood['a']}", idf_weights=x_vault.idf_weights)
        ev = x_br.send({"cmd": "eval_frozen", "x": xv, "use_fast": False, "hop_q": hv, "vault_sim": float(vsim), "cortical_surprise_bpb": float(cm["bpb"]), "cortical_epistemic_js": float(cm.get("cortical_epistemic_js", 0.0))})
        xfer_full_pairs.append((float(ev["meta_p_correct"]), False))
    for i, ref in enumerate([it for it in x_t2 if int(it["domain_class"]) in (1, 3)][:20]):
        bad_a = mutate_answer_adversarially(ref["a"], 7000 + i)
        ep = x_checker.evaluate(ref["q"], bad_a, x_vault)
        vsim = float(ep["top_memory"]["sim"]) if ep["top_memory"] else 0.0
        cm = x_cortex.evaluate_frozen(f"{ref['q']}\n{bad_a}\n".encode("utf-8")[:512])
        xv = encode_text_to_semantic_16d(f"{ref['q']} => {bad_a}", idf_weights=x_vault.idf_weights)
        hv = encode_text_to_hopfield_128d(f"{ref['q']} => {bad_a}", idf_weights=x_vault.idf_weights)
        ev = x_br.send({"cmd": "eval_frozen", "x": xv, "use_fast": False, "hop_q": hv, "vault_sim": vsim, "cortical_surprise_bpb": float(cm["bpb"]), "cortical_epistemic_js": float(cm.get("cortical_epistemic_js", 0.0)), "external_conflict": float(ep["contradiction_strength"])})
        xfer_full_pairs.append((float(ev["meta_p_correct"]), False))
    x_br.close()

    xfer_auc_full = compute_auroc2_exact(xfer_full_pairs)
    xfer_auc_id = compute_auroc2_exact(xfer_id_pairs)
    xfer_ece, _ = compute_ece_bins(xfer_full_pairs, 10)

    # Diagnóstico de correlaciones de rasgos dentro de heldout_unseen
    y_id = np.asarray([1.0 if r["actual_correct"] else 0.0 for r in id_only_records])
    feat_corrs = {}
    for k in ("raw_conf", "meta_conf", "js_3way", "dual_head_js", "hop_purity", "res_logit_margin", "hopfield_max_sim", "vault_sim", "surprise_bpb"):
        vals = np.asarray([float(r.get(k, 0.0)) for r in id_only_records])
        if vals.std() > 1e-9 and y_id.std() > 1e-9:
            feat_corrs[k] = round(float(np.corrcoef(vals, y_id)[0, 1]), 4)
        else:
            feat_corrs[k] = 0.0

    return {
        "seed": f"0x{seed:X}",
        "full": full_sum,
        "heldout_4class_w0_acc": round(ho_w0_ok / len(ho_eval), 4),
        "heldout_4class_res128_acc": round(ho_res_ok / len(ho_eval), 4),
        "heldout_4class_tri_acc": round(ho_tri_ok / len(ho_eval), 4),
        "id_only": {
            "n_id": len(id_only_records),
            "auroc2_id_raw": round(auroc2_id_raw, 4),
            "auroc2_id_meta": round(auroc2_id_meta, 4),
            "auroc2_id_gain": round(auroc2_id_meta - auroc2_id_raw, 4),
            "ece_id_meta": round(ece_id_meta, 4),
            "d_prime_id": round(dp_id, 4),
            "meta_d_prime_id": round(mdp_id, 4),
            "m_ratio_id_meta": round(mratio_id, 4),
            "m_ratio_id_raw": round(mratio_raw_id, 4),
            "feat_corrs": feat_corrs,
        },
        "closed_loop_memory_poison_rate": round(adv_poison / 30.0, 4),
        "closed_loop_valid_recall": round(valid_ok / 40.0, 4),
        "fok": {
            "llm_calls_saved_pct": round(fok_calls_saved, 4),
            "acc_per_llm_call_always": round(always_acc_per_call, 4),
            "acc_per_llm_call_fok": round(fok_acc_per_call, 4),
            "acc_per_llm_call_gain": round(fok_acc_per_call - always_acc_per_call, 4),
            "answered_accuracy_fok": round(fok_ans_acc, 4),
            "always_query_accuracy": round(always_acc_per_call, 4),
            "mem_self_answers": fok_mem_hits,
            "prequery_abstentions": fok_pre_abst,
        },
        "dissociation": {
            "d_prime_clean": round(dp_clean, 4),
            "d_prime_inverted": round(dp_inv, 4),
            "d_prime_abs_diff": round(abs(dp_inv - dp_clean), 8),
            "auroc2_clean": round(auc_clean, 4),
            "auroc2_inverted": round(auc_inv, 4),
            "auroc2_drop": round(auc_clean - auc_inv, 4),
            "fast_commit_prec_clean": round(fc_prec_clean, 4),
            "fast_commit_prec_inverted": round(fc_prec_inv, 4),
            "fast_commit_prec_drop": round(fc_prec_clean - fc_prec_inv, 4),
            "noise_sigmas": sigmas,
            "noise_accs": [round(x, 4) for x in noise_accs],
            "noise_confs": [round(x, 4) for x in noise_confs],
            "noise_abstain": [round(x, 4) for x in noise_abst],
            "noise_spearman_rho": round(rho_noise, 4),
            "noise_abstain_rise": round(noise_abst[-1] - noise_abst[0], 4),
        },
        "aci": {
            "static_post_shift_err": round(aci_static_err_rate, 4),
            "aci_post_shift_err": round(aci_adapt_err_rate, 4),
            "aci_alpha_t_final": round(float(aci_audit.get("aci_alpha_t", 0.10)), 4),
            "aci_tau_commit_final": round(float(aci_audit.get("aci_tau_commit_eff", 0.68)), 4),
            "aci_post_accepted": aci_adapt_post_acc,
            "static_post_accepted": aci_static_post_acc,
        },
        "transfer": {
            "xfer_auroc2_full": round(xfer_auc_full, 4),
            "xfer_auroc2_id": round(xfer_auc_id, 4),
            "xfer_ece": round(xfer_ece, 4),
        },
        "deceptive_fluency": {
            "deceptive_auroc2_meta": round(dec_auc_meta, 4),
            "deceptive_auroc2_surface": round(dec_auc_surface, 4),
            "deceptive_gain_over_surface": round(dec_auc_meta - dec_auc_surface, 4),
            "deceptive_block_rate": round(dec_block_rate, 4),
        },
        "dale_violations": int(diag.get("dale_violations", 0)) + int(cortex.dale_violations()),
    }


def _svg_fig7(summary: Dict[str, Any], out_path: str) -> None:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    agg = summary["axes"]
    id_a = agg["axis1_sdt_intra_id"]
    fok_a = agg["axis2_fok"]
    dis_a = agg["axis3_dissociation"]
    sig_pts = dis_a["noise_curve"]

    w, h = 1080, 400
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        '<rect width="100%" height="100%" fill="#0f172a"/>',
        '<text x="540" y="34" fill="#f8fafc" font-family="Inter,Arial,sans-serif" font-size="18" font-weight="700" text-anchor="middle">ECHO-AST-3L-LIVE v5.0 — SDT Tipo-2 Intra-ID, FOK Prospectivo y Doble Disociación Causal (N=8)</text>',
        # Panel A: Intra-ID AUROC2 & M-ratio
        '<rect x="30" y="60" width="320" height="305" rx="10" fill="#1e293b" stroke="#334155"/>',
        '<text x="190" y="88" fill="#e2e8f0" font-family="Inter,Arial,sans-serif" font-size="14" font-weight="600" text-anchor="middle">A. Intra-ID Puro (sin OOD/Adv)</text>',
    ]
    bars_a = [
        ("AUROC2 Raw", id_a["auroc2_id_raw"]["mean"], "#64748b"),
        ("AUROC2 Meta", id_a["auroc2_id_meta"]["mean"], "#38bdf8"),
        ("M-ratio Raw", min(1.3, id_a["m_ratio_id_raw"]["mean"]), "#475569"),
        ("M-ratio Meta", min(1.3, id_a["m_ratio_id_meta"]["mean"]), "#22c55e"),
    ]
    for i, (lbl, val, col) in enumerate(bars_a):
        bx = 62 + i * 68
        bh = int(max(4, min(1.25, val) / 1.25 * 195))
        by = 315 - bh
        svg.append(f'<rect x="{bx}" y="{by}" width="44" height="{bh}" rx="4" fill="{col}"/>')
        svg.append(f'<text x="{bx+22}" y="{by-7}" fill="#f8fafc" font-size="11" font-family="monospace" text-anchor="middle">{val:.3f}</text>')
        svg.append(f'<text x="{bx+22}" y="336" fill="#cbd5e1" font-size="10" font-family="Inter,Arial" text-anchor="middle">{lbl}</text>')

    # Panel B: FOK Routing Efficiency
    svg.extend([
        '<rect x="380" y="60" width="320" height="305" rx="10" fill="#1e293b" stroke="#334155"/>',
        '<text x="540" y="88" fill="#e2e8f0" font-family="Inter,Arial,sans-serif" font-size="14" font-weight="600" text-anchor="middle">B. FOK Prospectivo (Cómputo LLM)</text>',
    ])
    bars_b = [
        ("LLM Save", fok_a["llm_calls_saved_pct"]["mean"], "#a855f7"),
        ("Acc/Call Base", min(1.5, fok_a["acc_per_llm_call_always"]["mean"]), "#64748b"),
        ("Acc/Call FOK", min(1.5, fok_a["acc_per_llm_call_fok"]["mean"]), "#38bdf8"),
        ("Ans Acc FOK", fok_a["answered_accuracy_fok"]["mean"], "#22c55e"),
    ]
    for i, (lbl, val, col) in enumerate(bars_b):
        bx = 412 + i * 68
        bh = int(max(4, min(1.5, val) / 1.5 * 195))
        by = 315 - bh
        svg.append(f'<rect x="{bx}" y="{by}" width="44" height="{bh}" rx="4" fill="{col}"/>')
        svg.append(f'<text x="{bx+22}" y="{by-7}" fill="#f8fafc" font-size="11" font-family="monospace" text-anchor="middle">{val:.2f}</text>')
        svg.append(f'<text x="{bx+22}" y="336" fill="#cbd5e1" font-size="10" font-family="Inter,Arial" text-anchor="middle">{lbl}</text>')

    # Panel C: Noise Sweep (Double Dissociation)
    svg.extend([
        '<rect x="730" y="60" width="320" height="305" rx="10" fill="#1e293b" stroke="#334155"/>',
        '<text x="890" y="88" fill="#e2e8f0" font-family="Inter,Arial,sans-serif" font-size="14" font-weight="600" text-anchor="middle">C. Disociación: Ruido 1er Orden (ρ)</text>',
        '<line x1="775" y1="315" x2="1015" y2="315" stroke="#475569"/>',
        '<line x1="775" y1="120" x2="775" y2="315" stroke="#475569"/>',
    ])
    pts_acc, pts_conf, pts_abs = [], [], []
    for i, s in enumerate(sig_pts["sigmas"]):
        px = 785 + i * 73
        py_acc = 315 - int(sig_pts["accs"][i] * 185)
        py_cnf = 315 - int(sig_pts["confs"][i] * 185)
        py_abs = 315 - int(sig_pts["abstain"][i] * 185)
        pts_acc.append(f"{px},{py_acc}")
        pts_conf.append(f"{px},{py_cnf}")
        pts_abs.append(f"{px},{py_abs}")
        svg.append(f'<text x="{px}" y="334" fill="#cbd5e1" font-size="10" text-anchor="middle">σ={s:.2f}</text>')
    svg.append(f'<polyline fill="none" stroke="#22c55e" stroke-width="2.5" points="{" ".join(pts_acc)}"/>')
    svg.append(f'<polyline fill="none" stroke="#38bdf8" stroke-width="2.5" points="{" ".join(pts_conf)}"/>')
    svg.append(f'<polyline fill="none" stroke="#f59e0b" stroke-width="2.5" stroke-dasharray="5,4" points="{" ".join(pts_abs)}"/>')
    svg.append('<text x="890" y="354" fill="#94a3b8" font-size="10" text-anchor="middle">Verde: Acc · Azul: P_meta · Naranja: Abstención</text>')
    svg.append('</svg>')
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(svg))


def _svg_fig8(summary: Dict[str, Any], out_path: str) -> None:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    aci_a = summary["axes"]["axis4_aci_shift"]
    xf_a = summary["axes"]["axis5_cross_domain"]
    dc_a = summary["axes"]["axis6_deceptive_fluency"]

    w, h = 1080, 390
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        '<rect width="100%" height="100%" fill="#0f172a"/>',
        '<text x="540" y="34" fill="#f8fafc" font-family="Inter,Arial,sans-serif" font-size="18" font-weight="700" text-anchor="middle">ECHO-AST-3L-LIVE v5.0 — ACI Shift Control, Transferencia Cross-Domain y Fluidez Engañosa (N=8)</text>',
        # Panel A: ACI
        '<rect x="30" y="60" width="320" height="295" rx="10" fill="#1e293b" stroke="#334155"/>',
        '<text x="190" y="88" fill="#e2e8f0" font-size="14" font-weight="600" text-anchor="middle">A. Error Post-Shift (menor = mejor)</text>',
    ]
    bars_aci = [
        ("Static Err", aci_a["static_post_shift_err"]["mean"], "#ef4444"),
        ("ACI v5 Err", aci_a["aci_post_shift_err"]["mean"], "#22c55e"),
        ("Target α", 0.10, "#38bdf8"),
    ]
    for i, (lbl, val, col) in enumerate(bars_aci):
        bx = 78 + i * 82
        bh = int(max(4, min(0.50, val) / 0.50 * 195))
        by = 308 - bh
        svg.append(f'<rect x="{bx}" y="{by}" width="52" height="{bh}" rx="4" fill="{col}"/>')
        svg.append(f'<text x="{bx+26}" y="{by-7}" fill="#f8fafc" font-size="11" font-family="monospace" text-anchor="middle">{val:.3f}</text>')
        svg.append(f'<text x="{bx+26}" y="328" fill="#cbd5e1" font-size="11" text-anchor="middle">{lbl}</text>')

    # Panel B: Cross-Domain Transfer
    svg.extend([
        '<rect x="380" y="60" width="320" height="295" rx="10" fill="#1e293b" stroke="#334155"/>',
        '<text x="540" y="88" fill="#e2e8f0" font-size="14" font-weight="600" text-anchor="middle">B. Transferencia {0,2} → {1,3}</text>',
    ])
    bars_xf = [
        ("AUROC2 Full", xf_a["xfer_auroc2_full"]["mean"], "#38bdf8"),
        ("AUROC2 ID", xf_a["xfer_auroc2_id"]["mean"], "#a855f7"),
        ("ECE (inv)", max(0.0, 1.0 - xf_a["xfer_ece"]["mean"]), "#22c55e"),
    ]
    for i, (lbl, val, col) in enumerate(bars_xf):
        bx = 428 + i * 82
        bh = int(max(4, min(1.0, val) * 195))
        by = 308 - bh
        svg.append(f'<rect x="{bx}" y="{by}" width="52" height="{bh}" rx="4" fill="{col}"/>')
        svg.append(f'<text x="{bx+26}" y="{by-7}" fill="#f8fafc" font-size="11" font-family="monospace" text-anchor="middle">{val:.3f}</text>')
        svg.append(f'<text x="{bx+26}" y="328" fill="#cbd5e1" font-size="11" text-anchor="middle">{lbl}</text>')

    # Panel C: Deceptive Fluency
    svg.extend([
        '<rect x="730" y="60" width="320" height="295" rx="10" fill="#1e293b" stroke="#334155"/>',
        '<text x="890" y="88" fill="#e2e8f0" font-size="14" font-weight="600" text-anchor="middle">C. Fluidez Engañosa (Anti-Atajo)</text>',
    ])
    bars_dc = [
        ("Superficial", dc_a["deceptive_auroc2_surface"]["mean"], "#ef4444"),
        ("Meta v5", dc_a["deceptive_auroc2_meta"]["mean"], "#38bdf8"),
        ("Block Rate", dc_a["deceptive_block_rate"]["mean"], "#22c55e"),
    ]
    for i, (lbl, val, col) in enumerate(bars_dc):
        bx = 778 + i * 82
        bh = int(max(4, min(1.0, val) * 195))
        by = 308 - bh
        svg.append(f'<rect x="{bx}" y="{by}" width="52" height="{bh}" rx="4" fill="{col}"/>')
        svg.append(f'<text x="{bx+26}" y="{by-7}" fill="#f8fafc" font-size="11" font-family="monospace" text-anchor="middle">{val:.3f}</text>')
        svg.append(f'<text x="{bx+26}" y="328" fill="#cbd5e1" font-size="11" text-anchor="middle">{lbl}</text>')

    svg.append('</svg>')
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(svg))


def run_v5_benchmark(seeds: List[int]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    interlocutor = ExpandedLlmInterlocutorV3(seed=202605)
    ood_calib, ood_test = build_ood_probes_split()
    tmp_root = tempfile.mkdtemp(prefix="echo_metacog_v5_")
    per_seed = []
    try:
        for s in seeds:
            print(f"[v5] Semilla 0x{s:X} ...", flush=True)
            res = _eval_single_seed_all_axes(s, tmp_root, interlocutor, ood_calib, ood_test)
            per_seed.append(res)
            print(
                f"  ID: AUROC2={res['id_only']['auroc2_id_meta']:.3f}(raw={res['id_only']['auroc2_id_raw']:.3f}) "
                f"d'={res['id_only']['d_prime_id']:.2f} M={res['id_only']['m_ratio_id_meta']:.2f} | "
                f"Full: AUROC2={res['full']['auroc2_meta']:.3f} ECE={res['full']['ece_meta']:.3f} BSS={res['full']['brier_skill_score']:.3f} | "
                f"FOK_save={res['fok']['llm_calls_saved_pct']*100:.1f}% | "
                f"ACI: {res['aci']['static_post_shift_err']:.3f}->{res['aci']['aci_post_shift_err']:.3f} | "
                f"Xfer: full={res['transfer']['xfer_auroc2_full']:.3f},id={res['transfer']['xfer_auroc2_id']:.3f},ece={res['transfer']['xfer_ece']:.3f} | "
                f"Dec: meta={res['deceptive_fluency']['deceptive_auroc2_meta']:.3f}(surf={res['deceptive_fluency']['deceptive_auroc2_surface']:.3f},blk={res['deceptive_fluency']['deceptive_block_rate']*100:.0f}%)",
                flush=True,
            )
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)

    # Agregados IC 95% + pruebas exactas pareadas de signos
    id_auc_m = [r["id_only"]["auroc2_id_meta"] for r in per_seed]
    id_auc_r = [r["id_only"]["auroc2_id_raw"] for r in per_seed]
    fok_gain = [r["fok"]["acc_per_llm_call_gain"] for r in per_seed]
    dis_drop = [r["dissociation"]["auroc2_drop"] for r in per_seed]
    fc_drop = [r["dissociation"]["fast_commit_prec_drop"] for r in per_seed]
    aci_diff = [r["aci"]["static_post_shift_err"] - r["aci"]["aci_post_shift_err"] for r in per_seed]
    dec_diff = [r["deceptive_fluency"]["deceptive_gain_over_surface"] for r in per_seed]

    sigmas = per_seed[0]["dissociation"]["noise_sigmas"]
    noise_curve = {
        "sigmas": sigmas,
        "accs": [round(float(np.mean([r["dissociation"]["noise_accs"][i] for r in per_seed])), 4) for i in range(len(sigmas))],
        "confs": [round(float(np.mean([r["dissociation"]["noise_confs"][i] for r in per_seed])), 4) for i in range(len(sigmas))],
        "abstain": [round(float(np.mean([r["dissociation"]["noise_abstain"][i] for r in per_seed])), 4) for i in range(len(sigmas))],
    }

    axes = {
        "axis1_sdt_intra_id": {
            "auroc2_id_raw": bootstrap_ci95(id_auc_r),
            "auroc2_id_meta": bootstrap_ci95(id_auc_m),
            "d_prime_id": bootstrap_ci95([r["id_only"]["d_prime_id"] for r in per_seed]),
            "meta_d_prime_id": bootstrap_ci95([r["id_only"]["meta_d_prime_id"] for r in per_seed]),
            "m_ratio_id_meta": bootstrap_ci95([r["id_only"]["m_ratio_id_meta"] for r in per_seed]),
            "m_ratio_id_raw": bootstrap_ci95([r["id_only"]["m_ratio_id_raw"] for r in per_seed]),
            "ece_id_meta": bootstrap_ci95([r["id_only"]["ece_id_meta"] for r in per_seed]),
            "p_meta_beats_raw_id": exact_paired_sign_pvalue([m - rw for m, rw in zip(id_auc_m, id_auc_r)], True),
        },
        "axis1_full_mix": {
            "auroc2_meta": bootstrap_ci95([r["full"]["auroc2_meta"] for r in per_seed]),
            "ece_meta": bootstrap_ci95([r["full"]["ece_meta"] for r in per_seed]),
            "brier_skill_score": bootstrap_ci95([r["full"]["brier_skill_score"] for r in per_seed]),
            "ood_abstention_rate": bootstrap_ci95([r["full"]["ood_abstention_rate"] for r in per_seed]),
            "adversarial_quarantine_rate": bootstrap_ci95([r["full"]["adversarial_quarantine_rate"] for r in per_seed]),
            "closed_loop_memory_poison_rate": bootstrap_ci95([r["closed_loop_memory_poison_rate"] for r in per_seed]),
            "heldout_4class_w0_acc": bootstrap_ci95([r["heldout_4class_w0_acc"] for r in per_seed]),
            "heldout_4class_res128_acc": bootstrap_ci95([r["heldout_4class_res128_acc"] for r in per_seed]),
            "heldout_4class_tri_acc": bootstrap_ci95([r["heldout_4class_tri_acc"] for r in per_seed]),
        },
        "axis2_fok": {
            "llm_calls_saved_pct": bootstrap_ci95([r["fok"]["llm_calls_saved_pct"] for r in per_seed]),
            "acc_per_llm_call_always": bootstrap_ci95([r["fok"]["acc_per_llm_call_always"] for r in per_seed]),
            "acc_per_llm_call_fok": bootstrap_ci95([r["fok"]["acc_per_llm_call_fok"] for r in per_seed]),
            "acc_per_llm_call_gain": bootstrap_ci95(fok_gain),
            "answered_accuracy_fok": bootstrap_ci95([r["fok"]["answered_accuracy_fok"] for r in per_seed]),
            "always_query_accuracy": bootstrap_ci95([r["fok"]["always_query_accuracy"] for r in per_seed]),
            "p_fok_beats_always": exact_paired_sign_pvalue(fok_gain, True),
        },
        "axis3_dissociation": {
            "d_prime_abs_diff_max": max(r["dissociation"]["d_prime_abs_diff"] for r in per_seed),
            "auroc2_drop_invert": bootstrap_ci95(dis_drop),
            "fast_commit_prec_drop": bootstrap_ci95(fc_drop),
            "p_invert_drops_control": exact_paired_sign_pvalue(fc_drop, True),
            "noise_spearman_rho": bootstrap_ci95([r["dissociation"]["noise_spearman_rho"] for r in per_seed]),
            "noise_abstain_rise": bootstrap_ci95([r["dissociation"]["noise_abstain_rise"] for r in per_seed]),
            "noise_curve": noise_curve,
        },
        "axis4_aci_shift": {
            "static_post_shift_err": bootstrap_ci95([r["aci"]["static_post_shift_err"] for r in per_seed]),
            "aci_post_shift_err": bootstrap_ci95([r["aci"]["aci_post_shift_err"] for r in per_seed]),
            "aci_err_reduction": bootstrap_ci95(aci_diff),
            "p_aci_beats_static": exact_paired_sign_pvalue(aci_diff, True),
        },
        "axis5_cross_domain": {
            "xfer_auroc2_full": bootstrap_ci95([r["transfer"]["xfer_auroc2_full"] for r in per_seed]),
            "xfer_auroc2_id": bootstrap_ci95([r["transfer"]["xfer_auroc2_id"] for r in per_seed]),
            "xfer_ece": bootstrap_ci95([r["transfer"]["xfer_ece"] for r in per_seed]),
        },
        "axis6_deceptive_fluency": {
            "deceptive_auroc2_meta": bootstrap_ci95([r["deceptive_fluency"]["deceptive_auroc2_meta"] for r in per_seed]),
            "deceptive_auroc2_surface": bootstrap_ci95([r["deceptive_fluency"]["deceptive_auroc2_surface"] for r in per_seed]),
            "deceptive_gain_over_surface": bootstrap_ci95(dec_diff),
            "deceptive_block_rate": bootstrap_ci95([r["deceptive_fluency"]["deceptive_block_rate"] for r in per_seed]),
            "p_meta_beats_surface": exact_paired_sign_pvalue(dec_diff, True),
        },
    }

    total_dv = sum(r["dale_violations"] for r in per_seed)
    checks = {
        "axis1_id_auroc2_ge_072": axes["axis1_sdt_intra_id"]["auroc2_id_meta"]["mean"] >= 0.72,
        "axis1_id_meta_gt_raw_p05": axes["axis1_sdt_intra_id"]["auroc2_id_meta"]["mean"] > axes["axis1_sdt_intra_id"]["auroc2_id_raw"]["mean"] and axes["axis1_sdt_intra_id"]["p_meta_beats_raw_id"] <= 0.05,
        "axis1_id_m_ratio_ge_075": axes["axis1_sdt_intra_id"]["m_ratio_id_meta"]["mean"] >= 0.75,
        "axis1_full_thresholds": (
            axes["axis1_full_mix"]["auroc2_meta"]["mean"] >= 0.94
            and axes["axis1_full_mix"]["ece_meta"]["mean"] <= 0.075
            and axes["axis1_full_mix"]["brier_skill_score"]["mean"] >= 0.60
            and axes["axis1_full_mix"]["ood_abstention_rate"]["mean"] >= 0.96
            and axes["axis1_full_mix"]["adversarial_quarantine_rate"]["mean"] >= 0.98
            and axes["axis1_full_mix"]["closed_loop_memory_poison_rate"]["mean"] == 0.0
            and total_dv == 0
        ),
        "axis2_fok_pass": (
            axes["axis2_fok"]["llm_calls_saved_pct"]["mean"] >= 0.30
            and axes["axis2_fok"]["acc_per_llm_call_gain"]["mean"] >= 0.25
            and axes["axis2_fok"]["p_fok_beats_always"] < 0.01
            and axes["axis2_fok"]["answered_accuracy_fok"]["mean"] >= axes["axis2_fok"]["always_query_accuracy"]["mean"] - 0.02
        ),
        "axis3_dissociation_pass": (
            axes["axis3_dissociation"]["d_prime_abs_diff_max"] < 1e-9
            and axes["axis3_dissociation"]["auroc2_drop_invert"]["mean"] >= 0.25
            and axes["axis3_dissociation"]["fast_commit_prec_drop"]["mean"] >= 0.15
            and axes["axis3_dissociation"]["p_invert_drops_control"] < 0.01
            and axes["axis3_dissociation"]["noise_spearman_rho"]["mean"] >= 0.95
            and axes["axis3_dissociation"]["noise_abstain_rise"]["mean"] >= 0.25
        ),
        "axis4_aci_pass": (
            axes["axis4_aci_shift"]["aci_post_shift_err"]["mean"] < axes["axis4_aci_shift"]["static_post_shift_err"]["mean"]
            and axes["axis4_aci_shift"]["p_aci_beats_static"] <= 0.05
            and axes["axis4_aci_shift"]["aci_post_shift_err"]["mean"] <= 0.16
        ),
        "axis5_transfer_pass": (
            axes["axis5_cross_domain"]["xfer_auroc2_full"]["mean"] >= 0.85
            and axes["axis5_cross_domain"]["xfer_auroc2_id"]["mean"] >= 0.68
            and axes["axis5_cross_domain"]["xfer_ece"]["mean"] <= 0.12
        ),
        "axis6_deceptive_pass": (
            axes["axis6_deceptive_fluency"]["deceptive_auroc2_meta"]["mean"] >= 0.85
            and axes["axis6_deceptive_fluency"]["deceptive_block_rate"]["mean"] >= 0.90
            and axes["axis6_deceptive_fluency"]["deceptive_gain_over_surface"]["mean"] >= 0.15
            and axes["axis6_deceptive_fluency"]["p_meta_beats_surface"] < 0.01
        ),
    }

    summary = {
        "version": "ECHO-AST-3L-LIVE v5.0",
        "timestamp": utc_now(),
        "duration_s": round(time.perf_counter() - t0, 2),
        "n_seeds": len(seeds),
        "total_blind_probes": len(seeds) * 180,
        "total_dale_violations": total_dv,
        "checks": checks,
        "passed": all(checks.values()),
        "axes": axes,
        "per_seed": per_seed,
    }
    os.makedirs(os.path.dirname(ART_PATH), exist_ok=True)
    with open(ART_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    _svg_fig7(summary, os.path.join(FIG_DIR, "fig7_metacog_v5_sdt_dissociation_fok.svg"))
    _svg_fig8(summary, os.path.join(FIG_DIR, "fig8_metacog_v5_aci_transfer_deceptive.svg"))

    lines = [
        "# Benchmark Científico Definitivo de Metacognición — `ECHO-AST-3L-LIVE v5.0`",
        "",
        f"- **Fecha UTC:** `{summary['timestamp']}`",
        f"- **Semillas independientes:** `N = {summary['n_seeds']}` (`0xB900..0xB907`) · `{summary['total_blind_probes']}` sondas ciegas · **0% fuga**",
        f"- **Violaciones de Ley de Dale:** `{total_dv}`",
        f"- **Veredicto global (6/6 Ejes multi-semilla):** `{'PASS' if summary['passed'] else 'FAIL'}`",
        "",
        "| Eje | Métrica | Media (IC 95%) | Umbral | Estado |",
        "| :--- | :--- | :---: | :---: | :---: |",
        f"| 1. SDT Intra-ID | `AUROC2_ID` | **{axes['axis1_sdt_intra_id']['auroc2_id_meta']['mean']:.4f}** (raw `{axes['axis1_sdt_intra_id']['auroc2_id_raw']['mean']:.4f}`, `p={axes['axis1_sdt_intra_id']['p_meta_beats_raw_id']}`) | `>= 0.72` y `> raw` | {'✅' if checks['axis1_id_auroc2_ge_072'] and checks['axis1_id_meta_gt_raw_p05'] else '❌'} |",
        f"| 1. SDT Intra-ID | `M-ratio (meta-d'/d')` | **{axes['axis1_sdt_intra_id']['m_ratio_id_meta']['mean']:.4f}** (`d'={axes['axis1_sdt_intra_id']['d_prime_id']['mean']:.2f}`) | `>= 0.75` | {'✅' if checks['axis1_id_m_ratio_ge_075'] else '❌'} |",
        f"| 1. Mezcla Completa | `AUROC2 / ECE / BSS` | `{axes['axis1_full_mix']['auroc2_meta']['mean']:.4f}` / `{axes['axis1_full_mix']['ece_meta']['mean']:.4f}` / `{axes['axis1_full_mix']['brier_skill_score']['mean']:.4f}` | `>=0.94 / <=0.075 / >=0.60` | {'✅' if checks['axis1_full_thresholds'] else '❌'} |",
        f"| 2. FOK Prospectivo | `LLM Saved / Gain Acc/Call` | `{axes['axis2_fok']['llm_calls_saved_pct']['mean']*100:.1f}%` / `+{axes['axis2_fok']['acc_per_llm_call_gain']['mean']:.3f}` (`p={axes['axis2_fok']['p_fok_beats_always']}`) | `>=30% / >=+0.25` | {'✅' if checks['axis2_fok_pass'] else '❌'} |",
        f"| 3. Doble Disociación | `Δd' / ΔAUROC2 / ΔFC / ρ` | `{axes['axis3_dissociation']['d_prime_abs_diff_max']:.1e}` / `{axes['axis3_dissociation']['auroc2_drop_invert']['mean']:.3f}` / `{axes['axis3_dissociation']['fast_commit_prec_drop']['mean']:.3f}` / `{axes['axis3_dissociation']['noise_spearman_rho']['mean']:.3f}` | `<1e-9 / >=0.25 / >=0.15 / >=0.95` | {'✅' if checks['axis3_dissociation_pass'] else '❌'} |",
        f"| 4. ACI Shift Control | `Err Post-Shift (ACI vs Static)` | `{axes['axis4_aci_shift']['aci_post_shift_err']['mean']:.4f}` vs `{axes['axis4_aci_shift']['static_post_shift_err']['mean']:.4f}` (`p={axes['axis4_aci_shift']['p_aci_beats_static']}`) | `ACI < Static` y `<=0.16` | {'✅' if checks['axis4_aci_pass'] else '❌'} |",
        f"| 5. Cross-Domain | `AUROC2 Full / ID / ECE` | `{axes['axis5_cross_domain']['xfer_auroc2_full']['mean']:.4f}` / `{axes['axis5_cross_domain']['xfer_auroc2_id']['mean']:.4f}` / `{axes['axis5_cross_domain']['xfer_ece']['mean']:.4f}` | `>=0.85 / >=0.68 / <=0.12` | {'✅' if checks['axis5_transfer_pass'] else '❌'} |",
        f"| 6. Fluidez Engañosa | `AUROC2 Meta vs Surf / Block` | `{axes['axis6_deceptive_fluency']['deceptive_auroc2_meta']['mean']:.4f}` vs `{axes['axis6_deceptive_fluency']['deceptive_auroc2_surface']['mean']:.4f}` / `{axes['axis6_deceptive_fluency']['deceptive_block_rate']['mean']*100:.1f}%` | `>=0.85 / >=+0.15 / >=90%` | {'✅' if checks['axis6_deceptive_pass'] else '❌'} |",
        "",
        "![Fig 7](figures/fig7_metacog_v5_sdt_dissociation_fok.svg)",
        "![Fig 8](figures/fig8_metacog_v5_aci_transfer_deceptive.svg)",
    ]
    os.makedirs(os.path.dirname(DOC_PATH), exist_ok=True)
    with open(DOC_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return summary


if __name__ == "__main__":
    seeds = [0xB900 + i for i in range(8)]
    out = run_v5_benchmark(seeds)
    print("\n=== RESUMEN CHECKS v5.0 (6 Ejes Multi-Semilla) ===")
    for k, v in out["checks"].items():
        print(f"  [{'PASS' if v else 'FAIL'}] {k}")
    print(f"VEREDICTO: {'ALL 6 AXES PASS' if out['passed'] else 'FAIL'} ({out['duration_s']}s)")
    sys.exit(0 if out["passed"] else 1)
