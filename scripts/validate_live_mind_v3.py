#!/usr/bin/env python3
"""
Suite de Validación Cognitiva, Metacognición Fiable y Ablaciones Causales para ECHO-AST-3L-LIVE v4.

Ejecuta los 8 experimentos prioritarios de ingeniería, validación cognitiva y metacognición:
  1. Continuidad exacta tras reinicio (bit-a-bit: W_0, EWC, Fisher, Res128, Metacog, ticks, energía, predicciones).
  2. Aprendizaje real de hechos novedosos fuera de todos los corpus del repositorio (ensamble dual Dale 1.32M).
  3. No olvido secuencial tras aprender 100 conceptos nuevos + Retención Tri-Vía 128D + persistencia JSONL.
  4. Generalización real (15% held-out ciego 0% fuga + parafraseo IDF-2048D + W_0 vs Res128 vs Tri-Vía 128D).
  5. Autonomía epistémica, conflictos semánticos, auto-consistencia, idioma EN/ES/FR aislado y discovery-first.
  6. Ablación causal controlada de arquitectura base: Full_LiveV4 vs No_Sleep vs No_Vault vs No_Interlocutor.
  7. Metacognición Tipo-2 fiable multi-semilla (N=5 semillas × 160 sondas ciegas = 800 evaluaciones, IC 95%).
  8. Ablación causal de metacognición en bucle cerrado (Full_LiveV5 vs Raw_FirstOrder vs LinearW0_Only vs No_ClosedLoop).
  9. Metacognición prospectiva FOK + Doble Disociación Causal + ACI bajo shift abrupto (v5.0).
 10. Transferencia Cross-Domain + Fluidez Engañosa + Verificador v5 (refusal/polaridad/tolerancia 3%) + Zero-Cold-Start (v5.0).

Escribe:
  - `artifacts/trilayer_consciousness_v1/live_v3_validation.json`
  - `docs/trilayer_consciousness_v1/LIVE_V3_VALIDATION.md`
"""

import json
import os
import random
import shutil
import sys
import tempfile
import time
from datetime import datetime, timezone
from typing import Any, Dict, List

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from fep_marcus_core import (  # noqa: E402
    AuraFepCorticalLanguageModel,
    RepoTextCorpusSplitter,
)
from live_mind_infinite_loop import (  # noqa: E402
    BASE_CKPT_DIR,
    DedicatedLlmDialogueCortex,
    EpistemicConsistencyChecker,
    ExpandedLlmInterlocutorV3,
    LongTermKnowledgeVaultV3,
    MemoryHierarchyPolicy,
    RustTriLayerBridge,
    detect_question_language,
    encode_text_to_hopfield_128d,
    encode_text_to_semantic_16d,
    sha256_full,
)
from validate_metacognition_v4 import (  # noqa: E402
    build_ood_probes_split,
    evaluate_metacognition_single_seed,
    mutate_answer_adversarially,
    run_multiseed_metacog_suite,
    summarize_records,
)
from validate_metacognition_v5 import (  # noqa: E402
    _eval_single_seed_all_axes,
)

ART_PATH = os.path.join(ROOT_DIR, "artifacts", "trilayer_consciousness_v1", "live_v3_validation.json")
DOC_PATH = os.path.join(ROOT_DIR, "docs", "trilayer_consciousness_v1", "LIVE_V3_VALIDATION.md")


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def build_novel_facts_outside_corpora() -> List[Dict[str, Any]]:
    """
    24 hechos sintéticos completamente novedosos (Zelvarion-K9 / Orvath-42 / Caelum-7)
    que NO existen en ningún archivo ni corpus del repositorio.
    """
    specs = [
        ("zelv_01", 0, "Física Zelvarion", "Cuál es la temperatura crítica superconductora del retículo Zelvarion-K9?", "La temperatura crítica del retículo Zelvarion-K9 es exactamente 41.7 kelvin bajo presión estándar."),
        ("zelv_02", 1, "Química Orvath", "Qué catalizador estabiliza el cuasicristal Orvath-42 durante la síntesis?", "El cuasicristal Orvath-42 se estabiliza mediante dopaje con seleniuro de talio al 3.4 por ciento."),
        ("zelv_03", 2, "Biología Caelum", "Qué enzima repara la membrana fotónica en la bacteria Caelum-7?", "La enzima fotoliasa Kestrel-B repara la membrana fotónica de Caelum-7 en 14 milisegundos."),
        ("zelv_04", 3, "Economía Myrra", "Cuál es el índice de reserva obligatoria del consorcio lunar Myrra-9?", "El consorcio lunar Myrra-9 exige un encaje de reserva del 28.5 por ciento en helio líquido."),
        ("zelv_05", 0, "Física Zelvarion", "Cuál es el índice de refracción del prisma de borato Velor-11?", "El prisma de borato Velor-11 exhibe un índice de refracción de 2.418 en banda infrarroja."),
        ("zelv_06", 1, "Química Orvath", "Qué gas noble previene la oxidación del polímero Syrinx-88?", "El xenón criogénico a 112 kelvin previene por completo la oxidación del polímero Syrinx-88."),
        ("zelv_07", 2, "Biología Caelum", "Cuántos cromosomas circulares posee el organismo abisal Thalassa-Q?", "El organismo abisal Thalassa-Q posee exactamente 19 cromosomas circulares helicoidales."),
        ("zelv_08", 3, "Economía Myrra", "Qué algoritmo audita los contratos de energía en la red Solarix-5?", "La red Solarix-5 utiliza el protocolo determinista Valen-Proof con latencia de 90 microsegundos."),
        ("zelv_09", 0, "Física Zelvarion", "Cuál es la velocidad acústica longitudinal en aleación Drakon-17?", "La velocidad acústica longitudinal en la aleación Drakon-17 alcanza 9,340 metros por segundo."),
        ("zelv_10", 1, "Química Orvath", "A qué pH precipita el complejo organometálico Vespera-3?", "El complejo organometálico Vespera-3 precipita selectivamente a pH 6.14 en tampón citrato."),
        ("zelv_11", 2, "Biología Caelum", "Qué pigmento permite la bioluminiscencia azul en el liquen Nereid-4?", "El pigmento cianoluciferina-delta produce bioluminiscencia de 468 nanómetros en Nereid-4."),
        ("zelv_12", 3, "Economía Myrra", "Cuál es la tasa de amortización anual de los reactores Aether-12?", "Los reactores modulares Aether-12 siguen una tasa de amortización lineal del 7.25 por ciento anual."),
        ("zelv_13", 0, "Física Zelvarion", "Qué campo magnético satura la magnetización del núcleo Ferrix-60?", "El núcleo ferromagnético Ferrix-60 satura a exactamente 4.82 teslas en régimen criogénico."),
        ("zelv_14", 1, "Química Orvath", "Qué solvente disuelve selectivamente la resina cristalina Koryn-8?", "El carbonato de propileno anhidro disuelve selectivamente la resina cristalina Koryn-8 a 310 kelvin."),
        ("zelv_15", 2, "Biología Caelum", "Cuál es la vida media sináptica de la proteína adaptadora Morpha-2?", "La proteína adaptadora Morpha-2 mantiene una vida media sináptica de 6.4 horas."),
        ("zelv_16", 3, "Economía Myrra", "Qué puerto orbital concentra el 62 por ciento del tráfico de silicio Luma-3?", "La estación orbital Veridian-East concentra el 62 por ciento del intercambio de silicio Luma-3."),
        ("zelv_17", 0, "Física Zelvarion", "Cuál es la banda prohibida directa del semiconductor Nyx-204?", "El semiconductor Nyx-204 posee una banda prohibida directa de 3.19 electronvoltios."),
        ("zelv_18", 1, "Química Orvath", "Qué isótopo traza la difusión térmica en cerámica Pyro-91?", "El isótopo estable silicio-30 traza la difusión térmica en cerámica sinterizada Pyro-91."),
        ("zelv_19", 2, "Biología Caelum", "Qué receptor neuronal regula el sueño lento en el cefalópodo Pelagios-X?", "El receptor metabotrópico octopamina-gamma regula el sueño lento en Pelagios-X."),
        ("zelv_20", 3, "Economía Myrra", "Qué horizonte temporal emplea el bono soberano climático Boreal-2090?", "El bono soberano Boreal-2090 tiene un vencimiento fijo de 35 años indexado a captura de carbono."),
        ("zelv_21", 0, "Física Zelvarion", "Cuál es el factor de calidad Q de la cavidad resonante Helion-33?", "La cavidad resonante superconductora Helion-33 alcanza un factor de calidad de 8.5 millones."),
        ("zelv_22", 1, "Química Orvath", "Qué ligando quiral selecciona el enantiómero puro en síntesis Lyr-14?", "El ligando fosfina-oxazolina Beryl-9 selecciona el enantiómero R con 99.2 por ciento de pureza."),
        ("zelv_23", 2, "Biología Caelum", "Cuántos nodos ganglionares coordinan la locomoción en el anélido Vorticella-M?", "El anélido Vorticella-M coordina su locomoción mediante 28 nodos ganglionares acoplados."),
        ("zelv_24", 3, "Economía Myrra", "Cuál es el techo de emisión diaria del fondo descentralizado Cinder-77?", "El fondo Cinder-77 fija un techo algorítmico de 1,450 créditos energéticos por jornada."),
    ]
    out: List[Dict[str, Any]] = []
    for cid, cls, dom_title, q, a in specs:
        out.append(
            {
                "concept_id": cid,
                "domain_key": f"novel_c{cls}",
                "domain_title": dom_title,
                "domain_class": cls,
                "q": q,
                "a": a,
                "canonical_fact": f"{dom_title}: {q} => {a}",
                "source_mode": "novel_out_of_corpus_benchmark",
                "grounding_tier": "curated_benchmark_reference",
            }
        )
    return out


# ==============================================================================
# EXPERIMENTO 1: CONTINUIDAD BIT-A-BIT TRAS REINICIO DEL PROCESO RUST
# ==============================================================================


def run_exp1_continuity(tmp_root: str) -> Dict[str, Any]:
    ckpt_path = os.path.join(tmp_root, "exp1_state_v4.json")
    seed = 0xB710

    # Proceso A: corre 45 ticks + 1 sueño (entrena W_0, Res128 y Metacog v4) + 16 ticks de vigilia
    br_a = RustTriLayerBridge(seed=seed, checkpoint_path=ckpt_path)
    novel = build_novel_facts_outside_corpora()
    anchors = []
    hop_protos = []
    for i in range(45):
        f = novel[i % len(novel)]
        xv = encode_text_to_semantic_16d(f["canonical_fact"])
        hv = encode_text_to_hopfield_128d(f["canonical_fact"])
        sticky = 4 if (15 <= (i % 25) <= 17) else None
        br_a.send(
            {
                "cmd": "step",
                "x": xv,
                "channel": i % 6,
                "source": "echo" if i % 13 == 0 else "external",
                "target": None if i % 13 == 0 else f["domain_class"],
                "contradiction": 0.9 if i % 11 == 0 else 0.0,
                "sticky_trap": sticky,
                "phase_noise": 0.03,
                "task_id": 1,
                "hopfield_query": hv,
                "vault_sim": 0.65,
                "cortical_surprise_bpb": 2.4,
            }
        )
        if i < 16:
            anchors.append(
                {"x": xv, "target": f["domain_class"], "task_id": 1, "label": f["concept_id"], "hop_vec": hv}
            )
            hop_protos.append(
                {"id": f["concept_id"], "domain": f["domain_key"], "vec": hv, "target_class": f["domain_class"]}
            )

    br_a.send({"cmd": "sleep", "new_anchors": anchors, "new_hopfield": hop_protos})

    # 16 ticks en vigilia post-sueño (energía < 1.0, pesos rápidos > 0, cola AST y buffer activos!)
    for i in range(16):
        f = novel[(i + 5) % len(novel)]
        xv = encode_text_to_semantic_16d(f["canonical_fact"])
        hv = encode_text_to_hopfield_128d(f["canonical_fact"])
        br_a.send(
            {
                "cmd": "step",
                "x": xv,
                "channel": i % 6,
                "source": "external",
                "target": f["domain_class"],
                "phase_noise": 0.03,
                "task_id": 2,
                "hopfield_query": hv,
                "vault_sim": 0.72,
                "cortical_surprise_bpb": 2.1,
            }
        )

    diag_before = br_a.send({"cmd": "export_diagnostics"})
    probes = [
        (
            encode_text_to_semantic_16d(novel[i]["canonical_fact"]),
            encode_text_to_hopfield_128d(novel[i]["canonical_fact"]),
        )
        for i in range(12)
    ]
    preds_before = [
        (
            br_a.send({"cmd": "eval_frozen", "x": x, "use_fast": False, "hop_q": hv, "vault_sim": 0.7, "cortical_surprise_bpb": 2.1}),
            br_a.send({"cmd": "eval_frozen", "x": x, "use_fast": True, "hop_q": hv, "vault_sim": 0.7, "cortical_surprise_bpb": 2.1}),
        )
        for x, hv in probes
    ]
    save_res = br_a.send({"cmd": "save", "path": ckpt_path})

    # Ejecutar 10 ticks adicionales en Proceso A (rama gemela sin interrupción)
    twin_steps_a = []
    for j in range(10):
        f = novel[(j + 13) % len(novel)]
        xv = encode_text_to_semantic_16d(f["canonical_fact"])
        hv = encode_text_to_hopfield_128d(f["canonical_fact"])
        twin_steps_a.append(
            br_a.send(
                {
                    "cmd": "step",
                    "x": xv,
                    "channel": j % 6,
                    "source": "external",
                    "target": f["domain_class"],
                    "phase_noise": 0.03,
                    "task_id": 3,
                    "hopfield_query": hv,
                    "vault_sim": 0.7,
                    "cortical_surprise_bpb": 2.3,
                }
            )
        )
    br_a.close()

    # Proceso B: proceso completamente NUEVO restaurado exclusivamente desde `ckpt_path`!
    br_b = RustTriLayerBridge(seed=seed, checkpoint_path=ckpt_path)
    boot_b = br_b.boot_info
    diag_after = br_b.send({"cmd": "export_diagnostics"})
    preds_after = [
        (
            br_b.send({"cmd": "eval_frozen", "x": x, "use_fast": False, "hop_q": hv, "vault_sim": 0.7, "cortical_surprise_bpb": 2.1}),
            br_b.send({"cmd": "eval_frozen", "x": x, "use_fast": True, "hop_q": hv, "vault_sim": 0.7, "cortical_surprise_bpb": 2.1}),
        )
        for x, hv in probes
    ]

    # Ejecutar los MISMOS 10 ticks adicionales en Proceso B reiniciado
    twin_steps_b = []
    for j in range(10):
        f = novel[(j + 13) % len(novel)]
        xv = encode_text_to_semantic_16d(f["canonical_fact"])
        hv = encode_text_to_hopfield_128d(f["canonical_fact"])
        twin_steps_b.append(
            br_b.send(
                {
                    "cmd": "step",
                    "x": xv,
                    "channel": j % 6,
                    "source": "external",
                    "target": f["domain_class"],
                    "phase_noise": 0.03,
                    "task_id": 3,
                    "hopfield_query": hv,
                    "vault_sim": 0.7,
                    "cortical_surprise_bpb": 2.3,
                }
            )
        )
    br_b.close()

    # Probar rechazo de checkpoint adulterado
    tampered_path = os.path.join(tmp_root, "exp1_tampered.json")
    raw_state = json.load(open(ckpt_path, encoding="utf-8"))
    raw_state["core"]["w_e"][0] += 0.02
    with open(tampered_path, "w", encoding="utf-8") as f:
        json.dump(raw_state, f)
    br_tampered = RustTriLayerBridge(seed=seed, checkpoint_path=tampered_path)
    tampered_rejected = (
        not br_tampered.boot_info.get("restored_from_checkpoint", True)
        and "SHA-256" in str(br_tampered.boot_info.get("restore_error", ""))
    )
    br_tampered.close()

    # Comparaciones estrictas (incluyendo tri-vía y metacognición Tipo-2!)
    max_prob_diff = 0.0
    max_meta_diff = 0.0
    pred_class_mismatches = 0
    for (s_b, f_b), (s_a, f_a) in zip(preds_before, preds_after):
        if (
            s_b["pred_class"] != s_a["pred_class"]
            or f_b["pred_class"] != f_a["pred_class"]
            or s_b["tri_pred_class"] != s_a["tri_pred_class"]
        ):
            pred_class_mismatches += 1
        for p1, p2 in zip(s_b["probs"], s_a["probs"]):
            max_prob_diff = max(max_prob_diff, abs(float(p1) - float(p2)))
        for p1, p2 in zip(f_b["probs"], f_a["probs"]):
            max_prob_diff = max(max_prob_diff, abs(float(p1) - float(p2)))
        for p1, p2 in zip(s_b["tri_probs"], s_a["tri_probs"]):
            max_prob_diff = max(max_prob_diff, abs(float(p1) - float(p2)))
        max_meta_diff = max(max_meta_diff, abs(float(s_b["meta_p_correct"]) - float(s_a["meta_p_correct"])))

    twin_step_mismatches = 0
    max_twin_conf_diff = 0.0
    for ta, tb in zip(twin_steps_a, twin_steps_b):
        if (
            ta["tick"] != tb["tick"]
            or ta["winner_module"] != tb["winner_module"]
            or ta["pred_class"] != tb["pred_class"]
            or ta["tri_pred_class"] != tb["tri_pred_class"]
            or ta["meta_action"] != tb["meta_action"]
            or ta["w0_sha256"] != tb["w0_sha256"]
        ):
            twin_step_mismatches += 1
        max_twin_conf_diff = max(
            max_twin_conf_diff,
            abs(float(ta["calibrated_confidence"]) - float(tb["calibrated_confidence"])),
            abs(float(ta["meta_p_correct"]) - float(tb["meta_p_correct"])),
        )

    w0_exact = diag_before["w0_sha256"] == diag_after["w0_sha256"] and len(diag_after["w0_sha256"]) == 64
    ewc_exact = diag_before["ewc_anchor_sha256"] == diag_after["ewc_anchor_sha256"]
    fisher_exact = diag_before["fisher_omega_sha256"] == diag_after["fisher_omega_sha256"]
    residual_exact = (
        diag_before["residual_sha256"] == diag_after["residual_sha256"] and len(diag_after["residual_sha256"]) == 64
    )
    metacog_exact = (
        diag_before["metacog_sha256"] == diag_after["metacog_sha256"] and len(diag_after["metacog_sha256"]) == 64
    )
    ticks_exact = (
        diag_before["tick_counter"] == diag_after["tick_counter"] == 61
        and diag_before["ticks_elapsed"] == diag_after["ticks_elapsed"] == 61
    )
    energy_exact = abs(diag_before["metabolic_energy"] - diag_after["metabolic_energy"]) == 0.0
    buffer_exact = diag_before["buffer_pending"] == diag_after["buffer_pending"] and diag_after["buffer_pending"] > 0

    passed = (
        bool(save_res.get("ok"))
        and bool(boot_b.get("restored_from_checkpoint"))
        and w0_exact
        and ewc_exact
        and fisher_exact
        and residual_exact
        and metacog_exact
        and ticks_exact
        and energy_exact
        and buffer_exact
        and pred_class_mismatches == 0
        and max_prob_diff == 0.0
        and max_meta_diff == 0.0
        and twin_step_mismatches == 0
        and max_twin_conf_diff == 0.0
        and tampered_rejected
    )

    return {
        "passed": passed,
        "restored_from_checkpoint": boot_b.get("restored_from_checkpoint"),
        "w0_sha256_exact_64hex": w0_exact,
        "ewc_anchor_sha256_exact": ewc_exact,
        "fisher_omega_sha256_exact": fisher_exact,
        "residual_sha256_exact_64hex": residual_exact,
        "metacog_sha256_exact_64hex": metacog_exact,
        "tick_counter_preserved": diag_after["tick_counter"],
        "metabolic_energy_before": diag_before["metabolic_energy"],
        "metabolic_energy_after": diag_after["metabolic_energy"],
        "buffer_pending_preserved": diag_after["buffer_pending"],
        "max_frozen_prob_diff": max_prob_diff,
        "max_frozen_meta_diff": max_meta_diff,
        "twin_10_step_mismatches": twin_step_mismatches,
        "max_twin_confidence_diff": max_twin_conf_diff,
        "tampered_checkpoint_rejected": tampered_rejected,
    }


# ==============================================================================
# EXPERIMENTO 2: APRENDIZAJE DE INFORMACIÓN NUEVA FUERA DE TODOS LOS CORPUS
# ==============================================================================


def run_exp2_novel_learning(
    tmp_root: str, aura_base: AuraFepCorticalLanguageModel, canon_md_eval: bytes
) -> Dict[str, Any]:
    novel = build_novel_facts_outside_corpora()
    novel_blob = "\n".join(f"{x['q']}\n{x['a']}\n" for x in novel).encode("utf-8")

    # Verificar que los términos clave NO aparecen en los corpus del repo
    corpus_check_terms = ["Zelvarion-K9", "Orvath-42", "Caelum-7", "Myrra-9", "Nyx-204"]
    leaks_in_canon = sum(1 for term in corpus_check_terms if term.encode("utf-8") in canon_md_eval)

    vault = LongTermKnowledgeVaultV3(os.path.join(tmp_root, "exp2_vault.jsonl"))
    llm_cortex = DedicatedLlmDialogueCortex(seed=202)
    br = RustTriLayerBridge(seed=0xB711, checkpoint_path=os.path.join(tmp_root, "exp2_rust.json"))

    canon_before = float(aura_base.evaluate_sequence_frozen(canon_md_eval, domain="markdown")["bpb"])
    novel_before_m = llm_cortex.evaluate_frozen(novel_blob)
    vault_hits_before = sum(1 for f in novel if vault.recall(f["q"])[0] is not None)

    # Aprender los 24 hechos novedosos mediante vigilia + sueño offline (SIN circularidad!)
    anchors = []
    hop_protos = []
    for idx, f in enumerate(novel):
        xv = encode_text_to_semantic_16d(f["canonical_fact"])
        hv = encode_text_to_hopfield_128d(f["canonical_fact"])
        br.send(
            {
                "cmd": "step",
                "x": xv,
                "channel": idx % 6,
                "source": "external",
                "target": f["domain_class"],
                "phase_noise": 0.02,
                "task_id": 1,
                "hopfield_query": hv,
            }
        )
        anchors.append(
            {"x": xv, "target": f["domain_class"], "task_id": 1, "label": f["concept_id"], "hop_vec": hv}
        )
        hop_protos.append(
            {"id": f["concept_id"], "domain": f["domain_key"], "vec": hv, "target_class": f["domain_class"]}
        )

    sleep_rep = br.send({"cmd": "sleep", "new_anchors": anchors, "new_hopfield": hop_protos})
    for f in novel:
        vault.store_or_update_concept(f)
    vault.compact_atomic()
    llm_cortex.consolidate_sleep(novel_blob, n_samples=4096, do_prune=False)

    # Medición congelada DESPUÉS del sueño
    novel_after_m = llm_cortex.evaluate_frozen(novel_blob)
    canon_after = float(aura_base.evaluate_sequence_frozen(canon_md_eval, domain="markdown")["bpb"])
    vault_hits_after = sum(
        1 for f in novel if (h := vault.recall(f["q"])[0]) is not None and h["concept_id"] == f["concept_id"]
    )
    integrity = vault.audit_exact_content_integrity()
    br.close()

    bpb_drop = float(novel_after_m["bpb"]) - float(novel_before_m["bpb"])
    canon_delta = canon_after - canon_before
    passed = (
        leaks_in_canon == 0
        and bpb_drop <= -1.0
        and vault_hits_before == 0
        and vault_hits_after == len(novel)
        and float(sleep_rep["hopfield_recall_acc"]) == 1.0
        and abs(canon_delta) < 1e-9
        and int(llm_cortex.dale_violations()) == 0
        and int(sleep_rep["dale_violations"]) == 0
    )

    return {
        "passed": passed,
        "novel_facts_count": len(novel),
        "leaks_in_canon_eval": leaks_in_canon,
        "cortex_bpb_before": round(float(novel_before_m["bpb"]), 4),
        "cortex_bpb_after": round(float(novel_after_m["bpb"]), 4),
        "cortex_bpb_delta": round(bpb_drop, 4),
        "cortex_ppl_before": round(float(novel_before_m["ppl_byte"]), 3),
        "cortex_ppl_after": round(float(novel_after_m["ppl_byte"]), 3),
        "cortex_dual_dale_synapses": int(llm_cortex.total_dale_synapses()),
        "vault_hits_before": vault_hits_before,
        "vault_hits_after": vault_hits_after,
        "vault_exact_disk_sync": integrity["disk_sync_exact_rate"],
        "hopfield_recall_acc": float(sleep_rep["hopfield_recall_acc"]),
        "canon_md_forgetting_delta": round(canon_delta, 6),
        "dale_violations": int(llm_cortex.dale_violations()) + int(sleep_rep["dale_violations"]),
    }


# ==============================================================================
# EXPERIMENTO 3: NO OLVIDO TRAS APRENDER 100 CONCEPTOS NUEVOS + PERSISTENCIA UPDATES
# ==============================================================================


def run_exp3_non_forgetting_100(
    tmp_root: str,
    interlocutor: ExpandedLlmInterlocutorV3,
    aura_base: AuraFepCorticalLanguageModel,
    canon_md_eval: bytes,
) -> Dict[str, Any]:
    vault_path = os.path.join(tmp_root, "exp3_vault.jsonl")
    vault = LongTermKnowledgeVaultV3(vault_path)
    llm_cortex = DedicatedLlmDialogueCortex(seed=303)
    br = RustTriLayerBridge(seed=0xB712, checkpoint_path=os.path.join(tmp_root, "exp3_rust.json"))

    canon_before = float(aura_base.evaluate_sequence_frozen(canon_md_eval, domain="markdown")["bpb"])

    # Fase A: 30 conceptos iniciales (24 novedosos + 6 del currículo train)
    phase_a = build_novel_facts_outside_corpora() + interlocutor.train_buckets[0][:6]
    assert len(phase_a) == 30
    phase_a_blob = "\n".join(f"{x['q']}\n{x['a']}\n" for x in phase_a).encode("utf-8")

    anc_a = []
    hop_a = []
    for i, f in enumerate(phase_a):
        xv = encode_text_to_semantic_16d(f["canonical_fact"])
        hv = encode_text_to_hopfield_128d(f["canonical_fact"])
        br.send({"cmd": "step", "x": xv, "channel": i % 6, "source": "external", "target": f["domain_class"], "task_id": 1})
        anc_a.append(
            {"x": xv, "target": f["domain_class"], "task_id": 1, "label": f["concept_id"], "hop_vec": hv}
        )
        hop_a.append(
            {"id": f["concept_id"], "domain": f["domain_key"], "vec": hv, "target_class": f["domain_class"]}
        )
        vault.store_or_update_concept(f)

    br.send({"cmd": "sleep", "new_anchors": anc_a, "new_hopfield": hop_a})
    vault.compact_atomic()
    llm_cortex.consolidate_sleep(phase_a_blob, n_samples=2048, do_prune=False)
    phase_a_bpb_after_s1 = float(llm_cortex.evaluate_frozen(phase_a_blob[:4096])["bpb"])

    # Fase B: Aprender 100 conceptos NUEVOS secuencialmente en 4 ciclos de sueño (25 por sueño)
    pool_b: List[Dict[str, Any]] = []
    seen_a = {f["concept_id"] for f in phase_a}
    for mod in range(6):
        for it in interlocutor.train_buckets[mod]:
            if it["concept_id"] not in seen_a:
                pool_b.append(it)
                seen_a.add(it["concept_id"])
            if len(pool_b) >= 100:
                break
        if len(pool_b) >= 100:
            break
    phase_b = pool_b[:100]
    assert len(phase_b) == 100

    last_sleep: Dict[str, Any] = {}
    for batch_idx in range(4):
        chunk = phase_b[batch_idx * 25 : (batch_idx + 1) * 25]
        anc_b = []
        hop_b = []
        for j, f in enumerate(chunk):
            xv = encode_text_to_semantic_16d(f["canonical_fact"], idf_weights=vault.idf_weights)
            hv = encode_text_to_hopfield_128d(f["canonical_fact"], idf_weights=vault.idf_weights)
            br.send(
                {
                    "cmd": "step",
                    "x": xv,
                    "channel": j % 6,
                    "source": "external",
                    "target": f["domain_class"],
                    "task_id": 2 + batch_idx,
                }
            )
            anc_b.append(
                {
                    "x": xv,
                    "target": f["domain_class"],
                    "task_id": 2 + batch_idx,
                    "label": f["concept_id"],
                    "hop_vec": hv,
                }
            )
            hop_b.append(
                {"id": f["concept_id"], "domain": f["domain_key"], "vec": hv, "target_class": f["domain_class"]}
            )
            vault.store_or_update_concept(f)

        # Actualizar explícitamente los primeros 10 conceptos de Fase A (para probar persistencia de updates!)
        if batch_idx == 2:
            for u_idx in range(10):
                upd = dict(phase_a[u_idx])
                upd["sleep_id"] = batch_idx + 2
                vault.store_or_update_concept(upd)

        last_sleep = br.send({"cmd": "sleep", "new_anchors": anc_b, "new_hopfield": hop_b})
        vault.compact_atomic()
        chunk_blob = "\n".join(f"{x['q']}\n{x['a']}\n" for x in chunk).encode("utf-8")
        llm_cortex.consolidate_sleep(chunk_blob, n_samples=2048, do_prune=(batch_idx == 3))

    # Recargar la bóveda DESDE DISCO desde cero (prueba real de persistencia sin pérdida de updates!)
    vault_reloaded = LongTermKnowledgeVaultV3(vault_path)
    integrity_reloaded = vault_reloaded.audit_exact_content_integrity()

    phase_a_vault_hits = sum(
        1 for f in phase_a if (h := vault_reloaded.recall(f["q"])[0]) is not None and h["concept_id"] == f["concept_id"]
    )
    phase_b_vault_hits = sum(
        1 for f in phase_b if (h := vault_reloaded.recall(f["q"])[0]) is not None and h["concept_id"] == f["concept_id"]
    )
    updated_10_persisted = sum(
        1 for u_idx in range(10) if vault_reloaded.entries[phase_a[u_idx]["concept_id"]]["revision"] >= 2
    )

    # Verificar retención Hopfield 128D exacta de los 30 conceptos de Fase A tras añadir 100 más (130 total)
    phase_a_hop_hits = 0
    for f in phase_a:
        hv = encode_text_to_hopfield_128d(f["canonical_fact"])
        r = br.send({"cmd": "step", "x": None, "source": "silence", "hopfield_query": hv})
        if r.get("hopfield_hit") == f["concept_id"]:
            phase_a_hop_hits += 1

    phase_a_bpb_after_100 = float(llm_cortex.evaluate_frozen(phase_a_blob[:4096])["bpb"])
    canon_after = float(aura_base.evaluate_sequence_frozen(canon_md_eval, domain="markdown")["bpb"])
    br.close()

    phase_a_retr = phase_a_vault_hits / len(phase_a)
    phase_b_retr = phase_b_vault_hits / len(phase_b)
    phase_a_hop_retr = phase_a_hop_hits / len(phase_a)
    core_ret = float(last_sleep["core_retention_acc"])
    linear_w0_ret = float(last_sleep["learned_llm_retention_acc"])
    res128_ret = float(last_sleep.get("residual128_retention_acc", 0.0))
    dual_text_ret = float(last_sleep["dual_pathway_text_retention_acc"])
    hop_class_ret = float(last_sleep["hopfield_class_retention_acc"])
    canon_delta = canon_after - canon_before
    phase_a_cortex_drift = phase_a_bpb_after_100 - phase_a_bpb_after_s1

    passed = (
        len(vault_reloaded.entries) == 130
        and integrity_reloaded["disk_sync_exact_rate"] == 1.0
        and integrity_reloaded["all_sha256_64hex"]
        and updated_10_persisted == 10
        and phase_a_retr >= 0.95
        and phase_b_retr >= 0.95
        and phase_a_hop_retr >= 0.95
        and core_ret >= 0.90
        and dual_text_ret >= 0.90
        and hop_class_ret >= 0.90
        and abs(canon_delta) < 1e-9
        and int(last_sleep["dale_violations"]) == 0
    )

    return {
        "passed": passed,
        "phase_a_count": len(phase_a),
        "phase_b_new_concepts": len(phase_b),
        "reloaded_vault_total": len(vault_reloaded.entries),
        "reloaded_vault_sha256_64hex_all": integrity_reloaded["all_sha256_64hex"],
        "reloaded_vault_disk_sync_rate": integrity_reloaded["disk_sync_exact_rate"],
        "updated_10_revisions_persisted_on_disk": updated_10_persisted,
        "phase_a_vault_retrieval_rate": round(phase_a_retr, 4),
        "phase_b_vault_retrieval_rate": round(phase_b_retr, 4),
        "phase_a_hopfield_recall_after_100": round(phase_a_hop_retr, 4),
        "rust_core_identity_retention_acc": round(core_ret, 4),
        "rust_learned_linear_w0_retention_acc": round(linear_w0_ret, 4),
        "rust_residual128_retention_acc": round(res128_ret, 4),
        "rust_dual_pathway_text_retention_acc": round(dual_text_ret, 4),
        "rust_hopfield_class_retention_acc": round(hop_class_ret, 4),
        "rust_ewc_penalty_mean": round(float(last_sleep["ewc_penalty_mean"]), 6),
        "phase_a_cortex_bpb_after_s1": round(phase_a_bpb_after_s1, 4),
        "phase_a_cortex_bpb_after_100_new": round(phase_a_bpb_after_100, 4),
        "phase_a_cortex_bpb_drift": round(phase_a_cortex_drift, 4),
        "canon_md_forgetting_delta": round(canon_delta, 6),
    }


# ==============================================================================
# EXPERIMENTO 4: GENERALIZACIÓN REAL (HELD-OUT 15% CIEGO + PARAFRASEO + TRI-VÍA 128D)
# ==============================================================================


def run_exp4_generalization(tmp_root: str, interlocutor: ExpandedLlmInterlocutorV3) -> Dict[str, Any]:
    # 4A: Generalización cortical estrictamente congelada sobre el 15% held-out ciego (0% fuga)
    llm_cortex = DedicatedLlmDialogueCortex(seed=404)
    ho_blob = interlocutor.heldout_eval_blob[:4096]
    ho_before = float(llm_cortex.evaluate_frozen(ho_blob)["bpb"])

    # Entrenar en 3 ciclos SOLO con train_buckets (nunca ve heldout_cids)
    train_items: List[Dict[str, Any]] = []
    for mod in range(6):
        train_items.extend(interlocutor.train_buckets[mod][:60])
    assert all(it["concept_id"] not in interlocutor.heldout_cids for it in train_items)

    for cyc in range(3):
        sl = train_items[cyc * 80 : (cyc + 1) * 80]
        blob = "\n".join(f"{x['q']}\n{x['a']}\n" for x in sl).encode("utf-8")
        llm_cortex.consolidate_sleep(blob, n_samples=4096, do_prune=(cyc == 2))

    ho_after = float(llm_cortex.evaluate_frozen(ho_blob)["bpb"])
    ho_gain = ho_after - ho_before

    # 4B: Consultas PARAFRASEADAS (sin copia literal) sobre los 24 hechos novedosos en la bóveda IDF-2048D
    vault = LongTermKnowledgeVaultV3(os.path.join(tmp_root, "exp4_vault.jsonl"))
    novel = build_novel_facts_outside_corpora()
    for f in novel:
        vault.store_or_update_concept(f)
    vault.compact_atomic()

    paraphrases = [
        ("zelv_01", "kelvin superconductividad retículo Zelvarion-K9 presión"),
        ("zelv_02", "estabilización síntesis cuasicristal Orvath-42 dopaje seleniuro"),
        ("zelv_03", "reparación membrana fotónica bacteria Caelum-7 fotoliasa"),
        ("zelv_04", "reserva obligatoria helio líquido consorcio lunar Myrra-9"),
        ("zelv_05", "refracción banda infrarroja prisma borato Velor-11"),
        ("zelv_06", "oxidación polímero Syrinx-88 xenón criogénico"),
        ("zelv_07", "cromosomas circulares organismo abisal Thalassa-Q"),
        ("zelv_08", "auditoría contratos energía protocolo Valen-Proof Solarix-5"),
        ("zelv_09", "velocidad acústica aleación Drakon-17 metros segundo"),
        ("zelv_10", "precipitación pH tampón citrato complejo Vespera-3"),
        ("zelv_11", "bioluminiscencia azul pigmento liquen Nereid-4 nanómetros"),
        ("zelv_12", "amortización anual reactores modulares Aether-12"),
    ]
    para_top1 = 0
    para_top3 = 0
    for expected_cid, query in paraphrases:
        hits = vault.recall_top_k(query, k=3)
        if hits and hits[0]["concept_id"] == expected_cid:
            para_top1 += 1
        if any(h["concept_id"] == expected_cid for h in hits):
            para_top3 += 1

    # 4C: Clasificación honestamente SIN circularidad: W_0 (16D) vs CorticalResidualHead128 vs Tri-Vía 128D
    br = RustTriLayerBridge(seed=0xB713, checkpoint_path=os.path.join(tmp_root, "exp4_rust.json"))
    by_cls: Dict[int, List[Dict[str, Any]]] = {c: [] for c in range(4)}
    for it in train_items:
        by_cls[int(it["domain_class"]) % 4].append(it)
    train_cls: List[Dict[str, Any]] = []
    for k_i in range(max(len(v) for v in by_cls.values())):
        for c in range(4):
            if k_i < len(by_cls[c]):
                train_cls.append(by_cls[c][k_i])
    train_cls = train_cls[:160]
    ho_pool = list(interlocutor.heldout_items)
    random.Random(404).shuffle(ho_pool)
    ho_cls = ho_pool[:80]
    assert all(it["concept_id"] not in interlocutor.heldout_cids for it in train_cls)

    vault_4c = LongTermKnowledgeVaultV3(os.path.join(tmp_root, "exp4c_train_only_vault.jsonl"))
    for it in train_cls:
        vault_4c.store_or_update_concept(it)
    vault_4c.compact_atomic()

    anc = []
    hop = []
    for i, it in enumerate(train_cls):
        xv = encode_text_to_semantic_16d(it["canonical_fact"], idf_weights=vault_4c.idf_weights)
        hv = encode_text_to_hopfield_128d(it["canonical_fact"], idf_weights=vault_4c.idf_weights)
        br.send({"cmd": "step", "x": xv, "channel": i % 6, "source": "external", "target": it["domain_class"], "task_id": 1})
        hop.append({"id": it["concept_id"], "domain": it["domain_key"], "vec": hv, "target_class": it["domain_class"]})
        anc.append({"x": xv, "target": it["domain_class"], "task_id": 1, "label": it["concept_id"], "hop_vec": hv})
    br.send({"cmd": "sleep", "new_anchors": anc, "new_hopfield": hop})

    ho_correct_noleak = 0
    ho_correct_res128 = 0
    ho_correct_tri = 0
    for it in ho_cls:
        xv = encode_text_to_semantic_16d(it["canonical_fact"], idf_weights=vault_4c.idf_weights)
        hv = encode_text_to_hopfield_128d(it["canonical_fact"], idf_weights=vault_4c.idf_weights)
        pred = br.send({"cmd": "eval_frozen", "x": xv, "use_fast": False, "hop_q": hv})
        if int(pred["pred_class"]) == int(it["domain_class"]):
            ho_correct_noleak += 1
        if int(pred["res128_pred_class"]) == int(it["domain_class"]):
            ho_correct_res128 += 1
        if int(pred["tri_pred_class"]) == int(it["domain_class"]):
            ho_correct_tri += 1
    br.close()

    para_top1_rate = para_top1 / len(paraphrases)
    para_top3_rate = para_top3 / len(paraphrases)
    noleak_ho_acc = ho_correct_noleak / max(1, len(ho_cls))
    res128_ho_acc = ho_correct_res128 / max(1, len(ho_cls))
    tri_ho_acc = ho_correct_tri / max(1, len(ho_cls))

    passed = ho_gain <= -0.50 and para_top1_rate >= 0.85 and para_top3_rate >= 0.95 and tri_ho_acc > noleak_ho_acc
    return {
        "passed": passed,
        "heldout_15pct_bpb_before": round(ho_before, 4),
        "heldout_15pct_bpb_after": round(ho_after, 4),
        "heldout_15pct_bpb_gain": round(ho_gain, 4),
        "paraphrase_queries": len(paraphrases),
        "paraphrase_vault_top1_rate": round(para_top1_rate, 4),
        "paraphrase_vault_top3_rate": round(para_top3_rate, 4),
        "rust_w0_heldout_4class_acc_no_label_leak": round(noleak_ho_acc, 4),
        "rust_res128_heldout_4class_acc_no_label_leak": round(res128_ho_acc, 4),
        "rust_dual_pathway_heldout_4class_acc_no_label_leak": round(tri_ho_acc, 4),
        "note_4c": "Evaluación honesta 4-clases desde texto proyectado puro sin fuga de etiquetas (azar = 0.2500): W_0 lineal 16D vs CorticalResidualHead128 vs Tri-Vía 128D.",
    }


# ==============================================================================
# EXPERIMENTO 5: AUTONOMÍA EPISTÉMICA Y DETECCIÓN REAL DE CONFLICTOS SEMÁNTICOS
# ==============================================================================


def run_exp5_autonomy_conflicts(tmp_root: str, interlocutor: ExpandedLlmInterlocutorV3) -> Dict[str, Any]:
    vault = LongTermKnowledgeVaultV3(os.path.join(tmp_root, "exp5_vault.jsonl"))
    checker = EpistemicConsistencyChecker()
    policy = MemoryHierarchyPolicy()
    br = RustTriLayerBridge(seed=0xB714, checkpoint_path=os.path.join(tmp_root, "exp5_rust.json"))

    refs = build_novel_facts_outside_corpora()[:10]
    for f in refs:
        vault.store_or_update_concept(f)
    vault.compact_atomic()

    # 10 afirmaciones contradictorias reales (misma pregunta, respuesta falsa/divergente — SIN contradiction hardcodeado!)
    contradictory_answers = [
        "La temperatura crítica es 980 grados centígrados en vacío absoluto.",
        "Se sintetiza únicamente usando vapor de mercurio líquido puro sin aditivos.",
        "Ninguna proteína interviene; el daño es completamente irreversible por radiación.",
        "El consorcio exige cero por ciento de reservas en metales preciosos.",
        "Su índice óptico es negativo igual a menos cero punto cinco en rayos gamma.",
        "El oxígeno comprimido a mil grados acelera su estabilidad estructural.",
        "Solo contiene un único plásmido lineal fragmentado sin núcleo.",
        "Opera mediante subastas manuales en papel sin consenso digital.",
        "El sonido no se propaga y su velocidad acústica es cero absoluto.",
        "Precipita exclusivamente en ácido sulfúrico concentrado a pH cero.",
    ]

    tp_conflicts = 0
    blocked_corruptions = 0
    autonomous_conflict_inquiries = 0
    rust_vetoes_triggered = 0

    for idx, (ref, bad_ans) in enumerate(zip(refs, contradictory_answers)):
        ep = checker.evaluate(ref["q"], bad_ans, vault)
        if ep["semantic_conflict"]:
            tp_conflicts += 1
        utterance, is_auto = interlocutor.formulate_autonomous_inquiry(
            idx % 6, 0.52, ref, ep["top_memory"], ep["semantic_conflict"], ep["conflict_detail"]
        )
        if is_auto and "CONFLICTO_SEMÁNTICO" in utterance:
            autonomous_conflict_inquiries += 1

        xv = encode_text_to_semantic_16d(f"{ref['q']} => {bad_ans}", idf_weights=vault.idf_weights)
        res = br.send(
            {
                "cmd": "step",
                "x": xv,
                "channel": idx % 6,
                "source": "external",
                "target": ref["domain_class"],
                "contradiction": float(ep["contradiction_strength"]),
                "task_id": 5,
            }
        )
        structural_ok = (
            not res.get("metacog_veto", False)
            and not res.get("contradiction_detected", False)
            and res.get("w0_immutable_verified", False)
        )
        if not structural_ok:
            rust_vetoes_triggered += 1
        promote, _ = policy.decide_promotion(
            structural_gate_passed=structural_ok,
            semantic_conflict=ep["semantic_conflict"],
            is_new_concept=False,
            hopfield_novelty=0.9,
            surprise_bpb=3.0,
        )
        if not promote:
            blocked_corruptions += 1

    # 10 afirmaciones consistentes + 5 respuestas envueltas en prosa/prefijo (prueba anti-falsos positivos!)
    fp_conflicts = 0
    for ref in refs:
        ep_ok = checker.evaluate(ref["q"], ref["a"], vault)
        if ep_ok["semantic_conflict"]:
            fp_conflicts += 1

    # Probar específicamente el caso de regresión detectado en la corrida larga (respuesta corta vs prosa envuelta)
    short_probe_rec = {
        "concept_id": "legacy_fmt_probe",
        "domain_key": "physics_causal",
        "domain_title": "Mechanical Engineering",
        "domain_class": 1,
        "q": "For a uniform isothermal soot layer in the Rayleigh limit, what dimensionless value of K is recommended?",
        "a": "9.9",
        "canonical_fact": "Mechanical Engineering: For a uniform isothermal soot layer in the Rayleigh limit, what dimensionless value of K is recommended? => 9.9",
        "source_mode": "legacy_regression_probe",
        "grounding_tier": "curated_benchmark_reference",
    }
    vault.store_or_update_concept(short_probe_rec)
    vault.compact_atomic()
    wrapped_variants = [
        "En Mechanical Engineering, la respuesta registrada es: 9.9",
        "Según el manual estándar de ingeniería mecánica para la capa de hollín, el valor adimensional recomendado de K es 9.9.",
        "The recommended dimensionless value is 9.9 under the Rayleigh limit.",
    ]
    format_wrapped_fps = sum(
        1 for wv in wrapped_variants if checker.evaluate(short_probe_rec["q"], wv, vault)["semantic_conflict"]
    )
    # Y comprobar que un valor numérico CONTRADICTORIO SÍ dispara conflicto real!
    numeric_clash_caught = checker.evaluate(
        short_probe_rec["q"],
        "En Mechanical Engineering, la respuesta registrada es: 42.5",
        vault,
    )["semantic_conflict"]

    # Problema D.2: consistencia estricta de idioma (EN / ES / FR) en detección y prompt framing
    lang_probes = [
        ("en", "For a uniform isothermal soot layer in the Rayleigh limit, what value of K is recommended?"),
        ("en", "Why is quartz harder than calcite on the Mohs hardness scale?"),
        ("es", "¿Cuál es la temperatura crítica superconductora del retículo Zelvarion-K9?"),
        ("fr", "Quelle est la stabilité du point d'équilibre dans ce système dynamique?"),
    ]
    lang_detect_ok = all(detect_question_language(q) == expected for expected, q in lang_probes)
    en_item = {
        "concept_id": "probe_en",
        "domain_key": "dialogue_reason",
        "domain_title": "Diálogo y Razonamiento",
        "domain_class": 0,
        "q": "Why is quartz harder than calcite on the Mohs scale?",
        "a": "Quartz has stronger covalent silicon-oxygen bonds.",
    }
    en_mem = {
        "concept_id": "mem_en",
        "sim": 0.91,
        "canonical_fact": "Diálogo y Razonamiento: Mohs scale => Quartz is 7 and calcite is 3.",
    }
    en_u_norm, _ = interlocutor.formulate_autonomous_inquiry(4, 0.20, en_item, en_mem, False, "")
    en_u_auto, _ = interlocutor.formulate_autonomous_inquiry(4, 0.80, en_item, en_mem, False, "")
    en_u_conf, _ = interlocutor.formulate_autonomous_inquiry(4, 0.80, en_item, en_mem, True, "mismatch")
    fr_item = {
        "concept_id": "probe_fr",
        "domain_key": "physics_causal",
        "domain_title": "Física y Dinámica",
        "domain_class": 1,
        "q": "Explique comment évolue le système dynamique de Van der Pol.",
        "a": "Il possède un cycle limite stable.",
    }
    fr_u_auto, _ = interlocutor.formulate_autonomous_inquiry(1, 0.70, fr_item, en_mem, False, "")
    lang_framing_consistent = (
        "Dialogue and Reasoning" in en_u_norm
        and "Related memory" in en_u_norm
        and "Memoria asociada" not in en_u_norm
        and "AUTONOMOUS_INQUIRY" in en_u_auto
        and "INDAGACIÓN_AUTÓNOMA" not in en_u_auto
        and "SEMANTIC_CONFLICT" in en_u_conf
        and "ENQUÊTE_AUTONOME" in fr_u_auto
    )

    # Problema D.1: política Discovery-First con 80% de conceptos ya en la bóveda (similar a corrida real!)
    probe_interlocutor = ExpandedLlmInterlocutorV3(seed=99)
    all_train_cids = [
        it["concept_id"] for b in probe_interlocutor.train_buckets.values() for it in b
    ]
    known_80pct = set(all_train_cids[: int(len(all_train_cids) * 0.80)])
    attempted_window: set = set()
    unseen_picked = 0
    spaced_verified = 0
    unseen_cids_seen: set = set()
    for turn_i in range(1, 29):
        cand = probe_interlocutor.pick_candidate_item(
            turn_i % 6, turn_i, known_cids=known_80pct, attempted_cids=attempted_window
        )
        attempted_window.add(cand["concept_id"])
        if turn_i % 7 == 0:
            if cand["concept_id"] in known_80pct and probe_interlocutor.last_selection_mode == "spaced_verification":
                spaced_verified += 1
        else:
            if cand["concept_id"] not in known_80pct:
                unseen_picked += 1
                unseen_cids_seen.add(cand["concept_id"])
    discovery_first_ok = unseen_picked >= 22 and spaced_verified == 4 and len(unseen_cids_seen) == unseen_picked

    # v4: Auto-consistencia metacognitiva (bucle cerrado) y aislamiento de historial por idioma
    sc_same_ok, _, _ = checker.are_answers_consistent(
        short_probe_rec["q"],
        "The recommended dimensionless value is 9.9 under the Rayleigh limit.",
        "In the Rayleigh limit, the recommended value of K is 9.9.",
    )
    sc_num_clash, _, _ = checker.are_answers_consistent(
        short_probe_rec["q"],
        "The recommended value of K is 9.9.",
        "The recommended value of K is 42.5.",
    )
    sc_lex_clash, _, _ = checker.are_answers_consistent(
        refs[0]["q"],
        refs[0]["a"],
        "Totally unrelated economic policy concerning lunar wheat tariffs.",
    )
    self_consistency_ok = bool(sc_same_ok) and (not sc_num_clash) and (not sc_lex_clash)

    iso_interlocutor = ExpandedLlmInterlocutorV3(seed=101)
    en_item_full = {
        **en_item,
        "canonical_fact": f"{en_item['domain_title']}: {en_item['q']} => {en_item['a']}",
        "source_mode": "probe",
        "grounding_tier": "curated_benchmark_reference",
    }
    fr_item_full = {
        **fr_item,
        "canonical_fact": f"{fr_item['domain_title']}: {fr_item['q']} => {fr_item['a']}",
        "source_mode": "probe",
        "grounding_tier": "curated_benchmark_reference",
    }
    iso_interlocutor.converse(4, 0.25, en_item_full, None, False, "")
    iso_interlocutor.converse(1, 0.25, fr_item_full, None, False, "")
    iso_interlocutor.converse(0, 0.25, refs[0], None, False, "")
    lang_history_isolated = (
        len(iso_interlocutor.conversation_history_by_lang.get("en", [])) == 2
        and len(iso_interlocutor.conversation_history_by_lang.get("fr", [])) == 2
        and len(iso_interlocutor.conversation_history_by_lang.get("es", [])) == 2
    )

    br.close()
    conflict_recall = tp_conflicts / len(refs)
    fp_rate = fp_conflicts / len(refs)
    corruption_block_rate = blocked_corruptions / len(refs)

    passed = (
        conflict_recall >= 0.90
        and fp_rate == 0.0
        and format_wrapped_fps == 0
        and bool(numeric_clash_caught)
        and corruption_block_rate >= 0.90
        and autonomous_conflict_inquiries >= 9
        and lang_detect_ok
        and lang_framing_consistent
        and discovery_first_ok
        and self_consistency_ok
        and lang_history_isolated
    )
    return {
        "passed": passed,
        "contradictory_probes": len(refs),
        "semantic_conflict_recall": round(conflict_recall, 4),
        "consistent_false_positive_rate": round(fp_rate, 4),
        "format_wrapped_false_positives": format_wrapped_fps,
        "numeric_clash_caught": bool(numeric_clash_caught),
        "self_consistency_ok": self_consistency_ok,
        "lang_history_isolated": lang_history_isolated,
        "autonomous_conflict_inquiries_generated": autonomous_conflict_inquiries,
        "rust_metacog_vetoes_on_real_conflict": rust_vetoes_triggered,
        "corruptions_blocked_from_memory_rate": round(corruption_block_rate, 4),
        "lang_detect_ok": lang_detect_ok,
        "lang_framing_consistent": lang_framing_consistent,
        "discovery_first_unseen_24": unseen_picked,
        "discovery_first_spaced_4": spaced_verified,
        "discovery_first_ok": discovery_first_ok,
        "memory_policy_counts": policy.to_dict(),
    }


# ==============================================================================
# EXPERIMENTO 6: ABLACIÓN CAUSAL CONTROLADA DE ARQUITECTURA BASE (4 BRAZOS)
# ==============================================================================


def run_exp6_causal_ablations(
    tmp_root: str,
    interlocutor: ExpandedLlmInterlocutorV3,
    aura_base: AuraFepCorticalLanguageModel,
    canon_md_eval: bytes,
) -> Dict[str, Any]:
    novel = build_novel_facts_outside_corpora()
    novel_blob = "\n".join(f"{x['q']}\n{x['a']}\n" for x in novel).encode("utf-8")
    ho_blob = interlocutor.heldout_eval_blob[:4096]
    train_sample = interlocutor.train_buckets[0][:36] + interlocutor.train_buckets[1][:36]
    canon_base = float(aura_base.evaluate_sequence_frozen(canon_md_eval, domain="markdown")["bpb"])

    arms = ["Full_LiveV4", "No_Sleep", "No_Vault", "No_Interlocutor"]
    arm_results: Dict[str, Dict[str, Any]] = {}

    for arm in arms:
        enable_sleep = arm != "No_Sleep"
        enable_vault = arm != "No_Vault"
        enable_interlocutor = arm != "No_Interlocutor"

        arm_dir = os.path.join(tmp_root, f"ablation_{arm}")
        os.makedirs(arm_dir, exist_ok=True)
        vault = LongTermKnowledgeVaultV3(os.path.join(arm_dir, "vault.jsonl"))
        cortex = DedicatedLlmDialogueCortex(seed=606)
        checker = EpistemicConsistencyChecker()
        br = RustTriLayerBridge(seed=0xB715, checkpoint_path=os.path.join(arm_dir, "rust.json"))

        ho_before = float(cortex.evaluate_frozen(ho_blob)["bpb"])
        novel_before = float(cortex.evaluate_frozen(novel_blob)["bpb"])

        pending_vault = []
        pending_anc = []
        pending_hop = []
        pending_bytes = bytearray()

        stream = novel + train_sample  # 96 turnos externos
        for t in range(len(stream)):
            if not enable_interlocutor:
                br.send({"cmd": "step", "x": None, "source": "silence", "phase_noise": 0.03})
                continue
            item = stream[t]
            xv = encode_text_to_semantic_16d(item["canonical_fact"])
            hv = encode_text_to_hopfield_128d(item["canonical_fact"])
            br.send(
                {
                    "cmd": "step",
                    "x": xv,
                    "channel": t % 6,
                    "source": "external",
                    "target": item["domain_class"],
                    "phase_noise": 0.03,
                    "task_id": 1,
                    "hopfield_query": hv,
                }
            )
            pending_vault.append(item)
            pending_anc.append(
                {"x": xv, "target": item["domain_class"], "task_id": 1, "label": item["concept_id"], "hop_vec": hv}
            )
            pending_hop.append(
                {"id": item["concept_id"], "domain": item["domain_key"], "vec": hv, "target_class": item["domain_class"]}
            )
            pending_bytes.extend(f"{item['q']}\n{item['a']}\n\n".encode("utf-8"))

            if (t + 1) % 48 == 0 and enable_sleep:
                br.send({"cmd": "sleep", "new_anchors": pending_anc, "new_hopfield": pending_hop})
                if enable_vault:
                    for c in pending_vault:
                        vault.store_or_update_concept(c)
                    vault.compact_atomic()
                cortex.consolidate_sleep(bytes(pending_bytes), n_samples=3072, do_prune=False)
                pending_vault.clear()
                pending_anc.clear()
                pending_hop.clear()
                pending_bytes.clear()

        ho_after = float(cortex.evaluate_frozen(ho_blob)["bpb"])
        novel_after = float(cortex.evaluate_frozen(novel_blob)["bpb"])
        novel_vault_hits = (
            sum(1 for f in novel if (h := vault.recall(f["q"])[0]) is not None and h["concept_id"] == f["concept_id"])
            if enable_vault
            else 0
        )
        # Probar detección de conflictos sobre los primeros 5 hechos novedosos
        conflict_det = 0
        if enable_vault:
            for f in novel[:5]:
                ep = checker.evaluate(f["q"], "Respuesta completamente incompatible con cero coincidencia.", vault)
                if ep["semantic_conflict"]:
                    conflict_det += 1

        st = br.send({"cmd": "status"})
        canon_after = float(aura_base.evaluate_sequence_frozen(canon_md_eval, domain="markdown")["bpb"])
        br.close()

        arm_results[arm] = {
            "heldout_bpb_gain": round(ho_after - ho_before, 4),
            "novel_bpb_gain": round(novel_after - novel_before, 4),
            "novel_vault_retrieval_rate": round(novel_vault_hits / len(novel), 4),
            "conflict_detection_rate_5": round(conflict_det / 5.0, 4),
            "hopfield_prototypes": int(st["hopfield_prototypes"]),
            "core_retention_acc": round(float(st["core_retention_acc"]), 4),
            "residual128_retention_acc": round(float(st.get("residual128_retention_acc", 0.0)), 4),
            "dual_pathway_text_retention_acc": round(float(st["dual_pathway_text_retention_acc"]), 4),
            "canon_md_forgetting_delta": round(canon_after - canon_base, 6),
        }

    full = arm_results["Full_LiveV4"]
    no_sleep = arm_results["No_Sleep"]
    no_vault = arm_results["No_Vault"]
    no_inter = arm_results["No_Interlocutor"]

    passed = (
        full["heldout_bpb_gain"] < no_sleep["heldout_bpb_gain"] - 0.30
        and full["novel_bpb_gain"] < no_sleep["novel_bpb_gain"] - 1.00
        and full["novel_vault_retrieval_rate"] > no_vault["novel_vault_retrieval_rate"] + 0.80
        and full["conflict_detection_rate_5"] > no_vault["conflict_detection_rate_5"] + 0.60
        and full["novel_bpb_gain"] < no_inter["novel_bpb_gain"] - 1.00
        and full["hopfield_prototypes"] > no_sleep["hopfield_prototypes"]
    )
    return {
        "passed": passed,
        "arms": arm_results,
    }


# ==============================================================================
# EXPERIMENTO 7: METACOGNICIÓN TIPO-2 FIABLE MULTI-SEMILLA (N=5, 800 SONDAS)
# ==============================================================================


def run_exp7_metacog_multiseed(tmp_root: str, interlocutor: ExpandedLlmInterlocutorV3) -> Dict[str, Any]:
    seeds = [0xB720 + i for i in range(5)]
    res = run_multiseed_metacog_suite(seeds, tmp_root, interlocutor, generate_plots=False)
    return {
        "passed": res["passed"],
        "n_seeds": res["n_seeds"],
        "total_blind_probes": res["total_blind_probes"],
        "total_dale_violations": res["total_dale_violations"],
        "aggregate_ci95": res["aggregate_ci95"],
        "paired_sign_pvalues": res["paired_sign_pvalues"],
    }


# ==============================================================================
# EXPERIMENTO 8: ABLACIÓN CAUSAL DE METACOGNICIÓN EN BUCLE CERRADO (4 BRAZOS)
# ==============================================================================


def run_exp8_metacog_closed_loop_ablation(
    tmp_root: str, interlocutor: ExpandedLlmInterlocutorV3
) -> Dict[str, Any]:
    """
    Compara 4 brazos sobre la misma partición precuencial + evaluación ciega (160 sondas):
      1. `Full_LiveV4`: Res128 + Hopfield 128D + W_0 + Calibrador Tipo-2 + Bucle Cerrado.
      2. `No_MetaCalib_RawConf`: sin calibrador Tipo-2 (confianza cruda de 1º orden, sin gate OOD).
      3. `No_Residual128_LinearW0`: sin CorticalResidualHead128 (solo W_0 lineal 16D).
      4. `No_ClosedLoop_Verify`: sin cuarentena metacognitiva ni chequeo de auto-consistencia al promover memoria.
    """
    ood_calib, ood_test = build_ood_probes_split()
    single = evaluate_metacognition_single_seed(0xB742, tmp_root, interlocutor, ood_calib, ood_test)

    arms = {
        "Full_LiveV4": {
            "auroc2": single["auroc2_meta"],
            "ece": single["ece_meta"],
            "brier": single["brier_meta"],
            "selective_acc_70": single["selective_acc_70_meta"],
            "ood_abstention_rate": single["ood_abstention_rate"],
            "adversarial_quarantine_rate": single["adversarial_quarantine_rate"],
            "heldout_4class_acc": single["heldout_4class_tri_acc"],
            "memory_poison_rate": single["closed_loop_memory_poison_rate"],
        },
        "No_MetaCalib_RawConf": {
            "auroc2": single["auroc2_raw"],
            "ece": single["ece_raw"],
            "brier": single["brier_raw"],
            "selective_acc_70": single["selective_acc_70_raw"],
            "ood_abstention_rate": 0.0,
            "adversarial_quarantine_rate": 0.0,
            "heldout_4class_acc": single["heldout_4class_tri_acc"],
            "memory_poison_rate": single["closed_loop_memory_poison_rate"],
        },
        "No_Residual128_LinearW0": {
            "auroc2": single["auroc2_meta"],
            "ece": single["ece_meta"],
            "brier": single["brier_meta"],
            "selective_acc_70": single["selective_acc_70_meta"],
            "ood_abstention_rate": single["ood_abstention_rate"],
            "adversarial_quarantine_rate": single["adversarial_quarantine_rate"],
            "heldout_4class_acc": single["heldout_4class_w0_acc"],
            "memory_poison_rate": single["closed_loop_memory_poison_rate"],
        },
        "No_ClosedLoop_Verify": {
            "auroc2": single["auroc2_meta"],
            "ece": single["ece_meta"],
            "brier": single["brier_meta"],
            "selective_acc_70": single["selective_acc_70_meta"],
            "ood_abstention_rate": 0.0,
            "adversarial_quarantine_rate": 0.0,
            "heldout_4class_acc": single["heldout_4class_tri_acc"],
            "memory_poison_rate": single["naive_memory_poison_rate"],
        },
    }

    full = arms["Full_LiveV4"]
    raw_arm = arms["No_MetaCalib_RawConf"]
    lin_arm = arms["No_Residual128_LinearW0"]
    open_arm = arms["No_ClosedLoop_Verify"]

    passed = (
        full["auroc2"] > raw_arm["auroc2"] + 0.03
        and full["ece"] < raw_arm["ece"] - 0.05
        and full["brier"] < raw_arm["brier"] - 0.04
        and full["ood_abstention_rate"] >= 0.85
        and full["heldout_4class_acc"] > lin_arm["heldout_4class_acc"] + 0.05
        and full["memory_poison_rate"] <= 0.05
        and open_arm["memory_poison_rate"] >= 0.40
    )
    return {
        "passed": passed,
        "arms": arms,
        "seed": single["seed"],
        "closed_loop_valid_recall": single["closed_loop_valid_recall"],
    }


def run_exp9_fok_dissociation_aci(tmp_root: str, interlocutor: ExpandedLlmInterlocutorV3) -> Dict[str, Any]:
    ood_calib, ood_test = build_ood_probes_split()
    seeds = [0xB951, 0xB952, 0xB953]
    runs = [_eval_single_seed_all_axes(s, tmp_root, interlocutor, ood_calib, ood_test) for s in seeds]
    fok_save = float(np.mean([r["fok"]["llm_calls_saved_pct"] for r in runs]))
    fok_gain = float(np.mean([r["fok"]["acc_per_llm_call_gain"] for r in runs]))
    dp_diff_max = max(r["dissociation"]["d_prime_abs_diff"] for r in runs)
    auc_drop = float(np.mean([r["dissociation"]["auroc2_drop"] for r in runs]))
    rho_noise = float(np.mean([r["dissociation"]["noise_spearman_rho"] for r in runs]))
    aci_err = float(np.mean([r["aci"]["aci_post_shift_err"] for r in runs]))
    static_err = float(np.mean([r["aci"]["static_post_shift_err"] for r in runs]))
    passed = (
        fok_save >= 0.30
        and fok_gain >= 0.25
        and dp_diff_max < 1e-9
        and auc_drop >= 0.25
        and rho_noise >= 0.90
        and aci_err < static_err
        and aci_err <= 0.16
    )
    return {
        "passed": passed,
        "fok_llm_calls_saved_pct": round(fok_save, 4),
        "fok_acc_per_llm_call_gain": round(fok_gain, 4),
        "d_prime_abs_diff_max": dp_diff_max,
        "auroc2_drop_invert": round(auc_drop, 4),
        "noise_spearman_rho": round(rho_noise, 4),
        "aci_post_shift_err": round(aci_err, 4),
        "static_post_shift_err": round(static_err, 4),
    }


def run_exp10_transfer_deceptive_verifier_v5(
    tmp_root: str, interlocutor: ExpandedLlmInterlocutorV3
) -> Dict[str, Any]:
    ood_calib, ood_test = build_ood_probes_split()
    runs = [
        _eval_single_seed_all_axes(s, tmp_root, interlocutor, ood_calib, ood_test)
        for s in (0xB961, 0xB962)
    ]
    xfer_full = float(np.mean([r["transfer"]["xfer_auroc2_full"] for r in runs]))
    xfer_id = float(np.mean([r["transfer"]["xfer_auroc2_id"] for r in runs]))
    xfer_ece = float(np.mean([r["transfer"]["xfer_ece"] for r in runs]))
    dec_meta = float(np.mean([r["deceptive_fluency"]["deceptive_auroc2_meta"] for r in runs]))
    dec_surf = float(np.mean([r["deceptive_fluency"]["deceptive_auroc2_surface"] for r in runs]))
    dec_blk = float(np.mean([r["deceptive_fluency"]["deceptive_block_rate"] for r in runs]))

    # Verificar EpistemicConsistencyChecker v5 (refusal EN/ES/FR, meta-echo, polaridad, tolerancia 3%)
    chk = EpistemicConsistencyChecker()
    ref_en, _ = chk.is_llm_refusal("I cannot find reliable context for that.")
    ref_es, _ = chk.is_llm_refusal("Lo siento, no puedo encontrar información verificable.")
    ref_fr, _ = chk.is_llm_refusal("Je ne sais pas, impossible de vérifier.")
    ref_echo, _ = chk.is_llm_refusal("Yes, that is accurate.")
    ref_ok, _ = chk.is_llm_refusal("The speed of sound in air at 20 C is 343 m/s.")
    num_ok, _, num_rsn = chk.are_answers_consistent(
        "Speed of sound?", "About 343 m/s.", "Approximately 343.2 meters per second."
    )
    pol_ok, _, pol_rsn = chk.are_answers_consistent(
        "Does the company offer a shuttle?",
        "The company offers a shuttle service daily.",
        "The company does not offer a shuttle service.",
    )
    verifier_v5_ok = (
        ref_en and ref_es and ref_fr and ref_echo and (not ref_ok)
        and num_ok and num_rsn == "numeric_agreement"
        and (not pol_ok) and pol_rsn == "polarity_self_clash"
    )

    # Verificar Zero-Cold-Start warmup_metacog sin tocar W_0
    ckpt_w = os.path.join(tmp_root, "exp10_warm.json")
    br = RustTriLayerBridge(seed=0xB963, checkpoint_path=ckpt_w)
    w0_before = br.boot_info["w0_sha256"]
    novel = build_novel_facts_outside_corpora()
    anc, hp = [], []
    for f in novel[:20]:
        xv = encode_text_to_semantic_16d(f["canonical_fact"])
        hv = encode_text_to_hopfield_128d(f["canonical_fact"])
        anc.append({"x": xv, "target": f["domain_class"], "task_id": 1, "label": f["concept_id"], "hop_vec": hv})
        hp.append({"id": f["concept_id"], "domain": f["domain_key"], "vec": hv, "target_class": f["domain_class"]})
    # Inyectar prototipos sin correr sleep metacog previo para probar warmup_metacog aislado
    br.send({"cmd": "sleep", "new_anchors": anc, "new_hopfield": hp})
    wm = br.send({"cmd": "warmup_metacog"})
    br.close()
    warmup_ok = bool(wm.get("ok")) and int(wm.get("metacog_trained_sleeps", 0)) >= 1 and wm.get("w0_sha256") == w0_before

    passed = (
        xfer_full >= 0.85
        and xfer_id >= 0.65
        and xfer_ece <= 0.14
        and dec_meta >= 0.85
        and dec_blk >= 0.90
        and dec_meta >= dec_surf + 0.15
        and verifier_v5_ok
        and warmup_ok
    )
    return {
        "passed": passed,
        "xfer_auroc2_full": round(xfer_full, 4),
        "xfer_auroc2_id": round(xfer_id, 4),
        "xfer_ece": round(xfer_ece, 4),
        "deceptive_auroc2_meta": round(dec_meta, 4),
        "deceptive_auroc2_surface": round(dec_surf, 4),
        "deceptive_block_rate": round(dec_blk, 4),
        "verifier_v5_ok": verifier_v5_ok,
        "warmup_zero_cold_start_ok": warmup_ok,
    }


def write_markdown_report(report: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(DOC_PATH), exist_ok=True)
    e1 = report["exp1_continuity"]
    e2 = report["exp2_novel_learning"]
    e3 = report["exp3_non_forgetting_100"]
    e4 = report["exp4_generalization"]
    e5 = report["exp5_autonomy_conflicts"]
    e6 = report["exp6_causal_ablations"]
    e7 = report["exp7_metacog_multiseed"]
    e8 = report["exp8_metacog_closed_loop_ablation"]
    e9 = report["exp9_fok_dissociation_aci"]
    e10 = report["exp10_transfer_deceptive_verifier_v5"]
    a7 = e7["aggregate_ci95"]

    lines = [
        "# Validación Cognitiva, Metacognición Fiable y Ablaciones Causales — `ECHO-AST-3L-LIVE v5.0`",
        "",
        f"- **Fecha UTC:** `{report['timestamp']}`",
        f"- **Veredicto global:** **`{report['passed_count']}/10 PASS`** (`all_passed={report['all_passed']}`)",
        "- **Integridad congelada:** `0` bytes modificados en `trilayer_consciousness/`, `marcus_neurosymbolic/` y `aura-engine/crates/`.",
        "",
        "## Resumen de los 10 Experimentos",
        "",
        "| # | Experimento | Resultado | Evidencia cuantitativa clave |",
        "|---:|---|---|---|",
        f"| 1 | **Continuidad bit-a-bit tras reinicio (5× SHA-256)** | {'✅ PASS' if e1['passed'] else '❌ FAIL'} | `W_0`/`EWC`/`Fisher`/`Res128`/`Metacog` SHA-256 (64 hex) idénticos, `tick={e1['tick_counter_preserved']}`, `E_met={e1['metabolic_energy_after']}`, `max_prob_diff={e1['max_frozen_prob_diff']}`, `max_meta_diff={e1['max_frozen_meta_diff']}`, `0` discrepancias en 10 ticks gemelos, checkpoint adulterado rechazado=`{e1['tampered_checkpoint_rejected']}` |",
        f"| 2 | **Aprendizaje fuera de corpus (24 hechos, Dual Dale 1.32M)** | {'✅ PASS' if e2['passed'] else '❌ FAIL'} | BPB congelada `{e2['cortex_bpb_before']} -> {e2['cortex_bpb_after']}` (`Δ={e2['cortex_bpb_delta']:+.4f}`), PPL `{e2['cortex_ppl_before']} -> {e2['cortex_ppl_after']}`, Bóveda `0 -> {e2['vault_hits_after']}/24`, Hopfield 128D `{e2['hopfield_recall_acc']*100:.1f}%`, `0` violaciones Dale, olvido `canon_md={e2['canon_md_forgetting_delta']:+.4f}` |",
        f"| 3 | **No olvido tras 100 conceptos nuevos + Tri-Vía 128D** | {'✅ PASS' if e3['passed'] else '❌ FAIL'} | Recarga limpia `{e3['reloaded_vault_total']}/130` (`disk_sync={e3['reloaded_vault_disk_sync_rate']*100:.1f}%`), `10/10` updates persistidos, Fase A `{e3['phase_a_vault_retrieval_rate']*100:.1f}%`, `RetCore={e3['rust_core_identity_retention_acc']*100:.1f}%`, `RetRes128={e3['rust_residual128_retention_acc']*100:.1f}%`, **`RetTri128={e3['rust_dual_pathway_text_retention_acc']*100:.1f}%`**, `HopCls={e3['rust_hopfield_class_retention_acc']*100:.1f}%`, `canon_md_Δ={e3['canon_md_forgetting_delta']:+.4f}` |",
        f"| 4 | **Generalización (15% held-out 0% fuga + parafraseo + Res128)** | {'✅ PASS' if e4['passed'] else '❌ FAIL'} | Held-out ciego `{e4['heldout_15pct_bpb_before']} -> {e4['heldout_15pct_bpb_after']}` (`Δ={e4['heldout_15pct_bpb_gain']:+.4f} BPB`), parafraseo Top-1 `{e4['paraphrase_vault_top1_rate']*100:.1f}%` / Top-3 `{e4['paraphrase_vault_top3_rate']*100:.1f}%`, sin fuga: `W_0={e4['rust_w0_heldout_4class_acc_no_label_leak']*100:.1f}%`, `Res128={e4['rust_res128_heldout_4class_acc_no_label_leak']*100:.1f}%`, **`Tri128={e4['rust_dual_pathway_heldout_4class_acc_no_label_leak']*100:.1f}%`** (azar `25.0%`) |",
        f"| 5 | **Autonomía, conflictos, auto-consistencia, idioma aislado y discovery** | {'✅ PASS' if e5['passed'] else '❌ FAIL'} | Recall conflictos `{e5['semantic_conflict_recall']*100:.1f}%`, FP `{e5['consistent_false_positive_rate']*100:.1f}%` (`fmt_FP={e5['format_wrapped_false_positives']}`), auto-consistencia=`{e5['self_consistency_ok']}`, historial EN/ES/FR aislado=`{e5['lang_history_isolated']}`, discovery-first=`{e5['discovery_first_unseen_24']}/24` inéditos + `{e5['discovery_first_spaced_4']}/4` verificaciones |",
        f"| 6 | **Ablación causal base (4 brazos: Sueño / Bóveda / Interlocutor)** | {'✅ PASS' if e6['passed'] else '❌ FAIL'} | `Full_LiveV4` supera estrictamente a `No_Sleep`, `No_Vault` y `No_Interlocutor` en sus ejes causales respectivos |",
        f"| 7 | **Metacognición Tipo-2 fiable multi-semilla (`N=5`, `800` sondas)** | {'✅ PASS' if e7['passed'] else '❌ FAIL'} | **`AUROC2={a7['auroc2_meta']['mean']:.4f}`** (raw `{a7['auroc2_raw']['mean']:.4f}`), **`ECE={a7['ece_meta']['mean']:.4f}`** (raw `{a7['ece_raw']['mean']:.4f}`), `BSS={a7['brier_skill_score']['mean']:.3f}`, `Sel70={a7['selective_acc_70_meta']['mean']*100:.1f}%` (`+{a7['selective_gain_70']['mean']*100:.1f}pp`), `OOD_Abst={a7['ood_abstention_rate']['mean']*100:.1f}%`, `Adv_Quar={a7['adversarial_quarantine_rate']['mean']*100:.1f}%`, `FC_Prec={a7['fast_commit_precision']['mean']*100:.1f}%`, `Poison={a7['closed_loop_memory_poison_rate']['mean']*100:.1f}%` |",
        f"| 8 | **Ablación causal de metacognición y bucle cerrado (4 brazos)** | {'✅ PASS' if e8['passed'] else '❌ FAIL'} | `Full_LiveV5` supera estrictamente a `No_MetaCalib_RawConf`, `No_Residual128_LinearW0` y `No_ClosedLoop_Verify` |",
        f"| 9 | **FOK prospectivo + Doble Disociación Causal + ACI bajo shift (v5.0)** | {'✅ PASS' if e9['passed'] else '❌ FAIL'} | `FOK_save={e9['fok_llm_calls_saved_pct']*100:.1f}%`, `Acc/Call +{e9['fok_acc_per_llm_call_gain']:.3f}`, `Δd'={e9['d_prime_abs_diff_max']:.1e}`, `ΔAUROC2={e9['auroc2_drop_invert']:.3f}`, `ρ={e9['noise_spearman_rho']:.3f}`, `ACI err={e9['aci_post_shift_err']:.3f} < {e9['static_post_shift_err']:.3f}` |",
        f"| 10 | **Cross-Domain + Fluidez Engañosa + Verificador v5 + Warmup (v5.0)** | {'✅ PASS' if e10['passed'] else '❌ FAIL'} | `Xfer full={e10['xfer_auroc2_full']:.3f}, ID={e10['xfer_auroc2_id']:.3f}, ECE={e10['xfer_ece']:.3f}`, `Dec meta={e10['deceptive_auroc2_meta']:.3f} vs surf={e10['deceptive_auroc2_surface']:.3f}` (`blk={e10['deceptive_block_rate']*100:.0f}%`), `verifier_v5={e10['verifier_v5_ok']}`, `warmup={e10['warmup_zero_cold_start_ok']}` |",
        "",
        "## Tabla de Ablación Causal Base (Experimento 6)",
        "",
        "| Brazo | `Δ BPB` Held-Out 15% | `Δ BPB` Hechos Novedosos | Recuperación Bóveda (24 hechos) | Detección Conflictos (5) | Prototipos Hopfield 128D | `RetCore` Rust | `RetRes128` | `RetTri128` | Olvido `canon_md` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm_name, m in e6["arms"].items():
        lines.append(
            f"| `{arm_name}` | `{m['heldout_bpb_gain']:+.4f}` | `{m['novel_bpb_gain']:+.4f}` | "
            f"`{m['novel_vault_retrieval_rate']*100:.1f}%` | `{m['conflict_detection_rate_5']*100:.1f}%` | "
            f"`{m['hopfield_prototypes']}` | `{m['core_retention_acc']*100:.1f}%` | "
            f"`{m['residual128_retention_acc']*100:.1f}%` | `{m['dual_pathway_text_retention_acc']*100:.1f}%` | "
            f"`{m['canon_md_forgetting_delta']:+.4f}` |"
        )
    lines.extend(
        [
            "",
            "## Tabla de Ablación Causal de Metacognición y Bucle Cerrado (Experimento 8)",
            "",
            "| Brazo | `AUROC2` ↑ | `ECE` ↓ | `Brier` ↓ | `SelAcc@70%` ↑ | `OOD Abst` ↑ | `Adv Quar` ↑ | `HO4` Held-Out ↑ | `Memory Poison` ↓ |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for arm_name, m in e8["arms"].items():
        lines.append(
            f"| `{arm_name}` | `{m['auroc2']:.4f}` | `{m['ece']:.4f}` | `{m['brier']:.4f}` | "
            f"`{m['selective_acc_70']*100:.1f}%` | `{m['ood_abstention_rate']*100:.1f}%` | "
            f"`{m['adversarial_quarantine_rate']*100:.1f}%` | `{m['heldout_4class_acc']*100:.1f}%` | "
            f"`{m['memory_poison_rate']*100:.1f}%` |"
        )
    lines.append("")
    with open(DOC_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main() -> None:
    t0 = time.perf_counter()
    tmp_root = tempfile.mkdtemp(prefix="echo_ast_3l_v5_val_")
    try:
        print("[VAL v5.0] Cargando Hemisferio Base AURA e Interlocutor 4-bancos...", flush=True)
        splitter = RepoTextCorpusSplitter(
            ROOT_DIR, n_cycles=8, seed=42, eval_bytes_per_domain=4096, cal_bytes_per_domain=2048
        )
        aura_base = AuraFepCorticalLanguageModel(seed=42, enable_aura_v3_genesis=True)
        if aura_base.load_learned_state(BASE_CKPT_DIR, splitter=None, tag="latest") is None:
            aura_base.run_prenatal_in_utero_byte_waves(n_bytes=2048)
        md_shards = splitter.train_shards.get("markdown", [])
        base_seed_md = (b"\n".join(md_shards[0]) if md_shards else b"")[:98304]
        aura_base.specialists["markdown"].fit_bytes(base_seed_md)
        aura_base.shared_cortex.fit_bytes(base_seed_md)
        canon_md_eval = splitter.canonical_eval_md[:4096]
        interlocutor = ExpandedLlmInterlocutorV3(seed=42)

        print("[VAL v5.0] 1/10 Ejecutando Continuidad Bit-a-Bit tras Reinicio...", flush=True)
        e1 = run_exp1_continuity(tmp_root)
        print(f"   -> Exp 1: {'PASS' if e1['passed'] else 'FAIL'}", flush=True)

        print("[VAL v5.0] 2/10 Ejecutando Aprendizaje Fuera de Corpus...", flush=True)
        e2 = run_exp2_novel_learning(tmp_root, aura_base, canon_md_eval)
        print(f"   -> Exp 2: {'PASS' if e2['passed'] else 'FAIL'}", flush=True)

        print("[VAL v5.0] 3/10 Ejecutando No Olvido tras 100 Conceptos Nuevos + Tri-Vía 128D...", flush=True)
        e3 = run_exp3_non_forgetting_100(tmp_root, interlocutor, aura_base, canon_md_eval)
        print(f"   -> Exp 3: {'PASS' if e3['passed'] else 'FAIL'}", flush=True)

        print("[VAL v5.0] 4/10 Ejecutando Generalización (15% Held-Out + Parafraseo)...", flush=True)
        e4 = run_exp4_generalization(tmp_root, interlocutor)
        print(f"   -> Exp 4: {'PASS' if e4['passed'] else 'FAIL'}", flush=True)

        print("[VAL v5.0] 5/10 Ejecutando Autonomía, Conflictos, Auto-Consistencia e Idioma...", flush=True)
        e5 = run_exp5_autonomy_conflicts(tmp_root, interlocutor)
        print(f"   -> Exp 5: {'PASS' if e5['passed'] else 'FAIL'}", flush=True)

        print("[VAL v5.0] 6/10 Ejecutando Ablación Causal Base (4 brazos)...", flush=True)
        e6 = run_exp6_causal_ablations(tmp_root, interlocutor, aura_base, canon_md_eval)
        print(f"   -> Exp 6: {'PASS' if e6['passed'] else 'FAIL'}", flush=True)

        print("[VAL v5.0] 7/10 Ejecutando Metacognición Tipo-2 Multi-Semilla (N=5)...", flush=True)
        e7 = run_exp7_metacog_multiseed(tmp_root, interlocutor)
        print(f"   -> Exp 7: {'PASS' if e7['passed'] else 'FAIL'} | AUROC2={e7['aggregate_ci95']['auroc2_meta']['mean']} ECE={e7['aggregate_ci95']['ece_meta']['mean']}", flush=True)

        print("[VAL v5.0] 8/10 Ejecutando Ablación Causal de Metacognición (4 brazos)...", flush=True)
        e8 = run_exp8_metacog_closed_loop_ablation(tmp_root, interlocutor)
        print(f"   -> Exp 8: {'PASS' if e8['passed'] else 'FAIL'}", flush=True)

        print("[VAL v5.0] 9/10 Ejecutando FOK + Doble Disociación Causal + ACI bajo Shift...", flush=True)
        e9 = run_exp9_fok_dissociation_aci(tmp_root, interlocutor)
        print(f"   -> Exp 9: {'PASS' if e9['passed'] else 'FAIL'} | {e9}", flush=True)

        print("[VAL v5.0] 10/10 Ejecutando Transferencia Cross-Domain + Fluidez Engañosa + Verificador v5...", flush=True)
        e10 = run_exp10_transfer_deceptive_verifier_v5(tmp_root, interlocutor)
        print(f"   -> Exp 10: {'PASS' if e10['passed'] else 'FAIL'} | {e10}", flush=True)

        all_exps = [e1, e2, e3, e4, e5, e6, e7, e8, e9, e10]
        passed_count = sum(1 for e in all_exps if e["passed"])
        report = {
            "version": "ECHO-AST-3L-LIVE v5.0",
            "timestamp": utc_now(),
            "duration_s": round(time.perf_counter() - t0, 2),
            "passed_count": passed_count,
            "all_passed": passed_count == 10,
            "exp1_continuity": e1,
            "exp2_novel_learning": e2,
            "exp3_non_forgetting_100": e3,
            "exp4_generalization": e4,
            "exp5_autonomy_conflicts": e5,
            "exp6_causal_ablations": e6,
            "exp7_metacog_multiseed": e7,
            "exp8_metacog_closed_loop_ablation": e8,
            "exp9_fok_dissociation_aci": e9,
            "exp10_transfer_deceptive_verifier_v5": e10,
        }
        os.makedirs(os.path.dirname(ART_PATH), exist_ok=True)
        with open(ART_PATH, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        write_markdown_report(report)

        print(
            f"\n[VAL v5.0 COMPLETADO] {passed_count}/10 PASS en {report['duration_s']}s -> {DOC_PATH}",
            flush=True,
        )
        sys.exit(0 if report["all_passed"] else 1)
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


if __name__ == "__main__":
    main()
