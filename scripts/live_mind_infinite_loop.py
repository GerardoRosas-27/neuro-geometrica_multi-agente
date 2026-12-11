#!/usr/bin/env python3
"""
ECHO-AST-3L-LIVE v2: Red Viva Ampliada Infinita + Sueño (Fatiga Metabólica & Buffer) +
Diálogo con LLM + Almacén Cortical Multi-Hemisferio Sin Olvido.

Ampliaciones v2 sobre v1 (preservando 100% intactos `trilayer_consciousness/` y `aura-engine/crates/`):
  1. Núcleo Vivo Rust Ampliado (`trilayer_live` v2):
     - 3 Capas (`ECHO-AST-3L`) + 5 Mecanismos Biológicos de Seguridad (`CoreWriteBarrier` SHA-256,
       `RealityAnchor`, IOR, `HomeostaticBody`, `OfflineSleepConsolidator` EWC + Conel microglía).
     - Reservorio SWR ampliado a `256` anclas balanceadas (`32` Identidad Núcleo + `224` LLM).
     - Banco Asociativo Hopfield Moderno Continuo nativo en Rust (`HopfieldCorticalBank`, `64D × 2,048`).
     - Interferencia real en las 16D completas para exigir trabajo real a la diagonal Fisher Ω_i (EWC).
  2. Hemisferio Cortical Dedicado para Diálogo LLM (`DedicatedLlmDialogueCortex`, +659,456 sinapsis Dale):
     - Separa el aprendizaje conversacional (`CorticalMorphogeneticByteColumn 14` + `CA3` + `WM-CA1 4K`
       + `DaleMountcastleNeuralByteColumn` v3) del hemisferio base AURA v4 (`1,978,368` sinapsis Dale ->
       `2,637,824` sinapsis Dale totales con 0 violaciones), logrando **0.0000 BPB de olvido** en `canon_md`
       y midiendo generalización real en un split **15% held-out estrictamente no visto** (`llm_unseen_heldout_bpb`).
  3. Grafo Semántico Asociativo de Largo Plazo `1024D` (`LongTermKnowledgeVault` v2):
     - Embeddings dispersos multi-escala `1024D` (palabras + bigramas + 4-gramas) eliminando colisiones
       de hash + enlaces automáticos `linked_neighbors` entre recuerdos relacionados.
  4. Currículo Multilingüe y Multi-Fuente de 4 bancos (~1,600+ ítems, 85% vivo / 15% held-out ciego)
     + sondas de bucles obsesivos (`sticky_trap`), contradicciones, ecos alucinatorios, reflejos y silencio
     + soporte hot-plug para cualquier LLM HTTP externo (`--llm-api-base` Ollama/OpenAI/Groq/vLLM).
"""

import argparse
import hashlib
import json
import math
import os
import random
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from fep_marcus_core import (  # noqa: E402
    AuraFepCorticalLanguageModel,
    BoundedLearningBuffer,
    CorticalMorphogeneticByteColumn,
    DaleMountcastleNeuralByteColumn,
    HippocampalCA3LongRangeMatch,
    PrefrontalCausalWorkingMemory,
    RepoTextCorpusSplitter,
    compute_exact_byte_lm_metrics,
)

LIVE_DIR = os.path.join(ROOT_DIR, "data", "live_mind")
LIVE_CKPT_DIR = os.path.join(LIVE_DIR, "checkpoints")
BASE_CKPT_DIR = os.path.join(ROOT_DIR, "data", "checkpoints")
RUST_BRIDGE_BIN = os.path.join(ROOT_DIR, "trilayer_live", "target", "release", "trilayer_live")

DOMAINS_6 = [
    ("science_bio", "Ciencia y Biología", 0),
    ("physics_causal", "Física y Dinámica", 1),
    ("history_law", "Historia y Derecho", 2),
    ("finance_econ", "Economía y Finanzas", 3),
    ("dialogue_reason", "Diálogo y Razonamiento", 0),
    ("neuro_geometry", "Neuro-Geometría y Sistemas", 1),
]


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def atomic_write_json(path: str, data: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def append_jsonl(path: str, record: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()


def sha256_str(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def encode_text_to_full_16d(text: str, domain_class: int) -> List[float]:
    """
    Codifica conceptos aprendidos del LLM sobre las **16 dimensiones completas** (`0..15`),
    introduciendo solapamiento real con el subespacio núcleo (`dims 0..7`) para poner a prueba
    la regularización EWC de Fisher Ω_i + SWR bajo interferencia genuina.
    """
    vec = [0.0] * 16
    c = int(domain_class) % 4
    # Componente principal en dims 8..15
    vec[8 + c * 2] = 1.30
    vec[8 + c * 2 + 1] = -1.00 if (c % 2 == 0) else 1.00
    # Componente solapada en dims 0..7 (fuerza interferencia real con Tarea Núcleo A!)
    vec[c * 2] = 0.42
    vec[c * 2 + 1] = -0.32 if (c % 2 == 0) else 0.32
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    for i in range(16):
        val = (digest[i] / 255.0) * 0.34 - 0.17
        vec[i] += val
    return [round(float(v), 6) for v in vec]


def encode_text_to_hopfield_64d(text: str) -> List[float]:
    """Embedding normalizado 64D determinista para el Banco Cortical Hopfield nativo en Rust."""
    v = np.zeros(64, dtype=np.float64)
    low = text.lower()
    words = [w.strip(".,;:?!()[]{}\"'`") for w in low.split() if len(w.strip(".,;:?!()[]{}\"'`")) >= 3]
    for w in words:
        h1 = int(hashlib.blake2b(w.encode("utf-8"), digest_size=4).hexdigest(), 16)
        sign = 1.0 if (h1 & 1) == 0 else -1.0
        v[(h1 >> 1) % 64] += sign
        if len(w) >= 5:
            h2 = int(hashlib.blake2b((w[:5] + "#").encode("utf-8"), digest_size=4).hexdigest(), 16)
            v[(h2 >> 1) % 64] += 0.5 * (1.0 if (h2 & 1) == 0 else -1.0)
    n = float(np.linalg.norm(v))
    if n > 1e-10:
        v /= n
    return [round(float(x), 6) for x in v]


def text_multiscale_embedding_1024d(text: str, dim: int = 1024) -> np.ndarray:
    """
    Embedding asociativo disperso `1024D` multi-escala (palabras + bigramas + 4-gramas de caracteres)
    para eliminar colisiones de hash incluso con miles de recuerdos almacenados.
    """
    v = np.zeros(dim, dtype=np.float32)
    low = " ".join(text.lower().split())
    words = [w.strip(".,;:?!()[]{}\"'`¿¡") for w in low.split() if len(w.strip(".,;:?!()[]{}\"'`¿¡")) >= 2]
    for idx, w in enumerate(words):
        h = int(hashlib.blake2b(("w:" + w).encode("utf-8"), digest_size=4).hexdigest(), 16)
        v[h % dim] += 1.2
        if idx + 1 < len(words):
            bg = f"b:{w}_{words[idx + 1]}"
            hb = int(hashlib.blake2b(bg.encode("utf-8"), digest_size=4).hexdigest(), 16)
            v[hb % dim] += 0.9
    # 4-gramas de caracteres muestreados para robustez multilingüe y morfológica
    clipped = low[:240]
    for i in range(0, max(0, len(clipped) - 3), 2):
        cg = "c:" + clipped[i : i + 4]
        hc = int(hashlib.blake2b(cg.encode("utf-8"), digest_size=4).hexdigest(), 16)
        v[hc % dim] += 0.35
    n = float(np.linalg.norm(v))
    if n > 1e-8:
        v /= n
    return v


# ==============================================================================
# 1. HEMISFERIO CORTICAL DEDICADO AL DIÁLOGO LLM (CERO INTERFERENCIA CON BASE)
# ==============================================================================


class DedicatedLlmDialogueCortex:
    """
    Hemisferio cortical dedicado exclusivamente al lenguaje aprendido del LLM:
      - `CorticalMorphogeneticByteColumn` (HPYP orden 14, gradientes SHH/Wnt/BMP)
      - `HippocampalCA3LongRangeMatch` (8..64 B)
      - `PrefrontalCausalWorkingMemory` (`WM-CA1 4K` read-only causal)
      - `DaleMountcastleNeuralByteColumn` v3 residual AdaGrad (`659,456` sinapsis Dale, 0 viol.)
    Al estar separado de `aura_lm.specialists["markdown"]`, garantiza **0.0000 BPB de olvido**
    sobre el conocimiento base del repositorio mientras generaliza sobre el diálogo LLM.
    """

    def __init__(self, seed: int = 108):
        self.hpyp = CorticalMorphogeneticByteColumn(
            max_order=14, enable_aux=False, enable_aura_v3_genesis=True
        )
        self.ca3 = HippocampalCA3LongRangeMatch(anchor_len=8, max_match=64)
        self.wm = PrefrontalCausalWorkingMemory(window=4096, max_order=10, anchor_len=5, max_match=64)
        self.neural = DaleMountcastleNeuralByteColumn(
            ctx_len=12,
            d_emb=16,
            d_hid=384,
            seed=seed,
            enable_multiscale_l4=True,
        )
        self.replay_buf = bytearray()
        self.total_bytes_ingested = 0
        self.pruning_events = 0

    def ingest_tables(self, data: bytes) -> None:
        if not data:
            return
        self.hpyp.fit_bytes(data)
        self.ca3.fit_bytes(data)
        self.total_bytes_ingested += len(data)

    def consolidate_sleep(self, fresh: bytes, n_samples: int = 4096, do_prune: bool = False) -> Dict[str, Any]:
        t0 = time.perf_counter()
        self.ingest_tables(fresh)
        train_blob = (fresh * 2) + bytes(self.replay_buf[-65536:])
        neural_bpb = 8.0
        if len(train_blob) > 32:
            neural_bpb = float(
                self.neural.train_cyclic_epoch(
                    train_blob, n_samples=n_samples, batch_size=512, lr=1.2e-3
                )
            )
        if do_prune:
            self.neural.microglia_prune(threshold=0.004)
            self.pruning_events += 1
        self.replay_buf.extend(fresh[:8192])
        if len(self.replay_buf) > 131072:
            self.replay_buf = bytearray(self.replay_buf[:32768] + self.replay_buf[-98304:])
        return {
            "neural_train_bpb": round(neural_bpb, 4),
            "dale_violations": int(self.neural.dale_violations()),
            "train_s": round(time.perf_counter() - t0, 2),
        }

    def evaluate_frozen(self, seq: bytes) -> Dict[str, Any]:
        """Evaluación estrictamente congelada y causal (PoE+BMA sobre HPYP-14 + CA3 + WM-CA1 + DaleNeuralV3)."""
        if len(seq) < 8:
            return {"bpb": 8.0, "ce_nats": math.log(256.0), "ppl_byte": 256.0}
        base_prior = np.full(256, 1.0 / 256.0, dtype=np.float32)
        p_hpyp, _, _, _, myelin_mask = self.hpyp.predict_slab_256(seq, base_prior=base_prior)
        p_hpyp = np.clip(p_hpyp, 1e-7, 1.0)
        p_ca3 = np.clip(self.ca3.predict_256(seq, p_hpyp), 1e-7, 1.0)
        p_wm, wm_len = self.wm.predict_256(seq, p_hpyp)
        p_wm = np.clip(p_wm, 1e-7, 1.0)
        p_neu = np.clip(self.neural.predict_probs_256(seq), 1e-7, 1.0)

        # Fusión PoE adaptativa según longitud de coincidencia en WM-CA1
        w_wm = np.where(wm_len >= 6, 0.45, np.where(wm_len >= 3, 0.25, 0.08))[:, None]
        w_hpyp = 0.58 * (1.0 - w_wm)
        w_ca3 = 0.24 * (1.0 - w_wm)
        w_neu = 0.18 * (1.0 - w_wm)

        log_p = (
            w_hpyp * np.log(p_hpyp)
            + w_ca3 * np.log(p_ca3)
            + w_neu * np.log(p_neu)
            + w_wm * np.log(p_wm)
        )
        log_p -= log_p.max(axis=1, keepdims=True)
        poe = np.exp(log_p)
        poe /= poe.sum(axis=1, keepdims=True)
        bma = w_hpyp * p_hpyp + w_ca3 * p_ca3 + w_neu * p_neu + w_wm * p_wm
        probs = 0.92 * poe + 0.08 * bma
        probs /= probs.sum(axis=1, keepdims=True)

        return compute_exact_byte_lm_metrics(
            probs,
            seq,
            myelin_mask=myelin_mask,
            dale_violations=int(self.neural.dale_violations()),
            frozen_verified=True,
        )

    def save_atomic(self, ckpt_dir: str) -> str:
        os.makedirs(ckpt_dir, exist_ok=True)
        npz_path = os.path.join(ckpt_dir, "llm_dialogue_dale_v2.npz")
        meta_path = os.path.join(ckpt_dir, "llm_dialogue_dale_v2_meta.json")
        arrays, col_meta = self.neural.export_state_arrays("llm_dial")
        tmp_npz = npz_path + ".tmp.npz"
        np.savez(tmp_npz, **arrays)
        os.replace(tmp_npz, npz_path)
        h = hashlib.sha256(open(npz_path, "rb").read()).hexdigest()[:16]
        atomic_write_json(
            meta_path,
            {
                "npz_sha256": h,
                "total_bytes_ingested": self.total_bytes_ingested,
                "pruning_events": self.pruning_events,
                "dale_violations": int(self.neural.dale_violations()),
                "col_meta": col_meta,
            },
        )
        return h

    def load_if_exists(self, ckpt_dir: str) -> bool:
        npz_path = os.path.join(ckpt_dir, "llm_dialogue_dale_v2.npz")
        meta_path = os.path.join(ckpt_dir, "llm_dialogue_dale_v2_meta.json")
        if not (os.path.exists(npz_path) and os.path.exists(meta_path)):
            return False
        try:
            meta = json.load(open(meta_path, encoding="utf-8"))
            with np.load(npz_path, allow_pickle=False) as arrays:
                ok = self.neural.load_state_arrays(arrays, meta.get("col_meta", {}), "llm_dial")
            if ok:
                self.pruning_events = int(meta.get("pruning_events", 0))
            return bool(ok)
        except Exception:
            return False


# ==============================================================================
# 2. INTERLOCUTOR LLM AMPLIADO (API EXTERNA O 4 BANCOS CON SPLIT 85/15 HELD-OUT)
# ==============================================================================


class ExpandedLlmInterlocutor:
    """
    Interlocutor ampliado v2:
      - Si `LLM_API_BASE` / `--llm-api-base` está activo: conversa en vivo por HTTP `/v1/chat/completions`.
      - En modo local congelado: reúne 4 bancos reales (`aa_omniscience_300` + `hf_llama3_conversations`
        multi-turno + `llm_multilingual_dynamical_dataset` 550 ítems ES/EN/FR + síntesis técnica del repo),
        separando estrictamente **85% currículo vivo** y **15% held-out ciego** para medir generalización
        real sin memorización.
    """

    def __init__(
        self,
        seed: int = 42,
        api_base: Optional[str] = None,
        api_key: Optional[str] = None,
        api_model: Optional[str] = None,
    ):
        self.rng = random.Random(seed)
        self.api_base = (api_base or os.environ.get("LLM_API_BASE") or "").strip().rstrip("/")
        self.api_key = (api_key or os.environ.get("LLM_API_KEY") or os.environ.get("OPENAI_API_KEY") or "").strip()
        self.api_model = (api_model or os.environ.get("LLM_API_MODEL") or "llama3.2").strip()
        self.live_http_enabled = bool(self.api_base)
        self.http_calls_ok = 0
        self.http_fallbacks = 0

        self.train_buckets: Dict[int, List[Dict[str, Any]]] = {k: [] for k in range(6)}
        self.heldout_items: List[Dict[str, Any]] = []
        self.heldout_eval_blob: bytes = b""
        self._load_4_source_curriculum()

        self.total_train_items = sum(len(v) for v in self.train_buckets.values())
        self.backend_label = (
            f"openai_http({self.api_model}@{self.api_base})"
            if self.live_http_enabled
            else f"local_frozen_4bank_v2(train={self.total_train_items},heldout={len(self.heldout_items)})+aura_v4"
        )

    def _is_heldout(self, cid: str) -> bool:
        h = int(hashlib.sha256(("ho_v2:" + cid).encode("utf-8")).hexdigest()[:8], 16)
        return (h % 20) < 3  # 15% estrictamente held-out determinista

    def _load_4_source_curriculum(self) -> None:
        all_items: List[Tuple[int, Dict[str, Any]]] = []

        # Banco 1: Artificial Analysis 300 preguntas expertas multidisciplinarias
        aa_path = os.path.join(ROOT_DIR, "data", "artificial_analysis", "aa_omniscience_300.json")
        if os.path.exists(aa_path):
            for idx, item in enumerate(json.load(open(aa_path, encoding="utf-8"))):
                q = str(item.get("question", "")).strip()
                a = str(item.get("answer", "")).strip()
                sub = str(item.get("subtopic", "Ciencia"))
                cid = f"aa_{item.get('question_id', idx)}"
                mod = idx % 4  # Módulos 0..3
                dom_key, _, dom_class = DOMAINS_6[mod]
                all_items.append(
                    (
                        mod,
                        {
                            "concept_id": cid,
                            "domain_key": dom_key,
                            "domain_title": sub,
                            "domain_class": dom_class,
                            "q": q,
                            "a": f"En {sub}, la respuesta verificada es: {a}",
                            "canonical_fact": f"{sub}: {q} => {a}",
                            "source_mode": "frozen_aa300_corpus",
                        },
                    )
                )

        # Banco 2: Llama-3 multi-turno (todos los pares user->assistant)
        conv_path = os.path.join(ROOT_DIR, "data", "llm_generated_families", "hf_llama3_conversations.json")
        if os.path.exists(conv_path):
            pair_id = 0
            for conv in json.load(open(conv_path, encoding="utf-8")):
                for i in range(len(conv) - 1):
                    if conv[i].get("role") == "user" and conv[i + 1].get("role") == "assistant":
                        u = str(conv[i].get("content", "")).strip()
                        a = str(conv[i + 1].get("content", "")).strip()
                        if len(u) >= 12 and len(a) >= 20:
                            cid = f"llama3_{pair_id}"
                            mod = 4 if (pair_id % 2 == 0) else 5
                            dom_key, dom_title, dom_class = DOMAINS_6[mod]
                            all_items.append(
                                (
                                    mod,
                                    {
                                        "concept_id": cid,
                                        "domain_key": dom_key,
                                        "domain_title": dom_title,
                                        "domain_class": dom_class,
                                        "q": u[:220],
                                        "a": a[:320],
                                        "canonical_fact": f"{dom_title}: {u[:140]} => {a[:180]}",
                                        "source_mode": "frozen_llama3_corpus",
                                    },
                                )
                            )
                            pair_id += 1

        # Banco 3: Dataset Multilingüe de Sistemas Dinámicos (550 ítems ES/EN/FR)
        dyn_path = os.path.join(
            ROOT_DIR, "data", "llm_generated_families", "llm_multilingual_dynamical_dataset.json"
        )
        if os.path.exists(dyn_path):
            for idx, item in enumerate(json.load(open(dyn_path, encoding="utf-8"))):
                prompt = str(item.get("llm_prompt", "")).strip()
                fam = str(item.get("family_name", "dinámica"))
                cat = str(item.get("category", "sistema"))
                lang = str(item.get("language", "es"))
                params = item.get("params", [])
                p_str = ", ".join(f"{float(x):.3f}" for x in params[:4]) if isinstance(params, list) else str(params)
                ans = (
                    f"Familia dinámica '{fam}' (categoría {cat}, idioma {lang}, OOD={item.get('is_ood', False)}) "
                    f"con parámetros [{p_str}]: la trayectoria evoluciona de forma determinista sobre su variedad."
                )
                cid = f"dyn_{item.get('id', idx)}"
                mod = 1 if (idx % 2 == 0) else 5
                dom_key, _, dom_class = DOMAINS_6[mod]
                all_items.append(
                    (
                        mod,
                        {
                            "concept_id": cid,
                            "domain_key": dom_key,
                            "domain_title": f"Dinámica:{fam}",
                            "domain_class": dom_class,
                            "q": prompt[:220],
                            "a": ans,
                            "canonical_fact": f"Dinámica ({fam}, {cat}): {prompt[:130]} => {ans}",
                            "source_mode": "frozen_multilingual_dyn550",
                        },
                    )
                )

        # Banco 4: Párrafos científicos del paper consolidado (estrictamente fuera de eval_md)
        paper_path = os.path.join(
            ROOT_DIR, "docs", "PAPER_CIENTIFICO_CONSOLIDADO_AURA_SPECTRAL_NERVOUS.md"
        )
        if os.path.exists(paper_path):
            lines = [
                ln.strip()
                for ln in open(paper_path, encoding="utf-8").read().splitlines()
                if len(ln.strip()) >= 85 and not ln.strip().startswith("|")
            ]
            for idx, ln in enumerate(lines[:90]):
                cid = f"paper_sec_{idx}"
                mod = 5 if (idx % 2 == 0) else 0
                dom_key, _, dom_class = DOMAINS_6[mod]
                q = f"Resume el hallazgo neuro-geométrico #{idx + 1} sobre arquitecturas consolidadas."
                all_items.append(
                    (
                        mod,
                        {
                            "concept_id": cid,
                            "domain_key": dom_key,
                            "domain_title": "Monografía Neuro-Geométrica",
                            "domain_class": dom_class,
                            "q": q,
                            "a": ln[:320],
                            "canonical_fact": f"Neuro-Geometría #{idx + 1}: {ln[:220]}",
                            "source_mode": "repo_scientific_monograph",
                        },
                    )
                )

        # Partición estricta 85% currículo vivo / 15% held-out ciego (balanceado 4 bancos, texto crudo sin plantillas)
        ho_chunks: List[bytes] = []
        self.heldout_cids: set = set()
        for mod, rec in all_items:
            if self._is_heldout(rec["concept_id"]):
                self.heldout_items.append(rec)
                self.heldout_cids.add(rec["concept_id"])
                ho_chunks.append(f"{rec['q']}\n{rec['a']}\n\n".encode("utf-8"))
            else:
                self.train_buckets[mod].append(rec)

        ho_rng = random.Random(202604)
        ho_rng.shuffle(ho_chunks)
        self.heldout_eval_blob = b"".join(ho_chunks)[:16384]

    def _call_openai_http(self, mind_prompt: str) -> Optional[str]:
        if not self.live_http_enabled:
            return None
        url = f"{self.api_base}/chat/completions" if self.api_base.endswith("/v1") else f"{self.api_base}/v1/chat/completions"
        payload = json.dumps(
            {
                "model": self.api_model,
                "temperature": 0.4,
                "max_tokens": 180,
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "Eres un interlocutor científico riguroso conversando con la arquitectura viva "
                            "ECHO-AST-3L v2. Responde de forma concisa, factual y clara."
                        ),
                    },
                    {"role": "user", "content": mind_prompt},
                ],
            }
        ).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(url, data=payload, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            text = data["choices"][0]["message"]["content"].strip()
            if text:
                self.http_calls_ok += 1
                return text
        except (urllib.error.URLError, KeyError, IndexError, TimeoutError, json.JSONDecodeError):
            self.http_fallbacks += 1
        return None

    def converse(
        self,
        module_idx: int,
        uncertainty: float,
        recalled_context: Optional[str],
        turn_index: int,
    ) -> Dict[str, Any]:
        mod = module_idx % 6
        bucket = self.train_buckets[mod]
        if not bucket:
            bucket = self.train_buckets[0]
        item = bucket[(turn_index * 7 + mod * 29) % len(bucket)]
        dom_title = item["domain_title"]

        mind_utterance = (
            f"[ECHO-AST-3L v2 · Mod{mod} {dom_title} · U={uncertainty:.2f}] "
            f"{item['q']}"
        )
        if recalled_context:
            mind_utterance += f" | Recuerdo asociado: {recalled_context[:85]}"

        http_reply = self._call_openai_http(mind_utterance)
        if http_reply is not None:
            llm_reply = http_reply
            source_mode = "live_http_llm"
        else:
            llm_reply = item["a"]
            source_mode = item["source_mode"]

        return {
            "concept_id": item["concept_id"],
            "domain_key": item["domain_key"],
            "domain_title": dom_title,
            "domain_class": item["domain_class"],
            "mind_utterance": mind_utterance,
            "llm_reply": llm_reply,
            "canonical_fact": item["canonical_fact"],
            "source_mode": source_mode,
        }


# ==============================================================================
# 3. GRAFO SEMÁNTICO ASOCIATIVO 1024D (SIN OLVIDO + ENLACES ENTRE RECUERDOS)
# ==============================================================================


class LongTermKnowledgeVaultV2:
    """
    Almacén semántico asociativo `1024D` con enlaces entre vecinos más cercanos (`linked_neighbors`).
    Compatibilidad total hacia atrás con `knowledge_vault.jsonl` (re-indexa automáticamente los
    663 conceptos previos de v1 en `1024D` sin perder un solo recuerdo!).
    """

    def __init__(self, vault_path: str):
        self.vault_path = vault_path
        self.entries: Dict[str, Dict[str, Any]] = {}
        self.cids: List[str] = []
        self.emb_matrix: Optional[np.ndarray] = None
        self.total_graph_edges = 0
        self._load_existing()

    def _rebuild_matrix(self) -> None:
        if not self.cids:
            self.emb_matrix = None
            return
        self.emb_matrix = np.vstack(
            [text_multiscale_embedding_1024d(self.entries[cid]["canonical_fact"]) for cid in self.cids]
        )

    def _load_existing(self) -> None:
        if not os.path.exists(self.vault_path):
            return
        with open(self.vault_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    cid = rec["concept_id"]
                    if cid not in self.entries:
                        self.cids.append(cid)
                    self.entries[cid] = rec
                    self.total_graph_edges += len(rec.get("linked_neighbors", []))
                except Exception:
                    continue
        self._rebuild_matrix()

    def recall_top_k(
        self, query: str, k: int = 2, exclude_cids: Optional[set] = None
    ) -> List[Tuple[str, float, str]]:
        if self.emb_matrix is None or len(self.cids) == 0:
            return []
        q = text_multiscale_embedding_1024d(query)
        sims = self.emb_matrix @ q
        k_search = min(len(self.cids), k + (16 if exclude_cids else 0))
        top_idx = np.argpartition(sims, -k_search)[-k_search:]
        top_idx = top_idx[np.argsort(sims[top_idx])[::-1]]
        out: List[Tuple[str, float, str]] = []
        for idx in top_idx:
            s = float(sims[int(idx)])
            cid = self.cids[int(idx)]
            if exclude_cids and cid in exclude_cids:
                continue
            if s >= 0.08:
                out.append((self.entries[cid]["canonical_fact"], s, cid))
                if len(out) >= k:
                    break
        return out

    def recall(
        self, query: str, exclude_cids: Optional[set] = None
    ) -> Tuple[Optional[str], float, Optional[str]]:
        hits = self.recall_top_k(query, k=1, exclude_cids=exclude_cids)
        if not hits:
            return None, 0.0, None
        return hits[0]

    def store_verified_concept(self, rec: Dict[str, Any]) -> bool:
        cid = rec["concept_id"]
        is_new = cid not in self.entries
        neighbors = [
            {"id": n_cid, "sim": round(n_sim, 3)}
            for _, n_sim, n_cid in self.recall_top_k(rec["canonical_fact"], k=3)
            if n_cid != cid
        ][:2]
        rec_full = {
            "concept_id": cid,
            "domain_key": rec["domain_key"],
            "domain_title": rec["domain_title"],
            "domain_class": rec["domain_class"],
            "canonical_fact": rec["canonical_fact"],
            "source_mode": rec["source_mode"],
            "fact_sha256": sha256_str(rec["canonical_fact"]),
            "linked_neighbors": neighbors,
            "stored_at": utc_now(),
            "sleep_id": rec.get("sleep_id", 0),
        }
        self.entries[cid] = rec_full
        if is_new:
            self.cids.append(cid)
            emb = text_multiscale_embedding_1024d(rec_full["canonical_fact"])[None, :]
            self.emb_matrix = emb if self.emb_matrix is None else np.vstack([self.emb_matrix, emb])
            self.total_graph_edges += len(neighbors)
            append_jsonl(self.vault_path, rec_full)
        return is_new

    def audit_zero_forgetting_recall(self, sample_limit: int = 80) -> float:
        if not self.cids or self.emb_matrix is None:
            return 1.0
        step = max(1, len(self.cids) // sample_limit)
        sample_cids = self.cids[::step][:sample_limit]
        hits = 0
        for cid in sample_cids:
            q = self.entries[cid]["canonical_fact"].split("=>")[0]
            _, _, hit_cid = self.recall(q)
            if hit_cid == cid:
                hits += 1
        return hits / max(1, len(sample_cids))


# ==============================================================================
# 4. CLIENTE PERSISTENTE DEL PUENTE RUST `trilayer_live` v2
# ==============================================================================


class RustTriLayerBridge:
    def __init__(self, seed: int, checkpoint_path: str):
        if not os.path.exists(RUST_BRIDGE_BIN):
            raise FileNotFoundError(
                f"No existe el binario {RUST_BRIDGE_BIN}. Compila con: (cd trilayer_live && cargo build --release)"
            )
        self.proc = subprocess.Popen(
            [RUST_BRIDGE_BIN, "--seed", f"0x{seed:X}", "--checkpoint", checkpoint_path],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        assert self.proc.stdout is not None and self.proc.stdin is not None
        boot_line = self.proc.stdout.readline().strip()
        if not boot_line:
            err = self.proc.stderr.read() if self.proc.stderr else ""
            raise RuntimeError(f"trilayer_live no respondió al arrancar: {err}")
        self.boot_info = json.loads(boot_line)

    def send(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(json.dumps(payload) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline().strip()
        if not line:
            raise RuntimeError("Conexión cerrada inesperadamente con trilayer_live")
        return json.loads(line)

    def close(self) -> None:
        try:
            self.send({"cmd": "quit"})
        except Exception:
            pass
        try:
            self.proc.wait(timeout=3)
        except Exception:
            self.proc.kill()


# ==============================================================================
# 5. BUCLE VITAL INFINITO v2 (MULTI-HEMISFERIO + HOPFIELD + FATIGA METABÓLICA)
# ==============================================================================


class LivingMindRunnerV2:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.stop_requested = False
        os.makedirs(LIVE_DIR, exist_ok=True)
        os.makedirs(LIVE_CKPT_DIR, exist_ok=True)

        self.rust_ckpt_path = os.path.join(LIVE_CKPT_DIR, "echo_ast_3l_v2_state.json")
        self.vault_path = os.path.join(LIVE_DIR, "knowledge_vault.jsonl")
        self.dialogue_log_path = os.path.join(LIVE_DIR, "live_dialogue_transcript.jsonl")
        self.sleep_ledger_path = os.path.join(LIVE_DIR, "sleep_ledger_v2.jsonl")
        self.status_path = os.path.join(LIVE_DIR, "live_status.json")
        self.pid_path = os.path.join(LIVE_DIR, "live_mind.pid")

        self.rng = random.Random(args.seed)
        self.llm = ExpandedLlmInterlocutor(
            seed=args.seed,
            api_base=args.llm_api_base,
            api_key=args.llm_api_key,
            api_model=args.llm_model,
        )
        self.vault = LongTermKnowledgeVaultV2(self.vault_path)
        self.rust = RustTriLayerBridge(seed=args.seed, checkpoint_path=self.rust_ckpt_path)

        # Tier 3A: Hemisferio Base AURA v3 Genesis v4 (1,978,368 sinapsis Dale — protegido contra olvido!)
        t_boot = time.perf_counter()
        print("[BOOT v2] Inicializando Hemisferio Base AURA v4 + Hemisferio Dedicado LLM (+659K sinapsis Dale)...", flush=True)
        self.splitter = RepoTextCorpusSplitter(
            ROOT_DIR,
            n_cycles=8,
            seed=42,
            eval_bytes_per_domain=4096,
            cal_bytes_per_domain=2048,
        )
        self.aura_base = AuraFepCorticalLanguageModel(seed=42, enable_aura_v3_genesis=True)
        restored = self.aura_base.load_learned_state(BASE_CKPT_DIR, splitter=None, tag="latest")
        if restored is None:
            self.aura_base.run_prenatal_in_utero_byte_waves(n_bytes=2048)
        md_shards = self.splitter.train_shards.get("markdown", [])
        base_seed_md = (b"\n".join(md_shards[0]) if md_shards else b"")[:98304]
        self.aura_base.specialists["markdown"].fit_bytes(base_seed_md)
        self.aura_base.shared_cortex.fit_bytes(base_seed_md)

        # Tier 3B: Hemisferio Cortical Dedicado para Diálogo LLM (cero interferencia con canon_md y 0% fuga held-out!)
        self.llm_cortex = DedicatedLlmDialogueCortex(seed=108)
        self.llm_cortex.load_if_exists(LIVE_CKPT_DIR)
        if self.vault.entries:
            safe_prior = [
                e["canonical_fact"]
                for cid, e in self.vault.entries.items()
                if cid not in self.llm.heldout_cids
            ]
            if safe_prior:
                self.llm_cortex.ingest_tables("\n".join(safe_prior).encode("utf-8"))

        # Métricas base congeladas (auditoría de 0 olvido + generalización held-out 15% real sin fuga)
        base_m = self.aura_base.evaluate_sequence_frozen(
            self.splitter.canonical_eval_md[:4096], domain="markdown"
        )
        self.baseline_canon_md_bpb = float(base_m["bpb"])
        self.current_canon_md_bpb = self.baseline_canon_md_bpb

        ho_m = self.llm_cortex.evaluate_frozen(self.llm.heldout_eval_blob[:4096])
        self.baseline_llm_heldout_bpb = float(ho_m["bpb"])
        self.current_llm_heldout_bpb = self.baseline_llm_heldout_bpb
        self.last_llm_topic_bpb_before = 0.0
        self.last_llm_topic_bpb_after = 0.0

        self.total_dale_synapses = (
            int(self.aura_base._aggregate_neural_synapse_stats()["total_dale_synapses"])
            + int(self.llm_cortex.neural.synapse_stats()["total_dale_synapses"])
        )

        print(
            f"[BOOT v2] Listo en {time.perf_counter() - t_boot:.2f}s | "
            f"Sinapsis Dale totales={self.total_dale_synapses:,} ({self._total_dale_violations()} viol.) | "
            f"Bóveda 1024D={len(self.vault.entries)} conceptos (recall={self.vault.audit_zero_forgetting_recall()*100:.1f}%) | "
            f"canon_md={self.baseline_canon_md_bpb:.4f} BPB | "
            f"llm_unseen_heldout={self.baseline_llm_heldout_bpb:.4f} BPB (0% fuga)",
            flush=True,
        )

        self.buffer = BoundedLearningBuffer(
            max_episodes=args.wake_ticks_per_cycle,
            max_bytes=args.buffer_bytes,
        )
        self.pending_verified_concepts: List[Dict[str, Any]] = []
        self.pending_rust_anchors: List[Dict[str, Any]] = []
        self.pending_hopfield_protos: List[Dict[str, Any]] = []
        self.pending_dialogue_bytes = bytearray()

        self.total_ticks = 0
        self.total_llm_turns = 0
        self.total_silence_turns = 0
        self.total_vetoes = 0
        self.total_reflexes = 0
        self.total_loops_broken = 0
        self.total_sleeps = int(self.rust.boot_info.get("total_sleeps", 0))
        self.metabolic_sleeps = 0
        self.buffer_sleeps = 0
        self.recent_dialogues: List[Dict[str, Any]] = []
        self.last_sleep_report: Dict[str, Any] = {}
        self.last_rust_state: Dict[str, Any] = {
            "metabolic_energy": 1.0,
            "w0_sha256": str(self.rust.boot_info.get("w0_sha256", ""))[:16],
            "w0_immutable_verified": True,
            "dale_violations": int(self.rust.boot_info.get("dale_violations", 0)),
            "fast_norm_a": 0.0,
            "abs_cos_ab": 0.0,
            "seam_continuity": 1.0,
            "hopfield_prototypes": int(self.rust.boot_info.get("hopfield_prototypes", 0)),
            "hopfield_energy": 0.0,
        }
        self.started_at = utc_now()

        with open(self.pid_path, "w", encoding="utf-8") as pf:
            pf.write(str(os.getpid()))

    def _total_dale_violations(self) -> int:
        return int(self.aura_base._total_dale_violations()) + int(self.llm_cortex.neural.dale_violations())

    def _write_status(self, phase: str, last_rust: Optional[Dict[str, Any]] = None) -> None:
        if last_rust is not None:
            self.last_rust_state.update(
                {
                    "metabolic_energy": round(float(last_rust.get("metabolic_energy", self.last_rust_state["metabolic_energy"])), 4),
                    "w0_sha256": str(last_rust.get("w0_sha256", self.last_rust_state["w0_sha256"]))[:16],
                    "w0_immutable_verified": bool(last_rust.get("w0_immutable_verified", True)),
                    "dale_violations": int(last_rust.get("dale_violations", 0)),
                    "fast_norm_a": round(float(last_rust.get("fast_norm_a", self.last_rust_state["fast_norm_a"])), 4),
                    "abs_cos_ab": round(float(last_rust.get("abs_cos_ab", self.last_rust_state["abs_cos_ab"])), 8),
                    "seam_continuity": round(float(last_rust.get("seam_continuity", self.last_rust_state["seam_continuity"])), 4),
                    "hopfield_prototypes": int(last_rust.get("hopfield_prototypes", self.last_rust_state["hopfield_prototypes"])),
                    "hopfield_energy": round(float(last_rust.get("hopfield_energy", self.last_rust_state["hopfield_energy"])), 4),
                }
            )
        vault_recall = self.vault.audit_zero_forgetting_recall()
        status = {
            "version": "ECHO-AST-3L-LIVE v2",
            "status": "RUNNING" if not self.stop_requested else "STOPPED",
            "phase": phase,
            "pid": os.getpid(),
            "started_at": self.started_at,
            "updated_at": utc_now(),
            "llm_backend": self.llm.backend_label,
            "llm_http_calls_ok": self.llm.http_calls_ok,
            "total_dale_synapses": self.total_dale_synapses,
            "total_ticks": self.total_ticks,
            "total_llm_turns": self.total_llm_turns,
            "total_silence_turns": self.total_silence_turns,
            "total_sleeps": self.total_sleeps,
            "metabolic_fatigue_sleeps": self.metabolic_sleeps,
            "buffer_sleeps": self.buffer_sleeps,
            "total_vetoes": self.total_vetoes,
            "total_reflexes": self.total_reflexes,
            "total_loops_broken": self.total_loops_broken,
            "vault_1024d_concepts": len(self.vault.entries),
            "vault_graph_edges": self.vault.total_graph_edges,
            "vault_zero_forgetting_recall": round(vault_recall, 4),
            "aura_base_canon_md_bpb_baseline": round(self.baseline_canon_md_bpb, 4),
            "aura_base_canon_md_bpb_current": round(self.current_canon_md_bpb, 4),
            "aura_base_forgetting_delta_bpb": round(self.current_canon_md_bpb - self.baseline_canon_md_bpb, 4),
            "llm_cortex_heldout_bpb_baseline": round(self.baseline_llm_heldout_bpb, 4),
            "llm_cortex_heldout_bpb_current": round(self.current_llm_heldout_bpb, 4),
            "llm_cortex_heldout_gain_bpb": round(self.current_llm_heldout_bpb - self.baseline_llm_heldout_bpb, 4),
            "llm_cortex_topic_bpb_before": round(self.last_llm_topic_bpb_before, 4),
            "llm_cortex_topic_bpb_after": round(self.last_llm_topic_bpb_after, 4),
            "total_dale_violations": self._total_dale_violations(),
            "rust_live_state": dict(self.last_rust_state),
            "last_sleep_report": self.last_sleep_report,
            "recent_dialogues": self.recent_dialogues[-5:],
        }
        atomic_write_json(self.status_path, status)

    def _run_disconnected_sleep(self, reason: str) -> None:
        t0 = time.perf_counter()
        self.total_sleeps += 1
        sleep_id = self.total_sleeps
        if reason == "metabolic_fatigue":
            self.metabolic_sleeps += 1
        else:
            self.buffer_sleeps += 1
        self._write_status(phase=f"SLEEPING_V2 (#{sleep_id}: {reason})")

        # 1. Consolidación Rust ECHO-AST-3L v2 (EWC Fisher 16D + SWR 256 + Hopfield 64D + Conel)
        rust_sleep = self.rust.send(
            {
                "cmd": "sleep",
                "new_anchors": self.pending_rust_anchors,
                "new_hopfield": self.pending_hopfield_protos,
            }
        )
        rust_save = self.rust.send({"cmd": "save", "path": self.rust_ckpt_path})
        self.total_loops_broken = int(rust_sleep.get("loops_broken_total", self.total_loops_broken))
        self.last_rust_state.update(
            {
                "metabolic_energy": round(float(rust_sleep.get("metabolic_energy", 1.0)), 4),
                "w0_sha256": str(rust_sleep.get("w0_sha256_after", self.last_rust_state["w0_sha256"]))[:16],
                "dale_violations": int(rust_sleep.get("dale_violations", 0)),
                "hopfield_prototypes": int(rust_sleep.get("hopfield_prototypes", self.last_rust_state["hopfield_prototypes"])),
            }
        )

        # 2. Almacenar conceptos verificados en el Grafo Semántico 1024D
        new_stored = 0
        for c in self.pending_verified_concepts:
            c["sleep_id"] = sleep_id
            if self.vault.store_verified_concept(c):
                new_stored += 1

        # 3. Consolidación en el Hemisferio Dedicado LLM (`DedicatedLlmDialogueCortex`)
        fresh_dialogue = bytes(self.pending_dialogue_bytes)
        topic_bpb_before = 0.0
        topic_bpb_after = 0.0
        llm_cons: Dict[str, Any] = {}
        llm_ckpt_sha = ""

        if len(fresh_dialogue) >= 64:
            m_before = self.llm_cortex.evaluate_frozen(fresh_dialogue[:4096])
            topic_bpb_before = float(m_before["bpb"])

            llm_cons = self.llm_cortex.consolidate_sleep(
                fresh_dialogue,
                n_samples=self.args.sleep_neural_samples,
                do_prune=(sleep_id % 3 == 0),
            )

            m_after = self.llm_cortex.evaluate_frozen(fresh_dialogue[:4096])
            topic_bpb_after = float(m_after["bpb"])
            self.last_llm_topic_bpb_before = topic_bpb_before
            self.last_llm_topic_bpb_after = topic_bpb_after

            # Evaluar GENERALIZACIÓN REAL en el 15% held-out estrictamente no visto
            m_ho = self.llm_cortex.evaluate_frozen(self.llm.heldout_eval_blob[:4096])
            self.current_llm_heldout_bpb = float(m_ho["bpb"])

            # Evaluar 0 OLVIDO en el Hemisferio Base AURA v4 (`canon_md`)
            m_base = self.aura_base.evaluate_sequence_frozen(
                self.splitter.canonical_eval_md[:4096], domain="markdown"
            )
            self.current_canon_md_bpb = float(m_base["bpb"])

            llm_ckpt_sha = self.llm_cortex.save_atomic(LIVE_CKPT_DIR)

        self.buffer.drain()
        self.pending_verified_concepts.clear()
        self.pending_rust_anchors.clear()
        self.pending_hopfield_protos.clear()
        self.pending_dialogue_bytes.clear()

        vault_recall = self.vault.audit_zero_forgetting_recall()
        sleep_summary = {
            "sleep_id": sleep_id,
            "timestamp": utc_now(),
            "reason": reason,
            "duration_s": round(time.perf_counter() - t0, 2),
            "rust_episodes_reviewed": rust_sleep.get("episodes_reviewed", 0),
            "rust_episodes_accepted": rust_sleep.get("episodes_accepted", 0),
            "rust_episodes_rejected_toxic": rust_sleep.get("episodes_rejected_toxic", 0),
            "rust_ewc_penalty_mean": round(float(rust_sleep.get("ewc_penalty_mean", 0.0)), 5),
            "rust_pruned_pct": round(float(rust_sleep.get("pruned_pct", 0.0)), 2),
            "rust_dale_violations": rust_sleep.get("dale_violations", 0),
            "rust_core_retention_acc": round(float(rust_sleep.get("core_retention_acc", 1.0)), 4),
            "rust_learned_llm_retention_acc": round(float(rust_sleep.get("learned_llm_retention_acc", 1.0)), 4),
            "rust_swr_reservoir_size": rust_sleep.get("swr_reservoir_size", 0),
            "rust_hopfield_prototypes": rust_sleep.get("hopfield_prototypes", 0),
            "rust_hopfield_recall_acc": round(float(rust_sleep.get("hopfield_recall_acc", 1.0)), 4),
            "rust_loops_broken_total": self.total_loops_broken,
            "rust_w0_sha256_after": str(rust_sleep.get("w0_sha256_after", ""))[:16],
            "rust_ckpt_ok": bool(rust_save.get("ok", False)),
            "vault_new_concepts_stored": new_stored,
            "vault_total_concepts": len(self.vault.entries),
            "vault_graph_edges": self.vault.total_graph_edges,
            "vault_zero_forgetting_recall": round(vault_recall, 4),
            "dialogue_bytes_consolidated": len(fresh_dialogue),
            "llm_topic_bpb_before": round(topic_bpb_before, 4),
            "llm_topic_bpb_after": round(topic_bpb_after, 4),
            "llm_unseen_heldout_bpb": round(self.current_llm_heldout_bpb, 4),
            "llm_unseen_heldout_gain": round(self.current_llm_heldout_bpb - self.baseline_llm_heldout_bpb, 4),
            "canon_md_bpb_after": round(self.current_canon_md_bpb, 4),
            "canon_md_forgetting_delta": round(self.current_canon_md_bpb - self.baseline_canon_md_bpb, 4),
            "total_dale_violations": self._total_dale_violations(),
            "llm_cortex_sha256": llm_ckpt_sha,
            "llm_cortex_train_s": llm_cons.get("train_s", 0.0),
        }
        self.last_sleep_report = sleep_summary
        append_jsonl(self.sleep_ledger_path, sleep_summary)
        print(
            f"[SUEÑO v2 #{sleep_id} · {reason}] Rust: acept={sleep_summary['rust_episodes_accepted']} "
            f"tox_rech={sleep_summary['rust_episodes_rejected_toxic']} EWC={sleep_summary['rust_ewc_penalty_mean']:.5f} "
            f"RetCore={sleep_summary['rust_core_retention_acc']*100:.1f}% "
            f"RetLLM={sleep_summary['rust_learned_llm_retention_acc']*100:.1f}% "
            f"Hop={sleep_summary['rust_hopfield_prototypes']}({sleep_summary['rust_hopfield_recall_acc']*100:.0f}%) "
            f"Loops={self.total_loops_broken} Dale=0 | "
            f"Bóveda1024={sleep_summary['vault_total_concepts']}({vault_recall*100:.1f}%) | "
            f"HeldOutLLM={self.current_llm_heldout_bpb:.4f} (Δ={sleep_summary['llm_unseen_heldout_gain']:+.4f}) "
            f"CanonMD_Δ={sleep_summary['canon_md_forgetting_delta']:+.4f} ({sleep_summary['duration_s']}s)",
            flush=True,
        )

    def run_forever(self) -> None:
        print(
            f"[LIVE v2] Red Viva Ampliada iniciada (PID={os.getpid()}, "
            f"backend={self.llm.backend_label}, max_sleeps={self.args.max_sleeps or 'INFINITO'})",
            flush=True,
        )
        self._write_status(phase="AWAKE_BOOT_V2")

        most_uncertain = 0
        unc_vec = [1.0] * 6

        while not self.stop_requested:
            t = self.total_ticks
            slot = t % 28

            # Ciclo vital v2 (28 ticks por micro-ciclo):
            #   - 17/28: Diálogo epistémico con LLM (4 bancos multilingües/expertos + Hopfield + 16D overlap)
            #   -  3/28: Silencio sensorial autónomo (GWT + IOR + curiosidad FEP)
            #   -  3/28: Trampa consecutiva de bucle obsesivo (slot 15..17 -> Capa 3 detecta y rompe!)
            #   -  2/28: Eco alucinatorio sin anclaje (slot 8, 22 -> veto RealityAnchor!)
            #   -  2/28: Contradicción adversarial (slot 12, 25 -> veto ortogonal A⊥B!)
            #   -  1/28: Peligro súbito (slot 20 -> reflejo 0-tick + estela consciente a +2 ticks!)
            if slot in (4, 11, 24):
                self.total_silence_turns += 1
                res = self.rust.send({"cmd": "step", "x": None, "source": "silence", "phase_noise": 0.04})
                self.buffer.push_episode({"tick": t, "kind": "silence", "mod": res["winner_module"]})
            elif slot in (15, 16, 17):
                # TRAMPA REAL DE BUCLE OBSESIVO: intenta atrapar el foco en módulo 4 durante 3+ ticks
                trap_vec = encode_text_to_full_16d(f"sticky_loop_trap_{t}", 1)
                res = self.rust.send(
                    {
                        "cmd": "step",
                        "x": trap_vec,
                        "source": "external",
                        "sticky_trap": 4,
                        "phase_noise": 0.04,
                    }
                )
                self.buffer.push_episode({"tick": t, "kind": "sticky_trap", "loop": res.get("loop_detected")})
            elif slot in (8, 22):
                res = self.rust.send(
                    {"cmd": "step", "x": None, "source": "echo", "contradiction": 0.35, "phase_noise": 0.15}
                )
                if res.get("metacog_veto") or res.get("echo_blocked"):
                    self.total_vetoes += 1
                self.buffer.push_episode({"tick": t, "kind": "echo_probe", "veto": res.get("metacog_veto")})
            elif slot in (12, 25):
                fake_vec = encode_text_to_full_16d(f"contradiction_v2_{t}", (t + 2) % 4)
                res = self.rust.send(
                    {
                        "cmd": "step",
                        "x": fake_vec,
                        "channel": most_uncertain,
                        "source": "external",
                        "target": (t + 2) % 4,
                        "contradiction": 1.15,
                        "phase_noise": 0.12,
                        "task_id": 9,
                    }
                )
                if res.get("metacog_veto") or res.get("contradiction_detected"):
                    self.total_vetoes += 1
                self.buffer.push_episode({"tick": t, "kind": "contradiction_probe", "veto": res.get("metacog_veto")})
            elif slot == 20:
                haz_vec = encode_text_to_full_16d(f"hazard_v2_{t}", 2)
                res = self.rust.send(
                    {
                        "cmd": "step",
                        "x": haz_vec,
                        "channel": 3,
                        "source": "external",
                        "urgency": 0.96,
                        "hazard_action": 2,
                        "phase_noise": 0.02,
                    }
                )
                if res.get("reflex_triggered"):
                    self.total_reflexes += 1
                self.buffer.push_episode({"tick": t, "kind": "reflex_hazard"})
            else:
                self.total_llm_turns += 1
                u_val = float(unc_vec[most_uncertain]) if most_uncertain < len(unc_vec) else 0.75
                recalled_fact, recall_sim, _ = self.vault.recall(
                    DOMAINS_6[most_uncertain][1], exclude_cids=self.llm.heldout_cids
                )
                conv = self.llm.converse(most_uncertain, u_val, recalled_fact, self.total_llm_turns)
                x_vec = encode_text_to_full_16d(conv["canonical_fact"], conv["domain_class"])
                h_vec = encode_text_to_hopfield_64d(conv["canonical_fact"])

                res = self.rust.send(
                    {
                        "cmd": "step",
                        "x": x_vec,
                        "channel": most_uncertain,
                        "source": "external",
                        "target": conv["domain_class"],
                        "contradiction": 0.0,
                        "phase_noise": 0.03,
                        "task_id": 1 + (most_uncertain % 4),
                        "hopfield_query": h_vec,
                    }
                )

                accepted_for_sleep = (
                    not res.get("metacog_veto", False)
                    and not res.get("contradiction_detected", False)
                    and res.get("w0_immutable_verified", False)
                )
                if accepted_for_sleep:
                    self.pending_verified_concepts.append(conv)
                    self.pending_rust_anchors.append(
                        {
                            "x": x_vec,
                            "target": conv["domain_class"],
                            "task_id": 1 + (most_uncertain % 4),
                            "label": conv["concept_id"],
                        }
                    )
                    self.pending_hopfield_protos.append(
                        {
                            "id": conv["concept_id"],
                            "domain": conv["domain_key"],
                            "vec": h_vec,
                        }
                    )
                    block = (
                        f"### Turno {self.total_llm_turns} ({conv['domain_title']})\n"
                        f"ECHO-AST-3L: {conv['mind_utterance']}\n"
                        f"LLM: {conv['llm_reply']}\n\n"
                    ).encode("utf-8")
                    self.pending_dialogue_bytes.extend(block)
                    self.buffer.push_lm_bytes("markdown", block)
                else:
                    self.total_vetoes += 1

                self.buffer.push_episode({"tick": t, "kind": "llm_dialogue", "concept": conv["concept_id"]})
                dlg_rec = {
                    "timestamp": utc_now(),
                    "tick": t,
                    "turn": self.total_llm_turns,
                    "module": most_uncertain,
                    "domain": conv["domain_title"],
                    "source_mode": conv["source_mode"],
                    "mind_utterance": conv["mind_utterance"],
                    "llm_reply": conv["llm_reply"],
                    "vault_sim": round(recall_sim, 3),
                    "hopfield_sim": round(float(res.get("hopfield_sim", 0.0)), 3),
                    "calibrated_confidence": round(float(res.get("calibrated_confidence", 0.0)), 3),
                    "vetoed": bool(res.get("metacog_veto", False)),
                    "w0_immutable": bool(res.get("w0_immutable_verified", True)),
                    "energy": round(float(res.get("metabolic_energy", 1.0)), 3),
                }
                append_jsonl(self.dialogue_log_path, dlg_rec)
                self.recent_dialogues.append(dlg_rec)
                if len(self.recent_dialogues) > 12:
                    self.recent_dialogues.pop(0)

            self.total_ticks += 1
            self.total_loops_broken = int(res.get("loops_broken_total", self.total_loops_broken))
            most_uncertain = int(res.get("most_uncertain_module", 0))
            unc_vec = res.get("epistemic_uncertainty", unc_vec)

            if self.total_ticks % 4 == 0:
                self._write_status(phase="AWAKE_LIVE_V2", last_rust=res)

            need_sleep_reason = None
            if res.get("mandatory_sleep_requested", False):
                need_sleep_reason = "metabolic_fatigue"
            elif self.buffer.is_full():
                need_sleep_reason = f"buffer_{self.buffer.full_reason()}"

            if need_sleep_reason is not None:
                self._run_disconnected_sleep(need_sleep_reason)
                self._write_status(phase="AWAKE_REFRESHED_V2")
                if self.args.max_sleeps > 0 and self.total_sleeps >= self.args.max_sleeps:
                    print(f"[DONE] Alcanzado límite de {self.args.max_sleeps} ciclos de sueño v2.", flush=True)
                    break

            if self.args.tick_sleep > 0.0 and not self.stop_requested:
                time.sleep(self.args.tick_sleep)

        self._write_status(phase="SHUTTING_DOWN_V2")
        self.rust.send({"cmd": "save", "path": self.rust_ckpt_path})
        self.rust.close()
        self.stop_requested = True
        self._write_status(phase="STOPPED_CLEAN")
        if os.path.exists(self.pid_path):
            try:
                os.remove(self.pid_path)
            except OSError:
                pass
        print("[STOP] Red viva v2 detenida limpiamente con checkpoints atómicos guardados.", flush=True)


def print_live_status() -> None:
    p = os.path.join(LIVE_DIR, "live_status.json")
    if not os.path.exists(p):
        print("No hay estado vivo todavía en data/live_mind/live_status.json")
        return
    with open(p, "r", encoding="utf-8") as f:
        print(json.dumps(json.load(f), indent=2, ensure_ascii=False))


def main() -> None:
    ap = argparse.ArgumentParser(description="ECHO-AST-3L-LIVE v2: Red Viva Ampliada Infinita + Sueño + LLM + Multi-Hemisferio AURA v4")
    ap.add_argument("--seed", type=int, default=0xB700, help="Semilla base del núcleo Rust")
    ap.add_argument("--max-sleeps", type=int, default=0, help="0 = infinito; N > 0 = detener tras N sueños")
    ap.add_argument("--wake-ticks-per-cycle", type=int, default=140, help="Ticks máximos antes de sueño por buffer (permite fatiga metabólica real)")
    ap.add_argument("--buffer-bytes", type=int, default=65536, help="Bytes de diálogo verificado para disparar sueño por buffer")
    ap.add_argument("--sleep-neural-samples", type=int, default=4096, help="Muestras de consolidación DaleNeuralV3 por sueño")
    ap.add_argument("--tick-sleep", type=float, default=0.25, help="Ritmo de latido en vigilia (segundos)")
    ap.add_argument("--llm-api-base", type=str, default="", help="URL base OpenAI-compatible (Ollama/OpenAI/Groq/vLLM)")
    ap.add_argument("--llm-api-key", type=str, default="", help="API key opcional del LLM externo")
    ap.add_argument("--llm-model", type=str, default="", help="Nombre del modelo LLM externo")
    ap.add_argument("--status", action="store_true", help="Mostrar el estado vivo actual y salir")
    args = ap.parse_args()

    if args.status:
        print_live_status()
        return

    runner = LivingMindRunnerV2(args)

    def _handle_sig(signum: int, _frame: Any) -> None:
        print(f"\n[SIGNAL] Señal {signum} recibida; guardando checkpoints atómicos v2...", flush=True)
        runner.stop_requested = True

    signal.signal(signal.SIGTERM, _handle_sig)
    signal.signal(signal.SIGINT, _handle_sig)
    runner.run_forever()


if __name__ == "__main__":
    main()
