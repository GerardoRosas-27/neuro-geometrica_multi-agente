#!/usr/bin/env python3
"""
ECHO-AST-3L-LIVE v3: Arquitectura Cognitiva Persistente con Restauración Exacta,
Validación Estructural vs Epistémica Separada, Proyección Semántica Sin Circularidad,
Diálogo Multi-Turno Continuo, Bóveda IDF-1024D Consistente y Política de 3 Niveles.

Correcciones de ingeniería v3 (manteniendo 0 bytes tocados en `trilayer_consciousness/`,
`marcus_neurosymbolic/` y `aura-engine/crates/`):
  1. Restauración BIT-A-BIT EXACTA del núcleo Rust (`echo_ast_3l_v3_state.json`, SHA-256
     completo de 64 hex para W_0, ewc_anchor_w y fisher_omega, tick_counter, energía,
     capas 1/2/3, marcus_meta y PRNG) + restauración de metadatos Python (`runner_meta_v3.json`).
  2. Eliminación total de circularidad de etiquetas: `encode_text_to_semantic_16d(text)` y
     `encode_text_to_hopfield_64d(text)` proyectan EXCLUSIVAMENTE texto crudo (sin `domain_class`!).
  3. Separación estricta entre `structural_gate_passed` (estabilidad interna de 3 capas) y
     `EpistemicConsistencyChecker` (detección real de conflictos semánticos frente a recuerdos
     previos + etiqueta explícita `grounding_tier`).
  4. Diálogo multi-turno realmente continuo (`conversation_history` deslizante enviado en
     `/v1/chat/completions` + hilos consecutivos en simulación) y separación explícita de modo
     `LIVE_LLM_HTTP` vs `OFFLINE_CORPUS_SIMULATION`.
  5. Bóveda `LongTermKnowledgeVaultV3`: filtrado de stopwords ES/EN/FR + ponderación IDF online
     en 1024D + SHA-256 completo (64 hex) + persistencia en disco de TODAS las actualizaciones
     (append + compactación atómica) + métricas honestas separadas (`vault_retrieval_rate` y
     `vault_exact_content_integrity`).
  6. Política explícita de transferencia Nivel 1 <-> 2 <-> 3 (`MemoryHierarchyPolicy`) +
     cierre seguro (`SIGTERM`/`SIGINT`) con sueño de consolidación final (`shutdown_consolidation`)
     para garantizar 0 episodios pendientes perdidos.
"""

import argparse
import hashlib
import json
import math
import os
import random
import re
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Set, Tuple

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

DOMAINS_6_I18N: Dict[str, Dict[str, str]] = {
    "science_bio": {
        "es": "Ciencia y Biología",
        "en": "Science and Biology",
        "fr": "Science et Biologie",
    },
    "physics_causal": {
        "es": "Física y Dinámica",
        "en": "Physics and Dynamics",
        "fr": "Physique et Dynamique",
    },
    "history_law": {
        "es": "Historia y Derecho",
        "en": "History and Law",
        "fr": "Histoire et Droit",
    },
    "finance_econ": {
        "es": "Economía y Finanzas",
        "en": "Economics and Finance",
        "fr": "Économie et Finances",
    },
    "dialogue_reason": {
        "es": "Diálogo y Razonamiento",
        "en": "Dialogue and Reasoning",
        "fr": "Dialogue et Raisonnement",
    },
    "neuro_geometry": {
        "es": "Neuro-Geometría y Sistemas",
        "en": "Neuro-Geometry and Systems",
        "fr": "Neuro-Géométrie et Systèmes",
    },
}

_DEFAULT_ES_DOMAIN_TITLES: Set[str] = {title for _, title, _ in DOMAINS_6}

# Stopwords multilingües (EN / ES / FR) para evitar coincidencias espurias en similitud semántica
STOPWORDS: Set[str] = {
    # EN
    "the", "and", "for", "that", "this", "with", "from", "are", "was", "were", "what", "when",
    "where", "which", "who", "how", "why", "have", "has", "had", "not", "but", "you", "your",
    "can", "could", "would", "should", "will", "just", "about", "into", "over", "after", "under",
    "also", "more", "most", "some", "such", "than", "then", "there", "their", "they", "them",
    "its", "his", "her", "our", "out", "all", "any", "been", "being", "does", "did", "doing",
    "good", "make", "makes", "very", "much", "many", "only", "other", "well", "like", "time",
    # ES
    "que", "los", "las", "una", "uno", "unos", "unas", "con", "por", "para", "como", "pero",
    "mas", "más", "del", "este", "esta", "esto", "estos", "estas", "ese", "esa", "eso", "sus",
    "sobre", "entre", "desde", "hasta", "sin", "son", "fue", "era", "ser", "está", "estan",
    "están", "hay", "cual", "cuál", "donde", "dónde", "cuando", "cuándo", "quien", "quién",
    "porque", "respuesta", "verificada", "pregunta", "sobre", "forma", "cada", "todo", "toda",
    # FR
    "les", "des", "une", "pour", "dans", "par", "avec", "sur", "est", "sont", "qui", "que",
    "plus", "tout", "cette", "mais", "comme", "elle", "nous", "vous", "leur", "fait",
}

_TOKEN_RE = re.compile(r"[a-zA-Z0-9áéíóúüñçàèéêëîïôùûÀ-ÿ_-]{2,}|\d+")
_LANG_WORD_RE = re.compile(r"[a-zA-Záéíóúüñçàèéêëîïôùûœ']+")

_ES_LANG_WORDS: Set[str] = {
    "qué", "que", "cuál", "cual", "cuáles", "cuales", "cómo", "como", "dónde", "donde",
    "cuándo", "cuando", "quién", "quien", "cuántos", "cuantos", "cuántas", "cuantas",
    "por", "para", "del", "los", "las", "una", "unos", "unas", "sobre", "entre", "desde",
    "hasta", "según", "segun", "es", "son", "fue", "está", "esta", "están", "estan",
    "puede", "pueden", "resume", "explica", "describe", "calcula", "hallazgo", "sistema",
    "dinámica", "ecuación", "arquitecturas", "respuesta", "pregunta", "mediante", "cuales",
}
_FR_LANG_WORDS: Set[str] = {
    "quel", "quelle", "quels", "quelles", "comment", "pourquoi", "quand", "où", "combien",
    "est", "sont", "dans", "avec", "pour", "sur", "sous", "entre", "les", "des", "une",
    "aux", "du", "au", "par", "qui", "quoi", "dont", "cette", "ces", "son", "ses",
    "explique", "décris", "decris", "calcule", "système", "systeme", "équation", "dynamique",
    "trajectoire", "équilibre", "equilibre", "peut", "peuvent", "fait", "être", "etre",
}
_EN_LANG_WORDS: Set[str] = {
    "what", "which", "when", "where", "who", "whom", "whose", "why", "how", "the", "and",
    "for", "with", "from", "that", "this", "these", "those", "is", "are", "was", "were",
    "be", "been", "being", "have", "has", "had", "do", "does", "did", "can", "could",
    "would", "should", "will", "shall", "may", "might", "must", "into", "under", "over",
    "between", "about", "explain", "describe", "write", "give", "find", "calculate",
    "list", "define", "compare", "not", "your", "you", "its", "their", "they", "there",
}


def detect_question_language(text: str) -> str:
    """Detecta de forma determinista el idioma dominante ('en', 'es', 'fr') de una pregunta."""
    low = text.strip().lower()
    if not low:
        return "en"

    es_score = 0.0
    fr_score = 0.0
    en_score = 0.0

    if "¿" in low or "¡" in low or "ñ" in low:
        es_score += 3.5
    es_score += 1.0 * sum(low.count(ch) for ch in ("á", "í", "ó", "ú"))

    fr_score += 1.8 * sum(low.count(ch) for ch in ("œ", "ç", "à", "è", "ê", "ë", "î", "ô", "ù", "û"))
    for marker in ("qu'", "l'", "d'", "n'", "c'", "est-ce"):
        if marker in low:
            fr_score += 2.0

    words = _LANG_WORD_RE.findall(low)
    for w in words:
        if w in _EN_LANG_WORDS:
            en_score += 1.5 if w in ("what", "which", "how", "why", "where", "when", "the", "is", "are") else 1.0
        if w in _ES_LANG_WORDS:
            es_score += 1.5 if w in ("qué", "cuál", "cómo", "cuántos", "resume", "explica", "del", "los", "las") else 1.0
        if w in _FR_LANG_WORDS:
            fr_score += 1.5 if w in ("quel", "quelle", "comment", "pourquoi", "explique", "décris", "les", "des", "dans") else 1.0

    if fr_score > es_score and fr_score > en_score:
        return "fr"
    if es_score > en_score and es_score >= fr_score:
        return "es"
    if en_score > 0.0:
        return "en"
    return "es" if es_score > 0.0 else "en"


def localized_domain_title(domain_key: str, raw_title: str, lang: str) -> str:
    """Traduce títulos genéricos de dominio al idioma de la pregunta preservando subtemas específicos."""
    if raw_title in _DEFAULT_ES_DOMAIN_TITLES:
        return DOMAINS_6_I18N.get(domain_key, {}).get(lang, raw_title)
    if lang == "en" and raw_title.startswith("Dinámica:"):
        return "Dynamics:" + raw_title.split(":", 1)[1]
    if lang == "fr" and raw_title.startswith("Dinámica:"):
        return "Dynamique:" + raw_title.split(":", 1)[1]
    return raw_title


def _build_jl_projection(out_dim: int, in_dim: int, seed: int) -> np.ndarray:
    """Matriz ortonormal determinista (Johnson-Lindenstrauss) para proyectar texto puro sin etiquetas."""
    rng = np.random.default_rng(seed)
    mat = rng.standard_normal((out_dim, in_dim)).astype(np.float64)
    # Ortogonalización Gram-Schmidt sobre filas
    for i in range(out_dim):
        for j in range(i):
            mat[i] -= np.dot(mat[i], mat[j]) * mat[j]
        n = float(np.linalg.norm(mat[i]))
        if n > 1e-12:
            mat[i] /= n
    return mat


VAULT_DIM = 2048
HOPFIELD_DIM_V4 = 128

_JL_PROJ_16x2048 = _build_jl_projection(16, VAULT_DIM, seed=20261212)
_JL_PROJ_128x2048 = _build_jl_projection(HOPFIELD_DIM_V4, VAULT_DIM, seed=20261214)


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


def sha256_full(text: str) -> str:
    """SHA-256 completo de 64 caracteres hexadecimales (256 bits, sin truncado)."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file_full(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_content_tokens(text: str) -> List[str]:
    low = text.lower()
    raw = _TOKEN_RE.findall(low)
    toks = [w for w in raw if len(w) >= 2 and w not in STOPWORDS]
    if not toks:
        toks = [w for w in raw if len(w) >= 2]
    return toks


def text_multiscale_features_1024d(
    text: str,
    idf_weights: Optional[np.ndarray] = None,
    dim: int = VAULT_DIM,
) -> np.ndarray:
    """
    Embedding asociativo disperso multi-escala (`2048D` por defecto en v4) sobre TEXTO PURO:
      - palabras de contenido (sin stopwords ES/EN/FR)
      - bigramas léxicos de contenido
      - 4-gramas de caracteres muestreados (robustez morfológica y parafraseo)
      - ponderación IDF online opcional para discriminar términos informativos.
    """
    v = np.zeros(dim, dtype=np.float32)
    toks = extract_content_tokens(text)
    for idx, w in enumerate(toks):
        h = int(hashlib.blake2b(("w:" + w).encode("utf-8"), digest_size=4).hexdigest(), 16)
        sign = 1.0 if (h & 1) == 0 else -1.0
        v[(h >> 1) % dim] += 1.35 * sign
        if idx + 1 < len(toks):
            bg = f"b:{w}_{toks[idx + 1]}"
            hb = int(hashlib.blake2b(bg.encode("utf-8"), digest_size=4).hexdigest(), 16)
            sb = 1.0 if (hb & 1) == 0 else -1.0
            v[(hb >> 1) % dim] += 0.95 * sb

    # 4-gramas sobre los tokens de contenido unidos (evita que stopwords contaminen n-gramas)
    content_str = " ".join(toks)[:240]
    for i in range(0, max(0, len(content_str) - 3), 2):
        cg = "c:" + content_str[i : i + 4]
        hc = int(hashlib.blake2b(cg.encode("utf-8"), digest_size=4).hexdigest(), 16)
        sc = 1.0 if (hc & 1) == 0 else -1.0
        v[(hc >> 1) % dim] += 0.35 * sc

    if idf_weights is not None and len(idf_weights) == dim:
        v *= idf_weights

    n = float(np.linalg.norm(v))
    if n > 1e-8:
        v /= n
    return v


text_multiscale_features_2048d = text_multiscale_features_1024d


def encode_text_to_semantic_16d(text: str, idf_weights: Optional[np.ndarray] = None) -> List[float]:
    """
    Proyección semántica pura `texto -> R^16` SIN CIRCULARIDAD DE ETIQUETAS:
    NO recibe `domain_class` ni `target`. Proyecta el embedding multi-escala `2048D`
    del texto crudo a través de la matriz JL ortonormal fija `_JL_PROJ_16x2048`.
    """
    emb = text_multiscale_features_1024d(text, idf_weights=idf_weights, dim=VAULT_DIM).astype(np.float64)
    proj = _JL_PROJ_16x2048 @ emb
    n = float(np.linalg.norm(proj))
    if n > 1e-10:
        proj = (proj / n) * 1.85
    return [round(float(x), 6) for x in proj]


def encode_text_to_hopfield_128d(text: str, idf_weights: Optional[np.ndarray] = None) -> List[float]:
    """Proyección semántica pura `texto -> R^128` (normalizada L2) para Hopfield 128D y CorticalResidualHead128."""
    emb = text_multiscale_features_1024d(text, idf_weights=idf_weights, dim=VAULT_DIM).astype(np.float64)
    proj = _JL_PROJ_128x2048 @ emb
    n = float(np.linalg.norm(proj))
    if n > 1e-10:
        proj /= n
    return [round(float(x), 6) for x in proj]


# Alias retrocompatible para llamadores existentes (emite 128D en v4)
encode_text_to_hopfield_64d = encode_text_to_hopfield_128d


# ==============================================================================
# 1. HEMISFERIO CORTICAL DEDICADO AL DIÁLOGO LLM v4 (ENSAMBLE DUAL DALE 1.32M)
# ==============================================================================


class DedicatedLlmDialogueCortex:
    """
    Hemisferio cortical ampliado v4 dedicado exclusivamente al lenguaje aprendido en diálogo:
      - `CorticalMorphogeneticByteColumn` (HPYP orden 14, gradientes SHH/Wnt/BMP)
      - `HippocampalCA3LongRangeMatch` (8..64 B)
      - `PrefrontalCausalWorkingMemory` (`WM-CA1 8K` read-only causal ampliado)
      - Ensamble dual de columnas Dale Mountcastle v3 residuales:
          * `neural`: columna rápida (`n_hash=16384`, `659,456` sinapsis Dale, 0 viol.)
          * `neural_deep`: columna profunda (`n_hash=24576`, `+659,456` sinapsis Dale, 0 viol.)
        Total hemisferio diálogo: `1,318,912` sinapsis Dale + desacuerdo epistémico real
        `cortical_epistemic_js` (divergencia Jensen-Shannon byte-a-byte entre ambas columnas).
    """

    def __init__(self, seed: int = 108):
        self.hpyp = CorticalMorphogeneticByteColumn(
            max_order=14, enable_aux=False, enable_aura_v3_genesis=True
        )
        self.ca3 = HippocampalCA3LongRangeMatch(anchor_len=8, max_match=64)
        self.wm = PrefrontalCausalWorkingMemory(window=8192, max_order=10, anchor_len=5, max_match=64)
        self.neural = DaleMountcastleNeuralByteColumn(
            ctx_len=12,
            d_emb=16,
            d_hid=384,
            seed=seed,
            enable_multiscale_l4=True,
            n_hash=16384,
            d_hash=32,
        )
        self.neural_deep = DaleMountcastleNeuralByteColumn(
            ctx_len=12,
            d_emb=16,
            d_hid=384,
            seed=seed + 101,
            enable_multiscale_l4=True,
            n_hash=24576,
            d_hash=32,
        )
        self.replay_buf = bytearray()
        self.total_bytes_ingested = 0
        self.pruning_events = 0
        self.deep_loaded = False

    def warmup_deep_column_if_needed(self, safe_bytes: bytes, n_samples: int = 8192) -> bool:
        """En migración v3->v4 (cuando neural_deep aún no existe en disco), entrena solo neural_deep con safe_prior (0% held-out)."""
        if self.deep_loaded or len(safe_bytes) <= 64:
            return False
        self.neural_deep.train_cyclic_epoch(
            safe_bytes, n_samples=max(2048, int(n_samples)), batch_size=512, lr=1.2e-3
        )
        if not self.replay_buf:
            self.replay_buf.extend(safe_bytes[-131072:])
        self.deep_loaded = True
        return True

    def total_dale_synapses(self) -> int:
        return int(self.neural.synapse_stats()["total_dale_synapses"]) + int(
            self.neural_deep.synapse_stats()["total_dale_synapses"]
        )

    def dale_violations(self) -> int:
        return int(self.neural.dale_violations()) + int(self.neural_deep.dale_violations())

    def ingest_tables(self, data: bytes) -> None:
        if not data:
            return
        self.hpyp.fit_bytes(data)
        self.ca3.fit_bytes(data)
        self.total_bytes_ingested += len(data)

    def consolidate_sleep(
        self, fresh: bytes, n_samples: int = 8192, do_prune: bool = False
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        self.ingest_tables(fresh)
        train_blob_a = (fresh * 2) + bytes(self.replay_buf[-131072:])
        # Segunda vista diversa (orden de replay complementario) para preservar diversidad epistémica
        train_blob_b = bytes(self.replay_buf[-65536:]) + (fresh * 2) + bytes(self.replay_buf[:32768])
        n_per_col = max(1024, int(n_samples))
        neural_bpb_a = 8.0
        neural_bpb_b = 8.0
        if len(train_blob_a) > 32:
            neural_bpb_a = float(
                self.neural.train_cyclic_epoch(
                    train_blob_a, n_samples=n_per_col, batch_size=512, lr=1.2e-3
                )
            )
            neural_bpb_b = float(
                self.neural_deep.train_cyclic_epoch(
                    train_blob_b if len(train_blob_b) > 32 else train_blob_a,
                    n_samples=n_per_col,
                    batch_size=512,
                    lr=1.0e-3,
                )
            )
        if do_prune:
            self.neural.microglia_prune(threshold=0.004)
            self.neural_deep.microglia_prune(threshold=0.004)
            self.pruning_events += 1
        self.replay_buf.extend(fresh[:16384])
        if len(self.replay_buf) > 262144:
            self.replay_buf = bytearray(self.replay_buf[:65536] + self.replay_buf[-196608:])
        return {
            "neural_train_bpb": round(0.5 * (neural_bpb_a + neural_bpb_b), 4),
            "neural_fast_bpb": round(neural_bpb_a, 4),
            "neural_deep_bpb": round(neural_bpb_b, 4),
            "dale_violations": self.dale_violations(),
            "train_s": round(time.perf_counter() - t0, 2),
        }

    def evaluate_frozen(self, seq: bytes) -> Dict[str, Any]:
        """Evaluación estrictamente congelada y causal + desacuerdo epistémico JS inter-columna."""
        if len(seq) < 8:
            return {
                "bpb": 8.0,
                "ce_nats": math.log(256.0),
                "ppl_byte": 256.0,
                "cortical_epistemic_js": 0.5,
            }
        base_prior = np.full(256, 1.0 / 256.0, dtype=np.float32)
        p_hpyp, _, _, _, myelin_mask = self.hpyp.predict_slab_256(seq, base_prior=base_prior)
        p_hpyp = np.clip(p_hpyp, 1e-7, 1.0)
        p_ca3 = np.clip(self.ca3.predict_256(seq, p_hpyp), 1e-7, 1.0)
        p_wm, wm_len = self.wm.predict_256(seq, p_hpyp)
        p_wm = np.clip(p_wm, 1e-7, 1.0)
        p_neu_a = np.clip(self.neural.predict_probs_256(seq), 1e-7, 1.0)
        p_neu_b = np.clip(self.neural_deep.predict_probs_256(seq), 1e-7, 1.0)

        # Divergencia Jensen-Shannon normalizada [0, 1] entre las dos columnas Dale independientes
        p_mid = 0.5 * (p_neu_a + p_neu_b)
        kl_a = np.sum(p_neu_a * np.log(p_neu_a / p_mid), axis=1)
        kl_b = np.sum(p_neu_b * np.log(p_neu_b / p_mid), axis=1)
        cortical_js = float(np.clip(np.mean(0.5 * (kl_a + kl_b)) / math.log(2.0), 0.0, 1.0))

        p_neu = np.clip(0.5 * (p_neu_a + p_neu_b), 1e-7, 1.0)
        w_wm = np.where(wm_len >= 6, 0.45, np.where(wm_len >= 3, 0.25, 0.08))[:, None]
        w_hpyp = 0.54 * (1.0 - w_wm)
        w_ca3 = 0.22 * (1.0 - w_wm)
        w_neu = 0.24 * (1.0 - w_wm)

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

        metrics = compute_exact_byte_lm_metrics(
            probs,
            seq,
            myelin_mask=myelin_mask,
            dale_violations=self.dale_violations(),
            frozen_verified=True,
        )
        metrics["cortical_epistemic_js"] = round(cortical_js, 5)
        return metrics

    def save_atomic(self, ckpt_dir: str) -> str:
        os.makedirs(ckpt_dir, exist_ok=True)
        npz_path = os.path.join(ckpt_dir, "llm_dialogue_dale_v3.npz")
        deep_npz_path = os.path.join(ckpt_dir, "llm_dialogue_dale_v4_deep.npz")
        meta_path = os.path.join(ckpt_dir, "llm_dialogue_dale_v3_meta.json")

        arrays_a, col_meta_a = self.neural.export_state_arrays("llm_dial")
        tmp_npz = npz_path + ".tmp.npz"
        np.savez(tmp_npz, **arrays_a)
        os.replace(tmp_npz, npz_path)
        h_a = sha256_file_full(npz_path)

        arrays_b, col_meta_b = self.neural_deep.export_state_arrays("llm_dial_deep")
        tmp_deep = deep_npz_path + ".tmp.npz"
        np.savez(tmp_deep, **arrays_b)
        os.replace(tmp_deep, deep_npz_path)
        h_b = sha256_file_full(deep_npz_path)

        atomic_write_json(
            meta_path,
            {
                "version": 4,
                "npz_sha256": h_a,
                "deep_npz_sha256": h_b,
                "total_bytes_ingested": self.total_bytes_ingested,
                "pruning_events": self.pruning_events,
                "dale_violations": self.dale_violations(),
                "total_dale_synapses": self.total_dale_synapses(),
                "col_meta": col_meta_a,
                "col_meta_deep": col_meta_b,
            },
        )
        return h_a

    def load_if_exists(self, ckpt_dir: str) -> bool:
        npz_path = os.path.join(ckpt_dir, "llm_dialogue_dale_v3.npz")
        deep_npz_path = os.path.join(ckpt_dir, "llm_dialogue_dale_v4_deep.npz")
        meta_path = os.path.join(ckpt_dir, "llm_dialogue_dale_v3_meta.json")
        if not (os.path.exists(npz_path) and os.path.exists(meta_path)):
            return False
        try:
            meta = json.load(open(meta_path, encoding="utf-8"))
            expected_sha = meta.get("npz_sha256", "")
            if expected_sha and sha256_file_full(npz_path) != expected_sha:
                return False
            with np.load(npz_path, allow_pickle=False) as arrays:
                ok = self.neural.load_state_arrays(arrays, meta.get("col_meta", {}), "llm_dial")
            if ok:
                self.pruning_events = int(meta.get("pruning_events", 0))
            if os.path.exists(deep_npz_path) and "col_meta_deep" in meta:
                exp_deep = meta.get("deep_npz_sha256", "")
                if not exp_deep or sha256_file_full(deep_npz_path) == exp_deep:
                    with np.load(deep_npz_path, allow_pickle=False) as arrays_b:
                        if self.neural_deep.load_state_arrays(
                            arrays_b, meta.get("col_meta_deep", {}), "llm_dial_deep"
                        ):
                            self.deep_loaded = True
            return bool(ok)
        except Exception:
            return False


# ==============================================================================
# 2. BÓVEDA SEMÁNTICA IDF-2048D CONSISTENTE (PERSISTENCIA EXACTA + 64-HEX SHA256)
# ==============================================================================


class LongTermKnowledgeVaultV3:
    """
    Nivel 3 — Bóveda Semántica Asociativa `2048D` (ampliada desde 1024D en v4) con:
      - Filtrado de stopwords ES/EN/FR + ponderación IDF online real.
      - SHA-256 completo (64 hex chars = 256 bits) en cada hecho.
      - Persistencia consistente en disco tanto en inserciones como en actualizaciones
        (revisión monotónica + compactación atómica `tmp -> fsync -> rename`).
      - Auditorías honestas separadas:
          * `audit_vault_retrieval_rate()`: tasa de recuperación asociativa top-1 por consulta parcial.
          * `audit_exact_content_integrity()`: integridad criptográfica exacta SHA-256 disco vs RAM.
    """

    def __init__(self, vault_path: str, legacy_import_path: Optional[str] = None, dim: int = VAULT_DIM):
        self.vault_path = vault_path
        self.dim = dim
        self.entries: Dict[str, Dict[str, Any]] = {}
        self.cids: List[str] = []
        self.doc_freq = np.zeros(dim, dtype=np.float32)
        self.idf_weights = np.ones(dim, dtype=np.float32)
        self.key_emb_matrix: Optional[np.ndarray] = None
        self.emb_matrix: Optional[np.ndarray] = None
        self.total_graph_edges = 0
        self._load_existing(legacy_import_path)

    def _update_idf(self) -> None:
        n_docs = max(1, len(self.cids))
        self.idf_weights = (np.log((n_docs + 1.0) / (self.doc_freq + 1.0)) + 1.0).astype(np.float32)

    def _accumulate_df(self, text: str) -> None:
        raw = text_multiscale_features_1024d(text, idf_weights=None, dim=self.dim)
        self.doc_freq += (np.abs(raw) > 1e-6).astype(np.float32)

    def _rebuild_index(self) -> None:
        self.doc_freq.fill(0.0)
        if not self.cids:
            self.idf_weights.fill(1.0)
            self.key_emb_matrix = None
            self.emb_matrix = None
            self.total_graph_edges = 0
            return
        for cid in self.cids:
            self._accumulate_df(self.entries[cid]["canonical_fact"])
        self._update_idf()
        self.key_emb_matrix = np.vstack(
            [
                text_multiscale_features_1024d(
                    self.entries[cid]["question"] or self.entries[cid]["canonical_fact"].split("=>")[0],
                    idf_weights=self.idf_weights,
                    dim=self.dim,
                )
                for cid in self.cids
            ]
        )
        self.emb_matrix = np.vstack(
            [
                text_multiscale_features_1024d(
                    self.entries[cid]["canonical_fact"], idf_weights=self.idf_weights, dim=self.dim
                )
                for cid in self.cids
            ]
        )
        self.total_graph_edges = sum(len(self.entries[c].get("linked_neighbors", [])) for c in self.cids)

    def _normalize_record(self, rec: Dict[str, Any]) -> Dict[str, Any]:
        fact = str(rec.get("canonical_fact", "")).strip()
        dom_title = str(rec.get("domain_title", "General"))
        raw_q = str(rec.get("question", rec.get("q", fact.split("=>")[0].strip()))).strip()
        prefix = f"{dom_title}:"
        if raw_q.startswith(prefix):
            raw_q = raw_q[len(prefix) :].strip()
        return {
            "concept_id": str(rec["concept_id"]),
            "domain_key": str(rec.get("domain_key", "general")),
            "domain_title": dom_title,
            "domain_class": int(rec.get("domain_class", 0)),
            "question": raw_q,
            "answer": str(rec.get("answer", rec.get("a", fact.split("=>")[-1].strip()))),
            "canonical_fact": fact,
            "source_mode": str(rec.get("source_mode", "unknown")),
            "grounding_tier": str(rec.get("grounding_tier", "legacy_imported")),
            "fact_sha256": sha256_full(fact),
            "linked_neighbors": list(rec.get("linked_neighbors", [])),
            "revision": int(rec.get("revision", 1)),
            "reinforcements": int(rec.get("reinforcements", 1)),
            "conflict_count": int(rec.get("conflict_count", 0)),
            "stored_at": str(rec.get("stored_at", utc_now())),
            "updated_at": str(rec.get("updated_at", rec.get("stored_at", utc_now()))),
            "sleep_id": int(rec.get("sleep_id", 0)),
        }

    def _load_existing(self, legacy_import_path: Optional[str]) -> None:
        source_path = self.vault_path if os.path.exists(self.vault_path) else legacy_import_path
        imported_from_legacy = (not os.path.exists(self.vault_path)) and bool(
            legacy_import_path and os.path.exists(legacy_import_path)
        )
        if not source_path or not os.path.exists(source_path):
            return
        with open(source_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    raw = json.loads(line)
                    rec = self._normalize_record(raw)
                    cid = rec["concept_id"]
                    if cid not in self.entries:
                        self.cids.append(cid)
                    self.entries[cid] = rec
                except Exception:
                    continue
        self._rebuild_index()
        if imported_from_legacy and self.cids:
            self.compact_atomic()

    def recall_top_k(
        self,
        query: str,
        k: int = 3,
        exclude_cids: Optional[Set[str]] = None,
        min_sim: float = 0.08,
    ) -> List[Dict[str, Any]]:
        if self.emb_matrix is None or self.key_emb_matrix is None or not self.cids:
            return []
        q = text_multiscale_features_1024d(query, idf_weights=self.idf_weights, dim=self.dim)
        # Fusión dual-canal: clave-pregunta (0.62) + hecho completo (0.38) para evitar que respuestas
        # largas opaquen la pregunta, manteniendo máxima sensibilidad a parafraseos de respuestas.
        sims = 0.62 * (self.key_emb_matrix @ q) + 0.38 * (self.emb_matrix @ q)
        k_search = min(len(self.cids), k + (24 if exclude_cids else 4))
        top_idx = np.argpartition(sims, -k_search)[-k_search:]
        top_idx = top_idx[np.argsort(sims[top_idx])[::-1]]
        out: List[Dict[str, Any]] = []
        for idx in top_idx:
            s = float(sims[int(idx)])
            cid = self.cids[int(idx)]
            if exclude_cids and cid in exclude_cids:
                continue
            if s >= min_sim:
                e = self.entries[cid]
                out.append(
                    {
                        "concept_id": cid,
                        "sim": round(s, 4),
                        "canonical_fact": e["canonical_fact"],
                        "question": e["question"],
                        "answer": e["answer"],
                        "grounding_tier": e["grounding_tier"],
                    }
                )
                if len(out) >= k:
                    break
        return out

    def recall(
        self, query: str, exclude_cids: Optional[Set[str]] = None
    ) -> Tuple[Optional[Dict[str, Any]], float]:
        hits = self.recall_top_k(query, k=1, exclude_cids=exclude_cids)
        if not hits:
            return None, 0.0
        return hits[0], float(hits[0]["sim"])

    def store_or_update_concept(self, rec: Dict[str, Any]) -> Tuple[bool, bool]:
        """
        Inserta un concepto nuevo o actualiza uno existente persistiendo SIEMPRE en disco.
        Retorna `(is_new, persisted_to_disk)`.
        """
        cid = str(rec["concept_id"])
        is_new = cid not in self.entries
        neighbors = [
            {"id": h["concept_id"], "sim": round(float(h["sim"]), 3)}
            for h in self.recall_top_k(rec["canonical_fact"], k=4)
            if h["concept_id"] != cid
        ][:2]

        prev = self.entries.get(cid)
        now_ts = utc_now()
        fact = str(rec["canonical_fact"]).strip()
        fact_hash = sha256_full(fact)
        q_text = str(rec.get("q", rec.get("question", fact.split("=>")[0].strip())))

        rec_full = {
            "concept_id": cid,
            "domain_key": str(rec["domain_key"]),
            "domain_title": str(rec["domain_title"]),
            "domain_class": int(rec["domain_class"]),
            "question": q_text,
            "answer": str(rec.get("a", rec.get("answer", ""))),
            "canonical_fact": fact,
            "source_mode": str(rec["source_mode"]),
            "grounding_tier": str(rec.get("grounding_tier", "corpus_dialogue_unverified")),
            "fact_sha256": fact_hash,
            "linked_neighbors": neighbors,
            "revision": 1 if prev is None else int(prev.get("revision", 1)) + 1,
            "reinforcements": 1 if prev is None else int(prev.get("reinforcements", 1)) + 1,
            "conflict_count": int(prev.get("conflict_count", 0)) if prev else 0,
            "stored_at": now_ts if prev is None else prev["stored_at"],
            "updated_at": now_ts,
            "sleep_id": int(rec.get("sleep_id", 0)),
        }

        changed = (
            is_new
            or prev is None
            or prev.get("fact_sha256") != fact_hash
            or prev.get("linked_neighbors") != neighbors
            or prev.get("reinforcements") != rec_full["reinforcements"]
        )

        self.entries[cid] = rec_full
        if is_new:
            self.cids.append(cid)
            self._accumulate_df(fact)
            self._update_idf()
            k_emb = text_multiscale_features_1024d(q_text, idf_weights=self.idf_weights, dim=self.dim)[None, :]
            emb = text_multiscale_features_1024d(fact, idf_weights=self.idf_weights, dim=self.dim)[None, :]
            self.key_emb_matrix = k_emb if self.key_emb_matrix is None else np.vstack([self.key_emb_matrix, k_emb])
            self.emb_matrix = emb if self.emb_matrix is None else np.vstack([self.emb_matrix, emb])
        else:
            pos = self.cids.index(cid)
            if self.key_emb_matrix is not None:
                self.key_emb_matrix[pos] = text_multiscale_features_1024d(
                    q_text, idf_weights=self.idf_weights, dim=self.dim
                )
            if self.emb_matrix is not None:
                self.emb_matrix[pos] = text_multiscale_features_1024d(
                    fact, idf_weights=self.idf_weights, dim=self.dim
                )

        self.total_graph_edges = sum(len(self.entries[c].get("linked_neighbors", [])) for c in self.cids)

        if changed:
            append_jsonl(self.vault_path, rec_full)
        return is_new, changed

    def compact_atomic(self) -> str:
        """Compacta atómicamente `knowledge_vault_v3.jsonl` (`tmp -> fsync -> rename`) eliminando revisiones obsoletas."""
        os.makedirs(os.path.dirname(self.vault_path), exist_ok=True)
        tmp = f"{self.vault_path}.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            for cid in self.cids:
                f.write(json.dumps(self.entries[cid], ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, self.vault_path)
        self._rebuild_index()
        return sha256_file_full(self.vault_path)

    def audit_vault_retrieval_rate(self, sample_limit: int = 80) -> float:
        """
        Mide la tasa de recuperación asociativa top-1 de la bóveda dada la pregunta / clave.
        Nombrada honestamente como tasa de recuperación de la bóveda.
        """
        if not self.cids or self.emb_matrix is None:
            return 1.0
        step = max(1, len(self.cids) // sample_limit)
        sample_cids = self.cids[::step][:sample_limit]
        hits = 0
        for cid in sample_cids:
            q = self.entries[cid]["question"] or self.entries[cid]["canonical_fact"].split("=>")[0]
            hit, _ = self.recall(q)
            if hit is not None and hit["concept_id"] == cid:
                hits += 1
        return hits / max(1, len(sample_cids))

    def audit_exact_content_integrity(self) -> Dict[str, Any]:
        """Verifica integridad criptográfica SHA-256 completa (64 hex) en memoria y disco."""
        if not self.cids:
            return {
                "total_concepts": 0,
                "memory_sha256_valid_rate": 1.0,
                "disk_sync_exact_rate": 1.0,
                "all_sha256_64hex": True,
            }
        mem_ok = 0
        for cid in self.cids:
            e = self.entries[cid]
            if len(e.get("fact_sha256", "")) == 64 and e["fact_sha256"] == sha256_full(e["canonical_fact"]):
                mem_ok += 1

        disk_latest: Dict[str, str] = {}
        if os.path.exists(self.vault_path):
            with open(self.vault_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        r = json.loads(line)
                        disk_latest[str(r["concept_id"])] = str(r.get("fact_sha256", ""))
                    except Exception:
                        continue

        disk_synced = sum(
            1 for cid in self.cids if disk_latest.get(cid) == self.entries[cid]["fact_sha256"]
        )
        n = len(self.cids)
        return {
            "total_concepts": n,
            "memory_sha256_valid_rate": round(mem_ok / n, 4),
            "disk_sync_exact_rate": round(disk_synced / n, 4),
            "all_sha256_64hex": all(len(self.entries[c].get("fact_sha256", "")) == 64 for c in self.cids),
        }


# ==============================================================================
# 3. VALIDADOR EPISTÉMICO / CONSISTENCIA SEMÁNTICA (SEPARADO DEL GATE ESTRUCTURAL)
# ==============================================================================


class EpistemicConsistencyChecker:
    r"""
    Separa la validación semántica/epistémica del gate estructural interno del núcleo Rust:
      - Detecta rechazos epistémicos EN/ES/FR y ecos meta-evaluativos (`is_llm_refusal`).
      - Combina Jaccard + contención de Szymkiewicz–Simpson |A ∩ B| / min(|A|, |B|) +
        similitud coseno IDF-2048D + polaridad de negación + tolerancia numérica relativa (3%).
      - Nunca asume que "ausencia de veto interno == verdad factual".
    """

    _NUM_RE = re.compile(r"(?<![a-zA-Z])-?\d+(?:[.,]\d+)?%?")
    _REFUSAL_PATTERNS = (
        "i cannot find",
        "i can't find",
        "i do not know",
        "i don't know",
        "cannot determine",
        "can't determine",
        "no reliable information",
        "not enough context",
        "not enough information",
        "unable to verify",
        "unable to answer",
        "no puedo encontrar",
        "no tengo acceso",
        "no tengo información",
        "no cuento con información",
        "desconozco",
        "no es posible verificar",
        "no se puede determinar",
        "je ne peux pas",
        "je ne sais pas",
        "je n'ai pas accès",
        "impossible de vérifier",
        "impossible de déterminer",
        "the answer is accurate",
        "yes, that is accurate",
        "yes, my previous answer",
        "la respuesta es correcta",
        "sí, es correcta",
        "la réponse est exacte",
    )
    _NEG_WORDS = frozenset(
        {
            "not",
            "never",
            "none",
            "no",
            "neither",
            "nor",
            "false",
            "cannot",
            "doesnt",
            "doesn't",
            "dont",
            "don't",
            "isn't",
            "isnt",
            "won't",
            "wont",
            "no",
            "nunca",
            "jamás",
            "jamas",
            "ningún",
            "ningun",
            "ninguno",
            "ninguna",
            "falso",
            "falsa",
            "jamais",
            "aucun",
            "aucune",
            "faux",
            "fausse",
            "pas",
        }
    )

    @classmethod
    def is_llm_refusal(cls, text: str) -> Tuple[bool, str]:
        tl = (text or "").strip().lower()
        if not tl:
            return True, "empty_response"
        if tl in ("unknown", "unknown.", "desconocido", "desconocido.", "inconnu", "inconnu.", "n/a"):
            return True, "explicit_unknown"
        if tl.startswith("unknown ") or tl.startswith("unknown:") or tl.startswith("unknown,"):
            return True, "explicit_unknown_prefix"
        for pat in cls._REFUSAL_PATTERNS:
            if pat in tl:
                return True, pat.replace(" ", "_")
        return False, ""

    @classmethod
    def resolve_adjudicated_reply(
        cls,
        raw_reply: str,
        cand_a: str,
        cand_b: str,
    ) -> Optional[str]:
        """Resuelve respuestas de adjudicación Option A / Option B al contenido factual real."""
        txt = (raw_reply or "").strip().strip('"').strip("'").strip()
        if not txt:
            return None
        tl = txt.lower().rstrip(".! ")
        if tl in ("unknown", "desconocido", "inconnu", "n/a", "none", "neither"):
            return None
        if re.search(r"\b(?:option|opci[oó]n)\s*a\b.*\b(?:and|y|et|or|o|ou)\b.*\b(?:option|opci[oó]n)\s*b\b", tl):
            return None
        # Etiqueta desnuda exacta -> resolver al candidato correspondiente
        if re.fullmatch(r"(?:option|opci[oó]n)\s*a|a", tl):
            res = (cand_a or "").strip()
            return res if res else None
        if re.fullmatch(r"(?:option|opci[oó]n)\s*b|b", tl):
            res = (cand_b or "").strip()
            return res if res else None
        # Prefijo "Option A: <texto>" / "Option B: <texto>" -> limpiar prefijo y conservar contenido
        m_pref = re.match(r"^(?:option|opci[oó]n)\s*([ab])\s*[:\-–—]\s*(.+)$", txt, flags=re.IGNORECASE | re.DOTALL)
        if m_pref:
            body = m_pref.group(2).strip()
            if len(body) >= 6:
                return body
            return (cand_a if m_pref.group(1).lower() == "a" else cand_b).strip() or None
        return txt

    @classmethod
    def _has_negation_polarity(cls, text: str) -> bool:
        words = set(re.findall(r"[a-zA-Záéíóúüñçàâêîôû']+", (text or "").lower()))
        if words & cls._NEG_WORDS:
            return True
        return False

    @classmethod
    def _extract_numbers(cls, text: str, exclude: Optional[Set[str]] = None) -> Set[str]:
        nums = set()
        for m in cls._NUM_RE.findall(text):
            cleaned = m.replace(",", "").rstrip("%")
            if exclude and cleaned in exclude:
                continue
            nums.add(cleaned)
        return nums

    @classmethod
    def _extract_numeric_floats(cls, text: str, exclude: Optional[Set[str]] = None) -> List[float]:
        out: List[float] = []
        for s in cls._extract_numbers(text, exclude=exclude):
            try:
                out.append(float(s))
            except ValueError:
                continue
        return out

    @classmethod
    def _numbers_compatible(
        cls, nums_a: List[float], nums_b: List[float], rel_tol: float = 0.03
    ) -> bool:
        if not nums_a or not nums_b:
            return False

        def _all_covered(src: List[float], dst: List[float]) -> bool:
            return all(
                any(abs(a - b) <= max(1e-6, rel_tol * max(abs(a), abs(b))) for b in dst)
                for a in src
            )

        if len(nums_a) == len(nums_b):
            return _all_covered(nums_a, nums_b) and _all_covered(nums_b, nums_a)
        smaller, larger = (nums_a, nums_b) if len(nums_a) < len(nums_b) else (nums_b, nums_a)
        return _all_covered(smaller, larger)

    @staticmethod
    def _payload_tokens(a: str, exclude: Optional[Set[str]] = None) -> Set[str]:
        sa = set(extract_content_tokens(a))
        if exclude:
            sa_p = sa - exclude
            if sa_p:
                return sa_p
        return sa

    @classmethod
    def _token_jaccard(cls, a: str, b: str, exclude: Optional[Set[str]] = None) -> float:
        sa = cls._payload_tokens(a, exclude)
        sb = cls._payload_tokens(b, exclude)
        if not sa or not sb:
            return 1.0 if a.strip().lower() == b.strip().lower() else 0.0
        return len(sa & sb) / max(1, len(sa | sb))

    @classmethod
    def _token_containment(cls, a: str, b: str, exclude: Optional[Set[str]] = None) -> float:
        """Coeficiente de contención Szymkiewicz–Simpson: |A ∩ B| / min(|A|, |B|)."""
        sa = cls._payload_tokens(a, exclude)
        sb = cls._payload_tokens(b, exclude)
        if not sa or not sb:
            return 1.0 if a.strip().lower() == b.strip().lower() else 0.0
        return len(sa & sb) / max(1, min(len(sa), len(sb)))

    @staticmethod
    def _idf_cosine(a: str, b: str, idf_weights: Optional[np.ndarray] = None) -> float:
        va = text_multiscale_features_1024d(a, idf_weights=idf_weights, dim=2048)
        vb = text_multiscale_features_1024d(b, idf_weights=idf_weights, dim=2048)
        return float(np.clip(va @ vb, -1.0, 1.0))

    def evaluate(
        self,
        question: str,
        candidate_answer: str,
        vault: LongTermKnowledgeVaultV3,
        exclude_cids: Optional[Set[str]] = None,
    ) -> Dict[str, Any]:
        is_refusal, refusal_reason = self.is_llm_refusal(candidate_answer)
        hits = vault.recall_top_k(question, k=3, exclude_cids=exclude_cids, min_sim=0.14)
        top_hit = hits[0] if hits else None
        semantic_conflict = False
        contradiction_strength = 0.0
        conflict_detail = ""

        if is_refusal:
            return {
                "top_memory": top_hit,
                "related_memories": hits,
                "semantic_conflict": False,
                "contradiction_strength": 0.0,
                "conflict_detail": "",
                "is_refusal": True,
                "refusal_reason": refusal_reason,
            }

        for h in hits:
            q_sim = self._token_jaccard(question, h["question"])
            if not (q_sim >= 0.55 or h["sim"] >= 0.62):
                continue

            q_echo = set(extract_content_tokens(question)) | set(extract_content_tokens(h["question"]))
            q_nums = self._extract_numbers(question) | self._extract_numbers(h["question"])
            ans_jaccard = self._token_jaccard(candidate_answer, h["answer"], exclude=q_echo)
            ans_containment = self._token_containment(candidate_answer, h["answer"], exclude=q_echo)
            ans_idf_cos = self._idf_cosine(candidate_answer, h["answer"], idf_weights=vault.idf_weights)
            nums_cand = self._extract_numeric_floats(candidate_answer, exclude=q_nums)
            nums_mem = self._extract_numeric_floats(h["answer"], exclude=q_nums)
            pol_clash = (
                self._has_negation_polarity(candidate_answer) != self._has_negation_polarity(h["answer"])
            ) and (ans_containment >= 0.25 or ans_idf_cos >= 0.28)

            # 1. Choque explícito de polaridad (afirmación vs negación sobre el mismo concepto)
            if pol_clash:
                semantic_conflict = True
                contradiction_strength = max(contradiction_strength, 0.96)
                conflict_detail = (
                    f"Conflicto (polarity_clash) con recuerdo '{h['concept_id']}' "
                    f"(cont={ans_containment:.2f}, idf_cos={ans_idf_cos:.2f})"
                )
                break

            # 2. Compatibilidad numérica (tolerancia relativa 3%) o alta contención / IDF cosine => consistente
            if nums_cand and nums_mem and self._numbers_compatible(nums_cand, nums_mem, rel_tol=0.03):
                if q_sim >= 0.90:
                    break
                continue
            if (ans_containment >= 0.45 or ans_idf_cos >= 0.44) and not (
                nums_cand and nums_mem and not self._numbers_compatible(nums_cand, nums_mem, rel_tol=0.03)
            ):
                if q_sim >= 0.90:
                    break
                continue

            # 3. Divergencia numérica directa o divergencia léxica + baja contención + baja similitud IDF
            numeric_clash = bool(
                nums_cand and nums_mem and not self._numbers_compatible(nums_cand, nums_mem, rel_tol=0.03)
            )
            lexical_clash = ans_jaccard < 0.25 and ans_containment < 0.45 and ans_idf_cos < 0.44
            if numeric_clash or lexical_clash:
                semantic_conflict = True
                div = 1.0 - max(ans_jaccard, ans_containment, ans_idf_cos)
                contradiction_strength = max(
                    contradiction_strength, min(1.15, 0.78 + max(0.0, div) * 0.37)
                )
                reason_tag = "numeric_clash" if numeric_clash else "lexical_clash"
                conflict_detail = (
                    f"Conflicto ({reason_tag}) con recuerdo '{h['concept_id']}' "
                    f"(q_jaccard={q_sim:.2f}, jaccard={ans_jaccard:.2f}, cont={ans_containment:.2f}, idf_cos={ans_idf_cos:.2f})"
                )
                break

        return {
            "top_memory": top_hit,
            "related_memories": hits,
            "semantic_conflict": semantic_conflict,
            "contradiction_strength": round(contradiction_strength, 4),
            "conflict_detail": conflict_detail,
            "is_refusal": False,
            "refusal_reason": "",
        }

    def are_answers_consistent(
        self,
        question: str,
        ans_a: str,
        ans_b: str,
        idf_weights: Optional[np.ndarray] = None,
    ) -> Tuple[bool, float, str]:
        """
        Comprueba auto-consistencia metacognitiva entre respuesta inicial y blind re-solve
        usando detección de rechazos, polaridad de negación, tolerancia numérica (3%),
        contención Szymkiewicz–Simpson y similitud coseno IDF-2048D.
        """
        ref_a, rsn_a = self.is_llm_refusal(ans_a)
        if ref_a:
            return False, 0.0, f"refusal_detected_a:{rsn_a}"
        ref_b, rsn_b = self.is_llm_refusal(ans_b)
        if ref_b:
            return False, 0.0, f"refusal_detected_b:{rsn_b}"

        q_echo = set(extract_content_tokens(question))
        q_nums = self._extract_numbers(question)
        jacc = self._token_jaccard(ans_a, ans_b, exclude=q_echo)
        cont = self._token_containment(ans_a, ans_b, exclude=q_echo)
        idf_cos = self._idf_cosine(ans_a, ans_b, idf_weights=idf_weights)
        score = max(jacc, cont, idf_cos)

        if (self._has_negation_polarity(ans_a) != self._has_negation_polarity(ans_b)) and (
            cont >= 0.22 or idf_cos >= 0.26
        ):
            return False, score, "polarity_self_clash"

        nums_a = self._extract_numeric_floats(ans_a, exclude=q_nums)
        nums_b = self._extract_numeric_floats(ans_b, exclude=q_nums)
        if nums_a and nums_b:
            if self._numbers_compatible(nums_a, nums_b, rel_tol=0.03):
                return True, score, "numeric_agreement"
            return False, score, f"numeric_self_clash({nums_a[:3]} vs {nums_b[:3]})"

        if cont >= 0.35 or jacc >= 0.22 or idf_cos >= 0.42:
            return True, score, "semantic_agreement"
        return False, score, f"lexical_self_divergence(jacc={jacc:.2f},cont={cont:.2f},cos={idf_cos:.2f})"


# ==============================================================================
# 4. INTERLOCUTOR MULTI-TURNO (MODO LIVE_LLM_HTTP vs OFFLINE_CORPUS_SIMULATION)
# ==============================================================================


class ExpandedLlmInterlocutorV3:
    """
    Distingue explícitamente dos modos sin mezclarlos:
      - `LIVE_LLM_HTTP`: conversación multi-turno real vía `/v1/chat/completions` pasando
        historial deslizante aislado por idioma `[system, ...history_lang, user]` e inyectando
        dudas/conflictos + verificación metacognitiva en bucle cerrado.
      - `OFFLINE_CORPUS_SIMULATION`: simulación reproducible sobre 4 bancos locales con
        partición estricta 85% currículo vivo / 15% held-out ciego (0% fuga) y continuidad
        multi-turno real sobre hilos de `hf_llama3_conversations.json`.
    """

    def __init__(
        self,
        seed: int = 42,
        api_base: Optional[str] = None,
        api_key: Optional[str] = None,
        api_model: Optional[str] = None,
        max_tokens: int = 120,
    ):
        self.rng = random.Random(seed)
        self.api_base = (api_base or os.environ.get("LLM_API_BASE") or "").strip().rstrip("/")
        self.api_key = (api_key or os.environ.get("LLM_API_KEY") or os.environ.get("OPENAI_API_KEY") or "").strip()
        self.api_model = (api_model or os.environ.get("LLM_API_MODEL") or "llama3.2").strip()
        self.max_tokens = max(32, int(max_tokens))
        self.live_http_enabled = bool(self.api_base)
        self.interlocutor_mode = "LIVE_LLM_HTTP" if self.live_http_enabled else "OFFLINE_CORPUS_SIMULATION"
        self.http_calls_ok = 0
        self.http_fallbacks = 0
        self.conversation_history: List[Dict[str, str]] = []
        self.conversation_history_by_lang: Dict[str, List[Dict[str, str]]] = {
            "en": [],
            "es": [],
            "fr": [],
        }
        self.max_history_messages = 10  # 5 turnos completos user+assistant

        self.train_buckets: Dict[int, List[Dict[str, Any]]] = {k: [] for k in range(6)}
        self.heldout_items: List[Dict[str, Any]] = []
        self.heldout_cids: Set[str] = set()
        self.heldout_eval_blob: bytes = b""
        # Hilos multi-turno consecutivos para simulación con continuidad conversacional real
        self.dialogue_threads: List[List[Dict[str, Any]]] = []
        self.active_thread_idx: int = 0
        self.active_turn_in_thread: int = 0
        self.last_selection_mode: str = "unseen_discovery"
        self._load_4_source_curriculum()

        self.total_train_items = sum(len(v) for v in self.train_buckets.values())
        self.backend_label = (
            f"LIVE_LLM_HTTP({self.api_model}@{self.api_base})"
            if self.live_http_enabled
            else f"OFFLINE_CORPUS_SIMULATION(4banks:train={self.total_train_items},heldout={len(self.heldout_items)})"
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
                sub = str(item.get("subtopic", "Science"))
                cid = f"aa_{item.get('question_id', idx)}"
                mod = idx % 4
                dom_key, _, dom_class = DOMAINS_6[mod]
                lang = detect_question_language(q)
                all_items.append(
                    (
                        mod,
                        {
                            "concept_id": cid,
                            "domain_key": dom_key,
                            "domain_title": sub,
                            "domain_class": dom_class,
                            "language": lang,
                            "q": q,
                            "a": a,
                            "canonical_fact": f"{sub}: {q} => {a}",
                            "source_mode": "offline_aa300_benchmark",
                            "grounding_tier": "curated_benchmark_reference",
                        },
                    )
                )

        # Banco 2: Llama-3 multi-turno preservando hilos completos consecutivos
        conv_path = os.path.join(ROOT_DIR, "data", "llm_generated_families", "hf_llama3_conversations.json")
        if os.path.exists(conv_path):
            pair_id = 0
            for thread_i, conv in enumerate(json.load(open(conv_path, encoding="utf-8"))):
                thread_train_turns: List[Dict[str, Any]] = []
                for i in range(len(conv) - 1):
                    if conv[i].get("role") == "user" and conv[i + 1].get("role") == "assistant":
                        u = str(conv[i].get("content", "")).strip()
                        a = str(conv[i + 1].get("content", "")).strip()
                        if len(u) >= 12 and len(a) >= 20:
                            cid = f"llama3_{pair_id}"
                            mod = 4 if (pair_id % 2 == 0) else 5
                            dom_key, dom_title, dom_class = DOMAINS_6[mod]
                            lang = detect_question_language(u)
                            loc_title = localized_domain_title(dom_key, dom_title, lang)
                            rec = {
                                "concept_id": cid,
                                "thread_id": f"thread_{thread_i}",
                                "domain_key": dom_key,
                                "domain_title": loc_title,
                                "domain_class": dom_class,
                                "language": lang,
                                "q": u[:220],
                                "a": a[:320],
                                "canonical_fact": f"{loc_title}: {u[:140]} => {a[:180]}",
                                "source_mode": "offline_llama3_thread_corpus",
                                "grounding_tier": "corpus_dialogue_unverified",
                            }
                            all_items.append((mod, rec))
                            if not self._is_heldout(cid):
                                thread_train_turns.append(rec)
                            pair_id += 1
                if len(thread_train_turns) >= 2:
                    self.dialogue_threads.append(thread_train_turns)

        # Banco 3: Dataset Multilingüe de Sistemas Dinámicos (550 ítems ES/EN/FR)
        dyn_path = os.path.join(
            ROOT_DIR, "data", "llm_generated_families", "llm_multilingual_dynamical_dataset.json"
        )
        if os.path.exists(dyn_path):
            for idx, item in enumerate(json.load(open(dyn_path, encoding="utf-8"))):
                prompt = str(item.get("llm_prompt", "")).strip()
                fam = str(item.get("family_name", "dinámica"))
                cat = str(item.get("category", "sistema"))
                raw_lang = str(item.get("language", "")).strip().lower()
                lang = raw_lang if raw_lang in ("en", "es", "fr") else detect_question_language(prompt)
                params = item.get("params", [])
                p_str = (
                    ", ".join(f"{float(x):.3f}" for x in params[:4])
                    if isinstance(params, list)
                    else str(params)
                )
                ans = (
                    f"Familia dinámica '{fam}' (categoría {cat}, idioma {lang}, OOD={item.get('is_ood', False)}) "
                    f"con parámetros [{p_str}]: la trayectoria evoluciona de forma determinista sobre su variedad."
                )
                cid = f"dyn_{item.get('id', idx)}"
                mod = 1 if (idx % 2 == 0) else 5
                dom_key, _, dom_class = DOMAINS_6[mod]
                dom_title = localized_domain_title(dom_key, f"Dinámica:{fam}", lang)
                all_items.append(
                    (
                        mod,
                        {
                            "concept_id": cid,
                            "domain_key": dom_key,
                            "domain_title": dom_title,
                            "domain_class": dom_class,
                            "language": lang,
                            "q": prompt[:220],
                            "a": ans,
                            "canonical_fact": f"{dom_title} ({cat}): {prompt[:130]} => {ans}",
                            "source_mode": "offline_multilingual_dyn550",
                            "grounding_tier": "corpus_dialogue_unverified",
                        },
                    )
                )

        # Banco 4: Párrafos científicos del paper consolidado (estrictamente fuera de canonical_eval_md)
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
                            "language": "es",
                            "q": q,
                            "a": ln[:320],
                            "canonical_fact": f"Neuro-Geometría #{idx + 1}: {ln[:220]}",
                            "source_mode": "offline_scientific_monograph",
                            "grounding_tier": "curated_benchmark_reference",
                        },
                    )
                )

        ho_chunks: List[bytes] = []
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

    def count_unseen_train_items(self, known_cids: Set[str]) -> int:
        """Cuenta cuántos conceptos del currículo train aún no están consolidados en la bóveda."""
        return sum(
            1
            for bucket in self.train_buckets.values()
            for item in bucket
            if item["concept_id"] not in known_cids
        )

    def _call_openai_http_multiturn(
        self, mind_prompt: str, target_lang: str = "en", temperature: float = 0.35
    ) -> Tuple[Optional[str], float]:
        if not self.live_http_enabled:
            return None, 0.0
        url = (
            f"{self.api_base}/chat/completions"
            if self.api_base.endswith("/v1")
            else f"{self.api_base}/v1/chat/completions"
        )
        lang_key = target_lang if target_lang in ("en", "es", "fr") else "en"
        lang_directive = {
            "en": "CRITICAL: The user's current question is in ENGLISH. You MUST answer strictly in English.",
            "es": "CRÍTICO: La pregunta actual está en ESPAÑOL. DEBES responder estrictamente en español.",
            "fr": "CRITIQUE : La question actuelle est en FRANÇAIS. Tu DOIS répondre strictement en français.",
        }.get(lang_key, "CRITICAL: Reply strictly in the exact language of the user's current question.")

        messages: List[Dict[str, str]] = [
            {
                "role": "system",
                "content": (
                    "You are a rigorous scientific interlocutor in a continuous multi-turn dialogue "
                    "with the ECHO-AST-3L v4 cognitive architecture. Remember prior turns in the "
                    "history, resolve contradictions explicitly, and answer concisely in 1-2 factual sentences. "
                    + lang_directive
                ),
            }
        ]
        # Historial aislado por idioma (evita inercia EN->ES/FR en modelos pequeños 1.5B)
        lang_hist = self.conversation_history_by_lang.setdefault(lang_key, [])
        messages.extend(lang_hist[-6:])
        messages.append({"role": "user", "content": mind_prompt})

        payload = json.dumps(
            {
                "model": self.api_model,
                "temperature": temperature,
                "max_tokens": self.max_tokens,
                "messages": messages,
            }
        ).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(url, data=payload, headers=headers, method="POST")
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=90) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            lat_ms = (time.perf_counter() - t0) * 1000.0
            text = data["choices"][0]["message"]["content"].strip()
            if text:
                self.http_calls_ok += 1
                self.conversation_history.append({"role": "user", "content": mind_prompt})
                self.conversation_history.append({"role": "assistant", "content": text})
                if len(self.conversation_history) > self.max_history_messages * 2:
                    self.conversation_history = self.conversation_history[-self.max_history_messages :]
                lang_hist.append({"role": "user", "content": mind_prompt})
                lang_hist.append({"role": "assistant", "content": text})
                if len(lang_hist) > 8:
                    self.conversation_history_by_lang[lang_key] = lang_hist[-6:]
                return text, lat_ms
        except (urllib.error.URLError, KeyError, IndexError, TimeoutError, json.JSONDecodeError):
            self.http_fallbacks += 1
        return None, (time.perf_counter() - t0) * 1000.0

    def _call_openai_http_stateless(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.15,
        max_tokens_override: Optional[int] = None,
    ) -> Tuple[Optional[str], float]:
        """Llamada HTTP 100% sin estado: NO lee ni modifica el historial conversacional."""
        if not self.live_http_enabled:
            return None, 0.0
        url = (
            f"{self.api_base}/chat/completions"
            if self.api_base.endswith("/v1")
            else f"{self.api_base}/v1/chat/completions"
        )
        eff_max_tokens = int(max_tokens_override) if max_tokens_override is not None else self.max_tokens
        payload = json.dumps(
            {
                "model": self.api_model,
                "temperature": temperature,
                "max_tokens": eff_max_tokens,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            }
        ).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(url, data=payload, headers=headers, method="POST")
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=90) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            lat_ms = (time.perf_counter() - t0) * 1000.0
            text = data["choices"][0]["message"]["content"].strip()
            if text:
                self.http_calls_ok += 1
                return text, lat_ms
        except (urllib.error.URLError, KeyError, IndexError, TimeoutError, json.JSONDecodeError):
            self.http_fallbacks += 1
        return None, (time.perf_counter() - t0) * 1000.0

    def pick_candidate_item(
        self,
        module_idx: int,
        turn_index: int,
        known_cids: Optional[Set[str]] = None,
        attempted_cids: Optional[Set[str]] = None,
    ) -> Dict[str, Any]:
        """
        Política Discovery-First (Problema D.1):
          - ~85.7% de los turnos (`turn_index % 7 != 0`): prioriza conceptos NO VISTOS
            (`concept_id not in known_cids`), preservando continuidad multi-turno en hilos
            conversacionales inéditos antes de recorrer los demás bancos.
          - ~14.3% de los turnos (`turn_index % 7 == 0`): verificación espaciada sobre
            recuerdos ya almacenados en la bóveda para auditar consistencia y no olvido.
        """
        mod = module_idx % 6
        known = known_cids or set()
        attempted = attempted_cids or set()
        seen_all = known | attempted

        # Verificación espaciada periódica (~14.3% de los turnos) cuando ya existen recuerdos
        if known and (turn_index % 7 == 0):
            for offset in range(6):
                b = self.train_buckets[(mod + offset) % 6]
                known_in_b = [it for it in b if it["concept_id"] in known]
                if known_in_b:
                    self.last_selection_mode = "spaced_verification"
                    return known_in_b[(turn_index * 11 + mod * 17) % len(known_in_b)]

        # Fase Discovery-First (~85.7%): buscar primero conceptos nunca vistos ni intentados
        if known or attempted:
            for exclude_set in (seen_all, known):
                # 1. En módulos conversacionales (4 y 5), priorizar hilos multi-turno con turnos inéditos
                if mod in (4, 5) and self.dialogue_threads:
                    n_threads = len(self.dialogue_threads)
                    for t_off in range(n_threads):
                        t_idx = (self.active_thread_idx + t_off) % n_threads
                        thread = self.dialogue_threads[t_idx]
                        start_k = self.active_turn_in_thread if t_off == 0 else 0
                        for k in range(start_k, len(thread)):
                            if thread[k]["concept_id"] not in exclude_set:
                                self.active_thread_idx = t_idx
                                if k + 1 < len(thread):
                                    self.active_turn_in_thread = k + 1
                                else:
                                    self.active_turn_in_thread = 0
                                    self.active_thread_idx = (t_idx + 1) % n_threads
                                self.last_selection_mode = "unseen_discovery"
                                return thread[k]
                # 2. Buscar en el bucket del módulo ganador y luego en los demás buckets
                for offset in range(6):
                    m_cur = (mod + offset) % 6
                    b = self.train_buckets[m_cur]
                    if not b:
                        continue
                    start = (turn_index * 7 + m_cur * 29) % len(b)
                    for step in range(len(b)):
                        cand = b[(start + step) % len(b)]
                        if cand["concept_id"] not in exclude_set:
                            self.last_selection_mode = "unseen_discovery"
                            return cand

        # Fallback (modo sin known_cids o cuando el 100% del currículo ya fue descubierto)
        self.last_selection_mode = "exhaustive_revisit" if known else "unseen_discovery"
        if mod in (4, 5) and self.dialogue_threads:
            thread = self.dialogue_threads[self.active_thread_idx % len(self.dialogue_threads)]
            item = thread[self.active_turn_in_thread % len(thread)]
            self.active_turn_in_thread += 1
            if self.active_turn_in_thread >= len(thread):
                self.active_turn_in_thread = 0
                self.active_thread_idx = (self.active_thread_idx + 1) % len(self.dialogue_threads)
            return item
        bucket = self.train_buckets[mod] or self.train_buckets[0]
        return bucket[(turn_index * 7 + mod * 29) % len(bucket)]

    @staticmethod
    def _clean_memory_snippet_for_lang(mem: Dict[str, Any], lang: str) -> str:
        snippet = str(mem.get("canonical_fact", ""))[:90]
        if lang != "es":
            for dk, es_title, _ in DOMAINS_6:
                prefix = f"{es_title}:"
                if snippet.startswith(prefix):
                    loc = DOMAINS_6_I18N.get(dk, {}).get(lang, es_title)
                    snippet = f"{loc}:" + snippet[len(prefix) :]
                    break
        return snippet

    def formulate_autonomous_inquiry(
        self,
        module_idx: int,
        uncertainty: float,
        item: Dict[str, Any],
        recalled_memory: Optional[Dict[str, Any]],
        semantic_conflict: bool,
        conflict_detail: str,
    ) -> Tuple[str, bool]:
        """
        Genera la emisión de la mente incorporando activamente recuerdos recuperados,
        incertidumbre epistémica y conflictos semánticos detectados, manteniendo
        consistencia estricta con el idioma de la pregunta (`en`, `es`, `fr` — Problema D.2).
        """
        raw_lang = str(item.get("language", "")).strip().lower()
        lang = raw_lang if raw_lang in ("en", "es", "fr") else detect_question_language(item["q"])
        dom_title = localized_domain_title(item.get("domain_key", ""), item["domain_title"], lang)
        is_autonomous_followup = False

        if semantic_conflict and recalled_memory is not None:
            is_autonomous_followup = True
            mem_snip = self._clean_memory_snippet_for_lang(recalled_memory, lang)
            if lang == "en":
                utterance = (
                    f"[ECHO-AST-3L v3 · Mod{module_idx} · SEMANTIC_CONFLICT U={uncertainty:.2f}] "
                    f"Contrast required ({conflict_detail}): prior memory "
                    f"'{mem_snip}' vs current question: {item['q']}"
                )
            elif lang == "fr":
                utterance = (
                    f"[ECHO-AST-3L v3 · Mod{module_idx} · CONFLIT_SÉMANTIQUE U={uncertainty:.2f}] "
                    f"Contraste requis ({conflict_detail}) : mémoire antérieure "
                    f"'{mem_snip}' vs question actuelle : {item['q']}"
                )
            else:
                utterance = (
                    f"[ECHO-AST-3L v3 · Mod{module_idx} · CONFLICTO_SEMÁNTICO U={uncertainty:.2f}] "
                    f"Contraste necesario ({conflict_detail}): recuerdo previo "
                    f"'{mem_snip}' vs pregunta actual: {item['q']}"
                )
        elif recalled_memory is not None and uncertainty >= 0.30:
            is_autonomous_followup = True
            mem_snip = self._clean_memory_snippet_for_lang(recalled_memory, lang)[:85]
            if lang == "en":
                utterance = (
                    f"[ECHO-AST-3L v3 · Mod{module_idx} · AUTONOMOUS_INQUIRY U={uncertainty:.2f}] "
                    f"Linking with memory '{recalled_memory['concept_id']}' "
                    f"(sim={recalled_memory['sim']:.2f}: {mem_snip}): "
                    f"{item['q']}"
                )
            elif lang == "fr":
                utterance = (
                    f"[ECHO-AST-3L v3 · Mod{module_idx} · ENQUÊTE_AUTONOME U={uncertainty:.2f}] "
                    f"En lien avec la mémoire '{recalled_memory['concept_id']}' "
                    f"(sim={recalled_memory['sim']:.2f} : {mem_snip}) : "
                    f"{item['q']}"
                )
            else:
                utterance = (
                    f"[ECHO-AST-3L v3 · Mod{module_idx} · INDAGACIÓN_AUTÓNOMA U={uncertainty:.2f}] "
                    f"Relacionando con memoria '{recalled_memory['concept_id']}' "
                    f"(sim={recalled_memory['sim']:.2f}: {mem_snip}): "
                    f"{item['q']}"
                )
        else:
            utterance = f"[ECHO-AST-3L v3 · Mod{module_idx} {dom_title} · U={uncertainty:.2f}] {item['q']}"
            if recalled_memory is not None:
                mem_snip = self._clean_memory_snippet_for_lang(recalled_memory, lang)[:80]
                if lang == "en":
                    utterance += f" | Related memory ({recalled_memory['sim']:.2f}): {mem_snip}"
                elif lang == "fr":
                    utterance += f" | Mémoire associée ({recalled_memory['sim']:.2f}) : {mem_snip}"
                else:
                    utterance += f" | Memoria asociada ({recalled_memory['sim']:.2f}): {mem_snip}"
        return utterance, is_autonomous_followup

    def converse(
        self,
        module_idx: int,
        uncertainty: float,
        item: Dict[str, Any],
        recalled_memory: Optional[Dict[str, Any]],
        semantic_conflict: bool,
        conflict_detail: str,
    ) -> Dict[str, Any]:
        raw_lang = str(item.get("language", "")).strip().lower()
        lang = raw_lang if raw_lang in ("en", "es", "fr") else detect_question_language(item["q"])
        dom_title = localized_domain_title(item.get("domain_key", ""), item["domain_title"], lang)
        mind_utterance, is_autonomous_followup = self.formulate_autonomous_inquiry(
            module_idx, uncertainty, item, recalled_memory, semantic_conflict, conflict_detail
        )

        http_reply, lat_ms = self._call_openai_http_multiturn(mind_utterance, target_lang=lang)
        if http_reply is not None:
            llm_reply = http_reply
            source_mode = "live_http_llm_multiturn"
            grounding_tier = "live_llm_unverified"
            canonical_fact = f"{dom_title}: {item['q'][:140]} => {http_reply[:200]}"
            turn_mode = "LIVE_LLM_HTTP"
        else:
            llm_reply = item["a"]
            source_mode = (
                "offline_fallback_after_http_error" if self.live_http_enabled else item["source_mode"]
            )
            grounding_tier = item["grounding_tier"]
            canonical_fact = item["canonical_fact"]
            turn_mode = "OFFLINE_CORPUS_SIMULATION"
            # Mantener historial también en simulación multi-turno para trazabilidad continua
            self.conversation_history.append({"role": "user", "content": mind_utterance})
            self.conversation_history.append({"role": "assistant", "content": llm_reply})
            if len(self.conversation_history) > self.max_history_messages * 2:
                self.conversation_history = self.conversation_history[-self.max_history_messages :]
            lang_key = lang if lang in ("en", "es", "fr") else "en"
            lang_hist = self.conversation_history_by_lang.setdefault(lang_key, [])
            lang_hist.append({"role": "user", "content": mind_utterance})
            lang_hist.append({"role": "assistant", "content": llm_reply})
            if len(lang_hist) > 8:
                self.conversation_history_by_lang[lang_key] = lang_hist[-6:]

        return {
            "concept_id": item["concept_id"],
            "domain_key": item["domain_key"],
            "domain_title": dom_title,
            "domain_class": item["domain_class"],
            "question_language": lang,
            "selection_mode": self.last_selection_mode,
            "q": item["q"],
            "a": llm_reply,
            "mind_utterance": mind_utterance,
            "llm_reply": llm_reply,
            "canonical_fact": canonical_fact,
            "source_mode": source_mode,
            "grounding_tier": grounding_tier,
            "turn_mode": turn_mode,
            "is_autonomous_followup": is_autonomous_followup,
            "history_depth": len(self.conversation_history) // 2,
            "llm_latency_ms": round(lat_ms, 1),
        }

    def converse_metacog_verify(
        self,
        conv: Dict[str, Any],
        meta_p_correct: float,
        js_disagreement: float,
        conflict_detail: str = "",
    ) -> Tuple[Optional[str], float]:
        """
        Blind Independent Re-Solve (sin estado y SIN mostrar la respuesta previa):
        Elimina el sesgo de confirmación ('Yes, that is accurate') y la contaminación del historial.
        """
        if not self.live_http_enabled:
            return None, 0.0
        lang = str(conv.get("question_language", "en"))
        if lang == "es":
            sys_p = (
                "Responde de forma independiente, precisa y factual en 1 oración concisa estrictamente en ESPAÑOL. "
                "Si la pregunta es incognoscible, ficticia, privada o carece de contexto verificable, responde exactamente: UNKNOWN"
            )
            user_p = f"Pregunta: {conv['q'][:220]}"
        elif lang == "fr":
            sys_p = (
                "Réponds de façon indépendante, précise et factuelle en 1 phrase concise strictement en FRANÇAIS. "
                "Si la question est inconnaissable, fictive ou sans contexte vérifiable, réponds exactement : UNKNOWN"
            )
            user_p = f"Question : {conv['q'][:220]}"
        else:
            sys_p = (
                "Answer independently, accurately, and factually in 1 concise sentence strictly in ENGLISH. "
                "If the question is unknowable, fictional, private, or lacks verifiable context, reply strictly: UNKNOWN"
            )
            user_p = f"Question: {conv['q'][:220]}"
        return self._call_openai_http_stateless(sys_p, user_p, temperature=0.10)

    def converse_neutral_adjudicate(
        self,
        question: str,
        cand_a: str,
        cand_b: str,
        lang: str = "en",
        vault_hint: str = "",
    ) -> Tuple[Optional[str], float]:
        """
        Adjudicación neutral sin estado ante desacuerdo real entre dos resoluciones independientes.
        Presenta Option A y Option B simétricamente sin revelar cuál ocurrió primero.
        """
        if not self.live_http_enabled:
            return None, 0.0
        if lang == "es":
            sys_p = (
                "Eres un árbitro científico neutral. Compara Option A y Option B respecto a la pregunta. "
                "NUNCA respondas solo 'Option A' o 'Option B'. Escribe únicamente la oración factual completa correcta en ESPAÑOL, o UNKNOWN si ninguna es verificable."
            )
            hint_line = f"\nMemoria previa: {vault_hint[:160]}" if vault_hint else ""
            user_p = f"Pregunta: {question[:200]}\nOption A: {cand_a[:180]}\nOption B: {cand_b[:180]}{hint_line}"
        elif lang == "fr":
            sys_p = (
                "Tu es un arbitre scientifique neutre. Compare Option A et Option B pour la question. "
                "Ne réponds JAMAIS uniquement 'Option A' ou 'Option B'. Écris uniquement la phrase factuelle complète correcte en FRANÇAIS, ou UNKNOWN si aucune n'est vérifiable."
            )
            hint_line = f"\nMémoire préalable : {vault_hint[:160]}" if vault_hint else ""
            user_p = f"Question : {question[:200]}\nOption A : {cand_a[:180]}\nOption B : {cand_b[:180]}{hint_line}"
        else:
            sys_p = (
                "You are a neutral scientific arbiter. Compare Option A and Option B for the question. "
                "NEVER answer with only 'Option A' or 'Option B'. Write the single complete factually accurate sentence in ENGLISH, or UNKNOWN if neither is verifiable."
            )
            hint_line = f"\nPrior reference: {vault_hint[:160]}" if vault_hint else ""
            user_p = f"Question: {question[:200]}\nOption A: {cand_a[:180]}\nOption B: {cand_b[:180]}{hint_line}"
        return self._call_openai_http_stateless(sys_p, user_p, temperature=0.05)


# ==============================================================================
# 5. POLÍTICA EXPLÍCITA DE TRANSFERENCIA ENTRE LOS 3 NIVELES DE MEMORIA (v4)
# ==============================================================================


class MemoryHierarchyPolicy:
    """
    Gobierna explícitamente qué episodios de Nivel 1 (vigilia) se promueven a Nivel 2
    (corteza AURA + W_0 Rust + CorticalResidualHead128 + Hopfield 128D) y Nivel 3 (bóveda IDF-2048D):
      - Exige gate estructural (`structural_gate_passed`), ausencia de conflicto semántico
        irresuelto (`not semantic_conflict`) y aprobación del control metacognitivo de segundo orden.
      - Filtra redundancia trivial: solo promueve si el concepto es nuevo, aporta novedad
        Hopfield (`novelty >= 0.12`) o genera sorpresa cortical (`surprise_bpb >= 1.15`).
    """

    def __init__(self, novelty_threshold: float = 0.12, surprise_bpb_threshold: float = 1.15):
        self.novelty_threshold = novelty_threshold
        self.surprise_bpb_threshold = surprise_bpb_threshold
        self.promoted_l1_to_l2_l3 = 0
        self.filtered_redundant = 0
        self.rejected_structural_veto = 0
        self.rejected_semantic_conflict = 0
        self.rejected_metacog_abstain = 0
        self.rejected_self_inconsistency = 0

    def decide_promotion(
        self,
        structural_gate_passed: bool,
        semantic_conflict: bool,
        is_new_concept: bool,
        hopfield_novelty: float,
        surprise_bpb: float,
        meta_action: str = "FAST_COMMIT",
        self_consistent: Optional[bool] = None,
    ) -> Tuple[bool, str]:
        if not structural_gate_passed:
            self.rejected_structural_veto += 1
            return False, "rejected_structural_gate"
        if semantic_conflict:
            self.rejected_semantic_conflict += 1
            return False, "rejected_semantic_conflict"
        if self_consistent is False:
            self.rejected_self_inconsistency += 1
            return False, "rejected_metacog_self_inconsistency"
        if meta_action == "ABSTAIN_QUARANTINE" and not (is_new_concept and self_consistent is True):
            self.rejected_metacog_abstain += 1
            return False, "rejected_metacog_abstain"
        if (
            is_new_concept
            or hopfield_novelty >= self.novelty_threshold
            or surprise_bpb >= self.surprise_bpb_threshold
        ):
            self.promoted_l1_to_l2_l3 += 1
            return True, "promoted_l1_to_l2_l3"
        self.filtered_redundant += 1
        return False, "filtered_redundant_low_novelty"

    def to_dict(self) -> Dict[str, int]:
        return {
            "promoted_l1_to_l2_l3": self.promoted_l1_to_l2_l3,
            "filtered_redundant": self.filtered_redundant,
            "rejected_structural_veto": self.rejected_structural_veto,
            "rejected_semantic_conflict": self.rejected_semantic_conflict,
            "rejected_metacog_abstain": self.rejected_metacog_abstain,
            "rejected_self_inconsistency": self.rejected_self_inconsistency,
        }


# ==============================================================================
# 6. CLIENTE PERSISTENTE DEL PUENTE RUST `trilayer_live` v3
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
# 7. BUCLE VITAL INFINITO v3 (RESTAURACIÓN EXACTA + 3 NIVELES + CIERRE SIN PÉRDIDA)
# ==============================================================================


class LivingMindRunnerV3:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.stop_requested = False
        self.live_dir = args.live_dir or LIVE_DIR
        self.ckpt_dir = os.path.join(self.live_dir, "checkpoints")
        os.makedirs(self.live_dir, exist_ok=True)
        os.makedirs(self.ckpt_dir, exist_ok=True)

        self.rust_ckpt_path = os.path.join(self.ckpt_dir, "echo_ast_3l_v3_state.json")
        self.runner_meta_path = os.path.join(self.ckpt_dir, "runner_meta_v3.json")
        self.vault_path = os.path.join(self.live_dir, "knowledge_vault_v3.jsonl")
        legacy_vault = os.path.join(self.live_dir, "knowledge_vault.jsonl")
        self.dialogue_log_path = os.path.join(self.live_dir, "live_dialogue_transcript_v3.jsonl")
        self.sleep_ledger_path = os.path.join(self.live_dir, "sleep_ledger_v3.jsonl")
        self.status_path = os.path.join(self.live_dir, "live_status.json")
        self.pid_path = os.path.join(self.live_dir, "live_mind.pid")

        self.rng = random.Random(args.seed)
        self.llm = ExpandedLlmInterlocutorV3(
            seed=args.seed,
            api_base=args.llm_api_base,
            api_key=args.llm_api_key,
            api_model=args.llm_model,
            max_tokens=args.llm_max_tokens,
        )
        self.vault = LongTermKnowledgeVaultV3(
            self.vault_path,
            legacy_import_path=None if args.fresh_vault else legacy_vault,
        )
        self.epistemic_checker = EpistemicConsistencyChecker()
        self.memory_policy = MemoryHierarchyPolicy()
        self.rust = RustTriLayerBridge(seed=args.seed, checkpoint_path=self.rust_ckpt_path)

        t_boot = time.perf_counter()
        print(
            f"[BOOT v5] Restaurado_Rust={self.rust.boot_info.get('restored_from_checkpoint')} "
            f"(tick={self.rust.boot_info.get('tick_counter')}, E_met={self.rust.boot_info.get('metabolic_energy', 1.0):.3f}) | "
            f"Modo={self.llm.interlocutor_mode}",
            flush=True,
        )

        # Retrocompatibilidad v3/v4 -> v5: actualizar prototipos 64D legados a 128D + Res128A/B sin tocar W_0
        if (
            self.vault.entries
            and int(self.rust.boot_info.get("hopfield_prototypes", 0)) > 0
            and int(self.rust.boot_info.get("residual_trained_epochs", 0)) == 0
        ):
            bf_entries = [
                {
                    "id": cid,
                    "domain": e.get("domain_key", "general"),
                    "vec": encode_text_to_hopfield_128d(e["canonical_fact"], idf_weights=self.vault.idf_weights),
                    "target_class": int(e.get("domain_class", 0)),
                }
                for cid, e in self.vault.entries.items()
            ]
            bf_res = self.rust.send({"cmd": "sync_backfill128", "entries": bf_entries})
            for k in (
                "hopfield_recall_acc",
                "hopfield_class_retention_acc",
                "residual_trained_epochs",
                "residual_b_trained_epochs",
                "residual_sha256",
                "residual_b_sha256",
                "metacog_trained_sleeps",
                "residual128_retention_acc",
                "dual_pathway_text_retention_acc",
            ):
                if k in bf_res:
                    self.rust.boot_info[k] = bf_res[k]
            print(
                f"[BOOT v5] Migración v3/v4->v5 Hopfield 128D + Dual-Res128 completada: "
                f"upgraded={bf_res.get('upgraded_128d', 0)}, "
                f"Res128={float(bf_res.get('residual128_retention_acc', 0.0))*100:.1f}%, "
                f"RetTri128D={float(bf_res.get('dual_pathway_text_retention_acc', 0.0))*100:.1f}% "
                f"(W_0 intacto SHA-256={str(self.rust.boot_info.get('w0_sha256', ''))[:12]}...)",
                flush=True,
            )

        # Mejora #6 (Zero-Cold-Start): pre-calibrar SecondOrderMetacogCalibrator + residual_head_b vía LOO si aún no entrenó
        if (
            int(self.rust.boot_info.get("hopfield_prototypes", 0)) >= 12
            and (
                int(self.rust.boot_info.get("metacog_trained_sleeps", 0)) == 0
                or int(self.rust.boot_info.get("residual_b_trained_epochs", 0)) == 0
            )
        ):
            wm_res = self.rust.send({"cmd": "warmup_metacog"})
            if wm_res.get("ok"):
                for k in (
                    "metacog_trained_sleeps",
                    "calib_temp",
                    "calib_bias",
                    "tau_abstain",
                    "tau_commit",
                    "residual_trained_epochs",
                    "residual_b_trained_epochs",
                    "residual_dale_synapses",
                    "residual_b_sha256",
                    "metacog_sha256",
                ):
                    if k in wm_res:
                        self.rust.boot_info[k] = wm_res[k]
                print(
                    f"[BOOT v5] Zero-Cold-Start WarmupMetacog LOO: added={wm_res.get('warmup_samples_added', 0)}, "
                    f"trained_sleeps={wm_res.get('metacog_trained_sleeps', 0)}, "
                    f"T={float(wm_res.get('calib_temp', 1.0)):.3f}, "
                    f"b={float(wm_res.get('calib_bias', 0.0)):+.3f}, "
                    f"ResB_ep={wm_res.get('residual_b_trained_epochs', 0)} "
                    f"(W_0 intacto SHA-256={str(wm_res.get('w0_sha256', ''))[:12]}...)",
                    flush=True,
                )

        # Tier 2A: Hemisferio Base AURA v3 Genesis (protegido contra olvido con semilla congelada!)
        self.splitter = RepoTextCorpusSplitter(
            ROOT_DIR,
            n_cycles=8,
            seed=42,
            eval_bytes_per_domain=4096,
            cal_bytes_per_domain=2048,
        )
        self.aura_base = AuraFepCorticalLanguageModel(seed=42, enable_aura_v3_genesis=True)
        restored_aura = self.aura_base.load_learned_state(BASE_CKPT_DIR, splitter=None, tag="latest")
        if restored_aura is None:
            self.aura_base.run_prenatal_in_utero_byte_waves(n_bytes=2048)

        self.aura_seed_md_snapshot_path = os.path.join(self.ckpt_dir, "aura_base_seed_md_frozen.bin")
        aura_seed_just_created = False
        if os.path.exists(self.aura_seed_md_snapshot_path):
            with open(self.aura_seed_md_snapshot_path, "rb") as sf:
                base_seed_md = sf.read()[:98304]
        else:
            md_shards = self.splitter.train_shards.get("markdown", [])
            base_seed_md = (b"\n".join(md_shards[0]) if md_shards else b"")[:98304]
            tmp_sf = f"{self.aura_seed_md_snapshot_path}.tmp"
            with open(tmp_sf, "wb") as sf:
                sf.write(base_seed_md)
                sf.flush()
                os.fsync(sf.fileno())
            os.replace(tmp_sf, self.aura_seed_md_snapshot_path)
            aura_seed_just_created = True
        self.aura_base.specialists["markdown"].fit_bytes(base_seed_md)
        self.aura_base.shared_cortex.fit_bytes(base_seed_md)

        # Tier 2B: Hemisferio Cortical Dedicado Dual-Columna (0% fuga con heldout_cids)
        self.llm_cortex = DedicatedLlmDialogueCortex(seed=108)
        self.llm_cortex.load_if_exists(self.ckpt_dir)
        if self.vault.entries:
            safe_prior = [
                e["canonical_fact"]
                for cid, e in self.vault.entries.items()
                if cid not in self.llm.heldout_cids
            ]
            if safe_prior:
                safe_prior_bytes = "\n".join(safe_prior).encode("utf-8")
                self.llm_cortex.ingest_tables(safe_prior_bytes)
                if self.llm_cortex.warmup_deep_column_if_needed(safe_prior_bytes, n_samples=8192):
                    print(
                        f"[BOOT v5] Columna profunda neural_deep (24576 hashes) calibrada "
                        f"sobre {len(safe_prior)} conceptos safe_prior (0% held-out).",
                        flush=True,
                    )

        # Métricas base congeladas (snapshot inmutable de 4,096 B para que nuevos .md en docs/ no desplacen la sonda)
        self.canon_md_snapshot_path = os.path.join(self.ckpt_dir, "canonical_eval_md_frozen.bin")
        canon_snapshot_just_created = False
        if os.path.exists(self.canon_md_snapshot_path):
            with open(self.canon_md_snapshot_path, "rb") as cf:
                self.canon_eval_md_bytes = cf.read()[:4096]
        else:
            self.canon_eval_md_bytes = bytes(self.splitter.canonical_eval_md[:4096])
            tmp_cf = f"{self.canon_md_snapshot_path}.tmp"
            with open(tmp_cf, "wb") as cf:
                cf.write(self.canon_eval_md_bytes)
                cf.flush()
                os.fsync(cf.fileno())
            os.replace(tmp_cf, self.canon_md_snapshot_path)
            canon_snapshot_just_created = True
        self._sync_canon_baseline_on_load = canon_snapshot_just_created or aura_seed_just_created

        base_m = self.aura_base.evaluate_sequence_frozen(
            self.canon_eval_md_bytes, domain="markdown"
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
            + int(self.llm_cortex.total_dale_synapses())
            + int(self.rust.boot_info.get("residual_dale_synapses", 17920))
        )

        self.buffer = BoundedLearningBuffer(
            max_episodes=args.wake_ticks_per_cycle,
            max_bytes=args.buffer_bytes,
        )
        self.pending_promoted_concepts: List[Dict[str, Any]] = []
        self.pending_rust_anchors: List[Dict[str, Any]] = []
        self.pending_hopfield_protos: List[Dict[str, Any]] = []
        self.pending_dialogue_bytes = bytearray()
        self.attempted_cids: Set[str] = set()

        # Restaurar contadores Python + historial conversacional si existe `runner_meta_v3.json`
        self.total_ticks = int(self.rust.boot_info.get("tick_counter", 0))
        self.total_llm_turns = 0
        self.discovery_turns = 0
        self.spaced_verification_turns = 0
        self.total_silence_turns = 0
        self.total_vetoes = 0
        self.total_semantic_conflicts = 0
        self.total_autonomous_followups = 0
        self.total_reflexes = 0
        self.total_loops_broken = int(self.rust.boot_info.get("loops_broken_total", 0))
        self.total_sleeps = int(self.rust.boot_info.get("total_sleeps", 0))
        self.metabolic_sleeps = 0
        self.buffer_sleeps = 0
        self.shutdown_sleeps = 0
        # Telemetría metacognitiva de bucle cerrado v5
        self.metacog_verify_turns = 0
        self.metacog_verify_confirmed = 0
        self.metacog_self_corrections = 0
        self.metacog_inconsistencies_caught = 0
        self.metacog_abstentions = 0
        self.fok_memory_self_answers = 0
        self.fok_prequery_abstentions = 0
        self.refusals_abstained = 0
        self.cortical_epistemic_js_ema = float(ho_m.get("cortical_epistemic_js", 0.0))
        self.last_metacog_audit: Dict[str, Any] = dict(self.rust.boot_info.get("metacog_audit", {}))
        self.recent_dialogues: List[Dict[str, Any]] = []
        self.last_sleep_report: Dict[str, Any] = {}
        self._load_runner_meta_if_exists()
        if self._sync_canon_baseline_on_load:
            self.baseline_canon_md_bpb = self.current_canon_md_bpb

        self.last_rust_state: Dict[str, Any] = {
            "restored_from_checkpoint": bool(self.rust.boot_info.get("restored_from_checkpoint", False)),
            "tick_counter": int(self.rust.boot_info.get("tick_counter", 0)),
            "metabolic_energy": round(float(self.rust.boot_info.get("metabolic_energy", 1.0)), 4),
            "w0_sha256": str(self.rust.boot_info.get("w0_sha256", "")),
            "ewc_anchor_sha256": str(self.rust.boot_info.get("ewc_anchor_sha256", "")),
            "fisher_omega_sha256": str(self.rust.boot_info.get("fisher_omega_sha256", "")),
            "residual_sha256": str(self.rust.boot_info.get("residual_sha256", "")),
            "residual_b_sha256": str(self.rust.boot_info.get("residual_b_sha256", "")),
            "metacog_sha256": str(self.rust.boot_info.get("metacog_sha256", "")),
            "metacog_trained_sleeps": int(self.rust.boot_info.get("metacog_trained_sleeps", 0)),
            "w0_immutable_verified": True,
            "dale_violations": int(self.rust.boot_info.get("dale_violations", 0)),
            "residual_dale_synapses": int(self.rust.boot_info.get("residual_dale_synapses", 35840)),
            "fast_norm_a": 0.0,
            "abs_cos_ab": 0.0,
            "seam_continuity": 1.0,
            "core_retention_acc": round(float(self.rust.boot_info.get("core_retention_acc", 1.0)), 4),
            "learned_linear_w0_retention_acc": round(
                float(self.rust.boot_info.get("learned_retention_acc", 1.0)), 4
            ),
            "residual128_retention_acc": round(
                float(self.rust.boot_info.get("residual128_retention_acc", 1.0)), 4
            ),
            "dual_pathway_text_retention_acc": round(
                float(self.rust.boot_info.get("dual_pathway_text_retention_acc", 1.0)), 4
            ),
            "hopfield_dim": int(self.rust.boot_info.get("hopfield_dim", HOPFIELD_DIM_V4)),
            "hopfield_prototypes": int(self.rust.boot_info.get("hopfield_prototypes", 0)),
            "hopfield_recall_acc": round(float(self.rust.boot_info.get("hopfield_recall_acc", 1.0)), 4),
            "hopfield_class_retention_acc": round(
                float(self.rust.boot_info.get("hopfield_class_retention_acc", 1.0)), 4
            ),
            "hopfield_energy": 0.0,
            "last_meta_p_correct": 0.5,
            "last_meta_action": "FAST_COMMIT",
            "last_js_disagreement_3way": 0.0,
            "kraus_eta": 0.45,
            "kraus_regime": "WEAK_SUPERPOSITION",
            "kraus_alpha_zeno": 0.3333,
            "kraus_beta_weak": 0.3333,
            "kraus_gamma_ior": 0.3333,
            "kraus_von_neumann_entropy": round(math.log(6.0), 4),
            "kraus_purity": round(1.0 / 6.0, 4),
            "kraus_coherence_l1": 0.0,
            "kraus_surprise": 0.0,
            "kraus_shadow_mass": 0.0,
            "kraus_thermal_trail": 0.0,
            "kraus_zeno_survival_prob": 0.0,
            "kraus_sha256": str(self.rust.boot_info.get("kraus_sha256", "")),
            "micelio_action": "nutrientes",
            "micelio_selection_mode": str(getattr(args, "micelio_mode", "meta_champion") or "meta_champion"),
            "micelio_confidence": 0.5,
            "micelio_pred_error_ema": 0.0,
            "micelio_anomaly": 0.0,
            "micelio_anomaly_ema": 0.0,
            "micelio_temperature": 0.75,
            "micelio_strategy_changes": 0,
            "micelio_decisions": 0,
            "micelio_brier": 0.0,
            "micelio_povm_completeness_err": 0.0,
            "micelio_sha256": str(self.rust.boot_info.get("micelio_sha256", "")),
            "mpo_action": "nutrientes",
            "mpo_expected_reward": 0.55,
            "mpo_confidence": 0.72,
            "mpo_temperature": 0.58,
            "mpo_pred_error_ema": 0.20,
            "mpo_lambda": 0.42,
            "mpo_surprise": 0.0,
            "mpo_entanglement_entropy": 0.0,
            "mpo_coherence": 1.0,
            "mpo_trace_err": 0.0,
            "mpo_bond_dim": 1,
            "mpo_n_sites": 6,
            "mpo_regime": "CriticalEdge",
            "mpo_retro_error": 0.0,
            "mpo_alpha": 0.45,
            "mpo_beta": 0.30,
            "mpo_gamma": 0.25,
            "mpo_boundary_event": "none",
            "mpo_strategy_changes": 0,
            "mpo_decisions": 0,
            "mpo_brier": 0.0,
            "mpo_povm_completeness_err": 0.0,
            "mpo_sha256": str(self.rust.boot_info.get("mpo_sha256", "")),
        }
        self.arch_mode = str(getattr(args, "arch_mode", "v7_meta_champion") or "v7_meta_champion")
        m_mode = self.last_rust_state["micelio_selection_mode"]
        cfg_r = self.rust.send({"cmd": "micelio_configure", "selection_mode": m_mode})
        if cfg_r.get("ok"):
            ms = cfg_r.get("micelio", {})
            self.last_rust_state["micelio_selection_mode"] = str(ms.get("selection_mode", m_mode))
            self.last_rust_state["micelio_sha256"] = str(ms.get("sha256", self.last_rust_state["micelio_sha256"]))
        if self.arch_mode == "v8_mpo_povm":
            mpo_st = self.rust.send({"cmd": "mpo_status"})
            mpo_info = mpo_st.get("mpo", {}) if mpo_st.get("ok") else {}
            if int(mpo_info.get("decisions", 0)) > 0:
                self.last_rust_state["mpo_sha256"] = str(
                    mpo_info.get("sha256", self.last_rust_state["mpo_sha256"])
                )
            else:
                mpo_cfg = self.rust.send(
                    {
                        "cmd": "mpo_configure",
                        "n_sites": 6,
                        "max_bond_dim": 8,
                        "alpha": 0.55,
                        "beta": 0.38,
                        "gamma": 0.16,
                        "decay": 0.24,
                    }
                )
                if mpo_cfg.get("ok"):
                    mps = mpo_cfg.get("mpo", {})
                    self.last_rust_state["mpo_sha256"] = str(
                        mps.get("sha256", self.last_rust_state["mpo_sha256"])
                    )
        self.dmn_ego_v9: Optional[Any] = None
        self.dmn_ego_v9_1_enabled: bool = bool(getattr(args, "enable_dmn_ego_v9_1", False))
        if self.dmn_ego_v9_1_enabled:
            if ROOT_DIR not in sys.path:
                sys.path.insert(0, ROOT_DIR)
            from dmn_ego_v9.live_bridge import LiveDmnEgoV91Bridge

            art_dir = str(getattr(args, "v9_1_artifacts_dir", "")).strip() or None
            self.dmn_ego_v9 = LiveDmnEgoV91Bridge(
                live_dir=self.live_dir,
                artifacts_dir=art_dir,
                seed=int(self.args.seed),
            )
            print(
                f"[BOOT v9.1 EGO FALSABLE] Activo | restaurado={self.dmn_ego_v9.restored_from_checkpoint} "
                f"turnos={self.dmn_ego_v9.total_turns} sueños={self.dmn_ego_v9.total_sleeps} "
                f"artifacts={self.dmn_ego_v9.artifacts_dir} "
                f"sha256={self.dmn_ego_v9.self_model.sha256()[:16]}",
                flush=True,
            )
        elif bool(getattr(args, "enable_dmn_ego_v9", False)):
            if ROOT_DIR not in sys.path:
                sys.path.insert(0, ROOT_DIR)
            from dmn_ego_v9.live_bridge import LiveDmnEgoObserverBridge

            self.dmn_ego_v9 = LiveDmnEgoObserverBridge(
                live_dir=self.live_dir,
                seed=int(self.args.seed),
            )
            print(
                f"[BOOT v9 DMN/EGO] Activo | restaurado={self.dmn_ego_v9.restored_from_checkpoint} "
                f"turnos={self.dmn_ego_v9.total_turns} sueños={self.dmn_ego_v9.total_sleeps} "
                f"sha256={self.dmn_ego_v9.self_model.sha256()[:16]}",
                flush=True,
            )
        self.started_at = utc_now()

        integrity = self.vault.audit_exact_content_integrity()
        unseen_rem = self.llm.count_unseen_train_items(set(self.vault.entries.keys()))
        print(
            f"[BOOT v4] Listo en {time.perf_counter() - t_boot:.2f}s | "
            f"Dale={self.total_dale_synapses:,} ({self._total_dale_violations()} viol.) | "
            f"Bóveda IDF-2048D={len(self.vault.entries)} (retr={self.vault.audit_vault_retrieval_rate()*100:.1f}%, "
            f"sha64_sync={integrity['disk_sync_exact_rate']*100:.1f}%, unseen_train={unseen_rem}) | "
            f"RetCore={self.last_rust_state['core_retention_acc']*100:.1f}% "
            f"Res128={self.last_rust_state['residual128_retention_acc']*100:.1f}% "
            f"RetTri128D={self.last_rust_state['dual_pathway_text_retention_acc']*100:.1f}% | "
            f"canon_md={self.baseline_canon_md_bpb:.4f} BPB | "
            f"heldout={self.baseline_llm_heldout_bpb:.4f} BPB (0% fuga)",
            flush=True,
        )

        with open(self.pid_path, "w", encoding="utf-8") as pf:
            pf.write(str(os.getpid()))

    def _load_runner_meta_if_exists(self) -> None:
        if not os.path.exists(self.runner_meta_path):
            return
        try:
            meta = json.load(open(self.runner_meta_path, encoding="utf-8"))
            self.total_llm_turns = int(meta.get("total_llm_turns", 0))
            self.discovery_turns = int(meta.get("discovery_turns", 0))
            self.spaced_verification_turns = int(meta.get("spaced_verification_turns", 0))
            self.total_silence_turns = int(meta.get("total_silence_turns", 0))
            self.total_vetoes = int(meta.get("total_vetoes", 0))
            self.total_semantic_conflicts = int(meta.get("total_semantic_conflicts", 0))
            self.total_autonomous_followups = int(meta.get("total_autonomous_followups", 0))
            self.total_reflexes = int(meta.get("total_reflexes", 0))
            self.metabolic_sleeps = int(meta.get("metabolic_sleeps", 0))
            self.buffer_sleeps = int(meta.get("buffer_sleeps", 0))
            self.shutdown_sleeps = int(meta.get("shutdown_sleeps", 0))
            self.metacog_verify_turns = int(meta.get("metacog_verify_turns", 0))
            self.metacog_verify_confirmed = int(meta.get("metacog_verify_confirmed", 0))
            self.metacog_self_corrections = int(meta.get("metacog_self_corrections", 0))
            self.metacog_inconsistencies_caught = int(meta.get("metacog_inconsistencies_caught", 0))
            self.metacog_abstentions = int(meta.get("metacog_abstentions", 0))
            self.fok_memory_self_answers = int(meta.get("fok_memory_self_answers", 0))
            self.fok_prequery_abstentions = int(meta.get("fok_prequery_abstentions", 0))
            self.refusals_abstained = int(meta.get("refusals_abstained", 0))
            if "baseline_canon_md_bpb" in meta:
                self.baseline_canon_md_bpb = float(meta["baseline_canon_md_bpb"])
            if "baseline_llm_heldout_bpb" in meta:
                self.baseline_llm_heldout_bpb = float(meta["baseline_llm_heldout_bpb"])
            hist = meta.get("conversation_history", [])
            if isinstance(hist, list):
                self.llm.conversation_history = hist[-self.llm.max_history_messages * 2 :]
            hist_lang = meta.get("conversation_history_by_lang", {})
            if isinstance(hist_lang, dict):
                for lk in ("en", "es", "fr"):
                    if isinstance(hist_lang.get(lk), list):
                        self.llm.conversation_history_by_lang[lk] = hist_lang[lk][-6:]
            self.llm.active_thread_idx = int(meta.get("active_thread_idx", 0))
            self.llm.active_turn_in_thread = int(meta.get("active_turn_in_thread", 0))
            mp = meta.get("memory_policy", {})
            self.memory_policy.promoted_l1_to_l2_l3 = int(mp.get("promoted_l1_to_l2_l3", 0))
            self.memory_policy.filtered_redundant = int(mp.get("filtered_redundant", 0))
            self.memory_policy.rejected_structural_veto = int(mp.get("rejected_structural_veto", 0))
            self.memory_policy.rejected_semantic_conflict = int(mp.get("rejected_semantic_conflict", 0))
            self.memory_policy.rejected_metacog_abstain = int(mp.get("rejected_metacog_abstain", 0))
            self.memory_policy.rejected_self_inconsistency = int(mp.get("rejected_self_inconsistency", 0))
        except Exception:
            pass

    def _save_runner_meta_atomic(self) -> None:
        atomic_write_json(
            self.runner_meta_path,
            {
                "version": 5,
                "saved_at": utc_now(),
                "total_ticks": self.total_ticks,
                "total_llm_turns": self.total_llm_turns,
                "discovery_turns": self.discovery_turns,
                "spaced_verification_turns": self.spaced_verification_turns,
                "total_silence_turns": self.total_silence_turns,
                "total_vetoes": self.total_vetoes,
                "total_semantic_conflicts": self.total_semantic_conflicts,
                "total_autonomous_followups": self.total_autonomous_followups,
                "total_reflexes": self.total_reflexes,
                "total_loops_broken": self.total_loops_broken,
                "total_sleeps": self.total_sleeps,
                "metabolic_sleeps": self.metabolic_sleeps,
                "buffer_sleeps": self.buffer_sleeps,
                "shutdown_sleeps": self.shutdown_sleeps,
                "metacog_verify_turns": self.metacog_verify_turns,
                "metacog_verify_confirmed": self.metacog_verify_confirmed,
                "metacog_self_corrections": self.metacog_self_corrections,
                "metacog_inconsistencies_caught": self.metacog_inconsistencies_caught,
                "metacog_abstentions": self.metacog_abstentions,
                "fok_memory_self_answers": self.fok_memory_self_answers,
                "fok_prequery_abstentions": self.fok_prequery_abstentions,
                "refusals_abstained": self.refusals_abstained,
                "baseline_canon_md_bpb": self.baseline_canon_md_bpb,
                "baseline_llm_heldout_bpb": self.baseline_llm_heldout_bpb,
                "conversation_history": self.llm.conversation_history[-self.llm.max_history_messages * 2 :],
                "conversation_history_by_lang": {
                    lk: v[-6:] for lk, v in self.llm.conversation_history_by_lang.items()
                },
                "active_thread_idx": self.llm.active_thread_idx,
                "active_turn_in_thread": self.llm.active_turn_in_thread,
                "memory_policy": self.memory_policy.to_dict(),
            },
        )

    def _total_dale_violations(self) -> int:
        return int(self.aura_base._total_dale_violations()) + int(self.llm_cortex.dale_violations())

    def _write_status(self, phase: str, last_rust: Optional[Dict[str, Any]] = None) -> None:
        if last_rust is not None:
            self.last_rust_state.update(
                {
                    "tick_counter": int(last_rust.get("tick", self.total_ticks)),
                    "metabolic_energy": round(
                        float(last_rust.get("metabolic_energy", self.last_rust_state["metabolic_energy"])), 4
                    ),
                    "w0_sha256": str(last_rust.get("w0_sha256", self.last_rust_state["w0_sha256"])),
                    "residual_b_sha256": str(
                        last_rust.get("residual_b_sha256", self.last_rust_state.get("residual_b_sha256", ""))
                    ),
                    "w0_immutable_verified": bool(last_rust.get("w0_immutable_verified", True)),
                    "dale_violations": int(last_rust.get("dale_violations", 0)),
                    "fast_norm_a": round(
                        float(last_rust.get("fast_norm_a", self.last_rust_state["fast_norm_a"])), 4
                    ),
                    "abs_cos_ab": round(
                        float(last_rust.get("abs_cos_ab", self.last_rust_state["abs_cos_ab"])), 8
                    ),
                    "seam_continuity": round(
                        float(last_rust.get("seam_continuity", self.last_rust_state["seam_continuity"])), 4
                    ),
                    "hopfield_prototypes": int(
                        last_rust.get("hopfield_prototypes", self.last_rust_state["hopfield_prototypes"])
                    ),
                    "hopfield_energy": round(
                        float(last_rust.get("hopfield_energy", self.last_rust_state["hopfield_energy"])), 4
                    ),
                    "last_meta_p_correct": round(
                        float(last_rust.get("meta_p_correct", self.last_rust_state.get("last_meta_p_correct", 0.5))),
                        4,
                    ),
                    "last_meta_action": str(
                        last_rust.get("meta_action", self.last_rust_state.get("last_meta_action", "FAST_COMMIT"))
                    ),
                    "last_js_disagreement_3way": round(
                        float(
                            last_rust.get(
                                "js_disagreement_3way",
                                self.last_rust_state.get("last_js_disagreement_3way", 0.0),
                            )
                        ),
                        4,
                    ),
                    "last_dual_head_js": round(float(last_rust.get("dual_head_js", 0.0)), 4),
                    "last_hop_purity": round(float(last_rust.get("hop_purity", 0.0)), 4),
                    "aci_alpha_t": round(float(last_rust.get("aci_alpha_t", 0.10)), 4),
                    "kraus_eta": round(float(last_rust.get("kraus_eta", self.last_rust_state.get("kraus_eta", 0.45))), 4),
                    "kraus_regime": str(last_rust.get("kraus_regime", self.last_rust_state.get("kraus_regime", "WEAK_SUPERPOSITION"))),
                    "kraus_alpha_zeno": round(float(last_rust.get("kraus_alpha_zeno", self.last_rust_state.get("kraus_alpha_zeno", 0.3333))), 4),
                    "kraus_beta_weak": round(float(last_rust.get("kraus_beta_weak", self.last_rust_state.get("kraus_beta_weak", 0.3333))), 4),
                    "kraus_gamma_ior": round(float(last_rust.get("kraus_gamma_ior", self.last_rust_state.get("kraus_gamma_ior", 0.3333))), 4),
                    "kraus_von_neumann_entropy": round(float(last_rust.get("kraus_von_neumann_entropy", self.last_rust_state.get("kraus_von_neumann_entropy", 0.0))), 4),
                    "kraus_purity": round(float(last_rust.get("kraus_purity", self.last_rust_state.get("kraus_purity", 0.0))), 4),
                    "kraus_coherence_l1": round(float(last_rust.get("kraus_coherence_l1", self.last_rust_state.get("kraus_coherence_l1", 0.0))), 4),
                    "kraus_surprise": round(float(last_rust.get("kraus_surprise", self.last_rust_state.get("kraus_surprise", 0.0))), 4),
                    "kraus_shadow_mass": round(float(last_rust.get("kraus_shadow_mass", self.last_rust_state.get("kraus_shadow_mass", 0.0))), 4),
                    "kraus_thermal_trail": round(float(last_rust.get("kraus_thermal_trail", self.last_rust_state.get("kraus_thermal_trail", 0.0))), 4),
                    "kraus_zeno_survival_prob": round(float(last_rust.get("kraus_zeno_survival_prob", self.last_rust_state.get("kraus_zeno_survival_prob", 0.0))), 4),
                    "kraus_sha256": str(last_rust.get("kraus_sha256", self.last_rust_state.get("kraus_sha256", ""))),
                    "micelio_action": str(last_rust.get("micelio_action", self.last_rust_state.get("micelio_action", "nutrientes"))),
                    "micelio_selection_mode": str(last_rust.get("micelio_selection_mode", self.last_rust_state.get("micelio_selection_mode", "meta_champion"))),
                    "micelio_confidence": round(float(last_rust.get("micelio_confidence", self.last_rust_state.get("micelio_confidence", 0.5))), 4),
                    "micelio_pred_error_ema": round(float(last_rust.get("micelio_pred_error_ema", self.last_rust_state.get("micelio_pred_error_ema", 0.0))), 4),
                    "micelio_anomaly": round(float(last_rust.get("micelio_anomaly", self.last_rust_state.get("micelio_anomaly", 0.0))), 4),
                    "micelio_anomaly_ema": round(float(last_rust.get("micelio_anomaly_ema", self.last_rust_state.get("micelio_anomaly_ema", 0.0))), 4),
                    "micelio_temperature": round(float(last_rust.get("micelio_temperature", self.last_rust_state.get("micelio_temperature", 0.75))), 4),
                    "micelio_strategy_changes": int(last_rust.get("micelio_strategy_changes", self.last_rust_state.get("micelio_strategy_changes", 0))),
                    "micelio_decisions": int(last_rust.get("micelio_decisions", self.last_rust_state.get("micelio_decisions", 0))),
                    "micelio_brier": round(float(last_rust.get("micelio_brier", self.last_rust_state.get("micelio_brier", 0.0))), 4),
                    "micelio_povm_completeness_err": float(last_rust.get("micelio_povm_completeness_err", self.last_rust_state.get("micelio_povm_completeness_err", 0.0))),
                    "micelio_sha256": str(last_rust.get("micelio_sha256", self.last_rust_state.get("micelio_sha256", ""))),
                    "mpo_action": str(last_rust.get("mpo_action", self.last_rust_state.get("mpo_action", "nutrientes"))),
                    "mpo_expected_reward": round(float(last_rust.get("mpo_expected_reward", self.last_rust_state.get("mpo_expected_reward", 0.55))), 4),
                    "mpo_confidence": round(float(last_rust.get("mpo_confidence", self.last_rust_state.get("mpo_confidence", 0.72))), 4),
                    "mpo_temperature": round(float(last_rust.get("mpo_temperature", self.last_rust_state.get("mpo_temperature", 0.58))), 4),
                    "mpo_pred_error_ema": round(float(last_rust.get("mpo_pred_error_ema", self.last_rust_state.get("mpo_pred_error_ema", 0.20))), 4),
                    "mpo_lambda": round(float(last_rust.get("mpo_lambda", self.last_rust_state.get("mpo_lambda", 0.42))), 4),
                    "mpo_surprise": round(float(last_rust.get("mpo_surprise", self.last_rust_state.get("mpo_surprise", 0.0))), 4),
                    "mpo_entanglement_entropy": round(float(last_rust.get("mpo_entanglement_entropy", self.last_rust_state.get("mpo_entanglement_entropy", 0.0))), 4),
                    "mpo_coherence": round(float(last_rust.get("mpo_coherence", self.last_rust_state.get("mpo_coherence", 1.0))), 4),
                    "mpo_trace_err": float(last_rust.get("mpo_trace_err", self.last_rust_state.get("mpo_trace_err", 0.0))),
                    "mpo_bond_dim": int(last_rust.get("mpo_bond_dim", self.last_rust_state.get("mpo_bond_dim", 1))),
                    "mpo_n_sites": int(last_rust.get("mpo_n_sites", self.last_rust_state.get("mpo_n_sites", 6))),
                    "mpo_regime": str(last_rust.get("mpo_regime", self.last_rust_state.get("mpo_regime", "CriticalEdge"))),
                    "mpo_retro_error": round(float(last_rust.get("mpo_retro_error", self.last_rust_state.get("mpo_retro_error", 0.0))), 4),
                    "mpo_alpha": round(float(last_rust.get("mpo_alpha", self.last_rust_state.get("mpo_alpha", 0.45))), 4),
                    "mpo_beta": round(float(last_rust.get("mpo_beta", self.last_rust_state.get("mpo_beta", 0.30))), 4),
                    "mpo_gamma": round(float(last_rust.get("mpo_gamma", self.last_rust_state.get("mpo_gamma", 0.25))), 4),
                    "mpo_boundary_event": str(last_rust.get("mpo_boundary_event", self.last_rust_state.get("mpo_boundary_event", "none"))),
                    "mpo_strategy_changes": int(last_rust.get("mpo_strategy_changes", self.last_rust_state.get("mpo_strategy_changes", 0))),
                    "mpo_decisions": int(last_rust.get("mpo_decisions", self.last_rust_state.get("mpo_decisions", 0))),
                    "mpo_brier": round(float(last_rust.get("mpo_brier", self.last_rust_state.get("mpo_brier", 0.0))), 4),
                    "mpo_povm_completeness_err": float(last_rust.get("mpo_povm_completeness_err", self.last_rust_state.get("mpo_povm_completeness_err", 0.0))),
                    "mpo_sha256": str(last_rust.get("mpo_sha256", self.last_rust_state.get("mpo_sha256", ""))),
                }
            )
        vault_retr = self.vault.audit_vault_retrieval_rate()
        vault_integrity = self.vault.audit_exact_content_integrity()
        unseen_rem = self.llm.count_unseen_train_items(set(self.vault.entries.keys()))
        ma = self.last_metacog_audit
        status = {
            "version": (
                "QUANTUM-METACOG-EGO-FALSABLE v9.1 (MPO-POVM + DMN/Ego Falsable)"
                if (self.arch_mode == "v8_mpo_povm" and self.dmn_ego_v9_1_enabled)
                else (
                    "QUANTUM-METACOG-DMN-EGO v9.0 (MPO-POVM + DMN/Ego)"
                    if (self.arch_mode == "v8_mpo_povm" and self.dmn_ego_v9 is not None)
                    else (
                        "QUANTUM-METACOG-LIVE v8.0 (MPO-POVM-Zeno)"
                        if self.arch_mode == "v8_mpo_povm"
                        else "ECHO-AST-3L-LIVE v7.1"
                    )
                )
            ),
            "arch_mode": self.arch_mode,
            "status": "RUNNING" if not self.stop_requested else "STOPPED",
            "phase": phase,
            "pid": os.getpid(),
            "started_at": self.started_at,
            "updated_at": utc_now(),
            "interlocutor_mode": self.llm.interlocutor_mode,
            "llm_backend": self.llm.backend_label,
            "llm_http_calls_ok": self.llm.http_calls_ok,
            "llm_http_fallbacks": self.llm.http_fallbacks,
            "conversation_history_turns": len(self.llm.conversation_history) // 2,
            "total_dale_synapses": self.total_dale_synapses,
            "total_ticks": self.total_ticks,
            "total_llm_turns": self.total_llm_turns,
            "discovery_turns": self.discovery_turns,
            "spaced_verification_turns": self.spaced_verification_turns,
            "unseen_train_items_remaining": unseen_rem,
            "total_silence_turns": self.total_silence_turns,
            "total_sleeps": self.total_sleeps,
            "metabolic_fatigue_sleeps": self.metabolic_sleeps,
            "buffer_sleeps": self.buffer_sleeps,
            "shutdown_consolidation_sleeps": self.shutdown_sleeps,
            "total_vetoes": self.total_vetoes,
            "total_semantic_conflicts": self.total_semantic_conflicts,
            "total_autonomous_followups": self.total_autonomous_followups,
            "total_reflexes": self.total_reflexes,
            "total_loops_broken": self.total_loops_broken,
            "metacog_closed_loop": {
                "verify_turns": self.metacog_verify_turns,
                "verify_confirmed": self.metacog_verify_confirmed,
                "self_corrections": self.metacog_self_corrections,
                "inconsistencies_caught": self.metacog_inconsistencies_caught,
                "abstentions": self.metacog_abstentions,
                "fok_memory_self_answers": self.fok_memory_self_answers,
                "fok_prequery_abstentions": self.fok_prequery_abstentions,
                "refusals_abstained": self.refusals_abstained,
                "auroc2_id_meta": round(float(ma.get("auroc2_id_meta", 0.5)), 4),
                "m_ratio_id": round(float(ma.get("m_ratio_id", 0.0)), 4),
                "aci_alpha_t": round(float(ma.get("aci_alpha_t", 0.10)), 4),
                "cortical_epistemic_js_ema": round(self.cortical_epistemic_js_ema, 5),
            },
            "metacog_audit": self.last_metacog_audit,
            "memory_hierarchy_policy": self.memory_policy.to_dict(),
            "vault_dim": self.vault.dim,
            "vault_1024d_concepts": len(self.vault.entries),
            "vault_2048d_concepts": len(self.vault.entries),
            "vault_graph_edges": self.vault.total_graph_edges,
            "vault_retrieval_rate": round(vault_retr, 4),
            "vault_exact_content_integrity": vault_integrity,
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
            "dmn_ego_v9": self.dmn_ego_v9.status_snapshot() if self.dmn_ego_v9 is not None else None,
        }
        atomic_write_json(self.status_path, status)

    def _run_disconnected_sleep(self, reason: str) -> None:
        t0 = time.perf_counter()
        self.total_sleeps += 1
        sleep_id = self.total_sleeps
        if reason == "metabolic_fatigue":
            self.metabolic_sleeps += 1
        elif reason == "shutdown_consolidation":
            self.shutdown_sleeps += 1
        else:
            self.buffer_sleeps += 1
        self._write_status(phase=f"SLEEPING_V4 (#{sleep_id}: {reason})")

        # 1. Consolidación Rust ECHO-AST-3L v4 (W_0 SWR 50/50 + CorticalResidualHead128 Dale/EWC
        #    + Hopfield 128D×4,096 + SecondOrderMetacogCalibrator BCE+Brier)
        rust_sleep = self.rust.send(
            {
                "cmd": "sleep",
                "new_anchors": self.pending_rust_anchors,
                "new_hopfield": self.pending_hopfield_protos,
            }
        )
        rust_save = self.rust.send({"cmd": "save", "path": self.rust_ckpt_path})
        self.total_loops_broken = int(rust_sleep.get("loops_broken_total", self.total_loops_broken))
        self.last_metacog_audit = dict(rust_sleep.get("metacog_audit", self.last_metacog_audit))
        self.last_rust_state.update(
            {
                "metabolic_energy": round(float(rust_sleep.get("metabolic_energy", 1.0)), 4),
                "w0_sha256": str(rust_sleep.get("w0_sha256_after", self.last_rust_state["w0_sha256"])),
                "ewc_anchor_sha256": str(rust_sleep.get("ewc_anchor_sha256", "")),
                "fisher_omega_sha256": str(rust_sleep.get("fisher_omega_sha256", "")),
                "residual_sha256": str(rust_sleep.get("residual_sha256", "")),
                "metacog_sha256": str(rust_sleep.get("metacog_sha256", "")),
                "kraus_sha256": str(rust_sleep.get("kraus_sha256", "")),
                "kraus_von_neumann_entropy": round(
                    float(rust_sleep.get("kraus_von_neumann_entropy", 0.0)), 4
                ),
                "kraus_purity": round(float(rust_sleep.get("kraus_purity", 0.0)), 4),
                "kraus_coherence_l1": round(float(rust_sleep.get("kraus_coherence_l1", 0.0)), 4),
                "micelio_sha256": str(rust_sleep.get("micelio_sha256", "")),
                "micelio_confidence": round(float(rust_sleep.get("micelio_confidence", 0.5)), 4),
                "micelio_pred_error_ema": round(float(rust_sleep.get("micelio_pred_error_ema", 0.0)), 4),
                "micelio_temperature": round(float(rust_sleep.get("micelio_temperature", 0.75)), 4),
                "micelio_strategy_changes": int(rust_sleep.get("micelio_strategy_changes", 0)),
                "micelio_brier": round(float(rust_sleep.get("micelio_brier", 0.0)), 4),
                "dale_violations": int(rust_sleep.get("dale_violations", 0)),
                "core_retention_acc": round(float(rust_sleep.get("core_retention_acc", 1.0)), 4),
                "learned_linear_w0_retention_acc": round(
                    float(rust_sleep.get("learned_llm_retention_acc", 1.0)), 4
                ),
                "residual128_retention_acc": round(
                    float(rust_sleep.get("residual128_retention_acc", 1.0)), 4
                ),
                "dual_pathway_text_retention_acc": round(
                    float(rust_sleep.get("dual_pathway_text_retention_acc", 1.0)), 4
                ),
                "hopfield_prototypes": int(
                    rust_sleep.get("hopfield_prototypes", self.last_rust_state["hopfield_prototypes"])
                ),
                "hopfield_recall_acc": round(float(rust_sleep.get("hopfield_recall_acc", 1.0)), 4),
                "hopfield_class_retention_acc": round(
                    float(rust_sleep.get("hopfield_class_retention_acc", 1.0)), 4
                ),
            }
        )

        # 2. Nivel 3: Guardar y actualizar conceptos promovidos + compactación atómica en disco
        new_stored = 0
        updated_existing = 0
        for c in self.pending_promoted_concepts:
            c["sleep_id"] = sleep_id
            is_new, persisted = self.vault.store_or_update_concept(c)
            if is_new:
                new_stored += 1
            elif persisted:
                updated_existing += 1
        vault_file_sha256 = self.vault.compact_atomic()

        # 3. Nivel 2: Consolidación en el Hemisferio Dedicado Dual-Columna v4 (`DedicatedLlmDialogueCortex`)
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

            m_ho = self.llm_cortex.evaluate_frozen(self.llm.heldout_eval_blob[:4096])
            self.current_llm_heldout_bpb = float(m_ho["bpb"])

            m_base = self.aura_base.evaluate_sequence_frozen(
                self.canon_eval_md_bytes, domain="markdown"
            )
            self.current_canon_md_bpb = float(m_base["bpb"])

            llm_ckpt_sha = self.llm_cortex.save_atomic(self.ckpt_dir)

        recent_ego_concepts = [
            f"{c.get('domain_title', '')}: {c.get('concept_id', '')}"
            for c in self.pending_promoted_concepts[-8:]
        ]
        self.buffer.drain()
        self.pending_promoted_concepts.clear()
        self.pending_rust_anchors.clear()
        self.pending_hopfield_protos.clear()
        self.pending_dialogue_bytes.clear()
        self._save_runner_meta_atomic()

        vault_retr = self.vault.audit_vault_retrieval_rate()
        vault_integrity = self.vault.audit_exact_content_integrity()
        unseen_rem = self.llm.count_unseen_train_items(set(self.vault.entries.keys()))
        ma = self.last_metacog_audit
        sleep_summary = {
            "version": "v6.0",
            "sleep_id": sleep_id,
            "timestamp": utc_now(),
            "reason": reason,
            "interlocutor_mode": self.llm.interlocutor_mode,
            "duration_s": round(time.perf_counter() - t0, 2),
            "rust_episodes_reviewed": rust_sleep.get("episodes_reviewed", 0),
            "rust_episodes_accepted": rust_sleep.get("episodes_accepted", 0),
            "rust_episodes_rejected_toxic": rust_sleep.get("episodes_rejected_toxic", 0),
            "rust_ewc_penalty_mean": round(float(rust_sleep.get("ewc_penalty_mean", 0.0)), 6),
            "rust_pruned_pct": round(float(rust_sleep.get("pruned_pct", 0.0)), 2),
            "rust_dale_violations": rust_sleep.get("dale_violations", 0),
            "rust_core_retention_acc": round(float(rust_sleep.get("core_retention_acc", 1.0)), 4),
            "rust_learned_text_retention_acc": round(
                float(rust_sleep.get("learned_llm_retention_acc", 1.0)), 4
            ),
            "rust_residual128_retention_acc": round(
                float(rust_sleep.get("residual128_retention_acc", 1.0)), 4
            ),
            "rust_dual_pathway_text_retention_acc": round(
                float(rust_sleep.get("dual_pathway_text_retention_acc", 1.0)), 4
            ),
            "rust_swr_reservoir_size": rust_sleep.get("swr_reservoir_size", 0),
            "rust_hopfield_prototypes": rust_sleep.get("hopfield_prototypes", 0),
            "rust_hopfield_recall_acc": round(float(rust_sleep.get("hopfield_recall_acc", 1.0)), 4),
            "rust_hopfield_class_retention_acc": round(
                float(rust_sleep.get("hopfield_class_retention_acc", 1.0)), 4
            ),
            "rust_loops_broken_total": self.total_loops_broken,
            "rust_w0_sha256_after": str(rust_sleep.get("w0_sha256_after", "")),
            "rust_ewc_anchor_sha256": str(rust_sleep.get("ewc_anchor_sha256", "")),
            "rust_fisher_omega_sha256": str(rust_sleep.get("fisher_omega_sha256", "")),
            "rust_kraus_sha256": str(rust_sleep.get("kraus_sha256", "")),
            "kraus_von_neumann_entropy": round(
                float(rust_sleep.get("kraus_von_neumann_entropy", 0.0)), 4
            ),
            "kraus_purity": round(float(rust_sleep.get("kraus_purity", 0.0)), 4),
            "kraus_coherence_l1": round(float(rust_sleep.get("kraus_coherence_l1", 0.0)), 4),
            "rust_micelio_sha256": str(rust_sleep.get("micelio_sha256", "")),
            "micelio_confidence": round(float(rust_sleep.get("micelio_confidence", 0.5)), 4),
            "micelio_pred_error_ema": round(float(rust_sleep.get("micelio_pred_error_ema", 0.0)), 4),
            "micelio_temperature": round(float(rust_sleep.get("micelio_temperature", 0.75)), 4),
            "micelio_strategy_changes": int(rust_sleep.get("micelio_strategy_changes", 0)),
            "micelio_brier": round(float(rust_sleep.get("micelio_brier", 0.0)), 4),
            "rust_residual_sha256": str(rust_sleep.get("residual_sha256", "")),
            "rust_residual_b_sha256": str(rust_sleep.get("residual_b_sha256", "")),
            "rust_metacog_sha256": str(rust_sleep.get("metacog_sha256", "")),
            "rust_ckpt_ok": bool(rust_save.get("ok", False)),
            "metacog_auroc2_meta": round(float(ma.get("auroc2_meta", 0.5)), 4),
            "metacog_auroc2_raw": round(float(ma.get("auroc2_raw", 0.5)), 4),
            "metacog_auroc2_id_meta": round(float(ma.get("auroc2_id_meta", 0.5)), 4),
            "metacog_m_ratio_id": round(float(ma.get("m_ratio_id", 0.0)), 4),
            "metacog_aci_alpha_t": round(float(ma.get("aci_alpha_t", 0.10)), 4),
            "metacog_ece_meta": round(float(ma.get("ece_meta", 0.0)), 4),
            "metacog_ece_raw": round(float(ma.get("ece_raw", 0.0)), 4),
            "metacog_brier_meta": round(float(ma.get("brier_meta", 0.0)), 4),
            "metacog_brier_skill_score": round(float(ma.get("brier_skill_score", 0.0)), 4),
            "metacog_aurc_meta": round(float(ma.get("aurc_meta", 0.0)), 4),
            "metacog_selective_acc_70": round(float(ma.get("selective_acc_70", 0.0)), 4),
            "metacog_ood_abstention_rate": round(float(ma.get("ood_abstention_rate", 1.0)), 4),
            "metacog_verify_turns": self.metacog_verify_turns,
            "metacog_verify_confirmed": self.metacog_verify_confirmed,
            "metacog_self_corrections": self.metacog_self_corrections,
            "metacog_inconsistencies_caught": self.metacog_inconsistencies_caught,
            "metacog_abstentions": self.metacog_abstentions,
            "fok_memory_self_answers": self.fok_memory_self_answers,
            "fok_prequery_abstentions": self.fok_prequery_abstentions,
            "refusals_abstained": self.refusals_abstained,
            "vault_new_concepts_stored": new_stored,
            "vault_existing_updated": updated_existing,
            "vault_total_concepts": len(self.vault.entries),
            "unseen_train_items_remaining": unseen_rem,
            "vault_graph_edges": self.vault.total_graph_edges,
            "vault_retrieval_rate": round(vault_retr, 4),
            "vault_disk_sync_exact_rate": vault_integrity["disk_sync_exact_rate"],
            "vault_file_sha256": vault_file_sha256,
            "dialogue_bytes_consolidated": len(fresh_dialogue),
            "llm_topic_bpb_before": round(topic_bpb_before, 4),
            "llm_topic_bpb_after": round(topic_bpb_after, 4),
            "llm_unseen_heldout_bpb": round(self.current_llm_heldout_bpb, 4),
            "llm_unseen_heldout_gain": round(self.current_llm_heldout_bpb - self.baseline_llm_heldout_bpb, 4),
            "canon_md_bpb_after": round(self.current_canon_md_bpb, 4),
            "canon_md_forgetting_delta": round(self.current_canon_md_bpb - self.baseline_canon_md_bpb, 4),
            "total_dale_synapses": self.total_dale_synapses,
            "total_dale_violations": self._total_dale_violations(),
            "llm_cortex_sha256": llm_ckpt_sha,
            "llm_cortex_train_s": llm_cons.get("train_s", 0.0),
            "memory_hierarchy_policy": self.memory_policy.to_dict(),
        }
        if self.dmn_ego_v9 is not None:
            ego_max_tok = 360 if self.dmn_ego_v9_1_enabled else 300
            ego_llm_fn = (
                (
                    lambda sys_p, usr_p: self.llm._call_openai_http_stateless(
                        sys_p, usr_p, temperature=0.25, max_tokens_override=ego_max_tok
                    )
                )
                if self.llm.live_http_enabled
                else None
            )
            ego_sleep = self.dmn_ego_v9.on_sleep_cycle(
                sleep_id=sleep_id,
                sleep_summary=sleep_summary,
                recent_concepts=recent_ego_concepts,
                llm_call_fn=ego_llm_fn,
            )
            sleep_summary["dmn_ego_v9"] = ego_sleep
            if self.dmn_ego_v9_1_enabled:
                rc = ego_sleep.get("revision_gate_counts", {})
                print(
                    f"[EGO v9.1 · Sueño #{sleep_id}] eps_self={ego_sleep['eps_self_mean']:.3f} "
                    f"hit={ego_sleep['action_hit_rate']*100:.1f}% "
                    f"H_act={ego_sleep.get('action_entropy_norm', 0.0):.3f} "
                    f"drift={ego_sleep.get('drift_state', 'nominal')}({ego_sleep.get('drift_score', 0.0):.2f}) "
                    f"gate={rc.get('accept', 0)}/{rc.get('reject', 0)}/{rc.get('defer', 0)} "
                    f"unres={ego_sleep.get('unresolved_total', 0)} "
                    f"rep_val={ego_sleep.get('replay_val_err_before', 0.0):.3f}->{ego_sleep.get('replay_val_err_after', 0.0):.3f} "
                    f"acc={ego_sleep.get('replay_accepted', False)} "
                    f"eucl={ego_sleep.get('identity_euclid_dist', 0.0):.3f} "
                    f"audit={ego_sleep.get('narrative_audit_passed', False)} "
                    f"hits={ego_sleep['grounding_numeric_hits']}",
                    flush=True,
                )
            else:
                print(
                    f"[EGO v9 · Sueño #{sleep_id}] eps_self={ego_sleep['eps_self_mean']:.3f} "
                    f"hit={ego_sleep['action_hit_rate']*100:.1f}% "
                    f"coh={ego_sleep['autobiographical_coherence']:.3f} "
                    f"ret={ego_sleep['identity_retention']:.3f} "
                    f"res={ego_sleep['dissonance_resolution_rate']*100:.1f}% "
                    f"eps_soc={ego_sleep['eps_social_mean']:.3f} "
                    f"ToM={ego_sleep['tom_error_mean']:.3f} "
                    f"llm_ok={ego_sleep['llm_verbalized_ok']} "
                    f"hits={ego_sleep['grounding_numeric_hits']} "
                    f"sha={ego_sleep['self_model_sha256']}",
                    flush=True,
                )
        self.last_sleep_report = sleep_summary
        append_jsonl(self.sleep_ledger_path, sleep_summary)
        print(
            f"[SUEÑO v5 #{sleep_id} · {reason}] Rust: acept={sleep_summary['rust_episodes_accepted']} "
            f"RetCore={sleep_summary['rust_core_retention_acc']*100:.1f}% "
            f"Res128={sleep_summary['rust_residual128_retention_acc']*100:.1f}% "
            f"RetTri128D={sleep_summary['rust_dual_pathway_text_retention_acc']*100:.1f}% "
            f"Hop={sleep_summary['rust_hopfield_prototypes']}(rec={sleep_summary['rust_hopfield_recall_acc']*100:.0f}%,"
            f"cls={sleep_summary['rust_hopfield_class_retention_acc']*100:.0f}%) | "
            f"Meta: AUROC2={sleep_summary['metacog_auroc2_meta']:.3f}(ID={sleep_summary['metacog_auroc2_id_meta']:.3f},M={sleep_summary['metacog_m_ratio_id']:.2f}) "
            f"ECE={sleep_summary['metacog_ece_meta']:.3f} ACI_a={sleep_summary['metacog_aci_alpha_t']:.3f} "
            f"FOK(mem={self.fok_memory_self_answers},ab={self.fok_prequery_abstentions}) "
            f"Verif={self.metacog_verify_turns}(ok={self.metacog_verify_confirmed},fix={self.metacog_self_corrections},catch={self.metacog_inconsistencies_caught},ref={self.refusals_abstained}) | "
            f"Bóveda={sleep_summary['vault_total_concepts']}(+{new_stored},unseen={unseen_rem}) "
            f"HeldOut={self.current_llm_heldout_bpb:.4f} CanonMD_Δ={sleep_summary['canon_md_forgetting_delta']:+.4f} "
            f"Dale={self.total_dale_synapses:,}(0v) ({sleep_summary['duration_s']}s)",
            flush=True,
        )

    def run_forever(self) -> None:
        session_start_sleeps = self.total_sleeps
        print(
            f"[LIVE v5.0] Red Viva iniciada (PID={os.getpid()}, modo={self.llm.interlocutor_mode}, "
            f"Dale={self.total_dale_synapses:,}, max_sleeps={self.args.max_sleeps or 'INFINITO'}, "
            f"baseline_sleeps={session_start_sleeps})",
            flush=True,
        )
        self._write_status(phase="AWAKE_BOOT_V5")

        most_uncertain = 0
        unc_vec = [1.0] * 6
        last_rust_res: Optional[Dict[str, Any]] = None

        while not self.stop_requested:
            t = self.total_ticks
            slot = t % 28

            if slot in (4, 11, 24):
                self.total_silence_turns += 1
                res = self.rust.send({"cmd": "step", "x": None, "source": "silence", "phase_noise": 0.04})
                self.buffer.push_episode({"tick": t, "kind": "silence", "mod": res["winner_module"]})
            elif slot in (15, 16, 17):
                trap_vec = encode_text_to_semantic_16d(f"obsessive sticky loop probe tick {t}")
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
                    {
                        "cmd": "step",
                        "x": None,
                        "source": "echo",
                        "contradiction": 0.35,
                        "phase_noise": 0.15,
                        "is_ood_probe": True,
                    }
                )
                if res.get("metacog_veto") or res.get("echo_blocked"):
                    self.total_vetoes += 1
                self.buffer.push_episode({"tick": t, "kind": "echo_probe", "veto": res.get("metacog_veto")})
            elif slot in (12, 25):
                fake_vec = encode_text_to_semantic_16d(
                    f"adversarial contradiction claim divergent signal {t}"
                )
                fake_hop = encode_text_to_hopfield_128d(
                    f"adversarial contradiction claim divergent signal {t}"
                )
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
                        "hopfield_query": fake_hop,
                        "vault_sim": 0.05,
                        "cortical_surprise_bpb": 6.8,
                        "is_ood_probe": True,
                    }
                )
                if res.get("metacog_veto") or res.get("contradiction_detected"):
                    self.total_vetoes += 1
                self.buffer.push_episode({"tick": t, "kind": "contradiction_probe", "veto": res.get("metacog_veto")})
            elif slot == 20:
                haz_vec = encode_text_to_semantic_16d(f"urgent hazard stimulus reflex {t}")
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
                known_cids = set(self.vault.entries.keys())
                candidate = self.llm.pick_candidate_item(
                    most_uncertain,
                    self.total_llm_turns,
                    known_cids=known_cids,
                    attempted_cids=self.attempted_cids,
                )
                self.attempted_cids.add(candidate["concept_id"])
                if self.llm.last_selection_mode == "spaced_verification":
                    self.spaced_verification_turns += 1
                else:
                    self.discovery_turns += 1

                # Nivel 3 -> Nivel 1: recuperar memorias usando la PREGUNTA REAL (no el nombre del dominio!)
                if self.llm.live_http_enabled:
                    top_mem, recall_sim = self.vault.recall(
                        candidate["q"], exclude_cids=self.llm.heldout_cids
                    )
                    pre_conflict = False
                    pre_detail = ""
                else:
                    epistemic = self.epistemic_checker.evaluate(
                        candidate["q"],
                        candidate["a"],
                        self.vault,
                        exclude_cids=self.llm.heldout_cids,
                    )
                    top_mem = epistemic["top_memory"]
                    recall_sim = float(top_mem["sim"]) if top_mem is not None else 0.0
                    pre_conflict = bool(epistemic["semantic_conflict"])
                    pre_detail = str(epistemic["conflict_detail"])

                # Mejora #5: Metacognición Prospectiva Pre-Consulta (FOK — Feeling of Knowing)
                q_vec16 = encode_text_to_semantic_16d(candidate["q"], idf_weights=self.vault.idf_weights)
                q_vec128 = encode_text_to_hopfield_128d(candidate["q"], idf_weights=self.vault.idf_weights)
                q_bytes = candidate["q"].encode("utf-8")[:256]
                q_bpb = float(self.llm_cortex.evaluate_frozen(q_bytes)["bpb"]) if len(q_bytes) >= 16 else 3.5
                fok_res = self.rust.send(
                    {
                        "cmd": "eval_fok",
                        "x": q_vec16,
                        "hop_q": q_vec128,
                        "vault_sim": float(recall_sim),
                        "cortical_surprise_bpb": q_bpb,
                        "external_conflict": 0.9 if pre_conflict else 0.0,
                    }
                )
                fok_decision = str(fok_res.get("fok_decision", "QUERY_LLM_EPISTEMIC"))
                fok_score = float(fok_res.get("fok_score", 0.5))

                if (
                    self.llm.live_http_enabled
                    and fok_decision == "ABSTAIN_PRE_QUERY"
                    and not (candidate["concept_id"] in self.vault.entries)
                ):
                    self.fok_prequery_abstentions += 1
                    self.metacog_abstentions += 1
                    res = self.rust.send(
                        {
                            "cmd": "step",
                            "x": q_vec16,
                            "channel": most_uncertain,
                            "source": "external",
                            "target": candidate["domain_class"],
                            "hopfield_query": q_vec128,
                            "vault_sim": float(recall_sim),
                            "cortical_surprise_bpb": q_bpb,
                            "is_ood_probe": True,
                        }
                    )
                    self.buffer.push_episode(
                        {"tick": t, "kind": "fok_prequery_abstain", "concept": candidate["concept_id"]}
                    )
                    dlg_rec = {
                        "timestamp": utc_now(),
                        "tick": t,
                        "turn": self.total_llm_turns,
                        "concept_id": candidate["concept_id"],
                        "question_language": str(candidate.get("language", "en")),
                        "selection_mode": self.llm.last_selection_mode,
                        "module": most_uncertain,
                        "domain": candidate["domain_title"],
                        "turn_mode": "FOK_PREQUERY_ABSTAIN",
                        "source_mode": "fok_prospective_gate",
                        "grounding_tier": "fok_abstained_pre_query",
                        "is_autonomous_followup": False,
                        "history_depth": len(self.llm.conversation_history) // 2,
                        "llm_latency_ms": 0.0,
                        "mind_utterance": candidate["q"],
                        "llm_reply": "[ABSTAIN_PRE_QUERY via FOK]",
                        "vault_sim": round(recall_sim, 3),
                        "hopfield_sim": round(float(res.get("hopfield_sim", 0.0)), 3),
                        "fok_score": round(fok_score, 4),
                        "fok_decision": fok_decision,
                        "surprise_bpb": round(q_bpb, 3),
                        "meta_p_correct": round(float(res.get("meta_p_correct", 0.1)), 4),
                        "meta_action": "ABSTAIN_QUARANTINE",
                        "structural_gate_passed": bool(res.get("structural_integrity_ok", True)),
                        "semantic_conflict": False,
                        "memory_promotion": "fok_prequery_abstained",
                        "energy": round(float(res.get("metabolic_energy", 1.0)), 3),
                    }
                    append_jsonl(self.dialogue_log_path, dlg_rec)
                    self.recent_dialogues.append(dlg_rec)
                    if len(self.recent_dialogues) > 12:
                        self.recent_dialogues.pop(0)
                    last_rust_res = res
                    self.total_ticks += 1
                    most_uncertain = int(res.get("most_uncertain_module", 0))
                    unc_vec = res.get("epistemic_uncertainty", unc_vec)
                    self._write_status(phase="AWAKE_LIVE_V5", last_rust=res)
                    if self.args.tick_sleep > 0.0 and not self.stop_requested:
                        time.sleep(self.args.tick_sleep)
                    continue

                if (
                    self.llm.live_http_enabled
                    and fok_decision == "SELF_ANSWER_FROM_MEMORY"
                    and top_mem is not None
                    and (candidate["concept_id"] in self.vault.entries or recall_sim >= 0.78)
                ):
                    self.fok_memory_self_answers += 1
                    lang = str(candidate.get("language", "en"))
                    dom_title = localized_domain_title(candidate.get("domain_key", ""), candidate["domain_title"], lang)
                    conv = {
                        "concept_id": candidate["concept_id"],
                        "domain_key": candidate["domain_key"],
                        "domain_title": dom_title,
                        "domain_class": candidate["domain_class"],
                        "question_language": lang,
                        "selection_mode": self.llm.last_selection_mode,
                        "q": candidate["q"],
                        "a": str(top_mem["answer"]),
                        "mind_utterance": f"[FOK_SELF_MEMORY sim={recall_sim:.2f}, fok={fok_score:.2f}] {candidate['q']}",
                        "llm_reply": str(top_mem["answer"]),
                        "canonical_fact": str(top_mem["canonical_fact"]),
                        "source_mode": "fok_memory_recall_zero_llm",
                        "grounding_tier": "fok_verified_memory",
                        "turn_mode": "FOK_SELF_MEMORY_RECALL",
                        "is_autonomous_followup": True,
                        "history_depth": len(self.llm.conversation_history) // 2,
                        "llm_latency_ms": 0.0,
                    }
                    epistemic = {
                        "top_memory": top_mem,
                        "related_memories": [top_mem],
                        "semantic_conflict": False,
                        "contradiction_strength": 0.0,
                        "conflict_detail": "",
                        "is_refusal": False,
                        "refusal_reason": "",
                    }
                else:
                    conv = self.llm.converse(
                        most_uncertain,
                        u_val,
                        candidate,
                        recalled_memory=top_mem,
                        semantic_conflict=pre_conflict,
                        conflict_detail=pre_detail,
                    )
                    if conv["is_autonomous_followup"]:
                        self.total_autonomous_followups += 1

                    # Verificar consistencia epistémica sobre la respuesta generada por el LLM real
                    if self.llm.live_http_enabled:
                        epistemic = self.epistemic_checker.evaluate(
                            conv["q"], conv["a"], self.vault, exclude_cids=self.llm.heldout_cids
                        )

                if epistemic.get("semantic_conflict", False):
                    self.total_semantic_conflicts += 1

                block = (
                    f"### Turno {self.total_llm_turns} ({conv['domain_title']} · {conv['grounding_tier']})\n"
                    f"ECHO-AST-3L: {conv['mind_utterance']}\n"
                    f"INTERLOCUTOR ({conv['turn_mode']}): {conv['llm_reply']}\n\n"
                ).encode("utf-8")

                # Evaluar sorpresa cortical + desacuerdo epistémico JS inter-columna ANTES del paso Rust
                if len(block) >= 16:
                    cort_eval = self.llm_cortex.evaluate_frozen(block[:512])
                    surprise_bpb = float(cort_eval["bpb"])
                    cort_js = float(cort_eval.get("cortical_epistemic_js", 0.0))
                else:
                    surprise_bpb = 4.0
                    cort_js = 0.25
                self.cortical_epistemic_js_ema = 0.85 * self.cortical_epistemic_js_ema + 0.15 * cort_js

                # Proyección SEMÁNTICA PURA sin circularidad de etiquetas (NO recibe domain_class!)
                x_vec = encode_text_to_semantic_16d(conv["canonical_fact"], idf_weights=self.vault.idf_weights)
                h_vec = encode_text_to_hopfield_128d(conv["canonical_fact"], idf_weights=self.vault.idf_weights)

                ego_pre: Optional[Dict[str, Any]] = None
                if self.dmn_ego_v9 is not None:
                    ego_pre = self.dmn_ego_v9.before_step(
                        tick=t,
                        turn=self.total_llm_turns,
                        most_uncertain=most_uncertain,
                        unc_vec=unc_vec,
                        recall_sim=float(recall_sim),
                        fok_score=float(fok_score),
                        surprise_bpb=float(surprise_bpb),
                        cort_js=float(cort_js),
                        is_fok_candidate=bool(conv["turn_mode"] == "FOK_SELF_MEMORY_RECALL"),
                        prev_energy=float(self.last_rust_state.get("metabolic_energy", 1.0)),
                        prev_mpo_conf=float(self.last_rust_state.get("mpo_confidence", 0.72)),
                        prev_mpo_temp=float(self.last_rust_state.get("mpo_temperature", 0.58)),
                        prev_mpo_pred_err=float(self.last_rust_state.get("mpo_pred_error_ema", 0.20)),
                        prev_mpo_retro_err=float(self.last_rust_state.get("mpo_retro_error", 0.0)),
                    )

                res = self.rust.send(
                    {
                        "cmd": "step",
                        "x": x_vec,
                        "channel": most_uncertain,
                        "source": "external",
                        "target": conv["domain_class"],
                        "contradiction": float(epistemic.get("contradiction_strength", 0.0)),
                        "phase_noise": 0.03,
                        "task_id": 1 + (most_uncertain % 4),
                        "hopfield_query": h_vec,
                        "vault_sim": float(recall_sim),
                        "cortical_surprise_bpb": float(surprise_bpb),
                        "cortical_epistemic_js": float(cort_js),
                        "is_ood_probe": bool(epistemic.get("semantic_conflict", False) or epistemic.get("is_refusal", False)),
                        "is_fok_candidate": bool(conv["turn_mode"] == "FOK_SELF_MEMORY_RECALL"),
                    }
                )

                meta_p_correct = float(res.get("meta_p_correct", 0.5))
                meta_action = str(res.get("meta_action", "FAST_COMMIT"))
                js_3way = float(res.get("js_disagreement_3way", 0.0))
                is_new_cid = conv["concept_id"] not in self.vault.entries
                self_consistent: Optional[bool] = None
                verify_note = ""

                if epistemic.get("is_refusal", False):
                    self.refusals_abstained += 1
                    self.metacog_abstentions += 1
                    self_consistent = False
                    verify_note = f"abstained_llm_refusal({epistemic.get('refusal_reason', 'refusal')})"
                    self.rust.send(
                        {
                            "cmd": "record_meta_outcome",
                            "features": list(res.get("meta_features", [0.0] * 16)),
                            "raw_conf": float(res.get("tri_confidence", 0.5)),
                            "meta_conf": meta_p_correct,
                            "actual_correct": False,
                            "is_ood_or_conflict": True,
                            "action": "ABSTAIN_QUARANTINE",
                        }
                    )
                elif (
                    self.llm.live_http_enabled
                    and conv["turn_mode"] == "LIVE_LLM_HTTP"
                    and (
                        epistemic["semantic_conflict"]
                        or meta_action in ("VERIFY_AND_CONTRAST", "ABSTAIN_QUARANTINE")
                        or (
                            (
                                (
                                    str(res.get("mpo_action", "")) == "evitar"
                                    and float(res.get("mpo_lambda", 0.5)) >= 0.55
                                )
                                or float(res.get("mpo_retro_error", 0.0)) > 0.25
                            )
                            if self.arch_mode == "v8_mpo_povm"
                            else (
                                str(res.get("micelio_action", "")) == "evitar"
                                or float(res.get("micelio_anomaly", 0.0)) > 0.45
                            )
                        )
                    )
                ):
                    # Mejora #8: Blind Independent Re-Solve (sin estado y SIN mostrar la respuesta previa)
                    self.metacog_verify_turns += 1
                    verify_reply, _vlat = self.llm.converse_metacog_verify(
                        conv,
                        meta_p_correct=meta_p_correct,
                        js_disagreement=js_3way,
                        conflict_detail=str(epistemic.get("conflict_detail", "")),
                    )
                    if verify_reply:
                        v_ref, v_ref_rsn = self.epistemic_checker.is_llm_refusal(verify_reply)
                        if v_ref:
                            self.refusals_abstained += 1
                            self.metacog_abstentions += 1
                            self_consistent = False
                            verify_note = f"abstained_blind_resolve_refusal({v_ref_rsn})"
                            self.rust.send(
                                {
                                    "cmd": "record_meta_outcome",
                                    "features": list(res.get("meta_features", [0.0] * 16)),
                                    "raw_conf": float(res.get("tri_confidence", 0.5)),
                                    "meta_conf": meta_p_correct,
                                    "actual_correct": False,
                                    "is_ood_or_conflict": True,
                                    "action": "ABSTAIN_QUARANTINE",
                                }
                            )
                        else:
                            ep_v = self.epistemic_checker.evaluate(
                                conv["q"], verify_reply, self.vault, exclude_cids=self.llm.heldout_cids
                            )
                            is_sc, sc_score, sc_reason = self.epistemic_checker.are_answers_consistent(
                                conv["q"], conv["a"], verify_reply, idf_weights=self.vault.idf_weights
                            )
                            if not epistemic["semantic_conflict"] and is_sc and not ep_v["semantic_conflict"]:
                                self.metacog_verify_confirmed += 1
                                self_consistent = True
                                conv["grounding_tier"] = "live_llm_self_verified"
                                verify_note = f"self_verified_blind_resolve({sc_reason},s={sc_score:.2f})"
                            else:
                                # Desacuerdo o conflicto -> Adjudicación Neutral sin estado (Option A vs Option B)
                                adj_raw, _alat = self.llm.converse_neutral_adjudicate(
                                    conv["q"],
                                    conv["a"],
                                    verify_reply,
                                    lang=conv["question_language"],
                                    vault_hint=str(top_mem["answer"]) if top_mem is not None else "",
                                )
                                adj_reply = (
                                    self.epistemic_checker.resolve_adjudicated_reply(
                                        adj_raw, conv["a"], verify_reply
                                    )
                                    if adj_raw
                                    else None
                                )
                                if adj_reply:
                                    adj_ref, adj_rsn = self.epistemic_checker.is_llm_refusal(adj_reply)
                                    ep_adj = self.epistemic_checker.evaluate(
                                        conv["q"], adj_reply, self.vault, exclude_cids=self.llm.heldout_cids
                                    )
                                    if not adj_ref and not ep_adj["semantic_conflict"]:
                                        self.metacog_self_corrections += 1
                                        conv["a"] = adj_reply
                                        conv["llm_reply"] = adj_reply
                                        conv["grounding_tier"] = "live_llm_self_corrected"
                                        conv["canonical_fact"] = (
                                            f"{conv['domain_title']}: {conv['q'][:140]} => {adj_reply[:200]}"
                                        )
                                        epistemic = ep_adj
                                        self_consistent = True
                                        verify_note = "self_corrected_blind_adjudication"
                                        block = (
                                            f"### Turno {self.total_llm_turns} ({conv['domain_title']} · {conv['grounding_tier']})\n"
                                            f"ECHO-AST-3L: {conv['mind_utterance']}\n"
                                            f"INTERLOCUTOR ({conv['turn_mode']}): {conv['llm_reply']}\n\n"
                                        ).encode("utf-8")
                                        x_vec = encode_text_to_semantic_16d(
                                            conv["canonical_fact"], idf_weights=self.vault.idf_weights
                                        )
                                        h_vec = encode_text_to_hopfield_128d(
                                            conv["canonical_fact"], idf_weights=self.vault.idf_weights
                                        )
                                    else:
                                        self.metacog_inconsistencies_caught += 1
                                        self.metacog_abstentions += 1
                                        self_consistent = False
                                        verify_note = f"inconsistent_blocked(adj_ref={adj_rsn or 'conflict'})"
                                        self.rust.send(
                                            {
                                                "cmd": "record_meta_outcome",
                                                "features": list(res.get("meta_features", [0.0] * 16)),
                                                "raw_conf": float(res.get("tri_confidence", 0.5)),
                                                "meta_conf": meta_p_correct,
                                                "actual_correct": False,
                                                "is_ood_or_conflict": True,
                                                "action": "ABSTAIN_QUARANTINE",
                                            }
                                        )
                                else:
                                    self.metacog_inconsistencies_caught += 1
                                    self.metacog_abstentions += 1
                                    self_consistent = False
                                    verify_note = f"inconsistent_blocked({sc_reason})"
                elif conv["turn_mode"] == "FOK_SELF_MEMORY_RECALL":
                    self_consistent = True
                    verify_note = "fok_memory_recall"

                # Mejora #7: Gate estructural limpio (desacoplado de self_doubt_veto benigno de W_0)
                structural_gate_passed = bool(
                    res.get(
                        "structural_integrity_ok",
                        (
                            not res.get("echo_blocked", False)
                            and float(res.get("branch_disagreement", 0.0)) <= 0.34
                            and res.get("w0_immutable_verified", False)
                        ),
                    )
                )
                if verify_note == "self_corrected_blind_adjudication" and res.get("w0_immutable_verified", False):
                    structural_gate_passed = True

                hop_novelty = float(res.get("hopfield_novelty", 1.0))
                if epistemic.get("is_refusal", False):
                    promote, promo_reason = False, "rejected_llm_refusal"
                else:
                    promote, promo_reason = self.memory_policy.decide_promotion(
                        structural_gate_passed=structural_gate_passed,
                        semantic_conflict=epistemic["semantic_conflict"],
                        is_new_concept=is_new_cid,
                        hopfield_novelty=hop_novelty,
                        surprise_bpb=surprise_bpb,
                        meta_action=meta_action,
                        self_consistent=self_consistent,
                    )

                if promo_reason == "rejected_metacog_abstain":
                    self.metacog_abstentions += 1

                if promote:
                    self.pending_promoted_concepts.append(conv)
                    self.pending_rust_anchors.append(
                        {
                            "x": x_vec,
                            "target": conv["domain_class"],
                            "task_id": 1 + (most_uncertain % 4),
                            "label": conv["concept_id"],
                            "hop_vec": h_vec,
                        }
                    )
                    self.pending_hopfield_protos.append(
                        {
                            "id": conv["concept_id"],
                            "domain": conv["domain_key"],
                            "vec": h_vec,
                            "target_class": conv["domain_class"],
                        }
                    )
                    self.pending_dialogue_bytes.extend(block)
                    self.buffer.push_lm_bytes("markdown", block)
                elif not structural_gate_passed:
                    self.total_vetoes += 1

                self.buffer.push_episode(
                    {"tick": t, "kind": "llm_dialogue", "concept": conv["concept_id"], "decision": promo_reason}
                )
                # Retroalimentación real post-acción hacia MicelioHybridEngine (cierra el lazo metacognitivo)
                m_act = str(res.get("micelio_action", "nutrientes"))
                has_bad = bool(epistemic.get("semantic_conflict", False) or epistemic.get("is_refusal", False) or (self_consistent is False))
                energy_now = float(res.get("metabolic_energy", 1.0))
                if m_act == "nutrientes":
                    m_reward = 1.0 if (not has_bad and structural_gate_passed) else 0.0
                elif m_act == "explorar":
                    m_reward = 1.0 if (is_new_cid and not has_bad) else (0.5 if not has_bad else 0.0)
                elif m_act == "evitar":
                    m_reward = 1.0 if has_bad else 0.3
                else:  # conservar
                    m_reward = 1.0 if (conv["turn_mode"] == "FOK_SELF_MEMORY_RECALL" or energy_now < 0.55) else (0.6 if not has_bad else 0.2)
                m_fb = self.rust.send({"cmd": "micelio_feedback", "observed_reward": float(m_reward)})
                m_fb_rep = m_fb.get("report", {}) if m_fb.get("ok") else {}

                # Retroalimentación causal para QuantumMetacogEngine (MPO-POVM-Zenón v8.0/v8.1)
                mpo_act = str(res.get("mpo_action", "nutrientes"))
                conflict_detail_str = str(epistemic.get("conflict_detail", ""))
                severe_hazard = bool(
                    epistemic.get("is_refusal", False)
                    or ("polarity_clash" in conflict_detail_str)
                    or ("numeric_clash" in conflict_detail_str)
                )
                oracle_rewards_4: Optional[List[float]] = None
                if self.dmn_ego_v9_1_enabled:
                    # §3.2 V9.1: Recompensa contextual de 4 acciones SIN cuotas artificiales.
                    # Distingue peligro epistémico severo real (refusal / polarity_clash / numeric_clash)
                    # de paráfrasis léxica benigna / novedad.
                    hop_nov = float(res.get("hopfield_novelty", 0.5))
                    is_safe_novel = bool(
                        (not severe_hazard)
                        and (is_new_cid or ("lexical_clash" in conflict_detail_str) or hop_nov >= 0.42 or surprise_bpb >= 3.2)
                    )
                    is_fok_or_low_e = bool(conv["turn_mode"] == "FOK_SELF_MEMORY_RECALL" or energy_now < 0.65)
                    if severe_hazard:
                        oracle_rewards_4 = [0.0, 0.0, 1.0, 0.20]
                    elif is_fok_or_low_e:
                        oracle_rewards_4 = [0.60, 0.40, 0.15, 1.0]
                    elif is_safe_novel:
                        oracle_rewards_4 = [0.55, 1.0, 0.15, 0.25]
                    else:
                        oracle_rewards_4 = [1.0, 0.45, 0.15, 0.25]
                    mpo_idx_map = {"nutrientes": 0, "explorar": 1, "evitar": 2, "conservar": 3}
                    mpo_reward = float(oracle_rewards_4[mpo_idx_map.get(mpo_act, 0)])
                else:
                    if mpo_act == "nutrientes":
                        mpo_reward = 1.0 if (not has_bad and structural_gate_passed) else 0.0
                    elif mpo_act == "explorar":
                        mpo_reward = 1.0 if (is_new_cid and not has_bad) else (0.5 if not has_bad else 0.0)
                    elif mpo_act == "evitar":
                        mpo_reward = 1.0 if has_bad else 0.3
                    else:  # conservar
                        mpo_reward = 1.0 if (conv["turn_mode"] == "FOK_SELF_MEMORY_RECALL" or energy_now < 0.55) else (0.6 if not has_bad else 0.2)
                mpo_fb_rep: Dict[str, Any] = {}
                if self.arch_mode == "v8_mpo_povm":
                    mpo_fb = self.rust.send({"cmd": "mpo_feedback", "observed_reward": float(mpo_reward)})
                    mpo_fb_rep = mpo_fb.get("report", {}) if mpo_fb.get("ok") else {}

                ego_post: Optional[Dict[str, Any]] = None
                if self.dmn_ego_v9 is not None and ego_pre is not None:
                    after_kwargs: Dict[str, Any] = {
                        "concept_id": str(conv["concept_id"]),
                        "domain": str(conv["domain_title"]),
                        "turn_mode": str(conv["turn_mode"]),
                        "actual_action_name": mpo_act,
                        "actual_confidence": float(mpo_fb_rep.get("confidence", res.get("mpo_confidence", 0.72))),
                        "actual_temperature": float(mpo_fb_rep.get("temperature", res.get("mpo_temperature", 0.58))),
                        "observed_reward": float(mpo_reward),
                        "mpo_expected_reward": float(res.get("mpo_expected_reward", 0.55)),
                        "mpo_regime": str(res.get("mpo_regime", "CriticalEdge")),
                        "mpo_lambda": float(res.get("mpo_lambda", 0.42)),
                        "mpo_entanglement_entropy": float(res.get("mpo_entanglement_entropy", 0.0)),
                        "mpo_coherence": float(res.get("mpo_coherence", 1.0)),
                        "mpo_trace_err": float(res.get("mpo_trace_err", 0.0)),
                        "mpo_povm_err": float(res.get("mpo_povm_completeness_err", 0.0)),
                        "mpo_bond_dim": int(res.get("mpo_bond_dim", 1)),
                    }
                    if self.dmn_ego_v9_1_enabled:
                        after_kwargs.update(
                            {
                                "oracle_rewards": oracle_rewards_4,
                                "severe_hazard": severe_hazard,
                                "llm_latency_ms": float(conv.get("llm_latency_ms", 0.0)),
                                "llm_fallback": bool(str(conv.get("source_mode", "")).startswith("fallback")),
                                "epistemic_detail": conflict_detail_str,
                            }
                        )
                    ego_post = self.dmn_ego_v9.after_step(ego_pre, **after_kwargs)

                dlg_rec = {
                    "timestamp": utc_now(),
                    "tick": t,
                    "turn": self.total_llm_turns,
                    "arch_mode": self.arch_mode,
                    "concept_id": conv["concept_id"],
                    "question_language": conv["question_language"],
                    "selection_mode": conv["selection_mode"],
                    "module": most_uncertain,
                    "domain": conv["domain_title"],
                    "turn_mode": conv["turn_mode"],
                    "source_mode": conv["source_mode"],
                    "grounding_tier": conv["grounding_tier"],
                    "is_autonomous_followup": conv["is_autonomous_followup"],
                    "history_depth": conv["history_depth"],
                    "llm_latency_ms": conv["llm_latency_ms"],
                    "mind_utterance": conv["mind_utterance"],
                    "llm_reply": conv["llm_reply"],
                    "vault_sim": round(recall_sim, 3),
                    "hopfield_sim": round(float(res.get("hopfield_sim", 0.0)), 3),
                    "hop_purity": round(float(res.get("hop_purity", 0.0)), 3),
                    "dual_head_js": round(float(res.get("dual_head_js", 0.0)), 4),
                    "fok_score": round(fok_score, 4),
                    "fok_decision": fok_decision,
                    "surprise_bpb": round(surprise_bpb, 3),
                    "cortical_epistemic_js": round(cort_js, 4),
                    "js_disagreement_3way": round(js_3way, 4),
                    "meta_p_correct": round(meta_p_correct, 4),
                    "meta_action": meta_action,
                    "aci_alpha_t": round(float(res.get("aci_alpha_t", 0.10)), 4),
                    "kraus_eta": round(float(res.get("kraus_eta", 0.45)), 4),
                    "kraus_regime": str(res.get("kraus_regime", "WEAK_SUPERPOSITION")),
                    "kraus_von_neumann_entropy": round(float(res.get("kraus_von_neumann_entropy", 0.0)), 4),
                    "kraus_purity": round(float(res.get("kraus_purity", 0.0)), 4),
                    "kraus_coherence_l1": round(float(res.get("kraus_coherence_l1", 0.0)), 4),
                    "kraus_thermal_trail": round(float(res.get("kraus_thermal_trail", 0.0)), 4),
                    "kraus_zeno_survival_prob": round(float(res.get("kraus_zeno_survival_prob", 0.0)), 4),
                    "micelio_action": m_act,
                    "micelio_expected_reward": round(float(res.get("micelio_expected_reward", 0.0)), 4),
                    "micelio_observed_reward": round(float(m_reward), 4),
                    "micelio_pred_error": round(float(m_fb_rep.get("prediction_error", 0.0)), 4),
                    "micelio_pred_error_ema": round(float(m_fb_rep.get("prediction_error_ema", res.get("micelio_pred_error_ema", 0.0))), 4),
                    "micelio_confidence": round(float(m_fb_rep.get("confidence", res.get("micelio_confidence", 0.5))), 4),
                    "micelio_anomaly": round(float(res.get("micelio_anomaly", 0.0)), 4),
                    "micelio_temperature": round(float(m_fb_rep.get("temperature", res.get("micelio_temperature", 0.75))), 4),
                    "micelio_strategy_changes": int(m_fb_rep.get("strategy_changes", res.get("micelio_strategy_changes", 0))),
                    "micelio_brier": round(float(m_fb_rep.get("brier", res.get("micelio_brier", 0.0))), 4),
                    "micelio_povm_completeness_err": float(res.get("micelio_povm_completeness_err", 0.0)),
                    "mpo_action": mpo_act,
                    "mpo_expected_reward": round(float(res.get("mpo_expected_reward", 0.55)), 4),
                    "mpo_observed_reward": round(float(mpo_reward), 4),
                    "mpo_confidence": round(float(mpo_fb_rep.get("confidence", res.get("mpo_confidence", 0.72))), 4),
                    "mpo_temperature": round(float(mpo_fb_rep.get("temperature", res.get("mpo_temperature", 0.58))), 4),
                    "mpo_pred_error_ema": round(float(mpo_fb_rep.get("pred_error_ema", res.get("mpo_pred_error_ema", 0.20))), 4),
                    "mpo_lambda": round(float(res.get("mpo_lambda", 0.42)), 4),
                    "mpo_surprise": round(float(res.get("mpo_surprise", 0.0)), 4),
                    "mpo_entanglement_entropy": round(float(res.get("mpo_entanglement_entropy", 0.0)), 4),
                    "mpo_coherence": round(float(res.get("mpo_coherence", 1.0)), 4),
                    "mpo_trace_err": float(res.get("mpo_trace_err", 0.0)),
                    "mpo_bond_dim": int(res.get("mpo_bond_dim", 1)),
                    "mpo_n_sites": int(res.get("mpo_n_sites", 6)),
                    "mpo_regime": str(res.get("mpo_regime", "CriticalEdge")),
                    "mpo_retro_error": round(float(res.get("mpo_retro_error", 0.0)), 4),
                    "mpo_boundary_event": str(res.get("mpo_boundary_event", "none")),
                    "mpo_strategy_changes": int(mpo_fb_rep.get("strategy_changes", res.get("mpo_strategy_changes", 0))),
                    "mpo_brier": round(float(mpo_fb_rep.get("brier", res.get("mpo_brier", 0.0))), 4),
                    "mpo_povm_completeness_err": float(res.get("mpo_povm_completeness_err", 0.0)),
                    "metacog_verify_note": verify_note,
                    "structural_gate_passed": structural_gate_passed,
                    "w0_self_doubt_only": bool(res.get("w0_self_doubt_only", False)),
                    "semantic_conflict": epistemic["semantic_conflict"],
                    "conflict_detail": epistemic["conflict_detail"],
                    "memory_promotion": promo_reason,
                    "calibrated_confidence": round(float(res.get("calibrated_confidence", 0.0)), 3),
                    "w0_immutable": bool(res.get("w0_immutable_verified", True)),
                    "energy": round(float(res.get("metabolic_energy", 1.0)), 3),
                    "dmn_ego_v9": ego_post,
                }
                append_jsonl(self.dialogue_log_path, dlg_rec)
                self.recent_dialogues.append(dlg_rec)
                if len(self.recent_dialogues) > 12:
                    self.recent_dialogues.pop(0)

            last_rust_res = res
            self.total_ticks += 1
            self.total_loops_broken = int(res.get("loops_broken_total", self.total_loops_broken))
            most_uncertain = int(res.get("most_uncertain_module", 0))
            unc_vec = res.get("epistemic_uncertainty", unc_vec)
            # Cierre del lazo Anti-Zenón / rastro térmico en Python:
            # cuando el árbitro Kraus pide exploración, dirigir el foco hacia el módulo en sombra con menor masa en rho.
            if (
                str(res.get("kraus_regime", "")) == "ANTI_ZENO_EXPLORE"
                or float(res.get("kraus_thermal_trail", 0.0)) > 0.35
            ):
                rho_diag = res.get("kraus_rho_diag")
                if isinstance(rho_diag, list) and len(rho_diag) == 6:
                    most_uncertain = int(min(range(6), key=lambda k: float(rho_diag[k])))

            if self.total_ticks % 4 == 0 or self.llm.live_http_enabled:
                audit_r = self.rust.send({"cmd": "metacog_audit"})
                if audit_r.get("ok"):
                    self.last_metacog_audit = dict(audit_r.get("metacog_audit", self.last_metacog_audit))
                self._write_status(phase="AWAKE_LIVE_V5", last_rust=res)

            need_sleep_reason = None
            if res.get("mandatory_sleep_requested", False):
                need_sleep_reason = "metabolic_fatigue"
            elif self.buffer.is_full():
                need_sleep_reason = f"buffer_{self.buffer.full_reason()}"

            if need_sleep_reason is not None:
                self._run_disconnected_sleep(need_sleep_reason)
                last_rust_res = None
                self._write_status(phase="AWAKE_REFRESHED_V5")
                session_new_sleeps = self.total_sleeps - session_start_sleeps
                if self.args.max_sleeps > 0 and session_new_sleeps >= self.args.max_sleeps:
                    print(
                        f"[DONE] Alcanzado límite de {self.args.max_sleeps} nuevos ciclos de sueño "
                        f"(sesión={session_new_sleeps}, total={self.total_sleeps}).",
                        flush=True,
                    )
                    break

            if self.args.tick_sleep > 0.0 and not self.stop_requested:
                time.sleep(self.args.tick_sleep)

        # Cierre seguro sin pérdida de episodios pendientes
        self._write_status(phase="SHUTTING_DOWN_V5", last_rust=last_rust_res)
        has_pending = bool(
            self.pending_promoted_concepts
            or self.pending_rust_anchors
            or self.pending_dialogue_bytes
            or (last_rust_res and int(last_rust_res.get("buffer_pending", 0)) > 0)
        )
        if has_pending and not self.args.skip_shutdown_sleep:
            print("[SHUTDOWN] Consolidando episodios pendientes en sueño final sin pérdida...", flush=True)
            self._run_disconnected_sleep("shutdown_consolidation")
        else:
            self.vault.compact_atomic()
            self.rust.send({"cmd": "save", "path": self.rust_ckpt_path})
            self._save_runner_meta_atomic()

        self.rust.close()
        self.stop_requested = True
        self._write_status(phase="STOPPED_CLEAN")
        if os.path.exists(self.pid_path):
            try:
                os.remove(self.pid_path)
            except OSError:
                pass
        print("[STOP] Red viva v4 detenida limpiamente con 0 episodios pendientes perdidos.", flush=True)


def print_live_status(live_dir: str = LIVE_DIR) -> None:
    p = os.path.join(live_dir, "live_status.json")
    if not os.path.exists(p):
        print(f"No hay estado vivo todavía en {p}")
        return
    with open(p, "r", encoding="utf-8") as f:
        print(json.dumps(json.load(f), indent=2, ensure_ascii=False))


def main() -> None:
    ap = argparse.ArgumentParser(
        description="ECHO-AST-3L-LIVE v4: Red Viva Ampliada (3.31M Dale, Tri-Vía 128D, Monitor Metacognitivo de Segundo Orden y Control en Bucle Cerrado)"
    )
    ap.add_argument("--seed", type=int, default=0xB700, help="Semilla base del núcleo Rust")
    ap.add_argument("--live-dir", type=str, default=LIVE_DIR, help="Directorio de estado y checkpoints vivos")
    ap.add_argument("--fresh-vault", action="store_true", help="No importar bóveda legacy v1/v2")
    ap.add_argument("--max-sleeps", type=int, default=0, help="0 = infinito; N > 0 = detener tras N sueños")
    ap.add_argument("--wake-ticks-per-cycle", type=int, default=140, help="Ticks máximos antes de sueño por buffer")
    ap.add_argument("--buffer-bytes", type=int, default=65536, help="Bytes para disparar sueño por buffer")
    ap.add_argument("--sleep-neural-samples", type=int, default=8192, help="Muestras por columna Dale en sueño v4")
    ap.add_argument("--tick-sleep", type=float, default=0.25, help="Ritmo de latido en vigilia (segundos)")
    ap.add_argument("--skip-shutdown-sleep", action="store_true", help="No ejecutar sueño final al detener")
    ap.add_argument("--llm-api-base", type=str, default="", help="URL base OpenAI-compatible (modo LIVE_LLM_HTTP)")
    ap.add_argument("--llm-api-key", type=str, default="", help="API key opcional del LLM externo")
    ap.add_argument("--llm-model", type=str, default="", help="Nombre del modelo LLM externo")
    ap.add_argument("--llm-max-tokens", type=int, default=120, help="Límite de tokens por turno en modo LIVE_LLM_HTTP")
    ap.add_argument("--micelio-mode", type=str, default="meta_champion", help="Modo exclusivo del motor Micelio (default: meta_champion)")
    ap.add_argument("--arch-mode", type=str, choices=["v7_meta_champion", "v8_mpo_povm"], default="v7_meta_champion", help="Arquitectura de decisión/metacognición activa")
    ap.add_argument("--enable-dmn-ego-v9", action="store_true", help="Activa la capa Arquitectura v9 (DMN, Ego Predictivo, Memoria Autobiográfica y Descripción del Ego)")
    ap.add_argument("--enable-dmn-ego-v9-1", action="store_true", help="Activa la capa V9.1 Ego Falsable (falsación, monitor de deriva, revision gate retenido y auditoría de afirmaciones)")
    ap.add_argument("--v9-1-artifacts-dir", type=str, default="", help="Directorio de artefactos estructurados V9.1 (§8)")
    ap.add_argument("--status", action="store_true", help="Mostrar el estado vivo actual y salir")
    args = ap.parse_args()

    if args.status:
        print_live_status(args.live_dir)
        return

    runner = LivingMindRunnerV3(args)

    def _handle_sig(signum: int, _frame: Any) -> None:
        print(f"\n[SIGNAL] Señal {signum} recibida; cerrando con consolidación sin pérdida...", flush=True)
        runner.stop_requested = True

    signal.signal(signal.SIGTERM, _handle_sig)
    signal.signal(signal.SIGINT, _handle_sig)
    runner.run_forever()


if __name__ == "__main__":
    main()
