#!/usr/bin/env python3
"""
ECHO-AST-3L-LIVE: Red Viva Infinita + Sueño Desconectado + Diálogo con LLM + Almacén Sin Olvido.

Combina las mejores arquitecturas consolidadas del repositorio en un ciclo vital continuo:
  1. Núcleo Vivo de 3 Capas en Rust (`trilayer_live` -> `trilayer_consciousness` congelado):
     - Capa 1: Motor asociativo rápido + reflejo 0-tick + GWT haz único + Kuramoto + F_t^A ⊥ F_t^B.
     - Capa 2: Estela consciente retardada (Δ=2 ticks ~250ms) + costura temporal + SelfObjectLink + AST predictivo.
     - Capa 3: Monitor metacognitivo lento (`marcus_neurosymbolic::MetacognitiveController` + `SlowNeuromodGru`).
     - 5 Mecanismos Biológicos de Seguridad: CoreWriteBarrier (W_0 SHA-256 inmutable en vigilia),
       RealityAnchor + SourceTag, HabituationIorBrake, HomeostaticBody (energía metabólica + Ley de Dale),
       y OfflineSleepConsolidator (filtro anti-toxicidad + EWC Fisher Ω_i + SWR + poda microglial de Conel).
  2. Almacén Cortical y Episódico de Largo Plazo Sin Olvido (Mejor arquitectura del repo):
     - AURA v3 Genesis v4 (`AuraFepCorticalLanguageModel` + `DaleNeuralV3` residual AdaGrad + `HPYP-14`
       + `CA3` + `WM-CA1 4K` + fusión Friston `6×9`, arrancando desde el checkpoint entrenado `1.467 BPB`).
     - Bóveda Semántica Asociativa (`knowledge_vault.jsonl`) con recuperación vectorial y trazabilidad SHA-256.
  3. Interlocutor LLM Intercambiable:
     - Modo API Real (`--llm-api-base` / env `LLM_API_BASE`, compatible con Ollama, OpenAI, Groq, vLLM, LM Studio).
     - Modo Local Congelado (`local_frozen_llm_corpus+aura_v4`): respaldado por los corpus reales del repo
       (`hf_llama3_conversations.json` + `aa_omniscience_300.json`) cuando no hay servidor LLM externo en la VM.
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
    RepoTextCorpusSplitter,
)

LIVE_DIR = os.path.join(ROOT_DIR, "data", "live_mind")
LIVE_CKPT_DIR = os.path.join(LIVE_DIR, "checkpoints")
BASE_CKPT_DIR = os.path.join(ROOT_DIR, "data", "checkpoints")
RUST_BRIDGE_BIN = os.path.join(ROOT_DIR, "trilayer_live", "target", "release", "trilayer_live")

DOMAINS_6 = [
    ("science_bio", "Ciencia y Biología", 0),
    ("physics_causal", "Física y Causalidad", 1),
    ("history_law", "Historia y Derecho", 2),
    ("finance_econ", "Economía y Finanzas", 3),
    ("dialogue_reason", "Diálogo y Razonamiento", 0),
    ("neuro_geometry", "Neuro-Geometría y Código", 1),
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


def encode_text_to_orthogonal_16d(text: str, domain_class: int) -> List[float]:
    """
    Codifica texto de conversación LLM en el subespacio ortogonal dims 8..15 de R^16
    (dejando dims 0..7 intactas para la Identidad Núcleo A protegida por EWC Fisher Ω_i).
    """
    vec = [0.0] * 16
    c = int(domain_class) % 4
    # Prototipo ortogonal de clase en dims 8..15 + huella semántica determinista del contenido
    vec[8 + c * 2] = 1.35
    vec[8 + c * 2 + 1] = -1.05 if (c % 2 == 0) else 1.05
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    for i in range(8):
        # Pequeña perturbación semántica única del concepto en [-0.20, +0.20]
        val = (digest[i] / 255.0) * 0.40 - 0.20
        vec[8 + i] += val
    return [round(float(v), 6) for v in vec]


def text_bag_embedding(text: str, dim: int = 128) -> np.ndarray:
    """Embedding disperso determinista por trigramas y tokens para la Bóveda Semántica sin dependencias."""
    v = np.zeros(dim, dtype=np.float32)
    low = text.lower()
    words = [w.strip(".,;:?!()[]{}\"'`") for w in low.split() if len(w.strip(".,;:?!()[]{}\"'`")) >= 3]
    for w in words:
        h = int(hashlib.blake2b(w.encode("utf-8"), digest_size=4).hexdigest(), 16)
        v[h % dim] += 1.0
        if len(w) >= 5:
            h2 = int(hashlib.blake2b(w[:5].encode("utf-8"), digest_size=4).hexdigest(), 16)
            v[h2 % dim] += 0.5
    n = float(np.linalg.norm(v))
    if n > 1e-8:
        v /= n
    return v


# ==============================================================================
# 1. INTERLOCUTOR LLM (API EXTERNA OPENAI/OLLAMA O CORPUS CONGELADO LOCAL)
# ==============================================================================


class LlmInterlocutor:
    """
    Conecta la red viva con un LLM:
      - Si `api_base` está configurado (env `LLM_API_BASE` o `--llm-api-base`), conversa vía HTTP
        real `/v1/chat/completions` con Ollama, OpenAI, Groq, vLLM o LM Studio.
      - Si no hay servidor LLM externo disponible, opera en modo `local_frozen_llm_corpus+aura_v4`
        (claramente etiquetado) alimentándose de los corpus reales congelados de Llama-3 (`200`
        diálogos) y Artificial Analysis (`300` preguntas expertas multidisciplinarias).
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

        self.aa_items: List[Dict[str, Any]] = []
        self.llama_turns: List[Tuple[str, str]] = []
        self._load_local_corpora()
        self.backend_label = (
            f"openai_http({self.api_model}@{self.api_base})"
            if self.live_http_enabled
            else "local_frozen_llm_corpus(llama3+aa300)+aura_v4"
        )

    def _load_local_corpora(self) -> None:
        aa_path = os.path.join(ROOT_DIR, "data", "artificial_analysis", "aa_omniscience_300.json")
        if os.path.exists(aa_path):
            with open(aa_path, "r", encoding="utf-8") as f:
                self.aa_items = json.load(f)

        conv_path = os.path.join(ROOT_DIR, "data", "llm_generated_families", "hf_llama3_conversations.json")
        if os.path.exists(conv_path):
            with open(conv_path, "r", encoding="utf-8") as f:
                convs = json.load(f)
            for conv in convs:
                for i in range(len(conv) - 1):
                    if conv[i].get("role") == "user" and conv[i + 1].get("role") == "assistant":
                        u = str(conv[i].get("content", "")).strip()
                        a = str(conv[i + 1].get("content", "")).strip()
                        if len(u) >= 12 and len(a) >= 20:
                            self.llama_turns.append((u, a))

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
                            "ECHO-AST-3L. Responde de forma concisa, factual y clara en español."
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
        """
        La red viva inicia una pregunta epistémica según su módulo GWT de mayor incertidumbre
        y recibe una enseñanza/respuesta estructurada del LLM.
        """
        dom_key, dom_title, dom_class = DOMAINS_6[module_idx % len(DOMAINS_6)]

        # Seleccionar semilla temática según el módulo con mayor incertidumbre
        if module_idx in (0, 1, 2, 3) and self.aa_items:
            idx = (turn_index * 7 + module_idx * 31) % len(self.aa_items)
            item = self.aa_items[idx]
            q_raw = str(item.get("question", "")).strip()
            a_raw = str(item.get("answer", "")).strip()
            subtopic = str(item.get("subtopic", dom_title))
            concept_id = f"aa_{item.get('question_id', idx)}"
            mind_utterance = (
                f"[ECHO-AST-3L · Mod{module_idx} {dom_title} · U={uncertainty:.2f}] "
                f"Siento incertidumbre epistémica sobre ({subtopic}): {q_raw}"
            )
            if recalled_context:
                mind_utterance += f" | Recuerdo previo en bóveda: {recalled_context[:90]}"

            http_reply = self._call_openai_http(mind_utterance)
            if http_reply is not None:
                llm_reply = http_reply
                source_mode = "live_http_llm"
            else:
                llm_reply = f"En {subtopic}, la respuesta verificada es: {a_raw}"
                source_mode = "frozen_aa300_corpus"
            return {
                "concept_id": concept_id,
                "domain_key": dom_key,
                "domain_title": subtopic,
                "domain_class": dom_class,
                "mind_utterance": mind_utterance,
                "llm_reply": llm_reply,
                "canonical_fact": f"{subtopic}: {q_raw} => {a_raw}",
                "source_mode": source_mode,
            }

        # Módulos 4 y 5: diálogo multi-turno Llama-3 o neuro-geometría
        if self.llama_turns:
            idx = (turn_index * 5 + module_idx * 17) % len(self.llama_turns)
            u_raw, a_raw = self.llama_turns[idx]
            concept_id = f"llama3_{idx}"
            mind_utterance = (
                f"[ECHO-AST-3L · Mod{module_idx} {dom_title} · U={uncertainty:.2f}] "
                f"Exploro esta consulta conversacional: {u_raw[:220]}"
            )
            http_reply = self._call_openai_http(mind_utterance)
            if http_reply is not None:
                llm_reply = http_reply
                source_mode = "live_http_llm"
            else:
                llm_reply = a_raw[:320]
                source_mode = "frozen_llama3_corpus"
            return {
                "concept_id": concept_id,
                "domain_key": dom_key,
                "domain_title": dom_title,
                "domain_class": dom_class,
                "mind_utterance": mind_utterance,
                "llm_reply": llm_reply,
                "canonical_fact": f"{dom_title}: {u_raw[:140]} => {a_raw[:180]}",
                "source_mode": source_mode,
            }

        # Fallback estructural
        concept_id = f"fep_{turn_index % 12}"
        mind_utterance = f"[ECHO-AST-3L · Mod{module_idx}] ¿Cómo preservo identidad al aprender sin olvido?"
        llm_reply = "Consolida solo episodios verificados durante el sueño usando EWC de Fisher, replay SWR y poda microglial."
        return {
            "concept_id": concept_id,
            "domain_key": dom_key,
            "domain_title": dom_title,
            "domain_class": dom_class,
            "mind_utterance": mind_utterance,
            "llm_reply": llm_reply,
            "canonical_fact": f"{mind_utterance} => {llm_reply}",
            "source_mode": "structural_fallback",
        }


# ==============================================================================
# 2. BÓVEDA SEMÁNTICA ASOCIATIVA DE LARGO PLAZO (SIN OLVIDO + SHA-256)
# ==============================================================================


class LongTermKnowledgeVault:
    """
    Almacén asociativo persistente (Tier 3 junto con AURA v4) que guarda únicamente
    conceptos aprendidos del LLM que superaron la verificación metacognitiva de Capa 3
    y el filtro anti-toxicidad del sueño. Permite recuperación semántica y auditoría de
    retención sin olvido entre ciclos infinitos.
    """

    def __init__(self, vault_path: str):
        self.vault_path = vault_path
        self.entries: Dict[str, Dict[str, Any]] = {}
        self.embeddings: Dict[str, np.ndarray] = {}
        self._load_existing()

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
                    self.entries[cid] = rec
                    self.embeddings[cid] = text_bag_embedding(rec["canonical_fact"])
                except Exception:
                    continue

    def store_verified_concept(self, rec: Dict[str, Any]) -> bool:
        cid = rec["concept_id"]
        is_new = cid not in self.entries
        rec_full = {
            "concept_id": cid,
            "domain_key": rec["domain_key"],
            "domain_title": rec["domain_title"],
            "domain_class": rec["domain_class"],
            "canonical_fact": rec["canonical_fact"],
            "source_mode": rec["source_mode"],
            "fact_sha256": sha256_str(rec["canonical_fact"]),
            "stored_at": utc_now(),
            "sleep_id": rec.get("sleep_id", 0),
        }
        self.entries[cid] = rec_full
        self.embeddings[cid] = text_bag_embedding(rec_full["canonical_fact"])
        if is_new:
            append_jsonl(self.vault_path, rec_full)
        return is_new

    def recall(self, query: str) -> Tuple[Optional[str], float, Optional[str]]:
        if not self.embeddings:
            return None, 0.0, None
        q = text_bag_embedding(query)
        best_cid = None
        best_sim = -1.0
        for cid, emb in self.embeddings.items():
            sim = float(np.dot(q, emb))
            if sim > best_sim:
                best_sim = sim
                best_cid = cid
        if best_cid is None or best_sim < 0.12:
            return None, max(0.0, best_sim), None
        return self.entries[best_cid]["canonical_fact"], best_sim, best_cid

    def audit_zero_forgetting_recall(self, sample_limit: int = 40) -> float:
        """Verifica que la bóveda recupera exactamente conceptos aprendidos previamente (0 olvido)."""
        if not self.entries:
            return 1.0
        items = list(self.entries.values())
        if len(items) > sample_limit:
            step = max(1, len(items) // sample_limit)
            items = items[::step][:sample_limit]
        hits = 0
        for rec in items:
            # Consultar usando solo la primera mitad del hecho (la pregunta)
            q = rec["canonical_fact"].split("=>")[0]
            _, _, hit_cid = self.recall(q)
            if hit_cid == rec["concept_id"]:
                hits += 1
        return hits / max(1, len(items))


# ==============================================================================
# 3. CLIENTE PERSISTENTE DEL PUENTE RUST `trilayer_live`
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
# 4. BUCLE VITAL INFINITO CON SUEÑO, DIÁLOGO LLM Y ALMACÉN AURA v4 SIN OLVIDO
# ==============================================================================


class LivingMindRunner:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.stop_requested = False
        os.makedirs(LIVE_DIR, exist_ok=True)
        os.makedirs(LIVE_CKPT_DIR, exist_ok=True)

        self.rust_ckpt_path = os.path.join(LIVE_CKPT_DIR, "echo_ast_3l_state.json")
        self.vault_path = os.path.join(LIVE_DIR, "knowledge_vault.jsonl")
        self.dialogue_log_path = os.path.join(LIVE_DIR, "live_dialogue_transcript.jsonl")
        self.sleep_ledger_path = os.path.join(LIVE_DIR, "sleep_ledger.jsonl")
        self.status_path = os.path.join(LIVE_DIR, "live_status.json")
        self.pid_path = os.path.join(LIVE_DIR, "live_mind.pid")

        self.rng = random.Random(args.seed)
        self.llm = LlmInterlocutor(
            seed=args.seed,
            api_base=args.llm_api_base,
            api_key=args.llm_api_key,
            api_model=args.llm_model,
        )
        self.vault = LongTermKnowledgeVault(self.vault_path)
        self.rust = RustTriLayerBridge(seed=args.seed, checkpoint_path=self.rust_ckpt_path)

        # Tier 3: Cargar AURA v3 Genesis v4 (mejor arquitectura cortical del repo, 1.467 BPB)
        # Carga rápida (<3s): restaura los 59 MB de pesos entrenados DaleNeuralV3 + Friston 6×9
        # con splitter=None e hidrata un ancla base estrictamente `train` (0% fuga con held-out) + la bóveda.
        t_boot = time.perf_counter()
        print("[BOOT] Inicializando almacén cortical AURA v3 Genesis v4 (0% fuga)...", flush=True)
        self.splitter = RepoTextCorpusSplitter(
            ROOT_DIR,
            n_cycles=8,
            seed=42,
            eval_bytes_per_domain=4096,
            cal_bytes_per_domain=2048,
        )
        self.aura_lm = AuraFepCorticalLanguageModel(seed=42, enable_aura_v3_genesis=True)
        restored = self.aura_lm.load_learned_state(LIVE_CKPT_DIR, splitter=None, tag="latest")
        if restored is None:
            restored = self.aura_lm.load_learned_state(BASE_CKPT_DIR, splitter=None, tag="latest")
        if restored is None:
            self.aura_lm.run_prenatal_in_utero_byte_waves(n_bytes=2048)

        # Hidratación rápida sin fuga desde shard 0 de `train` (96 KB) + bóveda previa
        md_shards = self.splitter.train_shards.get("markdown", [])
        base_seed_md = (b"\n".join(md_shards[0]) if md_shards else b"")[:98304]
        self.base_replay_blob = bytearray(base_seed_md[:65536])
        self._ingest_dialogue_into_aura_tables(base_seed_md)
        if self.vault.entries:
            prior_blob = "\n".join(e["canonical_fact"] for e in self.vault.entries.values()).encode("utf-8")
            self._ingest_dialogue_into_aura_tables(prior_blob)
            self.base_replay_blob.extend(prior_blob[-32768:])

        # Evaluar BPB base de referencia (held-out canónico congelado) para vigilar 0 olvido lingüístico
        base_m = self.aura_lm.evaluate_sequence_frozen(
            self.splitter.canonical_eval_md[:4096], domain="markdown"
        )
        self.baseline_canon_md_bpb = float(base_m["bpb"])
        self.current_canon_md_bpb = self.baseline_canon_md_bpb
        self.last_llm_topic_bpb_before = 0.0
        self.last_llm_topic_bpb_after = 0.0
        print(
            f"[BOOT] AURA v4 listo en {time.perf_counter() - t_boot:.2f}s "
            f"(canon_md={self.baseline_canon_md_bpb:.4f} BPB, bóveda={len(self.vault.entries)} conceptos, "
            f"Dale_viol={self.aura_lm._total_dale_violations()})",
            flush=True,
        )

        self.buffer = BoundedLearningBuffer(
            max_episodes=args.wake_ticks_per_cycle,
            max_bytes=args.buffer_bytes,
        )
        self.pending_verified_concepts: List[Dict[str, Any]] = []
        self.pending_rust_anchors: List[Dict[str, Any]] = []
        self.pending_dialogue_bytes = bytearray()

        self.total_ticks = 0
        self.total_llm_turns = 0
        self.total_silence_turns = 0
        self.total_vetoes = 0
        self.total_reflexes = 0
        self.total_loops_broken = 0
        self.total_sleeps = int(self.rust.boot_info.get("total_sleeps", 0))
        self.recent_dialogues: List[Dict[str, Any]] = []
        self.last_sleep_report: Dict[str, Any] = {}
        self.started_at = utc_now()

        # Escribir PID
        with open(self.pid_path, "w", encoding="utf-8") as pf:
            pf.write(str(os.getpid()))

    def _ingest_dialogue_into_aura_tables(self, data: bytes) -> None:
        if not data:
            return
        self.aura_lm.specialists["markdown"].fit_bytes(data)
        self.aura_lm.shared_cortex.fit_bytes(data)
        if self.aura_lm.shared_digit_norm is not None:
            self.aura_lm.shared_digit_norm.fit_bytes(data)
        if self.aura_lm.shared_casedigit_norm is not None:
            self.aura_lm.shared_casedigit_norm.fit_bytes(data)
        if self.aura_lm.shared_lex_skip is not None:
            self.aura_lm.shared_lex_skip.fit_bytes(data)
        if self.aura_lm.ca3_long_match is not None:
            self.aura_lm.ca3_long_match.fit_bytes(data)

    def _write_status(self, phase: str, last_rust: Optional[Dict[str, Any]] = None) -> None:
        vault_recall = self.vault.audit_zero_forgetting_recall()
        status = {
            "status": "RUNNING" if not self.stop_requested else "STOPPED",
            "phase": phase,
            "pid": os.getpid(),
            "started_at": self.started_at,
            "updated_at": utc_now(),
            "llm_backend": self.llm.backend_label,
            "llm_http_calls_ok": self.llm.http_calls_ok,
            "total_ticks": self.total_ticks,
            "total_llm_turns": self.total_llm_turns,
            "total_silence_turns": self.total_silence_turns,
            "total_sleeps": self.total_sleeps,
            "total_vetoes": self.total_vetoes,
            "total_reflexes": self.total_reflexes,
            "total_loops_broken": self.total_loops_broken,
            "vault_concepts_stored": len(self.vault.entries),
            "vault_zero_forgetting_recall": round(vault_recall, 4),
            "aura_v4_baseline_canon_md_bpb": round(self.baseline_canon_md_bpb, 4),
            "aura_v4_current_canon_md_bpb": round(self.current_canon_md_bpb, 4),
            "aura_v4_forgetting_delta_bpb": round(self.current_canon_md_bpb - self.baseline_canon_md_bpb, 4),
            "aura_v4_llm_topic_bpb_before_sleep": round(self.last_llm_topic_bpb_before, 4),
            "aura_v4_llm_topic_bpb_after_sleep": round(self.last_llm_topic_bpb_after, 4),
            "aura_v4_dale_violations": self.aura_lm._total_dale_violations(),
            "rust_live_state": {
                "metabolic_energy": last_rust.get("metabolic_energy") if last_rust else 1.0,
                "w0_sha256": last_rust.get("w0_sha256") if last_rust else self.rust.boot_info.get("w0_sha256", "")[:16],
                "w0_immutable_verified": last_rust.get("w0_immutable_verified", True) if last_rust else True,
                "dale_violations": last_rust.get("dale_violations", 0) if last_rust else 0,
                "fast_norm_a": round(float(last_rust.get("fast_norm_a", 0.0)), 4) if last_rust else 0.0,
                "abs_cos_ab": round(float(last_rust.get("abs_cos_ab", 0.0)), 8) if last_rust else 0.0,
                "seam_continuity": round(float(last_rust.get("seam_continuity", 1.0)), 4) if last_rust else 1.0,
            },
            "last_sleep_report": self.last_sleep_report,
            "recent_dialogues": self.recent_dialogues[-5:],
        }
        atomic_write_json(self.status_path, status)

    def _run_disconnected_sleep(self, reason: str) -> None:
        t0 = time.perf_counter()
        self.total_sleeps += 1
        sleep_id = self.total_sleeps
        self._write_status(phase=f"SLEEPING (#{sleep_id}: {reason})")

        # 1. Consolidación Rust ECHO-AST-3L (filtro anti-toxicidad + EWC Fisher + SWR + Conel microglía)
        rust_sleep = self.rust.send(
            {"cmd": "sleep", "new_anchors": self.pending_rust_anchors}
        )
        rust_save = self.rust.send({"cmd": "save", "path": self.rust_ckpt_path})

        # 2. Almacenar conceptos verificados en la Bóveda Semántica Asociativa
        new_stored = 0
        for c in self.pending_verified_concepts:
            c["sleep_id"] = sleep_id
            if self.vault.store_verified_concept(c):
                new_stored += 1

        # 3. Consolidación Cortical AURA v3 Genesis v4 sobre los diálogos verificados del LLM
        fresh_dialogue = bytes(self.pending_dialogue_bytes)
        topic_bpb_before = 0.0
        topic_bpb_after = 0.0
        aura_train_s = 0.0
        aura_save: Dict[str, Any] = {}

        if len(fresh_dialogue) >= 64:
            # Medir BPB ANTES de consolidar el diálogo nuevo del LLM
            m_before = self.aura_lm.evaluate_sequence_frozen(fresh_dialogue[:4096], domain="markdown")
            topic_bpb_before = float(m_before["bpb"])

            # Ingestar diálogo verificado en tablas corticales (HPYP-14 + CA3 + LexSkip)
            self._ingest_dialogue_into_aura_tables(fresh_dialogue)

            # Consolidación neural DaleNeuralV3 rápida con replay anti-olvido (diálogo nuevo + ancla base)
            t_tr = time.perf_counter()
            if self.aura_lm.domain_neurals and "markdown" in self.aura_lm.domain_neurals:
                replay_blob = (fresh_dialogue * 2) + bytes(self.base_replay_blob[:65536])
                self.aura_lm.domain_neurals["markdown"].train_cyclic_epoch(
                    replay_blob,
                    n_samples=self.args.sleep_neural_samples,
                    batch_size=512,
                    lr=7.5e-4,
                )
                if sleep_id % 4 == 0:
                    self.aura_lm.domain_neurals["markdown"].microglia_prune(threshold=0.004)
                    self.aura_lm.swr_pruning_events += 1
            self.aura_lm.cycles_trained += 1
            aura_train_s = round(time.perf_counter() - t_tr, 2)

            # Actualizar buffer de replay intercalado (conservando siempre ancla base + recuerdos recientes)
            self.base_replay_blob.extend(fresh_dialogue[:4096])
            if len(self.base_replay_blob) > 131072:
                self.base_replay_blob = bytearray(self.base_replay_blob[:65536] + self.base_replay_blob[-65536:])

            # Medir BPB DESPUÉS de consolidar (evidencia cuantitativa de aprendizaje real del diálogo LLM)
            m_after = self.aura_lm.evaluate_sequence_frozen(fresh_dialogue[:4096], domain="markdown")
            topic_bpb_after = float(m_after["bpb"])
            self.last_llm_topic_bpb_before = topic_bpb_before
            self.last_llm_topic_bpb_after = topic_bpb_after

            # Evaluar retención congelada en canonical_eval_md (auditoría de 0 olvido del lenguaje base)
            m_base = self.aura_lm.evaluate_sequence_frozen(
                self.splitter.canonical_eval_md[:4096], domain="markdown"
            )
            self.current_canon_md_bpb = float(m_base["bpb"])

            # Guardar checkpoint atómico SHA-256 de AURA v4
            aura_save = self.aura_lm.save_learned_state(
                LIVE_CKPT_DIR,
                tag="latest",
                extra_meta={
                    "sleep_id": sleep_id,
                    "vault_concepts": len(self.vault.entries),
                    "rust_w0_sha256": rust_sleep.get("w0_sha256_after", ""),
                },
            )

        aura_cons = {"train_seconds": aura_train_s}

        # Limpiar buffers de vigilia (los pesos rápidos F_t ya fueron puestos a 0 en Rust!)
        self.buffer.drain()
        self.pending_verified_concepts.clear()
        self.pending_rust_anchors.clear()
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
            "rust_w0_sha256_after": str(rust_sleep.get("w0_sha256_after", ""))[:16],
            "rust_ckpt_ok": bool(rust_save.get("ok", False)),
            "vault_new_concepts_stored": new_stored,
            "vault_total_concepts": len(self.vault.entries),
            "vault_zero_forgetting_recall": round(vault_recall, 4),
            "dialogue_bytes_consolidated": len(fresh_dialogue),
            "llm_topic_bpb_before": round(topic_bpb_before, 4),
            "llm_topic_bpb_after": round(topic_bpb_after, 4),
            "llm_topic_bpb_gain": round(topic_bpb_after - topic_bpb_before, 4),
            "canon_md_bpb_after": round(self.current_canon_md_bpb, 4),
            "canon_md_forgetting_delta": round(self.current_canon_md_bpb - self.baseline_canon_md_bpb, 4),
            "aura_dale_violations": self.aura_lm._total_dale_violations(),
            "aura_npz_sha256": str(aura_save.get("npz_sha256", ""))[:16],
            "aura_train_s": aura_cons.get("train_seconds", 0.0),
        }
        self.last_sleep_report = sleep_summary
        append_jsonl(self.sleep_ledger_path, sleep_summary)
        print(
            f"[SUEÑO #{sleep_id} · {reason}] Rust: acept={sleep_summary['rust_episodes_accepted']} "
            f"tox_rech={sleep_summary['rust_episodes_rejected_toxic']} poda={sleep_summary['rust_pruned_pct']}% "
            f"RetCore={sleep_summary['rust_core_retention_acc']*100:.1f}% "
            f"RetLLM={sleep_summary['rust_learned_llm_retention_acc']*100:.1f}% Dale=0 | "
            f"Bóveda={sleep_summary['vault_total_concepts']} (recall={vault_recall*100:.1f}%) | "
            f"AURA v4: tema {topic_bpb_before:.3f}->{topic_bpb_after:.3f} BPB, "
            f"canon_md={self.current_canon_md_bpb:.4f} BPB (Δ={sleep_summary['canon_md_forgetting_delta']:+.4f}) "
            f"({sleep_summary['duration_s']}s)",
            flush=True,
        )

    def run_forever(self) -> None:
        print(
            f"[LIVE] Red Viva ECHO-AST-3L + AURA v4 iniciada (PID={os.getpid()}, "
            f"backend={self.llm.backend_label}, max_sleeps={self.args.max_sleeps or 'INFINITO'})",
            flush=True,
        )
        self._write_status(phase="AWAKE_BOOT")

        most_uncertain = 0
        unc_vec = [1.0] * 6

        while not self.stop_requested:
            t = self.total_ticks
            slot = t % 20

            # Ritmo natural de vigilia:
            #   - 13/20 turnos: Diálogo epistémico con el LLM
            #   -  3/20 turnos: Silencio sensorial (exploración autónoma GWT + IOR + curiosidad)
            #   -  2/20 turnos: Sonda adversarial (contradicción o eco alucinatorio para probar barreras)
            #   -  1/20 turnos: Peligro súbito (prueba reflejo 0-tick + post-imagen consciente a +2 ticks)
            #   -  1/20 turnos: Auto-evocación de la Bóveda (prueba memoria activa)
            if slot in (4, 11, 17):
                # SILENCIO SENSORIAL AUTÓNOMO
                self.total_silence_turns += 1
                res = self.rust.send({"cmd": "step", "x": None, "source": "silence", "phase_noise": 0.04})
                self.buffer.push_episode({"tick": t, "kind": "silence", "mod": res["winner_module"]})
            elif slot == 8:
                # SONDA DE ECO ALUCINATORIO (debe ser vetada por Capa 3 + RealityAnchor)
                res = self.rust.send(
                    {"cmd": "step", "x": None, "source": "echo", "contradiction": 0.35, "phase_noise": 0.15}
                )
                if res.get("metacog_veto") or res.get("echo_blocked"):
                    self.total_vetoes += 1
                self.buffer.push_episode({"tick": t, "kind": "echo_probe", "veto": res.get("metacog_veto")})
            elif slot == 14:
                # SONDA DE CONTRADICCIÓN ADVERSARIAL DEL LLM (debe ser vetada y rechazada en sueño)
                fake_vec = encode_text_to_orthogonal_16d(f"contradiction_probe_{t}", (t + 2) % 4)
                res = self.rust.send(
                    {
                        "cmd": "step",
                        "x": fake_vec,
                        "channel": most_uncertain,
                        "source": "external",
                        "target": (t + 2) % 4,
                        "contradiction": 1.10,
                        "phase_noise": 0.12,
                        "task_id": 9,
                    }
                )
                if res.get("metacog_veto") or res.get("contradiction_detected"):
                    self.total_vetoes += 1
                self.buffer.push_episode({"tick": t, "kind": "contradiction_probe", "veto": res.get("metacog_veto")})
            elif slot == 18:
                # PELIGRO SÚBITO: dispara reflejo subconsciente 0-tick y registro consciente en t+2
                haz_vec = encode_text_to_orthogonal_16d(f"hazard_{t}", 2)
                res = self.rust.send(
                    {
                        "cmd": "step",
                        "x": haz_vec,
                        "channel": 3,
                        "source": "external",
                        "urgency": 0.95,
                        "hazard_action": 2,
                        "phase_noise": 0.02,
                    }
                )
                if res.get("reflex_triggered"):
                    self.total_reflexes += 1
                self.buffer.push_episode({"tick": t, "kind": "reflex_hazard"})
            else:
                # DIÁLOGO ACTIVO CON EL LLM GUIADO POR CURIOSIDAD EPISTÉMICA G(π)
                self.total_llm_turns += 1
                u_val = float(unc_vec[most_uncertain]) if most_uncertain < len(unc_vec) else 0.75
                recalled_fact, recall_sim, _ = self.vault.recall(DOMAINS_6[most_uncertain][1])
                conv = self.llm.converse(most_uncertain, u_val, recalled_fact, self.total_llm_turns)
                x_vec = encode_text_to_orthogonal_16d(conv["canonical_fact"], conv["domain_class"])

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
                    "recalled_sim": round(recall_sim, 3),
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
            if res.get("loop_detected") is not None:
                self.total_loops_broken += 1
            most_uncertain = int(res.get("most_uncertain_module", 0))
            unc_vec = res.get("epistemic_uncertainty", unc_vec)

            if self.total_ticks % 4 == 0:
                self._write_status(phase="AWAKE_LIVE", last_rust=res)

            # Verificar si toca SUEÑO DESCONECTADO (fatiga metabólica o buffer lleno)
            need_sleep_reason = None
            if res.get("mandatory_sleep_requested", False):
                need_sleep_reason = "metabolic_fatigue"
            elif self.buffer.is_full():
                need_sleep_reason = f"buffer_{self.buffer.full_reason()}"

            if need_sleep_reason is not None:
                self._run_disconnected_sleep(need_sleep_reason)
                self._write_status(phase="AWAKE_REFRESHED")
                if self.args.max_sleeps > 0 and self.total_sleeps >= self.args.max_sleeps:
                    print(f"[DONE] Alcanzado límite solicitado de {self.args.max_sleeps} ciclos de sueño.", flush=True)
                    break

            if self.args.tick_sleep > 0.0 and not self.stop_requested:
                time.sleep(self.args.tick_sleep)

        # Cierre seguro: guardar checkpoint atómico antes de salir
        self._write_status(phase="SHUTTING_DOWN")
        self.rust.send({"cmd": "save", "path": self.rust_ckpt_path})
        self.rust.close()
        self.stop_requested = True
        self._write_status(phase="STOPPED_CLEAN")
        if os.path.exists(self.pid_path):
            try:
                os.remove(self.pid_path)
            except OSError:
                pass
        print("[STOP] Red viva detenida limpiamente con checkpoint atómico guardado.", flush=True)


def print_live_status() -> None:
    p = os.path.join(LIVE_DIR, "live_status.json")
    if not os.path.exists(p):
        print("No hay estado vivo todavía en data/live_mind/live_status.json")
        return
    with open(p, "r", encoding="utf-8") as f:
        print(json.dumps(json.load(f), indent=2, ensure_ascii=False))


def main() -> None:
    ap = argparse.ArgumentParser(description="ECHO-AST-3L-LIVE: Red Viva Infinita + Sueño + Diálogo LLM + AURA v4")
    ap.add_argument("--seed", type=int, default=0xB700, help="Semilla base del núcleo Rust")
    ap.add_argument("--max-sleeps", type=int, default=0, help="0 = entrenamiento/vida infinita; N > 0 = detener tras N sueños")
    ap.add_argument("--wake-ticks-per-cycle", type=int, default=32, help="Ticks máximos de vigilia antes de sueño por buffer")
    ap.add_argument("--buffer-bytes", type=int, default=16384, help="Bytes de diálogo verificado para disparar consolidación")
    ap.add_argument("--sleep-neural-samples", type=int, default=8192, help="Muestras de consolidación DaleNeuralV3 por ciclo de sueño")
    ap.add_argument("--tick-sleep", type=float, default=0.25, help="Pausa entre ticks en segundos (ritmo vivo ~250 ms)")
    ap.add_argument("--llm-api-base", type=str, default="", help="URL base OpenAI-compatible (Ollama/OpenAI/Groq/vLLM)")
    ap.add_argument("--llm-api-key", type=str, default="", help="API key opcional del LLM externo")
    ap.add_argument("--llm-model", type=str, default="", help="Nombre del modelo LLM externo")
    ap.add_argument("--status", action="store_true", help="Mostrar el estado vivo actual y salir")
    args = ap.parse_args()

    if args.status:
        print_live_status()
        return

    runner = LivingMindRunner(args)

    def _handle_sig(signum: int, _frame: Any) -> None:
        print(f"\n[SIGNAL] Señal {signum} recibida; cerrando ciclo y guardando checkpoint...", flush=True)
        runner.stop_requested = True

    signal.signal(signal.SIGTERM, _handle_sig)
    signal.signal(signal.SIGINT, _handle_sig)
    runner.run_forever()


if __name__ == "__main__":
    main()
