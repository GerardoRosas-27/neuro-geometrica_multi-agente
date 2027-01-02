#!/usr/bin/env python3
"""Orquestador longitudinal para **V9.1 — Ego Falsable** (`10 h` activas por defecto).

Cumple §7 y §8 de `V9_1_Ego_Falsable_Plan.md`:
  - Directorio vivo aislado (`data/live_mind_v9_1_ego_falsable_10h/`).
  - Artefactos estructurados en `artifacts/dmn_ego_v9_1/live_10h/`.
  - Protege `data/live_mind/`, `data/live_mind_mpo_v8_10h/` y `data/live_mind_v9_dmn_ego_10h/`.
  - Registra `config.json`, `environment.json`, `runtime_log.txt`, `restarts.json`,
    y `hourly_snapshots.json` en las horas `0, 1, 2, 4, 6, 8 y 10`.
  - Prohibido reiniciar silenciosamente: todo reinicio queda trazado.
  - Al finalizar genera `sha256_manifest.txt` y ejecuta el analizador independiente.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LIVE_DIR = REPO_ROOT / "data" / "live_mind_v9_1_ego_falsable_10h"
DEFAULT_ART_DIR = REPO_ROOT / "artifacts" / "dmn_ego_v9_1" / "live_10h"
BACKUP_BASE = Path(
    "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/"
    "9e46d9e5-8b9e-41fb-89bd-d43e0c138bc9/scratch/backup_sleep37_v71"
)
LLAMA_SERVER_BIN = Path("/home/antigravity/local_llm/bin/llama-b13171/llama-server")
LLAMA_MODEL_PATH = Path("/home/antigravity/local_llm/models/qwen2.5-1.5b-instruct-q4_k_m.gguf")
SNAPSHOT_HOURS: tuple[float, ...] = (0.0, 1.0, 2.0, 4.0, 6.0, 8.0, 10.0)


def _utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    sp = Path(f"/proc/{pid}/stat")
    if not sp.exists():
        return False
    try:
        return sp.read_text(encoding="utf-8").rsplit(")", 1)[1].strip().split()[0] != "Z"
    except Exception:
        return False


def _stop_pid(pid: int, timeout_s: float) -> None:
    if not _pid_alive(pid):
        return
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    deadline = time.time() + max(1.0, timeout_s)
    while time.time() < deadline:
        if not _pid_alive(pid):
            return
        time.sleep(0.5)
    try:
        os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def _cmd_out(cmd: List[str]) -> str:
    try:
        return subprocess.check_output(cmd, cwd=str(REPO_ROOT), text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"


def _log_runtime(art_dir: Path, msg: str) -> None:
    line = f"[{_utc_now()}] {msg}\n"
    with open(art_dir / "runtime_log.txt", "a", encoding="utf-8") as fh:
        fh.write(line)
        fh.flush()


def seed_isolated_dir_if_needed(live_dir: Path) -> None:
    if (live_dir / "live_status.json").exists():
        return
    if not BACKUP_BASE.exists():
        raise RuntimeError(f"Backup base no encontrado: {BACKUP_BASE}")
    live_dir.mkdir(parents=True, exist_ok=True)
    for item in (
        "live_status.json",
        "sleep_ledger_v3.jsonl",
        "live_dialogue_transcript_v3.jsonl",
        "knowledge_vault_v3.jsonl",
    ):
        src = BACKUP_BASE / item
        if src.exists():
            shutil.copy2(src, live_dir / item)
    ckpt_src = BACKUP_BASE / "checkpoints"
    ckpt_dst = live_dir / "checkpoints"
    if ckpt_src.exists() and not ckpt_dst.exists():
        shutil.copytree(ckpt_src, ckpt_dst)


def wait_llama(port: int, timeout_s: float = 60.0) -> bool:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            time.sleep(0.5)
    return False


def current_status(live_dir: Path) -> Dict[str, Any]:
    sp = live_dir / "live_status.json"
    if not sp.exists():
        return {}
    try:
        return json.loads(sp.read_text(encoding="utf-8"))
    except Exception:
        return {}


def start_llama(port: int, llama_f: Any) -> subprocess.Popen[bytes]:
    return subprocess.Popen(
        [
            str(LLAMA_SERVER_BIN),
            "-m", str(LLAMA_MODEL_PATH),
            "--host", "127.0.0.1",
            "--port", str(port),
            "-c", "2048",
            "-np", "1",
            "--cache-ram", "128",
            "--no-cache-idle-slots",
            "-t", str(max(os.cpu_count() or 4, 2)),
        ],
        stdout=llama_f,
        stderr=subprocess.STDOUT,
    )


def start_live(
    live_dir: Path,
    art_dir: Path,
    port: int,
    wake_ticks_per_cycle: int,
    tick_sleep: float,
    live_f: Any,
) -> subprocess.Popen[str]:
    return subprocess.Popen(
        [
            sys.executable, "-u",
            str(REPO_ROOT / "scripts" / "live_mind_infinite_loop.py"),
            "--live-dir", str(live_dir),
            "--arch-mode", "v8_mpo_povm",
            "--micelio-mode", "meta_champion",
            "--enable-dmn-ego-v9-1",
            "--v9-1-artifacts-dir", str(art_dir),
            "--llm-api-base", f"http://127.0.0.1:{port}/v1",
            "--llm-model", "qwen2.5-1.5b-instruct",
            "--llm-max-tokens", "96",
            "--wake-ticks-per-cycle", str(wake_ticks_per_cycle),
            "--tick-sleep", str(tick_sleep),
        ],
        cwd=str(REPO_ROOT),
        stdout=live_f,
        stderr=subprocess.STDOUT,
        text=True,
    )


def _record_snapshot(
    art_dir: Path,
    label_hour: float,
    active_seconds: float,
    st: Dict[str, Any],
) -> None:
    snap_path = art_dir / "hourly_snapshots.json"
    snaps: List[Dict[str, Any]] = []
    if snap_path.exists():
        try:
            snaps = json.loads(snap_path.read_text(encoding="utf-8"))
        except Exception:
            snaps = []
    ego = st.get("dmn_ego_v9") or {}
    snaps.append(
        {
            "hour_milestone": label_hour,
            "recorded_at": _utc_now(),
            "active_seconds": round(active_seconds, 1),
            "active_hours": round(active_seconds / 3600.0, 3),
            "total_ticks": int(st.get("total_ticks", 0)),
            "total_sleeps": int(st.get("total_sleeps", 0)),
            "total_llm_turns": int(st.get("total_llm_turns", 0)),
            "llm_http_calls_ok": int(st.get("llm_http_calls_ok", 0)),
            "llm_http_fallbacks": int(st.get("llm_http_fallbacks", 0)),
            "total_dale_violations": int(st.get("total_dale_violations", 0)),
            "action_counts": ego.get("action_counts", {}),
            "action_entropy_norm": ego.get("action_entropy_norm"),
            "mean_reward": ego.get("mean_reward"),
            "mean_regret": ego.get("mean_regret"),
            "eps_self_mean": ego.get("eps_self_mean"),
            "action_hit_rate": ego.get("action_hit_rate"),
            "mean_action_nll": ego.get("mean_action_nll"),
            "mean_policy_brier": ego.get("mean_policy_brier"),
            "identity_cosine": ego.get("identity_cosine"),
            "identity_euclid_dist": ego.get("identity_euclid_dist"),
            "drift_state": ego.get("drift_state"),
            "drift_score": ego.get("drift_score"),
            "calibrator_suspect": ego.get("calibrator_suspect"),
            "revision_gate_counts": ego.get("revision_gate_counts", {}),
            "unresolved_contradictions_count": ego.get("unresolved_contradictions_count", 0),
            "heldout_eval_count": ego.get("heldout_eval_count", 0),
        }
    )
    snap_path.write_text(json.dumps(snaps, indent=2, ensure_ascii=False), encoding="utf-8")


def run_analyzer(art_dir: Path, active_seconds: float, target_seconds: int, *, write_docs: bool = True) -> None:
    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "analyze_live_v9_1_ego_falsable.py"),
        "--artifacts-dir", str(art_dir),
        "--active-seconds", f"{active_seconds:.1f}",
        "--target-seconds", str(target_seconds),
    ]
    if not write_docs:
        cmd.append("--no-docs")
    subprocess.run(cmd, cwd=str(REPO_ROOT), check=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--duration-seconds", type=int, default=36000)
    ap.add_argument("--port", type=int, default=8091)
    ap.add_argument("--live-dir", type=str, default=str(DEFAULT_LIVE_DIR))
    ap.add_argument("--artifacts-dir", type=str, default=str(DEFAULT_ART_DIR))
    ap.add_argument("--wake-ticks-per-cycle", type=int, default=60)
    ap.add_argument("--tick-sleep", type=float, default=0.25)
    ap.add_argument("--tag", type=str, default="10h")
    ap.add_argument("--resume-active-seconds", type=float, default=0.0)
    ap.add_argument("--attach-llama-pid", type=int, default=0)
    ap.add_argument("--attach-live-pid", type=int, default=0)
    ap.add_argument("--no-docs", action="store_true")
    args = ap.parse_args()

    live_dir = Path(args.live_dir)
    art_dir = Path(args.artifacts_dir)
    protected = (
        (REPO_ROOT / "data" / "live_mind").resolve(),
        (REPO_ROOT / "data" / "live_mind_mpo_v8_10h").resolve(),
        (REPO_ROOT / "data" / "live_mind_v9_dmn_ego_10h").resolve(),
    )
    if live_dir.resolve() in protected:
        raise RuntimeError(f"Directorio histórico protegido: {live_dir}")

    seed_isolated_dir_if_needed(live_dir)
    art_dir.mkdir(parents=True, exist_ok=True)

    git_commit = _cmd_out(["git", "rev-parse", "--short", "HEAD"])
    git_branch = _cmd_out(["git", "branch", "--show-current"])
    if args.resume_active_seconds <= 0.0:
        (art_dir / "config.json").write_text(
            json.dumps(
                {
                    "created_at": _utc_now(),
                    "version": "QUANTUM-METACOG-EGO-FALSABLE v9.1",
                    "git_commit": git_commit,
                    "git_branch": git_branch,
                    "duration_seconds": int(args.duration_seconds),
                    "port": int(args.port),
                    "live_dir": str(live_dir),
                    "artifacts_dir": str(art_dir),
                    "wake_ticks_per_cycle": int(args.wake_ticks_per_cycle),
                    "tick_sleep": float(args.tick_sleep),
                    "llm_model": "qwen2.5-1.5b-instruct-q4_k_m.gguf",
                    "llm_max_tokens_turn": 96,
                    "llm_max_tokens_ego_sleep": 360,
                    "intervened": False,
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        (art_dir / "environment.json").write_text(
            json.dumps(
                {
                    "recorded_at": _utc_now(),
                    "python_version": sys.version.split()[0],
                    "rustc_version": _cmd_out(["rustc", "--version"]),
                    "platform": platform.platform(),
                    "cpu_count": os.cpu_count(),
                    "llm_model": str(LLAMA_MODEL_PATH.name),
                    "llama_server_bin": str(LLAMA_SERVER_BIN),
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    restarts_path = art_dir / "restarts.json"
    restarts: List[Dict[str, Any]] = []
    if restarts_path.exists():
        try:
            restarts = json.loads(restarts_path.read_text(encoding="utf-8"))
        except Exception:
            restarts = []

    log_path = live_dir / f"run_{args.tag}_v9_1_ego_falsable.log"
    llama_log = live_dir / f"llama_server_{args.tag}.log"
    done_path = live_dir / f"run_{args.tag}_v9_1_ego_falsable.done"
    hb_path = live_dir / f"run_{args.tag}_heartbeat.json"
    if done_path.exists():
        done_path.unlink()

    start_epoch = time.time() - args.resume_active_seconds
    active_seconds = float(args.resume_active_seconds)
    recorded_hours: set[float] = set()
    if (art_dir / "hourly_snapshots.json").exists():
        try:
            for s in json.loads((art_dir / "hourly_snapshots.json").read_text(encoding="utf-8")):
                recorded_hours.add(float(s.get("hour_milestone", -1.0)))
        except Exception:
            pass

    stop_flag = {"stop": False}

    def _on_sig(_s: int, _f: object) -> None:
        stop_flag["stop"] = True

    signal.signal(signal.SIGTERM, _on_sig)
    signal.signal(signal.SIGINT, _on_sig)

    open_mode = "a" if args.resume_active_seconds > 0 else "w"
    llama_f = open(llama_log, open_mode, encoding="utf-8")
    live_f = open(log_path, open_mode, encoding="utf-8")
    _log_runtime(art_dir, f"START V9.1 commit={git_commit} target={args.duration_seconds}s resume={args.resume_active_seconds:.1f}s")

    srv: subprocess.Popen[bytes] | None = None
    llama_pid = 0
    if args.attach_llama_pid > 0 and _pid_alive(args.attach_llama_pid):
        llama_pid = int(args.attach_llama_pid)
        _log_runtime(art_dir, f"ATTACHED llama-server PID={llama_pid}")
    else:
        srv = start_llama(args.port, llama_f)
        llama_pid = int(srv.pid)

    live_proc: subprocess.Popen[str] | None = None
    live_pid = 0
    try:
        if not wait_llama(args.port, 60.0):
            raise RuntimeError("llama-server no respondió en /health")

        if args.attach_live_pid > 0 and _pid_alive(args.attach_live_pid):
            live_pid = int(args.attach_live_pid)
            _log_runtime(art_dir, f"ATTACHED live_mind PID={live_pid}")
        else:
            live_proc = start_live(live_dir, art_dir, args.port, args.wake_ticks_per_cycle, args.tick_sleep, live_f)
            live_pid = int(live_proc.pid)

        if 0.0 not in recorded_hours:
            _record_snapshot(art_dir, 0.0, active_seconds, current_status(live_dir))
            recorded_hours.add(0.0)

        last_seen_sleeps = int(current_status(live_dir).get("total_sleeps", 0))
        prev_t = time.time()
        while not stop_flag["stop"] and active_seconds < args.duration_seconds:
            llama_alive = (srv.poll() is None) if srv is not None else _pid_alive(llama_pid)
            if not llama_alive:
                rc = srv.returncode if srv is not None else "attached_exited"
                restarts.append({"at": _utc_now(), "component": "llama-server", "reason": str(rc), "active_seconds": round(active_seconds, 1)})
                restarts_path.write_text(json.dumps(restarts, indent=2), encoding="utf-8")
                _log_runtime(art_dir, f"RESTART llama-server reason={rc}")
                srv = start_llama(args.port, llama_f)
                llama_pid = int(srv.pid)
                wait_llama(args.port, 60.0)

            live_alive = (live_proc.poll() is None) if live_proc is not None else _pid_alive(live_pid)
            if not live_alive and not stop_flag["stop"]:
                rc = live_proc.returncode if live_proc is not None else "attached_exited"
                restarts.append({"at": _utc_now(), "component": "live_mind", "reason": str(rc), "active_seconds": round(active_seconds, 1)})
                restarts_path.write_text(json.dumps(restarts, indent=2), encoding="utf-8")
                _log_runtime(art_dir, f"RESTART live_mind reason={rc}")
                time.sleep(3)
                live_proc = start_live(live_dir, art_dir, args.port, args.wake_ticks_per_cycle, args.tick_sleep, live_f)
                live_pid = int(live_proc.pid)

            time.sleep(20)
            now_t = time.time()
            active_seconds += min(max(now_t - prev_t, 0.0), 30.0)
            prev_t = now_t

            st = current_status(live_dir)
            now_s = int(st.get("total_sleeps", 0))
            if now_s > last_seen_sleeps:
                last_seen_sleeps = now_s
                run_analyzer(art_dir, active_seconds, args.duration_seconds, write_docs=not args.no_docs)

            hrs = active_seconds / 3600.0
            for mh in SNAPSHOT_HOURS:
                if mh > 0.0 and hrs >= mh and mh not in recorded_hours:
                    _record_snapshot(art_dir, mh, active_seconds, st)
                    recorded_hours.add(mh)
                    _log_runtime(art_dir, f"SNAPSHOT hour={mh}")

            ego = st.get("dmn_ego_v9") or {}
            try:
                hb_path.write_text(
                    json.dumps(
                        {
                            "updated_at": _utc_now(),
                            "version": "QUANTUM-METACOG-EGO-FALSABLE v9.1",
                            "active_seconds": round(active_seconds, 1),
                            "active_hours": round(hrs, 3),
                            "target_duration_seconds": int(args.duration_seconds),
                            "pct_complete": round(100.0 * min(active_seconds / max(args.duration_seconds, 1), 1.0), 2),
                            "total_sleeps": now_s,
                            "total_ticks": int(st.get("total_ticks", 0)),
                            "total_llm_turns": int(st.get("total_llm_turns", 0)),
                            "llm_http_calls_ok": int(st.get("llm_http_calls_ok", 0)),
                            "llm_http_fallbacks": int(st.get("llm_http_fallbacks", 0)),
                            "total_dale_violations": int(st.get("total_dale_violations", 0)),
                            "action_entropy_norm": ego.get("action_entropy_norm"),
                            "action_counts": ego.get("action_counts", {}),
                            "mean_reward": ego.get("mean_reward"),
                            "mean_regret": ego.get("mean_regret"),
                            "eps_self_mean": ego.get("eps_self_mean"),
                            "action_hit_rate": ego.get("action_hit_rate"),
                            "identity_euclid_dist": ego.get("identity_euclid_dist"),
                            "drift_state": ego.get("drift_state"),
                            "drift_score": ego.get("drift_score"),
                            "revision_gate_counts": ego.get("revision_gate_counts", {}),
                            "unresolved_contradictions_count": ego.get("unresolved_contradictions_count", 0),
                            "restarts_count": len(restarts),
                            "llama_pid": llama_pid,
                            "live_pid": live_pid,
                        },
                        indent=2,
                        ensure_ascii=False,
                    ),
                    encoding="utf-8",
                )
            except Exception:
                pass
    finally:
        if live_proc is not None and live_proc.poll() is None:
            live_proc.send_signal(signal.SIGTERM)
            try:
                live_proc.wait(timeout=180)
            except Exception:
                live_proc.kill()
        elif live_pid > 0:
            _stop_pid(live_pid, 180.0)
        if srv is not None and srv.poll() is None:
            srv.send_signal(signal.SIGTERM)
            try:
                srv.wait(timeout=10)
            except Exception:
                srv.kill()
        elif llama_pid > 0:
            _stop_pid(llama_pid, 10.0)

        st_final = current_status(live_dir)
        if args.duration_seconds >= 36000 and active_seconds >= 35990 and 10.0 not in recorded_hours:
            _record_snapshot(art_dir, 10.0, active_seconds, st_final)

        restarts_path.write_text(json.dumps(restarts, indent=2), encoding="utf-8")
        _log_runtime(art_dir, f"FINISH active_seconds={active_seconds:.1f} restarts={len(restarts)}")
        done_path.write_text(
            json.dumps(
                {
                    "finished_at": _utc_now(),
                    "version": "QUANTUM-METACOG-EGO-FALSABLE v9.1",
                    "wall_elapsed_seconds": round(time.time() - start_epoch, 1),
                    "active_seconds": round(active_seconds, 1),
                    "active_hours": round(active_seconds / 3600.0, 3),
                    "target_duration_seconds": int(args.duration_seconds),
                    "is_complete": bool(active_seconds >= args.duration_seconds),
                    "final_sleeps": int(st_final.get("total_sleeps", 0)),
                    "restarts_count": len(restarts),
                    "git_commit": git_commit,
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        run_analyzer(art_dir, active_seconds, args.duration_seconds, write_docs=not args.no_docs)
        live_f.close()
        llama_f.close()


if __name__ == "__main__":
    main()
