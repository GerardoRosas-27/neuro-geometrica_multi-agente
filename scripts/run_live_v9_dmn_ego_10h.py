#!/usr/bin/env python3
"""Orquestador para corridas largas de `QUANTUM-METACOG-DMN-EGO v9.0`
(`MPO-POVM-Zenón v8.1` + `DMN/Ego Predictivo v9.0` + `Qwen2.5-1.5B-Instruct`).

Por defecto: 10 horas de cómputo activo (`36,000 s`), inmune a hibernación de VM,
watchdog con reinicio desde checkpoints `v9` + `dmn_ego_v9_state.json`, reporte
longitudinal y autobiografía del Ego actualizados tras cada ciclo de sueño.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LIVE_DIR = REPO_ROOT / "data" / "live_mind_v9_dmn_ego_10h"
BACKUP_BASE = Path(
    "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/"
    "9e46d9e5-8b9e-41fb-89bd-d43e0c138bc9/scratch/backup_sleep37_v71"
)
LLAMA_SERVER_BIN = Path("/home/antigravity/local_llm/bin/llama-b13171/llama-server")
LLAMA_MODEL_PATH = Path("/home/antigravity/local_llm/models/qwen2.5-1.5b-instruct-q4_k_m.gguf")


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    stat_path = Path(f"/proc/{pid}/stat")
    if not stat_path.exists():
        return False
    try:
        raw = stat_path.read_text(encoding="utf-8")
        state = raw.rsplit(")", 1)[1].strip().split()[0]
        return state != "Z"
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


def current_status(live_dir: Path) -> dict:
    sp = live_dir / "live_status.json"
    if not sp.exists():
        return {}
    try:
        return json.loads(sp.read_text(encoding="utf-8"))
    except Exception:
        return {}


def current_sleeps(live_dir: Path) -> int:
    return int(current_status(live_dir).get("total_sleeps", 0))


def current_last_turn(live_dir: Path) -> int:
    dp = live_dir / "live_dialogue_transcript_v3.jsonl"
    if not dp.exists():
        return 0
    last = 0
    try:
        for line in dp.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                last = max(last, int(json.loads(line).get("turn", 0)))
            except Exception:
                continue
    except Exception:
        return 0
    return last


def count_ego_descriptions(live_dir: Path, baseline_sleeps: int) -> int:
    ep = live_dir / "ego_descriptions_v9_live.jsonl"
    if not ep.exists():
        return 0
    n = 0
    try:
        for line in ep.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                if int(json.loads(line).get("sleep_id", 0)) > baseline_sleeps:
                    n += 1
            except Exception:
                continue
    except Exception:
        return 0
    return n


def run_analyzer(
    live_dir: Path,
    start_epoch: float,
    baseline_sleeps: int,
    baseline_turns: int,
    active_seconds: float,
    tag: str,
) -> None:
    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "analyze_live_v9_dmn_ego_run.py"),
            "--live-dir",
            str(live_dir),
            "--start-epoch",
            str(start_epoch),
            "--baseline-sleeps",
            str(baseline_sleeps),
            "--baseline-turns",
            str(baseline_turns),
            "--active-seconds",
            f"{active_seconds:.1f}",
            "--tag",
            tag,
        ],
        cwd=str(REPO_ROOT),
        check=False,
    )


def start_llama(port: int, llama_f: object) -> subprocess.Popen[bytes]:
    return subprocess.Popen(
        [
            str(LLAMA_SERVER_BIN),
            "-m",
            str(LLAMA_MODEL_PATH),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "-c",
            "2048",
            "-np",
            "1",
            "--cache-ram",
            "128",
            "--no-cache-idle-slots",
            "-t",
            str(max(os.cpu_count() or 4, 2)),
        ],
        stdout=llama_f,
        stderr=subprocess.STDOUT,
    )


def start_live(
    live_dir: Path,
    port: int,
    wake_ticks_per_cycle: int,
    tick_sleep: float,
    live_f: object,
) -> subprocess.Popen[str]:
    live_cmd = [
        sys.executable,
        "-u",
        str(REPO_ROOT / "scripts" / "live_mind_infinite_loop.py"),
        "--live-dir",
        str(live_dir),
        "--arch-mode",
        "v8_mpo_povm",
        "--micelio-mode",
        "meta_champion",
        "--enable-dmn-ego-v9",
        "--llm-api-base",
        f"http://127.0.0.1:{port}/v1",
        "--llm-model",
        "qwen2.5-1.5b-instruct",
        "--llm-max-tokens",
        "96",
        "--wake-ticks-per-cycle",
        str(wake_ticks_per_cycle),
        "--tick-sleep",
        str(tick_sleep),
    ]
    return subprocess.Popen(
        live_cmd,
        cwd=str(REPO_ROOT),
        stdout=live_f,
        stderr=subprocess.STDOUT,
        text=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--duration-seconds", type=int, default=36000)
    ap.add_argument("--port", type=int, default=8091)
    ap.add_argument("--live-dir", type=str, default=str(DEFAULT_LIVE_DIR))
    ap.add_argument("--wake-ticks-per-cycle", type=int, default=60)
    ap.add_argument("--tick-sleep", type=float, default=0.25)
    ap.add_argument("--tag", type=str, default="10h")
    ap.add_argument("--baseline-turns", type=int, default=-1)
    ap.add_argument("--resume-active-seconds", type=float, default=0.0)
    ap.add_argument("--resume-baseline-sleeps", type=int, default=-1)
    ap.add_argument("--attach-llama-pid", type=int, default=0)
    ap.add_argument("--attach-live-pid", type=int, default=0)
    args = ap.parse_args()

    live_dir = Path(args.live_dir)
    protected = (
        (REPO_ROOT / "data" / "live_mind").resolve(),
        (REPO_ROOT / "data" / "live_mind_mpo_v8_10h").resolve(),
    )
    if live_dir.resolve() in protected:
        raise RuntimeError(f"Directorio histórico protegido: {live_dir}")
    seed_isolated_dir_if_needed(live_dir)

    log_path = live_dir / f"run_{args.tag}_v9_dmn_ego.log"
    llama_log = live_dir / f"llama_server_{args.tag}.log"
    done_path = live_dir / f"run_{args.tag}_v9_dmn_ego.done"
    hb_path = live_dir / f"run_{args.tag}_heartbeat.json"
    if done_path.exists():
        done_path.unlink()

    baseline_sleeps = args.resume_baseline_sleeps if args.resume_baseline_sleeps >= 0 else current_sleeps(live_dir)
    baseline_turns = args.baseline_turns if args.baseline_turns >= 0 else current_last_turn(live_dir)
    start_epoch = time.time() - args.resume_active_seconds
    active_seconds = float(args.resume_active_seconds)
    watchdog_restarts = {"llama": 0, "live": 0}
    stop_flag = {"stop": False}

    def _on_sig(_signum: int, _frame: object) -> None:
        stop_flag["stop"] = True

    signal.signal(signal.SIGTERM, _on_sig)
    signal.signal(signal.SIGINT, _on_sig)

    open_mode = "a" if args.resume_active_seconds > 0 else "w"
    llama_f = open(llama_log, open_mode, encoding="utf-8")
    live_f = open(log_path, open_mode, encoding="utf-8")

    srv: subprocess.Popen[bytes] | None = None
    llama_pid = 0
    if args.attach_llama_pid > 0 and _pid_alive(args.attach_llama_pid):
        llama_pid = int(args.attach_llama_pid)
        live_f.write(f"\n[SUPERVISOR] Attached to running llama-server PID={llama_pid}\n")
        live_f.flush()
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
            live_f.write(f"[SUPERVISOR] Attached to running live_mind PID={live_pid}\n")
            live_f.flush()
        else:
            live_proc = start_live(live_dir, args.port, args.wake_ticks_per_cycle, args.tick_sleep, live_f)
            live_pid = int(live_proc.pid)

        last_seen_sleeps = current_sleeps(live_dir)
        prev_t = time.time()
        while not stop_flag["stop"] and active_seconds < args.duration_seconds:
            llama_alive = (srv.poll() is None) if srv is not None else _pid_alive(llama_pid)
            if not llama_alive:
                watchdog_restarts["llama"] += 1
                rc = srv.returncode if srv is not None else "attached_exited"
                live_f.write(
                    f"\n[WATCHDOG] llama-server exited ({rc}), restarting (#{watchdog_restarts['llama']})...\n"
                )
                live_f.flush()
                srv = start_llama(args.port, llama_f)
                llama_pid = int(srv.pid)
                wait_llama(args.port, 60.0)

            live_alive = (live_proc.poll() is None) if live_proc is not None else _pid_alive(live_pid)
            if not live_alive and not stop_flag["stop"]:
                watchdog_restarts["live"] += 1
                rc = live_proc.returncode if live_proc is not None else "attached_exited"
                live_f.write(
                    f"\n[WATCHDOG] live_mind exited ({rc}), restarting from checkpoints (#{watchdog_restarts['live']})...\n"
                )
                live_f.flush()
                time.sleep(3)
                live_proc = start_live(live_dir, args.port, args.wake_ticks_per_cycle, args.tick_sleep, live_f)
                live_pid = int(live_proc.pid)

            time.sleep(20)
            now_t = time.time()
            active_seconds += min(max(now_t - prev_t, 0.0), 30.0)
            prev_t = now_t

            st = current_status(live_dir)
            now_s = int(st.get("total_sleeps", 0))
            if now_s > last_seen_sleeps:
                last_seen_sleeps = now_s
                run_analyzer(live_dir, start_epoch, baseline_sleeps, baseline_turns, active_seconds, args.tag)

            ego = st.get("dmn_ego_v9") or {}
            try:
                hb_path.write_text(
                    json.dumps(
                        {
                            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                            "tag": args.tag,
                            "arch_mode": "v8_mpo_povm+dmn_ego_v9",
                            "version": "QUANTUM-METACOG-DMN-EGO v9.0",
                            "active_seconds": round(active_seconds, 1),
                            "active_hours": round(active_seconds / 3600.0, 3),
                            "wall_elapsed_seconds": round(now_t - start_epoch, 1),
                            "target_duration_seconds": args.duration_seconds,
                            "pct_complete": round(100.0 * min(active_seconds / max(args.duration_seconds, 1), 1.0), 2),
                            "baseline_sleeps": baseline_sleeps,
                            "baseline_turns": baseline_turns,
                            "total_sleeps": now_s,
                            "new_sleeps": max(0, now_s - baseline_sleeps),
                            "total_ticks": int(st.get("total_ticks", 0)),
                            "total_llm_turns": int(st.get("total_llm_turns", 0)),
                            "llm_http_calls_ok": int(st.get("llm_http_calls_ok", 0)),
                            "llm_http_fallbacks": int(st.get("llm_http_fallbacks", 0)),
                            "total_dale_violations": int(st.get("total_dale_violations", 0)),
                            "ego_descriptions_count": count_ego_descriptions(live_dir, baseline_sleeps),
                            "ego_eps_self_mean": ego.get("eps_self_mean"),
                            "ego_action_hit_rate": ego.get("action_hit_rate"),
                            "ego_coherence": ego.get("autobiographical_coherence"),
                            "ego_identity_retention": ego.get("identity_retention"),
                            "ego_eps_social_mean": ego.get("eps_social_mean"),
                            "ego_self_model_sha256": ego.get("self_model_sha256"),
                            "llama_pid": llama_pid,
                            "live_pid": live_pid,
                            "watchdog_restarts": watchdog_restarts,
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
        done_path.write_text(
            json.dumps(
                {
                    "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "tag": args.tag,
                    "arch_mode": "v8_mpo_povm+dmn_ego_v9",
                    "wall_elapsed_seconds": round(time.time() - start_epoch, 1),
                    "active_seconds": round(active_seconds, 1),
                    "active_hours": round(active_seconds / 3600.0, 3),
                    "target_duration_seconds": args.duration_seconds,
                    "baseline_sleeps": baseline_sleeps,
                    "baseline_turns": baseline_turns,
                    "final_sleeps": current_sleeps(live_dir),
                    "ego_descriptions_count": count_ego_descriptions(live_dir, baseline_sleeps),
                    "watchdog_restarts": watchdog_restarts,
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        run_analyzer(live_dir, start_epoch, baseline_sleeps, baseline_turns, active_seconds, args.tag)
        live_f.close()
        llama_f.close()


if __name__ == "__main__":
    main()
