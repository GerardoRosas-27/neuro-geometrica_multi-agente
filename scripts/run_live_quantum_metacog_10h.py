#!/usr/bin/env python3
"""Orquestador daemon para corridas largas de `QUANTUM-METACOG v8.1 (MPO-POVM-Zenón)`
con `Qwen2.5-1.5B-Instruct` local (por defecto 10 horas = 36,000 s de cómputo activo).

Características:
  - Copia aislada desde `backup_sleep37_v71` solo si `--live-dir` no existe aún (nunca toca `data/live_mind/`).
  - `llama-server` acotado con `-c 2048 -np 1 --cache-ram 128 --no-cache-idle-slots`.
  - Presupuesto de cómputo activo (`dt <= 30s` por poll de `20s`) inmune a hibernación de VM.
  - Watchdog con reinicio automático de `llama-server` y `live_mind_infinite_loop.py` desde el último checkpoint `v9`.
  - Heartbeat JSON + reporte longitudinal actualizado tras cada ciclo de sueño + auto-commit opcional.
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
DEFAULT_LIVE_DIR = REPO_ROOT / "data" / "live_mind_mpo_v8_10h"
BACKUP_BASE = Path(
    "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/"
    "9e46d9e5-8b9e-41fb-89bd-d43e0c138bc9/scratch/backup_sleep37_v71"
)
LLAMA_SERVER_BIN = Path("/home/antigravity/local_llm/bin/llama-b13171/llama-server")
LLAMA_MODEL_PATH = Path("/home/antigravity/local_llm/models/qwen2.5-1.5b-instruct-q4_k_m.gguf")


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
            str(REPO_ROOT / "scripts" / "analyze_live_quantum_metacog_run.py"),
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


def auto_commit_results(branch_expected: str, tag: str) -> None:
    targets = [
        f"artifacts/quantum_metacog_v8/live_quantum_metacog_{tag}_results.json",
        f"docs/quantum_metacog_v8/figures/fig14_live_quantum_metacog_{tag}.svg",
        f"docs/quantum_metacog_v8/LIVE_QUANTUM_METACOG_{tag.upper()}_REPORT.md",
    ]
    existing = [t for t in targets if (REPO_ROOT / t).exists()]
    if not existing:
        return
    br = subprocess.run(
        ["git", "rev-parse", "--abbrev-ref", "HEAD"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    if br != branch_expected:
        return
    subprocess.run(["git", "add", *existing], cwd=str(REPO_ROOT), check=False)
    diff = subprocess.run(
        ["git", "diff", "--cached", "--quiet"],
        cwd=str(REPO_ROOT),
        check=False,
    )
    if diff.returncode != 0:
        subprocess.run(
            [
                "git",
                "commit",
                "-m",
                f"results(quantum-metacog-v8.1): {tag} live MPO-POVM-Zeno run artifacts and report",
            ],
            cwd=str(REPO_ROOT),
            check=False,
        )
        subprocess.run(["git", "push", "origin", branch_expected], cwd=str(REPO_ROOT), check=False)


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
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--live-dir", type=str, default=str(DEFAULT_LIVE_DIR))
    ap.add_argument("--wake-ticks-per-cycle", type=int, default=60)
    ap.add_argument("--tick-sleep", type=float, default=0.25)
    ap.add_argument("--tag", type=str, default="10h")
    ap.add_argument("--baseline-turns", type=int, default=-1)
    ap.add_argument("--resume-active-seconds", type=float, default=0.0)
    ap.add_argument("--resume-baseline-sleeps", type=int, default=-1)
    ap.add_argument("--auto-commit", action="store_true")
    ap.add_argument("--branch", type=str, default="exp/quantum-metacog-mpo-povm")
    args = ap.parse_args()

    live_dir = Path(args.live_dir)
    if live_dir.resolve() == (REPO_ROOT / "data" / "live_mind").resolve():
        raise RuntimeError("No se permite sobrescribir data/live_mind/ (archivo histórico v7.1)")
    seed_isolated_dir_if_needed(live_dir)

    log_path = live_dir / f"run_{args.tag}_mpo_v8.log"
    llama_log = live_dir / f"llama_server_{args.tag}.log"
    done_path = live_dir / f"run_{args.tag}_mpo_v8.done"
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
    srv = start_llama(args.port, llama_f)
    live_proc: subprocess.Popen[str] | None = None
    try:
        if not wait_llama(args.port, 60.0):
            raise RuntimeError("llama-server no respondió en /health")

        live_proc = start_live(live_dir, args.port, args.wake_ticks_per_cycle, args.tick_sleep, live_f)

        last_seen_sleeps = baseline_sleeps
        prev_t = time.time()
        while not stop_flag["stop"] and active_seconds < args.duration_seconds:
            if srv.poll() is not None:
                watchdog_restarts["llama"] += 1
                live_f.write(
                    f"\n[WATCHDOG] llama-server exited ({srv.returncode}), restarting (#{watchdog_restarts['llama']})...\n"
                )
                live_f.flush()
                srv = start_llama(args.port, llama_f)
                wait_llama(args.port, 60.0)

            if live_proc is not None and live_proc.poll() is not None and not stop_flag["stop"]:
                watchdog_restarts["live"] += 1
                live_f.write(
                    f"\n[WATCHDOG] live_mind exited ({live_proc.returncode}), restarting from v9 checkpoint (#{watchdog_restarts['live']})...\n"
                )
                live_f.flush()
                time.sleep(3)
                live_proc = start_live(live_dir, args.port, args.wake_ticks_per_cycle, args.tick_sleep, live_f)

            time.sleep(20)
            now_t = time.time()
            active_seconds += min(max(now_t - prev_t, 0.0), 30.0)
            prev_t = now_t

            st = current_status(live_dir)
            now_s = int(st.get("total_sleeps", 0))
            if now_s > last_seen_sleeps:
                last_seen_sleeps = now_s
                run_analyzer(live_dir, start_epoch, baseline_sleeps, baseline_turns, active_seconds, args.tag)

            try:
                hb_path.write_text(
                    json.dumps(
                        {
                            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                            "tag": args.tag,
                            "arch_mode": "v8_mpo_povm",
                            "version": "QUANTUM-METACOG v8.1 (MPO-POVM-Zeno)",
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
                            "llm_http_calls_ok": int(st.get("llm_http_calls_ok", 0)),
                            "llm_http_fallbacks": int(st.get("llm_http_fallbacks", 0)),
                            "total_dale_violations": int(st.get("total_dale_violations", 0)),
                            "watchdog_restarts": watchdog_restarts,
                        },
                        indent=2,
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
        if srv.poll() is None:
            srv.send_signal(signal.SIGTERM)
            try:
                srv.wait(timeout=10)
            except Exception:
                srv.kill()
        done_path.write_text(
            json.dumps(
                {
                    "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "tag": args.tag,
                    "arch_mode": "v8_mpo_povm",
                    "wall_elapsed_seconds": round(time.time() - start_epoch, 1),
                    "active_seconds": round(active_seconds, 1),
                    "active_hours": round(active_seconds / 3600.0, 3),
                    "target_duration_seconds": args.duration_seconds,
                    "baseline_sleeps": baseline_sleeps,
                    "baseline_turns": baseline_turns,
                    "final_sleeps": current_sleeps(live_dir),
                    "watchdog_restarts": watchdog_restarts,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        run_analyzer(live_dir, start_epoch, baseline_sleeps, baseline_turns, active_seconds, args.tag)
        if args.auto_commit:
            auto_commit_results(args.branch, args.tag)
        live_f.close()
        llama_f.close()


if __name__ == "__main__":
    main()
