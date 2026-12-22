#!/usr/bin/env python3
"""Orquestador daemon para correr `ECHO-AST-3L-LIVE v7.1` exclusivamente con `meta_champion`
y `Qwen2.5-1.5B-Instruct` local durante 10 horas (`36,000s`), actualizando reportes
parciales tras cada ciclo de sueño y cerrando limpiamente con sueño final y análisis.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
LIVE_DIR = REPO_ROOT / "data" / "live_mind"
LLAMA_SERVER_BIN = Path("/home/antigravity/local_llm/bin/llama-b13171/llama-server")
LLAMA_MODEL_PATH = Path("/home/antigravity/local_llm/models/qwen2.5-1.5b-instruct-q4_k_m.gguf")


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


def current_sleeps(live_dir: Path) -> int:
    sp = live_dir / "live_status.json"
    if not sp.exists():
        return 0
    try:
        return int(json.loads(sp.read_text(encoding="utf-8")).get("total_sleeps", 0))
    except Exception:
        return 0


def run_analyzer(live_dir: Path, start_epoch: float, baseline_sleeps: int) -> None:
    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "analyze_live_meta_champion_run.py"),
            "--live-dir",
            str(live_dir),
            "--start-epoch",
            str(start_epoch),
            "--baseline-sleeps",
            str(baseline_sleeps),
        ],
        cwd=str(REPO_ROOT),
        check=False,
    )


def auto_commit_results(branch_expected: str) -> None:
    targets = [
        "artifacts/trilayer_consciousness_v1/live_meta_champion_10h_results.json",
        "docs/trilayer_consciousness_v1/figures/fig11_live_meta_champion_10h.svg",
        "docs/trilayer_consciousness_v1/LIVE_META_CHAMPION_10H_REPORT.md",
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
                "results(live-v7.1): 10h MetaChampion live metacognition run artifacts and report",
            ],
            cwd=str(REPO_ROOT),
            check=False,
        )
        subprocess.run(["git", "push", "origin", branch_expected], cwd=str(REPO_ROOT), check=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--duration-seconds", type=int, default=36000)
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--live-dir", type=str, default=str(LIVE_DIR))
    ap.add_argument("--wake-ticks-per-cycle", type=int, default=60)
    ap.add_argument("--tick-sleep", type=float, default=0.25)
    ap.add_argument("--auto-commit", action="store_true")
    ap.add_argument("--branch", type=str, default="exp/trilayer-live-v7-micelio-hybrid-metacog")
    args = ap.parse_args()

    live_dir = Path(args.live_dir)
    live_dir.mkdir(parents=True, exist_ok=True)
    log_path = live_dir / "run_10h_meta_champion.log"
    llama_log = live_dir / "llama_server_10h.log"
    done_path = live_dir / "run_10h_meta_champion.done"
    if done_path.exists():
        done_path.unlink()

    baseline_sleeps = current_sleeps(live_dir)
    start_epoch = time.time()
    active_seconds = 0.0
    stop_flag = {"stop": False}

    def _on_sig(signum: int, _frame: object) -> None:
        stop_flag["stop"] = True

    signal.signal(signal.SIGTERM, _on_sig)
    signal.signal(signal.SIGINT, _on_sig)

    llama_f = open(llama_log, "w", encoding="utf-8")
    live_f = open(log_path, "w", encoding="utf-8")
    srv = subprocess.Popen(
        [
            str(LLAMA_SERVER_BIN),
            "-m",
            str(LLAMA_MODEL_PATH),
            "--host",
            "127.0.0.1",
            "--port",
            str(args.port),
            "-c",
            "2048",
            "-t",
            str(max(os.cpu_count() or 4, 2)),
        ],
        stdout=llama_f,
        stderr=subprocess.STDOUT,
    )
    live_proc: subprocess.Popen[str] | None = None
    try:
        if not wait_llama(args.port, 60.0):
            raise RuntimeError("llama-server no respondió en /health")

        live_cmd = [
            sys.executable,
            "-u",
            str(REPO_ROOT / "scripts" / "live_mind_infinite_loop.py"),
            "--live-dir",
            str(live_dir),
            "--micelio-mode",
            "meta_champion",
            "--llm-api-base",
            f"http://127.0.0.1:{args.port}/v1",
            "--llm-model",
            "qwen2.5-1.5b-instruct",
            "--llm-max-tokens",
            "96",
            "--wake-ticks-per-cycle",
            str(args.wake_ticks_per_cycle),
            "--tick-sleep",
            str(args.tick_sleep),
        ]
        live_proc = subprocess.Popen(
            live_cmd,
            cwd=str(REPO_ROOT),
            stdout=live_f,
            stderr=subprocess.STDOUT,
            text=True,
        )

        last_seen_sleeps = baseline_sleeps
        prev_t = time.time()
        while not stop_flag["stop"] and active_seconds < args.duration_seconds:
            if live_proc.poll() is not None:
                break
            time.sleep(20)
            now_t = time.time()
            # Acotar dt <= 30s para que pausas de hibernación de VM no consuman el presupuesto de 10h
            active_seconds += min(max(now_t - prev_t, 0.0), 30.0)
            prev_t = now_t
            now_s = current_sleeps(live_dir)
            if now_s > last_seen_sleeps:
                last_seen_sleeps = now_s
                run_analyzer(live_dir, start_epoch, baseline_sleeps)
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
        run_analyzer(live_dir, start_epoch, baseline_sleeps)
        if args.auto_commit:
            auto_commit_results(args.branch)
        done_path.write_text(
            json.dumps(
                {
                    "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "wall_elapsed_seconds": round(time.time() - start_epoch, 1),
                    "active_seconds": round(active_seconds, 1),
                    "target_duration_seconds": args.duration_seconds,
                    "baseline_sleeps": baseline_sleeps,
                    "final_sleeps": current_sleeps(live_dir),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        live_f.close()
        llama_f.close()


if __name__ == "__main__":
    main()
