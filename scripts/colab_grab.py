#!/usr/bin/env python3
"""Safe, rate-limited GPU/TPU allocation wrapper for google-colab-cli.

Supports:
- `--auth adc|oauth2` (default: adc, which holds the colaboratory scope)
- `--gpu` (e.g. A100,L4,T4) or `--tpu` (e.g. V6E1,V5E1)
- `--race` concurrent multi-accelerator race: requests all targets in parallel,
  keeps the first one allocated, terminates the rest, and stops any losing
  session that completed server-side so no orphan runtime leaks compute units.
- Upstream-recommended `COLAB_CLI_REQUEST_TIMEOUT=300`, `502/503/504/ReadTimeout`
  retry classification, and post-timeout session reconciliation.
"""

from __future__ import annotations

import argparse
import os
import random
import re
import shutil
import subprocess
import sys
import threading
import time

# Patterns indicating errors that should NOT be retried (auth, tier, quota, bad args).
FATAL_PATTERNS = re.compile(
    r"(unauthorized|forbidden|401|403|invalid_grant|oauth|not logged in|"
    r"no credentials|quota|insufficient|compute unit|not entitled|"
    r"not eligible|subscription|tier|no such option|invalid value|"
    r"unrecognized|already exists|abuse|suspended|blocked)",
    re.IGNORECASE,
)

# Patterns indicating transient capacity/availability or temporary backend errors.
RETRYABLE_PATTERNS = re.compile(
    r"(502|503|504|bad gateway|service unavailable|gateway timeout|"
    r"unavailable|out of resources|capacity|cannot currently connect|"
    r"try again|timed out|timeout|readtimeout|deadline|"
    r"429|too many requests|rate limit|temporarily|resource exhausted)",
    re.IGNORECASE,
)


def ts() -> str:
    return time.strftime("%H:%M:%S")


def find_colab_bin() -> str:
    found = shutil.which("colab")
    if found:
        return found
    local_bin = os.path.expanduser("~/.local/bin/colab")
    if os.path.isfile(local_bin):
        return local_bin
    return "colab"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Retry `colab new` for GPU or TPU with backoff and optional concurrent race."
    )
    parser.add_argument(
        "--gpu",
        default=None,
        help="Comma-separated GPU targets (e.g. 'H100', 'A100,L4,T4'). Can combine with --tpu.",
    )
    parser.add_argument(
        "--tpu",
        default=None,
        help="Comma-separated TPU targets (e.g. 'V6E1,V5E1'). Can combine with --gpu.",
    )
    parser.add_argument(
        "--auth",
        choices=("adc", "oauth2"),
        default="adc",
        help="Colab CLI auth strategy (default: adc).",
    )
    parser.add_argument(
        "-s",
        "--session",
        default="colab-job",
        help="Session name (in --race mode, used as prefix '<session>-<accel>').",
    )
    parser.add_argument(
        "--race",
        action="store_true",
        help="Request all listed accelerators concurrently; keep the first winner and cancel others.",
    )
    parser.add_argument(
        "--high-mem",
        action="store_true",
        help="Pass --high-mem to `colab new` (GPU/CPU only; ignored for V5E1/V6E1).",
    )
    parser.add_argument(
        "--max-rounds",
        type=int,
        default=20,
        help="Maximum retry rounds (default: 20).",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=30.0,
        help="Base delay in seconds between rounds (minimum enforced: 20s).",
    )
    parser.add_argument(
        "--max-delay",
        type=float,
        default=120.0,
        help="Maximum backoff delay in seconds (default: 120).",
    )
    parser.add_argument(
        "--request-timeout",
        type=int,
        default=300,
        help="COLAB_CLI_REQUEST_TIMEOUT in seconds (default: 300).",
    )
    parser.add_argument(
        "--cli-retries",
        type=int,
        default=1,
        help="COLAB_CLI_ASSIGN_RETRIES inside each `colab new` call (default: 1).",
    )
    return parser.parse_args()


def build_env(request_timeout: int, cli_retries: int) -> dict[str, str]:
    env = os.environ.copy()
    env["COLAB_CLI_REQUEST_TIMEOUT"] = str(request_timeout)
    env["COLAB_CLI_ASSIGN_RETRIES"] = str(cli_retries)
    env["COLAB_CLI_RETRY_BACKOFF"] = "10"
    return env


def list_active_sessions(colab_bin: str, auth: str) -> str:
    try:
        p = subprocess.run(
            [colab_bin, "--auth", auth, "sessions"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        return (p.stdout + "\n" + p.stderr).strip()
    except Exception:
        return ""


def stop_session(colab_bin: str, auth: str, session_name: str) -> None:
    try:
        p = subprocess.run(
            [colab_bin, "--auth", auth, "stop", "-s", session_name],
            capture_output=True,
            text=True,
            timeout=45,
        )
        out = (p.stdout + "\n" + p.stderr).strip()
        print(f"[{ts()}] Stopped redundant session '{session_name}' (rc={p.returncode}): {out}", flush=True)
    except Exception as exc:
        print(f"[{ts()}] Warning: failed stopping '{session_name}': {exc}", file=sys.stderr, flush=True)


def session_is_active(sessions_out: str, session_name: str) -> bool:
    if not sessions_out or "No active sessions" in sessions_out:
        return False
    return bool(re.search(rf"(^|\s){re.escape(session_name)}(\s|$)", sessions_out, re.MULTILINE))


def classify_result(returncode: int, output: str) -> str:
    if returncode == 0:
        return "ok"
    if FATAL_PATTERNS.search(output):
        return "fatal"
    if RETRYABLE_PATTERNS.search(output):
        return "retry"
    return "fatal"


def build_new_cmd(
    colab_bin: str,
    auth: str,
    session: str,
    kind: str,
    accel: str,
    high_mem: bool,
) -> list[str]:
    flag = "--tpu" if kind == "tpu" else "--gpu"
    cmd = [colab_bin, "--auth", auth, "new", "-s", session, flag, accel]
    if high_mem and kind == "gpu":
        cmd.append("--high-mem")
    return cmd


def run_sequential(
    colab_bin: str,
    args: argparse.Namespace,
    targets: list[tuple[str, str]],
    env: dict[str, str],
) -> int:
    base_delay = max(args.delay, 20.0)
    sub_timeout = args.request_timeout + 60

    for rnd in range(1, args.max_rounds + 1):
        for kind, accel in targets:
            print(f"[{ts()}] Round {rnd}/{args.max_rounds} - requesting {kind.upper()} {accel} -> '{args.session}' ...", flush=True)
            cmd = build_new_cmd(colab_bin, args.auth, args.session, kind, accel, args.high_mem)
            try:
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=sub_timeout, env=env)
                output = "\n".join(p for p in (proc.stdout, proc.stderr) if p).strip()
                status = classify_result(proc.returncode, output)
            except subprocess.TimeoutExpired:
                sessions_out = list_active_sessions(colab_bin, args.auth)
                if session_is_active(sessions_out, args.session):
                    print(f"[{ts()}] SUCCESS (reconciled after timeout): {accel} -> '{args.session}'", flush=True)
                    print(sessions_out, flush=True)
                    return 0
                status, output = "retry", f"Timed out after {sub_timeout}s."
            except FileNotFoundError:
                print(f"[{ts()}] FATAL: `{colab_bin}` not found.", file=sys.stderr, flush=True)
                return 1

            if status == "ok":
                print(f"[{ts()}] SUCCESS: {accel} allocated to session '{args.session}'.", flush=True)
                if output:
                    print(output, flush=True)
                return 0
            if status == "fatal":
                print(f"[{ts()}] FATAL ({accel}, not retrying):\n{output}", file=sys.stderr, flush=True)
                return 1

            backoff = min(args.max_delay, base_delay * (1.2 ** min(rnd - 1, 6)))
            sleep_s = backoff + random.uniform(0, 8.0)
            print(f"[{ts()}] Unavailable ({accel}): {output[-260:]}", flush=True)
            print(f"[{ts()}] Sleeping {sleep_s:.1f}s before next attempt...", flush=True)
            time.sleep(sleep_s)

    print(f"Failed to allocate any of {targets} after {args.max_rounds} rounds.", file=sys.stderr)
    return 1


def run_race(
    colab_bin: str,
    args: argparse.Namespace,
    targets: list[tuple[str, str]],
    env: dict[str, str],
) -> int:
    """Concurrently race all accelerators (mixed TPU/GPU supported); keep first winner, stop losers."""
    base_delay = max(args.delay, 20.0)
    sub_timeout = args.request_timeout + 60
    names = [f"{k.upper()}:{a}" for k, a in targets]

    for rnd in range(1, args.max_rounds + 1):
        print(
            f"[{ts()}] Round {rnd}/{args.max_rounds} [RACE] - concurrently requesting {', '.join(names)} ...",
            flush=True,
        )
        lock = threading.Lock()
        winner: dict[str, str] = {}
        procs: dict[str, subprocess.Popen[str]] = {}
        results: dict[str, tuple[str, str]] = {}
        session_map = {accel: f"{args.session}-{accel.lower()}" for _, accel in targets}

        def worker(kind: str, accel: str) -> None:
            sess = session_map[accel]
            cmd = build_new_cmd(colab_bin, args.auth, sess, kind, accel, args.high_mem)
            try:
                proc = subprocess.Popen(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    env=env,
                )
            except FileNotFoundError:
                with lock:
                    results[accel] = ("fatal", f"`{colab_bin}` not found.")
                return

            with lock:
                if winner:
                    proc.terminate()
                    results[accel] = ("cancelled", "another accelerator already won")
                    return
                procs[accel] = proc

            try:
                stdout, stderr = proc.communicate(timeout=sub_timeout)
                output = "\n".join(p for p in (stdout, stderr) if p).strip()
                status = classify_result(proc.returncode, output)
            except subprocess.TimeoutExpired:
                proc.terminate()
                try:
                    proc.communicate(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.communicate()
                status, output = "retry", f"Timed out after {sub_timeout}s."

            with lock:
                if winner:
                    results[accel] = ("late_win" if status == "ok" else "cancelled", output)
                    return
                if status == "ok":
                    winner["accel"] = accel
                    winner["kind"] = kind
                    winner["session"] = sess
                    winner["output"] = output
                    results[accel] = ("ok", output)
                    for other_acc, other_proc in procs.items():
                        if other_acc != accel and other_proc.poll() is None:
                            other_proc.terminate()
                else:
                    results[accel] = (status, output)

        threads = [threading.Thread(target=worker, args=(k, a), daemon=True) for k, a in targets]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        sessions_out = list_active_sessions(colab_bin, args.auth)
        if not winner:
            for kind, accel in targets:
                sess = session_map[accel]
                if session_is_active(sessions_out, sess):
                    winner["accel"] = accel
                    winner["kind"] = kind
                    winner["session"] = sess
                    winner["output"] = sessions_out
                    break

        if winner:
            win_acc = winner["accel"]
            win_sess = winner["session"]
            time.sleep(2.0)
            sessions_out = list_active_sessions(colab_bin, args.auth)
            for _, accel in targets:
                sess = session_map[accel]
                if accel != win_acc and session_is_active(sessions_out, sess):
                    stop_session(colab_bin, args.auth, sess)
            print(
                f"[{ts()}] SUCCESS [RACE WINNER]: {winner['kind'].upper()}:{win_acc} allocated to session '{win_sess}'.",
                flush=True,
            )
            if winner.get("output"):
                print(winner["output"], flush=True)
            return 0

        fatal_msgs = [(a, msg) for a, (st, msg) in results.items() if st == "fatal"]
        if len(fatal_msgs) == len(targets):
            for a, msg in fatal_msgs:
                print(f"[{ts()}] FATAL ({a}):\n{msg}", file=sys.stderr, flush=True)
            return 1

        for _, accel in targets:
            st, msg = results.get(accel, ("unknown", ""))
            print(f"[{ts()}] {accel} ({st}): {msg[-240:]}", flush=True)

        backoff = min(args.max_delay, base_delay * (1.2 ** min(rnd - 1, 6)))
        sleep_s = backoff + random.uniform(0, 8.0)
        print(f"[{ts()}] Sleeping {sleep_s:.1f}s before next race round...", flush=True)
        try:
            time.sleep(sleep_s)
        except KeyboardInterrupt:
            print("\nCancelled by user.", flush=True)
            return 130

    print(f"Failed to allocate any of {names} after {args.max_rounds} race rounds.", file=sys.stderr)
    return 1


def main() -> int:
    args = parse_args()
    targets: list[tuple[str, str]] = []
    if args.tpu:
        targets.extend(("tpu", x.strip().upper()) for x in args.tpu.split(",") if x.strip())
    if args.gpu:
        targets.extend(("gpu", x.strip().upper()) for x in args.gpu.split(",") if x.strip())
    if not targets:
        targets = [("gpu", x) for x in ("A100", "L4", "T4")]

    colab_bin = find_colab_bin()
    env = build_env(args.request_timeout, args.cli_retries)
    mode = "CONCURRENT RACE" if (args.race and len(targets) > 1) else "SEQUENTIAL"
    target_str = ", ".join(f"{k.upper()}:{a}" for k, a in targets)
    print(
        f"Targets: {target_str} | Mode: {mode} | Auth: {args.auth} | Session: {args.session}",
        flush=True,
    )

    if args.race and len(targets) > 1:
        return run_race(colab_bin, args, targets, env)
    return run_sequential(colab_bin, args, targets, env)


if __name__ == "__main__":
    raise SystemExit(main())
