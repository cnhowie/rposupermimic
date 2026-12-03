"""Launch the RPO leg-box training from the baseline args.json."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
BASE = REPO / "logs/rpo_stage2_recording_split/args.json"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("smoke", "train"), required=True)
    ap.add_argument("--motion-dir", type=Path, required=True)
    ap.add_argument("--log-dir", type=Path, required=True)
    ap.add_argument("--iterations", type=int, required=True)
    ap.add_argument("--ckpt-every", type=int, required=True)
    ap.add_argument("--ckpt-at", default="")
    ap.add_argument("--resume", type=Path, default=None)
    args = ap.parse_args()

    base = json.loads(BASE.read_text())
    if args.mode == "smoke":
        base["log_every"] = 1
    skip = {
        "robot", "motion_dir", "log_dir", "resume", "init", "iterations",
        "ckpt_every", "ckpt_at", "seed",
    }
    cmd = [
        sys.executable, "-u", "-m", "partymimic.train",
        "--robot", "rpo",
        "--motion_dir", str(args.motion_dir),
        "--log_dir", str(args.log_dir),
        "--seed", "0",
        "--iterations", str(args.iterations),
        "--ckpt_every", str(args.ckpt_every),
    ]
    if args.ckpt_at:
        cmd += ["--ckpt_at", args.ckpt_at]
    if args.resume is not None:
        cmd += ["--resume", str(args.resume)]
    for key, value in base.items():
        if key in skip:
            continue
        flag = "--" + key
        if value is None:
            continue
        if isinstance(value, bool):
            if value:
                cmd.append(flag)
            continue
        if value == "" or value == []:
            continue
        cmd += [flag, str(value)]
    print(" ".join(cmd), flush=True)
    args.log_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.setdefault("PYTHONPATH", "src")
    env.setdefault("OMP_NUM_THREADS", "4")
    with open(args.log_dir / "stdout.log", "a") as log:
        subprocess.run(cmd, cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)


if __name__ == "__main__":
    main()
