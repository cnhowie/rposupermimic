"""Evaluate a PartyMimic RPO leg-box run on the strict 30/8 split.

Runs the same protocol as the 30/8 baseline: training-library nominal, held-out
nominal, and held-out under the RPO training randomization with two repeats.
The held-out records are also scored by tools/eval_rpo_metrics.py.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PY = sys.executable


def run(cmd: list[str], log: Path) -> None:
    print("+", " ".join(cmd), flush=True)
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "w") as fh:
        subprocess.run(cmd, cwd=REPO, env={**os.environ, "PYTHONPATH": "src"},
                       stdout=fh, stderr=subprocess.STDOUT, check=True)


def evaluate(ckpt: Path, run_dir: Path, motion_dir: Path, out: Path, log: Path,
             *, dr: bool = False, repeats: int = 1, record: Path | None = None) -> None:
    cmd = [
        PY, "-u", "-m", "partymimic.evaluate",
        "--robot", "rpo",
        "--run_dir", str(run_dir),
        "--ckpt", str(ckpt),
        "--motion_dir", str(motion_dir),
        "--repeats", str(repeats),
        "--out", str(out),
    ]
    if dr:
        cmd += ["--dr_from", "self"]
    if record is not None:
        cmd += ["--record", str(record)]
    run(cmd, log)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--quick", action="store_true", help="held-out nominal + DRx2 only, no records")
    ap.add_argument("--train-dir", type=Path,
                    default=REPO / "data/rpo_stage2_legbox_split/train")
    ap.add_argument("--heldout-dir", type=Path,
                    default=REPO / "data/rpo_stage2_legbox_split/heldout")
    args = ap.parse_args()

    run_dir = args.run_dir.resolve()
    ckpt = args.ckpt.resolve()
    out = run_dir / f"eval_{args.tag}"
    out.mkdir(parents=True, exist_ok=True)

    if not args.quick:
        evaluate(
            ckpt, run_dir, args.train_dir, out / "train_nominal.json",
            out / "train_nominal.log",
        )

    evaluate(
        ckpt, run_dir, args.heldout_dir, out / "heldout_nominal.json",
        out / "heldout_nominal.log",
        record=None if args.quick else out / "heldout_nominal_record.npz",
    )
    evaluate(
        ckpt, run_dir, args.heldout_dir, out / "heldout_dr_self_x2.json",
        out / "heldout_dr_self_x2.log",
        dr=True, repeats=2,
        record=None if args.quick else out / "heldout_dr_self_x2_record.npz",
    )

    if not args.quick:
        for stem in ("heldout_nominal", "heldout_dr_self_x2"):
            rec = out / f"{stem}_record.npz"
            if rec.exists():
                run(
                    [PY, "-u", "tools/eval_rpo_metrics.py", "--record", str(rec)],
                    out / f"{stem}_metrics.log",
                )

    print(out, flush=True)


if __name__ == "__main__":
    main()
