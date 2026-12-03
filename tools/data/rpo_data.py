"""RPO (23-DoF) R2R CSV -> PartyMimic npz.

    python tools/data/rpo_data.py npz <rpo csv dir> <out dir>

Reads the R2R export (header + `# sample_rate` metadata, columns
`root_x/y/z`, `root_qw/x/y/z`, `dof_<joint>`) and writes the same npz schema as
`rp1_data.py npz`: fps, body_pos_w (T,1,3), body_quat_w (T,1,4), joint_pos (T,23)
in RPO MJCF order. The tracked-body FK is rebuilt from the root + joints at load
time, exactly as PartyMimic's MotionLib does.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import mujoco
import numpy as np

REPO = Path(__file__).resolve().parents[2]
RPO_XML = REPO / "src" / "partymimic" / "rpo" / "assets" / "rpo_box.xml"


def rpo_joints() -> list[str]:
    m = mujoco.MjModel.from_xml_path(str(RPO_XML))
    return [
        m.joint(i).name
        for i in range(m.njnt)
        if m.jnt_type[i] != mujoco.mjtJoint.mjJNT_FREE
    ]


def load_csv(path: Path, joints: list[str]) -> tuple[np.ndarray, float | None]:
    fps = None
    n_meta = 0
    head: list[str] = []
    with open(path) as fh:
        for n_meta, line in enumerate(fh):
            if not line.startswith("#"):
                head = line.strip().split(",")
                break
            if line.startswith("# sample_rate:"):
                fps = float(line.split(":")[1])
    raw = np.loadtxt(path, delimiter=",", skiprows=n_meta + 1, ndmin=2)
    col = {n: i for i, n in enumerate(head)}
    q = raw[:, [col[k] for k in ("root_qw", "root_qx", "root_qy", "root_qz")]]
    q /= np.linalg.norm(q, axis=-1, keepdims=True)
    q *= np.where(q[:, :1] < 0, -1.0, 1.0)
    qpos = np.concatenate(
        (
            raw[:, [col["root_x"], col["root_y"], col["root_z"]]],
            q,
            raw[:, [col[f"dof_{n}"] for n in joints]],
        ),
        -1,
    )
    return qpos, fps


def cmd_npz(src: Path, out: Path) -> None:
    joints = rpo_joints()
    out.mkdir(parents=True, exist_ok=True)
    n = bad = 0
    for f in sorted(src.rglob("*.csv")):
        if f.stat().st_size == 0 or f.with_suffix(".csv.skip").exists():
            bad += 1
            continue
        qpos, fps = load_csv(f, joints)
        if fps is None or len(qpos) < 2 or not np.isfinite(qpos).all():
            bad += 1
            continue
        np.savez(
            out / f"{f.stem}.npz",
            fps=np.array([fps]),
            body_pos_w=qpos[:, None, :3],
            body_quat_w=qpos[:, None, 3:7],
            joint_pos=qpos[:, 7:].astype(np.float32),
        )
        n += 1
    print(f"{n} clips -> {out} | skipped: {bad}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("npz")
    p.add_argument("src", type=Path)
    p.add_argument("out", type=Path)
    a = ap.parse_args()
    if a.cmd == "npz":
        cmd_npz(a.src, a.out)


if __name__ == "__main__":
    main()
