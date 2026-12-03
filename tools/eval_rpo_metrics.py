"""Red-line metrics for the PartyMimic RPO MVP from an evaluate.py --record npz."""

from __future__ import annotations

import argparse
import re

import numpy as np
import torch

from partymimic.kinematics import Kinematics
from partymimic.robot import get_robot
from partymimic.rotations import quat_to_mat
from partymimic.rpo.rpo_constants import DEFAULT_JOINT_POS, actuator_of


def euler(R: np.ndarray):
    roll = np.arctan2(R[..., 2, 1], R[..., 2, 2])
    pitch = np.arcsin(np.clip(-R[..., 2, 0], -1.0, 1.0))
    return roll, pitch


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--record", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    z = np.load(args.record, allow_pickle=True)
    names = [str(x) for x in z["names"]]
    root_p, root_q, q, qd, a = z["root_p"], z["root_quat"], z["q"], z["qd"], z["a"]
    f, alive = z["f"], z["alive"].astype(bool)
    ref_p, ref_R, ref_q = z["ref_root_p"], z["ref_root_R"], z["ref_q"]
    clip_start, clip_len = z["clip_start"], z["clip_len"]
    T, N, J = q.shape
    C = len(names)

    spec = get_robot("rpo")
    kin = Kinematics(spec, "cpu")
    jn = list(spec.joint_names)
    q0 = []
    for n in jn:
        hit = [v for k, v in DEFAULT_JOINT_POS.items() if re.fullmatch(k, n)]
        q0.append(float(hit[0]) if hit else 0.0)
    q0 = np.array(q0)

    idx = {n: jn.index(n) for n in jn}
    knees = [idx["left_knee_joint"], idx["right_knee_joint"]]
    ankles = [idx["left_ankle_pitch_joint"], idx["right_ankle_pitch_joint"]]
    sh_l = [idx[f"left_arm_{x}_joint"] for x in ("pitch", "roll", "yaw")]
    sh_r = [idx[f"right_arm_{x}_joint"] for x in ("pitch", "roll", "yaw")]
    el_l = [idx["left_elbow_pitch_joint"], idx["left_elbow_yaw_joint"]]
    el_r = [idx["right_elbow_pitch_joint"], idx["right_elbow_yaw_joint"]]
    kp = np.array([actuator_of(n)[0] for n in jn])
    kd = np.array([actuator_of(n)[1] for n in jn])

    # FK all steps (vectorized per env)
    tb = list(spec.tracked_bodies)
    foot_b = [tb.index(n) for n in ("left_ankle_roll_link", "right_ankle_roll_link")]
    torso_b = tb.index("torso_link")
    wrist_b = [tb.index(n) for n in ("left_elbow_yaw_link", "right_elbow_yaw_link")]
    ceil = np.zeros((N,), dtype=int)
    for i in range(N):
        ceil[i] = int(alive[:, i].sum())
    pos = np.full((T, N, len(spec.tracked_bodies), 3), np.nan, dtype=np.float64)
    rpos = np.full((T, N, len(spec.tracked_bodies), 3), np.nan, dtype=np.float64)
    with torch.no_grad():
        for i in range(N):
            m = ceil[i]
            if m == 0:
                continue
            R = quat_to_mat(torch.tensor(root_q[:m, i], dtype=torch.float32))
            P = torch.tensor(root_p[:m, i], dtype=torch.float32)
            qq = torch.tensor(q[:m, i], dtype=torch.float32)
            out = kin.forward(P, R, torch.zeros(m, 3), torch.zeros(m, 3), qq,
                              torch.zeros_like(qq))
            pos[:m, i] = out[0].numpy()
            fi = f[:m, i].astype(int)
            Rr = torch.tensor(ref_R[fi], dtype=torch.float32)
            Pr = torch.tensor(ref_p[fi], dtype=torch.float32)
            qr = torch.tensor(ref_q[fi], dtype=torch.float32)
            outr = kin.forward(Pr, Rr, torch.zeros(m, 3), torch.zeros(m, 3), qr,
                               torch.zeros_like(qr))
            rpos[:m, i] = outr[0].numpy()

    # absolute and reference-relative base attitude
    pitch_abs, roll_abs, pitch_rel, roll_rel = [], [], [], []
    for i in range(N):
        m = ceil[i]
        if m < 2:
            continue
        R = quat_to_mat(torch.tensor(root_q[:m, i], dtype=torch.float32)).numpy()
        fi = f[:m, i].astype(int)
        Rr = ref_R[fi]
        roll_a, pitch_a = euler(R)
        Rrel = np.einsum("tji,tjk->tik", Rr, R)
        roll_r, pitch_r = euler(Rrel)
        roll_abs.append(roll_a); pitch_abs.append(pitch_a)
        roll_rel.append(roll_r); pitch_rel.append(pitch_r)
    rms = lambda xs: float(np.degrees(np.sqrt(np.mean(np.concatenate(xs) ** 2))))
    out = {
        "clips": names,
        "fail_rate": float(np.mean(1.0 - alive.sum(0) / np.array([clip_len[i % C] - 1 for i in range(N)]).clip(min=1))),
        "torso_pitch_abs_rms_deg": rms(pitch_abs),
        "torso_roll_abs_rms_deg": rms(roll_abs),
        "torso_pitch_rel_rms_deg": rms(pitch_rel),
        "torso_roll_rel_rms_deg": rms(roll_rel),
    }

    # joint / arm / wrist / ankle / slip per clip
    per_clip = {}
    for c, name in enumerate(names):
        envs = [i for i in range(N) if i % C == c]
        kn, arm, wrist, sat_l, sat_r, slip, prog = [], [], [], [], [], [], []
        shL, shR, elL, elR = [], [], [], []
        for i in envs:
            m = ceil[i]
            prog.append(m / max(int(clip_len[c]) - 1, 1))
            if m < 2:
                continue
            qa = q[:m, i]; fi = f[:m, i].astype(int); qr = ref_q[fi]
            e = qa - qr
            kn.append(e[:, knees])
            shL.append(e[:, sh_l]); shR.append(e[:, sh_r])
            elL.append(e[:, el_l]); elR.append(e[:, el_r])
            arm.append(np.concatenate([e[:, sh_l], e[:, sh_r], e[:, el_l], e[:, el_r]], 1))
            tgt = q0 + 0.25 * a[:m, i]
            tau = kp * (tgt - qa) - kd * qd[:m, i]
            sat_l.append(np.abs(tau[:, ankles[0]])); sat_r.append(np.abs(tau[:, ankles[1]]))
            R = quat_to_mat(torch.tensor(root_q[:m, i], dtype=torch.float32)).numpy()
            for side, wb in enumerate(wrist_b):
                d = np.einsum("tji,tj->ti", R, pos[:m, i, wb] - pos[:m, i, torso_b]) - \
                    np.einsum("tji,tj->ti", ref_R[fi], rpos[:m, i, wb] - rpos[:m, i, torso_b])
                wrist.append(np.linalg.norm(d, axis=1)[:, None] if False else np.linalg.norm(d, axis=1))
            feet = pos[:m, i, foot_b]; h = feet[..., 2]
            contact = h <= (h.min(1, keepdims=True) + 0.02)
            dxy = np.linalg.norm(np.diff(feet[:, :, :2], axis=0) / 0.02, axis=-1)
            slip.append(dxy[contact[1:]])

        deg = lambda x: np.degrees(np.concatenate(x)) if x else np.array([np.nan])
        cm = lambda x: np.concatenate(x) * 100 if x else np.array([np.nan])
        per_clip[name] = {
            "progress": float(np.mean(prog)),
            "knee_err_med_LR": [float(np.nanmedian(np.abs(deg([k[:, [0]] for k in kn])))),
                                float(np.nanmedian(np.abs(deg([k[:, [1]] for k in kn]))))],
            "arm_med_p95": [float(np.nanmedian(np.abs(deg(arm)))),
                            float(np.nanpercentile(np.abs(deg(arm)), 95))],
            "shoulder_med_LR": [float(np.nanmedian(np.abs(deg(shL)))), float(np.nanmedian(np.abs(deg(shR))))],
            "elbow_med_LR": [float(np.nanmedian(np.abs(deg(elL)))), float(np.nanmedian(np.abs(deg(elR))))],
            "wrist_med_p95_cm": [float(np.nanmedian(cm(wrist))), float(np.nanpercentile(cm(wrist), 95))],
            "ankle_sat_LR": [float(np.mean(np.concatenate(sat_l) >= 26.99)),
                             float(np.mean(np.concatenate(sat_r) >= 26.99))],
            "stance_slip_rms": float(np.sqrt(np.mean(np.concatenate(slip).astype(np.float64) ** 2))),
        }
    out["per_clip"] = per_clip
    print(np.round(out["fail_rate"], 3) if isinstance(out["fail_rate"], np.ndarray) else out["fail_rate"])
    print(out)


if __name__ == "__main__":
    main()
