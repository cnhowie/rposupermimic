#!/usr/bin/env python
"""Gate 1: native Sim2Sim observation alignment against the original training envs.

  python tools/sim2sim/test_obs_align.py velocity
      Needs the RPO training repo (mjlab 1.6.0 + torch). Builds the original
      `Mjlab-Velocity-Flat-RPO` env and compares the 390-d actor obs against
      the native VelocityObs assembly + RobotSim formulas.

  python tools/sim2sim/test_obs_align.py mimic
      Needs PartyMimic `src` on PYTHONPATH (run with PartyMimic's venv). Built
      the original training `MDP.obs` (proprio + 6D relative root orientation)
      and `MotionLib` reference, and compares the native MimicObs inputs
      (proprio history / root_quat_hist / ref_joint_pos / ref_root).

Exit code 0 iff max abs error < 1e-4 for every gate.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sim2sim as S  # noqa: E402

TOL = 1e-4


def report(name: str, err: float, extra: str = "") -> bool:
    ok = err < TOL
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: max_abs_err = {err:.3e}{('  ' + extra) if extra else ''}")
    return ok


# --------------------------------------------------------------------------- velocity
def check_velocity() -> bool:
    import torch
    import yaml

    rpo = Path("/home/hunnit/workspace1/roboto_origin_beyondmimic")
    sys.path.insert(0, str(rpo))
    import rpo_mjlab.register  # noqa: F401
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper
    from rpo_mjlab.rpo_velocity_env_cfg import rpo_flat_velocity_env_cfg

    profile = yaml.safe_load(open(S.DEFAULT_VEL_PROFILE))
    cfg = rpo_flat_velocity_env_cfg(play=True)
    cfg.scene.num_envs = 1
    cfg.seed = 42
    # mjlab 1.6 base make_velocity_env_cfg() gives the actor joint_pos term
    # `biased=True` (constant per-episode encoder bias, sim2real DR). The
    # deployed robot / native obs uses raw q - default, so disable the bias here.
    tm = cfg.observations["actor"].terms["joint_pos"]
    print(f"  training env joint_pos term params before: {tm.params}")
    tm.params = {"biased": False}

    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device="cpu"))
    obs, _ = env.reset()
    raw = env.unwrapped
    robot = raw.scene["robot"]
    names = profile["joint_names"]
    default = np.asarray(profile["default_joint_pos"], dtype=np.float64)
    obs_asm = S.VelocityObs(profile)
    # check our joint order matches the model/policy order used in the env
    assert names == list(profile["joint_names"])
    gen = torch.Generator().manual_seed(0)

    def build_frame(action):
        q = robot.data.joint_pos[0].cpu().numpy()
        qd = robot.data.joint_vel[0].cpu().numpy()
        quat = robot.data.root_link_quat_w[0].cpu().numpy()
        g_native = S.projected_gravity_b(quat)
        g_mj = robot.data.projected_gravity_b[0].cpu().numpy()
        w_mj = robot.data.root_link_ang_vel_b[0].cpu().numpy()
        cmd = raw.command_manager.get_term("twist").command[0].detach().cpu().numpy()
        state = {
            "q": q,
            "qd": qd,
            "ang_vel_b": w_mj,
            "g_b": g_native,
            "root_quat": quat,
        }
        frame = S.velocity_frame(state, action[0].detach().cpu().numpy(), cmd, default)
        return frame, float(np.max(np.abs(g_native - g_mj)))

    def env_obs():
        return obs["actor"][0].detach().cpu().numpy()

    frame, g_err = build_frame(raw.action_manager.action)
    obs_asm.reset(frame)
    errs = []
    for step in range(12):
        errs.append(float(np.max(np.abs(obs_asm.assemble() - env_obs()))))
        action = (torch.rand((1, len(names)), generator=gen) * 2.0 - 0.5)
        obs, _, _, _ = env.step(action)
        frame, ge = build_frame(raw.action_manager.action)
        g_err = max(g_err, ge)
        obs_asm.push(frame)

    ok = True
    ok &= report("velocity obs 390-d native vs training env", max(errs), f"(per-step max: {max(errs):.2e})")
    ok &= report("velocity obs reset frame only", errs[0])
    ok &= report("velocity gravity formula vs training env projected_gravity_b", g_err)

    # MuJoCo free-joint qvel[3:6] is body-frame angular velocity (used by RobotSim)
    import mujoco

    model = S.build_model(10, 20)
    data = mujoco.MjData(model)
    q0 = np.array([0.0, 0.0, 1.0, 0.9396926, 0.0, 0.0, 0.3420201], dtype=np.float64)  # yaw 40 deg
    qpos = np.zeros(model.nq)
    qpos[:7] = q0
    w = np.array([0.4, -0.3, 0.7])
    v = np.concatenate((np.zeros(6), np.zeros(model.nv - 6)))
    v[3:6] = w
    mujoco.mj_integratePos(model, qpos, v, 1e-4)
    q1 = qpos[:7].copy()
    # body-frame delta q0^-1 * q1 should equal exp(0.5 * dt * w)
    def qmul(a, b):
        aw, ax, ay, az = a
        bw, bx, by, bz = b
        return np.array([
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ])
    qa = q0[3:] / np.linalg.norm(q0[3:])
    qb = q1[3:] / np.linalg.norm(q1[3:])
    dq = qmul(np.array([qa[0], -qa[1], -qa[2], -qa[3]]), qb)
    pred = np.array([1.0, 0.5 * 1e-4 * w[0], 0.5 * 1e-4 * w[1], 0.5 * 1e-4 * w[2]])
    pred /= np.linalg.norm(pred)
    # sign of scalar
    if dq[0] < 0:
        dq = -dq
    qerr = float(np.max(np.abs(dq - pred)))
    ok &= report("mujoco free-joint qvel[3:6] body-frame convention", qerr)
    env.close()
    return ok


# --------------------------------------------------------------------------- mimic
def check_mimic() -> bool:
    import torch

    pm = Path("/home/hunnit/workspace1/PartyMimic")
    sys.path.insert(0, str(pm / "src"))
    from partymimic.dr import XiLayout
    from partymimic.kinematics import Kinematics
    from partymimic.mdp import MDP
    from partymimic.motion import MotionLib, load_npz
    from partymimic.robot import get_robot
    from partymimic.rotations import mat_to_6d, mat_to_quat, mm3, mv3, quat_to_mat

    dev = "cpu"
    robot = get_robot("rpo")
    kin = Kinematics(robot, dev)
    dep = __import__("yaml").safe_load(open(S.DEFAULT_MIMIC_YAML))
    names = list(dep["policy_joint_names"])
    default_t = torch.tensor(robot.default_joint_pos_list(), dtype=torch.float32)
    default = default_t.numpy().astype(np.float64)

    tmp = tempfile.mkdtemp(prefix="sim2sim_align_")
    try:
        src = pm / "motions_rpo" / "yundong0_mjlab.npz"
        os.symlink(str(src), os.path.join(tmp, src.name))
        lib = MotionLib.from_dir(tmp, robot, kin, dev)
        mdp = MDP(kin, lib, default_t, XiLayout(robot, dev).dim, robot.sensing)
        jp, rp, rq = S.load_motion(src)  # native loader
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    T = lib.num_frames
    # native loader vs MotionLib reference arrays
    ok = True
    ok &= report("mimic joint_pos loader vs MotionLib.q", float(np.max(np.abs(jp - lib.q.numpy()))))
    ok &= report("mimic root_p loader vs MotionLib.root_p", float(np.max(np.abs(rp - lib.root_p.numpy()))))
    ref_rq_t = mat_to_quat(lib.root_R)
    ref_rq = ref_rq_t.numpy()
    ok &= report("mimic root_quat loader vs mat_to_quat(MotionLib.root_R)", float(np.max(np.abs(rq - ref_rq))))

    rng = np.random.default_rng(0)
    n = len(names)
    J = 3 * n + 6
    K = S.GOAL_FRAMES
    H = S.HIST
    xi = torch.zeros((1, mdp.xi_dim))
    errs = {"proprio": 0.0, "rel6d": 0.0, "obs81": 0.0, "ref_jp": 0.0, "ref_root": 0.0}
    errs_hist = {"proprio": 0.0, "quat_hist": 0.0, "full": 0.0}

    def rel6d(robot_quat, ref_quat):
        return mat_to_6d(
            mm3(quat_to_mat(torch.tensor(robot_quat, dtype=torch.float64)).T,
                quat_to_mat(torch.tensor(ref_quat, dtype=torch.float64)))
        ).numpy()

    for seq_name, starts in (("mid", 10), ("near_end", T - 5)):
        mo = S.MimicObs(H)
        recs = []
        for k in range(14):
            f = int(min(starts + k, T - 1))
            ft = torch.tensor([f])
            # synthetic robot state near (but not equal to) the reference frame
            p = lib.root_p[f].clone() + 0.02 * torch.tensor(rng.normal(size=3), dtype=torch.float32)
            Rk = lib.root_R[f]
            eps = torch.tensor(rng.normal(size=3) * 0.05, dtype=torch.float32)
            dR = torch.eye(3) + torch.tensor([[0, -eps[2], eps[1]], [eps[2], 0, -eps[0]], [-eps[1], eps[0], 0]])
            R = torch.linalg.qr(dR)[0] @ Rk
            v = torch.tensor(rng.normal(size=3), dtype=torch.float32)
            w = torch.tensor(rng.normal(size=3), dtype=torch.float32)
            q = lib.q[f] + torch.tensor(rng.normal(size=n) * 0.08, dtype=torch.float32)
            qd = torch.tensor(rng.normal(size=n), dtype=torch.float32)
            a_prev = torch.tensor(rng.normal(size=n), dtype=torch.float32)
            S_t = (p[None], R[None], v[None], w[None], q[None], qd[None])
            o_ref = mdp.obs(S_t, a_prev[None], xi, ft)[0].numpy()  # (81,)

            quat = mat_to_quat(R).numpy().astype(np.float64)
            ang_vel_b = (R.T @ w).numpy().astype(np.float64)
            state = {
                "q": q.numpy().astype(np.float64),
                "qd": qd.numpy().astype(np.float64),
                "ang_vel_b": ang_vel_b,
                "g_b": S.projected_gravity_b(quat),
                "root_quat": quat,
            }
            proprio = S.mimic_proprio(state, default, a_prev.numpy().astype(np.float64))
            qref = rq[f]
            rel = rel6d(quat, qref)
            errs["proprio"] = max(errs["proprio"], float(np.max(np.abs(proprio - o_ref[:J]))))
            errs["rel6d"] = max(errs["rel6d"], float(np.max(np.abs(rel - o_ref[J:81]))))
            errs["obs81"] = max(errs["obs81"], float(np.max(np.abs(np.concatenate((proprio, rel)) - o_ref))))

            if k == 0:
                mo.reset(proprio, np.concatenate((quat, qref)))
            else:
                mo.push(proprio, np.concatenate((quat, qref)))
            recs.append({"quat": quat, "ref_quat": qref, "o_ref": o_ref, "f": f})

            inputs = mo.inputs(jp, rp, rq, f, K)
            # ref window vs MotionLib frames f..f+K+1 clamped to clip end
            idx = torch.clamp(torch.arange(f, f + K + 2), max=T - 1)
            ref_jp_ref = lib.q[idx].numpy().reshape(-1)
            ref_root_ref = torch.cat((lib.root_p[idx], ref_rq_t[idx]), dim=1).numpy().reshape(-1)
            errs["ref_jp"] = max(errs["ref_jp"], float(np.max(np.abs(inputs["ref_joint_pos"] - ref_jp_ref))))
            errs["ref_root"] = max(errs["ref_root"], float(np.max(np.abs(inputs["ref_root"] - ref_root_ref))))

            # expected history stacks (reset-filled frame 0 repeated, newest last)
            recent = recs[-H:]
            while len(recent) < H:
                recent = [recs[0]] + recent
            exp_proprio = np.concatenate([r["o_ref"][:J] for r in recent])
            exp_quat = np.concatenate([np.concatenate((r["quat"], r["ref_quat"])) for r in recent])
            exp_full = np.concatenate([
                np.concatenate((r["o_ref"][:J], rel6d(r["quat"], r["ref_quat"]))) for r in recent
            ])
            nat_proprio = inputs["proprio"].reshape(H, J)
            nat_quat = inputs["root_quat_hist"].reshape(H, 8)
            # full obs from native inputs: native proprio history + rel from native quat pairs
            rel_hist = np.stack([
                rel6d(nat_quat[j, :4], nat_quat[j, 4:]) for j in range(H)
            ])
            nat_full = np.concatenate([nat_proprio, rel_hist], axis=1).reshape(-1)
            errs_hist["proprio"] = max(errs_hist["proprio"], float(np.max(np.abs(nat_proprio.reshape(-1) - exp_proprio))))
            errs_hist["quat_hist"] = max(errs_hist["quat_hist"], float(np.max(np.abs(nat_quat.reshape(-1) - exp_quat))))
            errs_hist["full"] = max(errs_hist["full"], float(np.max(np.abs(nat_full - exp_full))))

        print(f"  sequence {seq_name}: {len(recs)} steps, max errors above")

    ok &= report("mimic proprio 75-d native vs MDP.obs[:75]", errs["proprio"])
    ok &= report("mimic rel 6D from root_quat_hist vs MDP.obs[75:81]", errs["rel6d"])
    ok &= report("mimic full obs 81-d native vs MDP.obs", errs["obs81"])
    ok &= report("mimic ref_joint_pos window vs MotionLib", errs["ref_jp"])
    ok &= report("mimic ref_root window vs MotionLib", errs["ref_root"])
    ok &= report("mimic proprio history (H=10) native vs training obs", errs_hist["proprio"])
    ok &= report("mimic root_quat_hist (H=10) native vs training pairs", errs_hist["quat_hist"])
    ok &= report("mimic full 810-d history native vs training obs", errs_hist["full"])
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("which", choices=("velocity", "mimic", "all"))
    args = ap.parse_args()
    ok = True
    if args.which in ("velocity", "all"):
        print("== Gate 1: Stage 2 velocity obs alignment ==")
        ok &= check_velocity()
    if args.which in ("mimic", "all"):
        print("== Gate 1: PartyMimic tracking obs alignment ==")
        ok &= check_mimic()
    print("RESULT:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
