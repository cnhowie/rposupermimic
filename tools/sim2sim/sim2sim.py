#!/usr/bin/env python
"""Native CPU MuJoCo Sim2Sim for the RPO humanoid.

No mjlab / partymimic / torch imports at runtime: only mujoco + numpy +
onnxruntime + yaml (+ glfw lazily for the interactive viewer).

Two deployment modes share one control kernel (200 Hz physics, 50 Hz policy,
explicit PD torque recomputed every physics substep and clipped to the RPO
limits 120 N*m legs/torso, 27 N*m ankles/arms):

  velocity : Stage 2 pure-proprio RSL-RL policy; input = joystick command
             (vx, vy, wz); 5-frame obs-major history (390-d).
  mimic    : PartyMimic 23-DoF full-body tracking policy (+ deploy YAML);
             input = reference motion npz (root pose + 23 joint angles).

Deployment modules included for later real-robot reuse:
  * joint-name -> qposadr/dofadr mapping (never positional slicing),
  * command delay queue in physics substeps (--delay-substeps),
  * optional first-order low-pass on the joint target (--lpf),
  * tilt safety stop (--tilt-stop, default 35 deg) switching to pure damping,
  * 50 Hz black-box log (--log-out npz),
  * headless metrics (JSON) and an interactive viewer (--viewer).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import deque
from pathlib import Path

import mujoco
import mujoco.viewer  # noqa: F401  (passive viewer, optional --viewer path)
import numpy as np
import onnxruntime as ort
import yaml

REPO = Path(__file__).resolve().parents[2]
RPO_XML = REPO / "src" / "partymimic" / "rpo" / "assets" / "rpo_box.xml"

RPO_REPO = Path("/home/hunnit/workspace1/roboto_origin_beyondmimic")
DEFAULT_VEL_ONNX = (
    RPO_REPO
    / "logs/velocity_batches/20261202_142921_stage2_sim2real_proprio/logs/rsl_rl/"
    "rpo_velocity/2026-12-02_15-23-46_stage2_sim2real_proprio_2000/"
    "2026-12-02_15-23-46_stage2_sim2real_proprio_2000.onnx"
)
DEFAULT_VEL_PROFILE = RPO_REPO / "configs/stage2_proprio.yaml"
DEFAULT_MIMIC_ONNX = REPO / "exports/rpo_stage2_legbox_lag14_ft6k.onnx"
DEFAULT_MIMIC_YAML = REPO / "exports/rpo_stage2_legbox_lag14_ft6k_deploy.yaml"

DT = 0.005  # physics timestep (200 Hz)
DECIMATION = 4  # policy at 50 Hz
CTRL_DT = DT * DECIMATION
CLIP_ACTIONS = 5.0
GOAL_FRAMES = 10  # PartyMimic goal_frames (K)
HIST = 10  # PartyMimic policy history (H)


# --------------------------------------------------------------------------- math
def quat_to_mat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def projected_gravity_b(quat: np.ndarray) -> np.ndarray:
    """R^T @ (0, 0, -1): gravity direction in the body frame."""
    return -quat_to_mat(quat)[2, :]


def tilt_deg(quat: np.ndarray) -> float:
    R = quat_to_mat(quat)
    return float(math.degrees(math.acos(float(np.clip(R[2, 2], -1.0, 1.0)))))


def roll_pitch(quats: np.ndarray):
    """Per-step |roll|, |pitch| in degrees from wxyz root quats (N, 4)."""
    q = np.atleast_2d(np.asarray(quats, float))
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    roll = np.degrees(np.abs(np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))))
    pitch = np.degrees(np.abs(np.arcsin(np.clip(2 * (w * y - z * x), -1.0, 1.0))))
    return roll, pitch


def effort_limit(name: str) -> float:
    return 27.0 if any(k in name for k in ("ankle", "arm_", "elbow")) else 120.0


# --------------------------------------------------------------------------- model
def build_model(solver_iters: int = 100, ls_iters: int = 50) -> mujoco.MjModel:
    """Bare rpo_box.xml + flat ground plane (priority 0, feet keep priority 1)."""
    spec = mujoco.MjSpec.from_file(str(RPO_XML))
    g = spec.worldbody.add_geom()
    g.name = "sim2sim_ground"
    g.type = mujoco.mjtGeom.mjGEOM_PLANE
    g.size = [0.0, 0.0, 1.0]
    g.contype = 1
    g.conaffinity = 1
    g.priority = 0
    g.friction = [1.0, 0.005, 0.0001]
    g.solref = [0.02, 1.0]
    model = spec.compile()
    model.opt.timestep = DT
    model.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    model.opt.solver = mujoco.mjtSolver.mjSOL_NEWTON
    model.opt.iterations = solver_iters
    model.opt.ls_iterations = ls_iters
    model.opt.tolerance = 1e-6
    model.opt.cone = mujoco.mjtCone.mjCONE_PYRAMIDAL
    return model


def robot_params(cfg: dict, kind: str):
    """Normalize the Stage-2 profile or PartyMimic deploy YAML into arrays."""
    if kind == "velocity":
        names = list(cfg["joint_names"])
        default = np.asarray(cfg["default_joint_pos"], dtype=np.float64)
        kp = np.asarray(cfg["joint_stiffness"], dtype=np.float64)
        kd = np.asarray(cfg["joint_damping"], dtype=np.float64)
        scale = cfg["action_scale"]
        scale = np.full(len(names), float(scale)) if np.isscalar(scale) else np.asarray(
            [scale[n] for n in names], dtype=np.float64
        )
    else:
        names = list(cfg["policy_joint_names"])
        default = np.asarray([cfg["default_joint_pos"][n] for n in names], dtype=np.float64)
        kp = np.asarray([cfg["joint_kp"][n] for n in names], dtype=np.float64)
        kd = np.asarray([cfg["joint_kd"][n] for n in names], dtype=np.float64)
        scale = np.asarray([cfg["action_scale"][n] for n in names], dtype=np.float64)
    lim = np.asarray([effort_limit(n) for n in names], dtype=np.float64)
    return names, default, kp, kd, scale, lim


class RobotSim:
    """MuJoCo plant + explicit per-substep PD, delay queue, LPF and tilt stop."""

    def __init__(
        self,
        names,
        default,
        kp,
        kd,
        scale,
        lim,
        delay_substeps: int = 0,
        lpf: float = 0.0,
        tilt_stop: float = 35.0,
        solver_iters: int = 100,
        ls_iters: int = 50,
    ):
        self.model = build_model(solver_iters, ls_iters)
        self.data = mujoco.MjData(self.model)
        self.names = list(names)
        self.n = len(names)
        self.default = np.asarray(default, float)
        self.kp = np.asarray(kp, float)
        self.kd = np.asarray(kd, float)
        self.scale = np.asarray(scale, float)
        self.lim = np.asarray(lim, float)
        self.qadr = np.zeros(self.n, dtype=int)
        self.dadr = np.zeros(self.n, dtype=int)
        for i, name in enumerate(self.names):
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if jid < 0:
                raise KeyError(f"joint not in model: {name}")
            self.qadr[i] = int(self.model.jnt_qposadr[jid])
            self.dadr[i] = int(self.model.jnt_dofadr[jid])
        self.free_jid = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_JOINT, "floating_base_joint"
        )
        self.root_qadr = 0 if self.free_jid < 0 else int(self.model.jnt_qposadr[self.free_jid])
        self.root_dadr = 0 if self.free_jid < 0 else int(self.model.jnt_dofadr[self.free_jid])
        self.delay = int(delay_substeps)
        self.lpf = float(lpf)
        self.tilt_stop = float(tilt_stop)
        self.reset(np.array([0.0, 0.0, 0.75]), np.array([1.0, 0.0, 0.0, 0.0]))

    # -- state ---------------------------------------------------------------
    def reset(self, root_pos, root_quat, joints=None):
        d = self.data
        mujoco.mj_resetData(self.model, d)
        d.qpos[self.root_qadr : self.root_qadr + 3] = root_pos
        qn = np.asarray(root_quat, float)
        d.qpos[self.root_qadr + 3 : self.root_qadr + 7] = qn / np.linalg.norm(qn)
        d.qpos[self.qadr] = self.default if joints is None else joints
        d.qvel[:] = 0.0
        d.qfrc_applied[:] = 0.0
        mujoco.mj_forward(self.model, d)
        self.target = self.default.copy()
        self.target_filt = self.default.copy()
        self.delay_buf = deque(
            [self.default.copy() for _ in range(self.delay + 1)],
            maxlen=self.delay + 1,
        )
        self.fallen = False
        self.ctrl_steps = 0

    def state(self):
        d = self.data
        q = d.qpos[self.qadr].copy()
        qd = d.qvel[self.dadr].copy()
        root_pos = d.qpos[self.root_qadr : self.root_qadr + 3].copy()
        root_quat = d.qpos[self.root_qadr + 3 : self.root_qadr + 7].copy()
        ang_vel_b = d.qvel[self.root_dadr + 3 : self.root_dadr + 6].copy()
        lin_vel_w = d.qvel[self.root_dadr : self.root_dadr + 3].copy()
        return {
            "q": q,
            "qd": qd,
            "root_pos": root_pos,
            "root_quat": root_quat,
            "ang_vel_b": ang_vel_b,
            "lin_vel_w": lin_vel_w,
            "g_b": projected_gravity_b(root_quat),
            "tilt": tilt_deg(root_quat),
        }

    # -- one 50 Hz control step (4 physics substeps) --------------------------
    def step_policy(self, action_raw: np.ndarray):
        a = np.clip(np.asarray(action_raw, float), -100.0, 100.0)
        target = self.default + self.scale * a
        if self.lpf > 0.0:
            self.target_filt = self.lpf * self.target_filt + (1.0 - self.lpf) * target
            target = self.target_filt
        applied = target.copy()
        tau = np.zeros(self.n)
        for _ in range(DECIMATION):
            self.delay_buf.append(target)
            applied = self.delay_buf.popleft()
            s = self.state()
            if not self.fallen and s["tilt"] > self.tilt_stop:
                self.fallen = True
            if self.fallen:
                tau = np.clip(-5.0 * s["qd"], -self.lim, self.lim)
            else:
                tau = np.clip(
                    self.kp * (applied - s["q"]) - self.kd * s["qd"], -self.lim, self.lim
                )
            self.data.qfrc_applied[self.dadr] = tau
            mujoco.mj_step(self.model, self.data)
        self.ctrl_steps += 1
        return {"target": applied, "tau": tau, "fallen": self.fallen}


# --------------------------------------------------------------------------- logs
class Logger:
    def __init__(self):
        self.rec = {
            k: []
            for k in (
                "t", "q", "qd", "q_target", "tau", "imu_quat", "imu_ang_vel",
                "root_pos", "root_vel", "tilt", "done",
            )
        }

    def add(self, t, s, out, done):
        self.rec["t"].append(t)
        self.rec["q"].append(s["q"])
        self.rec["qd"].append(s["qd"])
        self.rec["q_target"].append(out["target"])
        self.rec["tau"].append(out["tau"])
        self.rec["imu_quat"].append(s["root_quat"])
        self.rec["imu_ang_vel"].append(s["ang_vel_b"])
        self.rec["root_pos"].append(s["root_pos"])
        self.rec["root_vel"].append(s["lin_vel_w"])
        self.rec["tilt"].append(s["tilt"])
        self.rec["done"].append(bool(done))

    def arrays(self):
        return {k: np.asarray(v) for k, v in self.rec.items() if len(v)}

    def save(self, path: Path):
        arr = self.arrays()
        np.savez_compressed(path, **arr)


def summarize_common(log: dict, mode: str, n_steps: int, names) -> dict:
    t = log["t"]
    tilt = log["tilt"]
    done = log["done"]
    alive = int(np.argmax(done)) + 1 if done.any() else len(t)
    out = {
        "mode": mode,
        "total_steps": int(n_steps),
        "survived_steps": int(min(alive, len(t))),
        "survive_fraction": float(min(alive, len(t)) / max(n_steps, 1)),
        "survived_seconds": float(min(alive, len(t)) * CTRL_DT),
        "fallen": bool(done.any()),
        "max_tilt_deg": float(np.max(tilt)) if len(tilt) else float("nan"),
        "max_pitch_deg": float(roll_pitch(np.asarray(log["imu_quat"]))[1].max()) if len(t) else float("nan"),
        "max_roll_deg": float(roll_pitch(np.asarray(log["imu_quat"]))[0].max()) if len(t) else float("nan"),
        "max_abs_tau": float(np.max(np.abs(log["tau"]))) if len(log["tau"]) else float("nan"),
        "log_steps": int(len(t)),
    }
    tau = log["tau"]
    ank = [i for i, n in enumerate(names) if "ankle" in n]
    if len(ank) and len(tau):
        sat = np.abs(tau[:alive, ank]) >= 26.99
        out["ankle_sat_LR"] = [float(sat[:, 0].mean()), float(sat[:, 1].mean())]
    return out


# --------------------------------------------------------------------------- velocity
def velocity_frame(s: dict, a_prev, cmd, default):
    return {
        "base_ang_vel": np.asarray(s["ang_vel_b"], float),
        "projected_gravity": np.asarray(s["g_b"], float),
        "joint_pos": np.asarray(s["q"], float) - default,
        "joint_vel": np.asarray(s["qd"], float),
        "actions": np.asarray(a_prev, float),
        "command": np.asarray(cmd, float),
    }


class VelocityObs:
    """Deploy obs assembly: fields in profile order, each field stacked oldest -> newest."""

    def __init__(self, prof: dict):
        self.fields = prof["observation_fields"]
        self.stacks = int(prof["frame_stacks"][0])
        self.sources = [f["source"] for f in self.fields]
        self.size = int(prof["onnx"]["input_dim"])
        self.hist = {}

    def reset(self, frame: dict):
        self.hist = {
            s: deque(
                [np.asarray(frame[s], float).copy() for _ in range(self.stacks)],
                maxlen=self.stacks,
            )
            for s in self.sources
        }

    def push(self, frame: dict):
        for s in self.sources:
            self.hist[s].append(np.asarray(frame[s], float).copy())

    def assemble(self) -> np.ndarray:
        out = np.concatenate([np.concatenate(list(self.hist[s])) for s in self.sources])
        assert out.size == self.size, (out.size, self.size)
        return out.astype(np.float32)


def run_velocity(args, cmd0, viewer=None):
    prof_path = Path(args.velocity_profile or DEFAULT_VEL_PROFILE)
    onnx_path = Path(args.onnx or DEFAULT_VEL_ONNX)
    prof = yaml.safe_load(open(prof_path))
    names, default, kp, kd, scale, lim = robot_params(prof, "velocity")
    sim = RobotSim(
        names, default, kp, kd, scale, lim,
        delay_substeps=args.delay_substeps, lpf=args.lpf, tilt_stop=args.tilt_stop,
        solver_iters=args.solver_iters or 10, ls_iters=args.ls_iters or 20,
    )
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_name = prof["onnx"]["input_name"]
    cmd = np.asarray(cmd0, float)
    obs = VelocityObs(prof)
    key = {"cmd": cmd.copy(), "stop": False}
    sim.reset(np.array([0.0, 0.0, 0.75]), np.array([1.0, 0.0, 0.0, 0.0]), default)
    a_prev = np.zeros(len(names))
    obs.reset(velocity_frame(sim.state(), a_prev, cmd, default))

    total = int(round(args.seconds / CTRL_DT))
    logger = Logger()

    def one_step(k):
        nonlocal a_prev
        a = sess.run(None, {in_name: obs.assemble()[None]})[0][0].astype(np.float64)
        a = np.clip(a, -CLIP_ACTIONS, CLIP_ACTIONS)
        out = sim.step_policy(a)
        a_prev = a
        s2 = sim.state()
        logger.add(k * CTRL_DT, s2, out, out["fallen"])
        c = key["cmd"] if viewer is not None else cmd
        obs.push(velocity_frame(s2, a_prev, c, default))
        return out

    if viewer is None:
        for k in range(total):
            out = one_step(k)
            if out["fallen"]:
                break
        log = logger.arrays()
        metrics = summarize_common(log, "velocity", total, names)
        al = int(metrics["survived_steps"])
        # tracked velocity in the heading frame
        q = log["imu_quat"][:al]
        v = log["root_vel"][:al]
        w = log["imu_ang_vel"][:al]
        yaw = np.array([math.atan2(quat_to_mat(x)[1, 0], quat_to_mat(x)[0, 0]) for x in q])
        c, s_ = np.cos(yaw), np.sin(yaw)
        vx = c * v[:, 0] + s_ * v[:, 1]
        vy = -s_ * v[:, 0] + c * v[:, 1]
        wz = w[:, 2]
        metrics.update(
            {
                "cmd": [float(cmd[0]), float(cmd[1]), float(cmd[2])],
                "vx_mean": float(vx.mean()) if len(vx) else float("nan"),
                "vy_mean": float(vy.mean()) if len(vy) else float("nan"),
                "wz_mean": float(wz.mean()) if len(wz) else float("nan"),
                "vx_mae": float(np.mean(np.abs(vx - cmd[0]))) if len(vx) else float("nan"),
                "vy_mae": float(np.mean(np.abs(vy - cmd[1]))) if len(vy) else float("nan"),
                "wz_mae": float(np.mean(np.abs(wz - cmd[2]))) if len(wz) else float("nan"),
            }
        )
        return log, metrics

    # -- interactive viewer ---------------------------------------------------
    import glfw

    def on_key(k):
        if k == glfw.KEY_W:
            key["cmd"][0] = min(key["cmd"][0] + 0.1, 0.8)
        elif k == glfw.KEY_S:
            key["cmd"][0] = max(key["cmd"][0] - 0.1, -0.5)
        elif k == glfw.KEY_D:
            key["cmd"][1] = max(key["cmd"][1] - 0.1, -0.3)
        elif k == glfw.KEY_A:
            key["cmd"][1] = min(key["cmd"][1] + 0.1, 0.3)
        elif k == glfw.KEY_E:
            key["cmd"][2] = min(key["cmd"][2] + 0.1, 0.6)
        elif k == glfw.KEY_Q:
            key["cmd"][2] = max(key["cmd"][2] - 0.1, -0.6)
        elif k == glfw.KEY_SPACE:
            key["cmd"][:] = 0.0
        elif k == glfw.KEY_ESCAPE:
            key["stop"] = True
        print(f"cmd = vx {key['cmd'][0]:+.1f}  vy {key['cmd'][1]:+.1f}  wz {key['cmd'][2]:+.1f}", flush=True)

    print("Viewer keys: W/S vx, A/D vy, Q/E wz, Space stop, Esc quit", flush=True)
    with mujoco.viewer.launch_passive(sim.model, sim.data, key_callback=on_key) as vw:
        with vw.lock():
            vw.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            vw.cam.trackbodyid = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
            vw.cam.distance = 2.7
            vw.cam.azimuth = 135
            vw.cam.elevation = -15
        next_t = time.monotonic()
        k = 0
        while vw.is_running() and not key["stop"]:
            now = time.monotonic()
            if now >= next_t:
                one_step(k)
                k += 1
                next_t = now + CTRL_DT
                vw.sync()
            time.sleep(0.001)
    return logger.arrays(), summarize_common(logger.arrays(), "velocity", max(k, 1), names)


# --------------------------------------------------------------------------- mimic
def load_motion(path: Path):
    z = np.load(path)
    jp = np.asarray(z["joint_pos"], dtype=np.float64)
    root_p = np.asarray(z["body_pos_w"][:, 0], dtype=np.float64)
    root_q = np.asarray(z["body_quat_w"][:, 0], dtype=np.float64)
    root_q = root_q / np.linalg.norm(root_q, axis=-1, keepdims=True)
    return jp, root_p, root_q


def mimic_proprio(s: dict, default, a_prev) -> np.ndarray:
    """PartyMimic proprio (75 = 23 + 23 + 3 + 3 + 23), raw (policy graph scales qd/angvel)."""
    return np.concatenate(
        (
            np.asarray(s["q"], float) - default,
            np.asarray(s["qd"], float),
            np.asarray(s["ang_vel_b"], float),
            np.asarray(s["g_b"], float),
            np.asarray(a_prev, float),
        )
    )


def ref_window(jp, rp, rq, f: int, K: int = GOAL_FRAMES):
    """Reference frames f..f+K+1 (clamped to clip end) -> ONNX ref_joint_pos / ref_root."""
    idx = np.clip(np.arange(f, f + K + 2), None, len(jp) - 1)
    ref_jp = jp[idx].reshape(-1).astype(np.float32)
    ref_root = np.concatenate((rp[idx], rq[idx]), axis=1).reshape(-1).astype(np.float32)
    return ref_jp, ref_root


class MimicObs:
    """10-step history of (proprio 75, robot root quat + ref root quat 8), reset-filled."""

    def __init__(self, H: int = HIST):
        self.H = int(H)
        self.proprio = deque(maxlen=self.H)
        self.quat = deque(maxlen=self.H)

    def reset(self, proprio0, quat0):
        self.proprio = deque([np.asarray(proprio0, float).copy() for _ in range(self.H)], maxlen=self.H)
        self.quat = deque([np.asarray(quat0, float).copy() for _ in range(self.H)], maxlen=self.H)

    def push(self, proprio, quat):
        self.proprio.append(np.asarray(proprio, float).copy())
        self.quat.append(np.asarray(quat, float).copy())

    def inputs(self, jp, rp, rq, f: int, K: int = GOAL_FRAMES) -> dict:
        ref_jp, ref_root = ref_window(jp, rp, rq, f, K)
        return {
            "proprio": np.concatenate(list(self.proprio)).astype(np.float32),
            "root_quat_hist": np.concatenate(list(self.quat)).astype(np.float32),
            "ref_joint_pos": ref_jp,
            "ref_root": ref_root,
        }


def run_mimic(args, onnx_path, yaml_path, motion_paths, viewer=None):
    dep = yaml.safe_load(open(yaml_path))
    names, default, kp, kd, scale, lim = robot_params(dep, "mimic")
    motion_names = list(dep["motion"]["joint_names"])
    if motion_names != names:
        raise ValueError("deploy YAML: motion.joint_names != policy_joint_names")
    K = GOAL_FRAMES
    H = HIST
    n = len(names)
    sim = RobotSim(
        names, default, kp, kd, scale, lim,
        delay_substeps=args.delay_substeps, lpf=args.lpf, tilt_stop=args.tilt_stop,
        solver_iters=args.solver_iters or 100, ls_iters=args.ls_iters or 50,
    )
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_names = [i.name for i in sess.get_inputs()]

    def make_state(jp, rp, rq, speed=1.0):
        sim.reset(rp[0], rq[0], jp[0])
        a_prev = np.zeros(n)
        o = MimicObs(H)
        s = sim.state()
        o.reset(mimic_proprio(s, default, a_prev), np.concatenate((s["root_quat"], rq[0])))
        return {
            "jp": jp, "rp": rp, "rq": rq, "T": len(jp),
            "obs": o, "a_prev": a_prev, "speed": speed,
        }

    def push_obs(st, f):
        s = sim.state()
        st["obs"].push(
            mimic_proprio(s, default, st["a_prev"]),
            np.concatenate((s["root_quat"], st["rq"][f])),
        )

    expected_inputs = {"proprio", "root_quat_hist", "ref_joint_pos", "ref_root"}
    if set(in_names) != expected_inputs:
        raise ValueError(f"unexpected PartyMimic ONNX inputs: {in_names}")

    def step_once(st, f):
        inp = st["obs"].inputs(st["jp"], st["rp"], st["rq"], f, K)
        a = sess.run(None, {name: inp[name] for name in in_names})[0].reshape(-1)
        a = a.astype(np.float64)  # PartyMimic has no +-5.0 action clip (knee 140deg needs a~8.6)
        out = sim.step_policy(a)
        st["a_prev"] = a
        return out

    def rollout(jp, rp, rq, speed, total_steps, log=True):
        st = make_state(jp, rp, rq, speed)
        logger = Logger()
        alive = total_steps
        for k in range(total_steps):
            f = min(int(round(k * speed)), st["T"] - 1)
            if k > 0:
                push_obs(st, f)
            out = step_once(st, f)
            s2 = sim.state()
            if log:
                logger.add(k * CTRL_DT, s2, out, out["fallen"])
            if out["fallen"]:
                alive = k + 1
                break
        log_arr = logger.arrays()
        # ref joint angles for tracking error
        ref_q = np.zeros((len(log_arr["t"]), n))
        for i, tt in enumerate(log_arr["t"]):
            f = min(int(round((tt / CTRL_DT) * speed)), st["T"] - 1)
            ref_q[i] = st["jp"][f]
        return st, log_arr, ref_q, total_steps, alive

    if viewer is None:
        results = []
        for mp in motion_paths:
            mp = Path(mp)
            jp, rp, rq = load_motion(mp)
            T = len(jp)
            total = min(T, int(round(args.max_seconds / CTRL_DT))) if args.max_seconds else T
            st, log, ref_q, total, alive = rollout(jp, rp, rq, args.speed, total)
            log["ref_q"] = ref_q
            metrics = summarize_common(log, "mimic", total, names)
            al = int(metrics["survived_steps"])
            err = np.abs(log["q"][:al] - ref_q[:al])
            kn = [names.index(x) for x in ("left_knee_joint", "right_knee_joint")]
            metrics.update(
                {
                    "motion": mp.stem,
                    "speed": float(args.speed),
                    "knee_err_med_LR_deg": [float(np.degrees(np.median(err[:, i]))) for i in kn]
                    if al else [float("nan")] * 2,
                    "joint_err_med_deg": float(np.degrees(np.median(err))) if al else float("nan"),
                }
            )
            results.append((mp.stem, log, metrics))
        if args.log_out and len(results) == 1:
            np.savez_compressed(args.log_out, **results[0][1])
        elif args.log_out:
            base = Path(args.log_out)
            for name, log, _ in results:
                np.savez_compressed(base.with_name(f"{base.stem}_{name}{base.suffix}"), **log)
        return results

    # -- viewer ---------------------------------------------------------------
    import glfw

    motions = []
    for mp in motion_paths:
        jp, rp, rq = load_motion(Path(mp))
        motions.append((Path(mp).stem, jp, rp, rq))
    state = {"index": 0, "paused": False, "reload": False, "quit": False}

    def reset_current():
        name, jp, rp, rq = motions[state["index"]]
        st = make_state(jp, rp, rq, args.speed)
        print(f"Now playing {name} ({len(jp)} frames, speed {args.speed})", flush=True)
        return st, name

    def on_key(k):
        if k == glfw.KEY_RIGHT:
            state["index"] = (state["index"] + 1) % len(motions)
            state["reload"] = True
        elif k == glfw.KEY_LEFT:
            state["index"] = (state["index"] - 1) % len(motions)
            state["reload"] = True
        elif k == glfw.KEY_SPACE:
            state["paused"] = not state["paused"]
        elif k == glfw.KEY_ESCAPE:
            state["quit"] = True

    print("Viewer keys: Left/Right switch motion, Space pause, Esc quit", flush=True)
    st, current = reset_current()
    with mujoco.viewer.launch_passive(sim.model, sim.data, key_callback=on_key) as vw:
        with vw.lock():
            vw.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            vw.cam.trackbodyid = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
            vw.cam.distance = 2.7
            vw.cam.azimuth = 135
            vw.cam.elevation = -15
        next_t = time.monotonic()
        k = 0
        while vw.is_running() and not state["quit"]:
            if state["reload"]:
                state["reload"] = False
                st, current = reset_current()
                k = 0
                next_t = time.monotonic()
            if state["paused"]:
                time.sleep(0.01)
                continue
            now = time.monotonic()
            if now >= next_t:
                f = min(int(round(k * args.speed)), st["T"] - 1)
                if k > 0:
                    push_obs(st, f)
                step_once(st, f)
                k += 1
                if k >= st["T"]:
                    st, current = reset_current()
                    k = 0
                next_t = now + CTRL_DT
                vw.sync()
            time.sleep(0.001)
    return []


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=("velocity", "mimic"), default="mimic")
    ap.add_argument("--onnx", type=Path, default=None)
    ap.add_argument("--velocity-profile", type=Path, default=None)
    ap.add_argument("--deploy-yaml", type=Path, default=None, help="PartyMimic deploy YAML (mimic)")
    ap.add_argument("--motion", nargs="+", type=Path, default=None, help="reference .npz (mimic)")
    ap.add_argument("--speed", type=float, default=1.0, help="reference playback speed (mimic)")
    ap.add_argument("--max-seconds", type=float, default=0.0,
                    help="mimic: clip length limit in seconds (0 = full clip)")
    ap.add_argument("--cmd", type=str, default="0,0,0", help="velocity mode: vx,vy,wz")
    ap.add_argument("--seconds", type=float, default=8.0, help="velocity mode: rollout length")
    ap.add_argument("--delay-substeps", type=int, default=0,
                    help="command delay in physics substeps of 5 ms (0-4 = 0-20 ms)")
    ap.add_argument("--lpf", type=float, default=0.0,
                    help="first-order target low-pass coefficient (0 = off)")
    ap.add_argument("--tilt-stop", type=float, default=35.0,
                    help="tilt angle (deg) at which pure damping engages")
    ap.add_argument("--solver-iters", type=int, default=None)
    ap.add_argument("--ls-iters", type=int, default=None)
    ap.add_argument("--log-out", type=Path, default=None, help="50 Hz black-box log (.npz)")
    ap.add_argument("--metrics-out", type=Path, default=None, help="metrics JSON")
    ap.add_argument("--viewer", action="store_true", help="open the interactive MuJoCo window")
    args = ap.parse_args()

    headless = not args.viewer
    if args.mode == "velocity":
        cmd = np.asarray([float(x) for x in args.cmd.split(",")], dtype=float)
        if cmd.shape != (3,):
            raise SystemExit("--cmd must be vx,vy,wz")
        if args.viewer:
            run_velocity(args, cmd, viewer=True)
            return
        log, metrics = run_velocity(args, cmd)
        if args.log_out:
            np.savez_compressed(args.log_out, **log)
        if args.metrics_out:
            args.metrics_out.write_text(json.dumps(metrics, indent=1))
        print(json.dumps(metrics, indent=1))
        return

    if not args.motion:
        raise SystemExit("mimic mode needs --motion <ref.npz> [...]")
    if args.onnx is None and args.deploy_yaml is None:
        onnx_path, yaml_path = DEFAULT_MIMIC_ONNX, DEFAULT_MIMIC_YAML
    elif args.deploy_yaml is not None and args.onnx is None:
        yaml_path = Path(args.deploy_yaml)
        stem = yaml_path.name[: -len("_deploy.yaml")] if yaml_path.name.endswith("_deploy.yaml") else yaml_path.stem
        onnx_path = yaml_path.with_name(stem + ".onnx")
    else:
        onnx_path = Path(args.onnx)
        if args.deploy_yaml is not None:
            yaml_path = Path(args.deploy_yaml)
        else:
            yaml_path = onnx_path.with_name(onnx_path.stem + "_deploy.yaml")
            if not yaml_path.exists():
                yaml_path = onnx_path.with_suffix(".yaml")
    if args.viewer:
        run_mimic(args, onnx_path, Path(yaml_path), args.motion, viewer=True)
        return
    results = run_mimic(args, onnx_path, Path(yaml_path), args.motion)
    allm = {}
    for name, log, metrics in results:
        allm[name] = metrics
        if args.log_out and len(results) == 1:
            np.savez_compressed(args.log_out, **log)
    if args.metrics_out:
        args.metrics_out.write_text(json.dumps(allm, indent=1))
    print(json.dumps(allm, indent=1))


if __name__ == "__main__":
    main()
