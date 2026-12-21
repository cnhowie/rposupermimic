#!/usr/bin/env python
"""Native CPU MuJoCo Sim2Sim for the RPO humanoid.

No mjlab / partymimic / torch imports at runtime: only mujoco + numpy +
onnxruntime + yaml (+ glfw lazily for the interactive viewer).

Four deployment modes share one control kernel (200 Hz physics, 50 Hz policy,
explicit PD torque recomputed every physics substep and clipped to the RPO
limits 120 N*m legs/torso, 27 N*m ankles/arms):

  velocity : Stage 2 pure-proprio RSL-RL policy; input = joystick command
             (vx, vy, wz); 5-frame obs-major history (390-d).
  amp      : RPO-AMP PPO-AMP locomotion policy (default + checkpoints/rpo_amp_v6_unified.yaml);
             input = joystick command (vx, vy, wz); 3-frame term-major history (234-d),
             no action clipping (matches AmpEnvCfg / runner clip_actions=None).
  mimic    : PartyMimic 23-DoF full-body tracking policy (+ deploy YAML);
             input = reference motion npz (root pose + 23 joint angles).
  hybrid   : unified AMP <-> SuperMimic controller on one MjData (no reset),
             unified official runtime contact (91 geoms: condim=4,
             friction=[0.9,0.2,0.2], solref=[0.001,2.0],
             solimp=[0.9,0.95,0.001,0.5,2.0], priority=0, 8 excludes),
             stand gate, heading-aligned reference, raw/blended/executed targets
             and two-level safety; see hybrid_controller.py / unified_physics.py.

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
import hashlib
import json
import math
import os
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
_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
import unified_physics as UP  # noqa: E402
from hybrid_controller import (  # noqa: E402
    COMMAND_LIMITS_DICT as HYBRID_CMD_LIMITS,
    COMMAND_AXIS_NAMES as HYBRID_CMD_AXIS_NAMES,
    clamp_user_cmd as clamp_hybrid_user_cmd,
)

RPO_XML = REPO / "src" / "partymimic" / "rpo" / "assets" / "rpo_capsule_official.xml"
RPO_CAPSULE_V1_XML = REPO / "src" / "partymimic" / "rpo" / "assets" / "rpo_capsule_v1.xml"
RPO_BOX_XML = REPO / "src" / "partymimic" / "rpo" / "assets" / "rpo_box.xml"

# Stage-2 velocity mode is external to this repository: pass --onnx / --velocity-profile,
# or point PARTYMIMIC_STAGE2_REPO at the companion Stage-2 RPO workspace.
RPO_REPO = Path(os.environ.get("PARTYMIMIC_STAGE2_REPO", REPO.parent / "roboto_origin_beyondmimic"))
DEFAULT_VEL_ONNX = (
    RPO_REPO
    / "logs/velocity_batches/20261202_142921_stage2_sim2real_proprio/logs/rsl_rl/"
    "rpo_velocity/2026-12-02_15-23-46_stage2_sim2real_proprio_2000/"
    "2026-12-02_15-23-46_stage2_sim2real_proprio_2000.onnx"
)
DEFAULT_VEL_PROFILE = RPO_REPO / "configs/stage2_proprio.yaml"
DEFAULT_MIMIC_ONNX = REPO / "checkpoints/rpo_stage2_v6_capsule_30k.onnx"
DEFAULT_MIMIC_YAML = REPO / "checkpoints/rpo_stage2_v6_capsule_30k.yaml"
DEFAULT_AMP_ONNX = REPO / "checkpoints/rpo_amp_v6_unified.onnx"
DEFAULT_AMP_YAML = REPO / "checkpoints/rpo_amp_v6_unified.yaml"
DEFAULT_HYBRID_AMP_YAML = REPO / "checkpoints/rpo_amp_v6_unified.yaml"
DEFAULT_HYBRID_MIMIC_YAML = REPO / "checkpoints/rpo_stage2_v6_capsule_30k.yaml"
EXPECTED_AMP_V6_ONNX_SHA256 = "691571c7e82f07a9833f5a61b4ae3e632eb52cbd0de81970e3d1fc82ec336214"
EXPECTED_MIMIC_V6_ONNX_SHA256 = "1ab2d542087b1e92cc4b15744a39fbcc4aa43f455caf9b064e8d12534d02bf39"
EXPECTED_OFFICIAL_XML_SHA256 = UP.OFFICIAL_XML_SHA256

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


def _sha256_file(path) -> str | None:
    p = Path(path)
    if not p.is_file():
        return None
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _make_ort_session(onnx_path):
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])
    meta = {
        "onnx_path": str(Path(onnx_path).resolve()),
        "onnx_sha256": _sha256_file(onnx_path),
        "intra_op_num_threads": 1,
        "inter_op_num_threads": 1,
        "providers": ["CPUExecutionProvider"],
    }
    return sess, meta


def runtime_physics_metadata(sim, onnx_path=None, ort_meta=None):
    """Record actual XML/ONNX hashes and compiled official contact facts for any mode."""
    xml_path = Path(getattr(sim, "xml_path", RPO_XML)).resolve()
    out = {
        "xml": str(xml_path),
        "xml_sha256": _sha256_file(xml_path),
    }
    if onnx_path is not None:
        out["onnx"] = str(Path(onnx_path).resolve())
        out["onnx_sha256"] = _sha256_file(onnx_path)
    if ort_meta is not None:
        out["ort_session"] = dict(ort_meta)
    try:
        info = UP.validate_unified_official(sim.model)
        out["frozen_contact"] = UP.frozen_contact_metrics(info)
    except Exception as exc:
        out["frozen_contact"] = None
        out["official_contact_validation_error"] = str(exc)
    return out


# --------------------------------------------------------------------------- model
def build_model(solver_iters: int = 100, ls_iters: int = 50, xml_path: Path | None = None) -> mujoco.MjModel:
    """RPO MJCF + flat ground plane.

    Production default XML is ``rpo_capsule_official.xml`` with explicit official
    ground contact parameters (condim=4, friction=[0.9,0.2,0.2], solref=[0.001,2.0],
    solimp official default, priority=0, margin=0, gap=0).  Legacy XMLs
    (rpo_capsule_v1.xml / rpo_box.xml) are only loaded when explicitly passed via
    ``--xml`` (explicit CLI fallback).
    """
    xml_actual = Path(xml_path) if xml_path is not None else RPO_XML
    spec = mujoco.MjSpec.from_file(str(xml_actual))
    g = spec.worldbody.add_geom()
    g.name = UP.OFFICIAL_GROUND_NAME
    g.type = mujoco.mjtGeom.mjGEOM_PLANE
    g.size = [0.0, 0.0, 1.0]
    g.contype = 1
    g.conaffinity = 1
    g.condim = int(UP.OFFICIAL_CONDIM)
    g.priority = int(UP.OFFICIAL_PRIORITY)
    g.friction = list(UP.OFFICIAL_FRICTION)
    g.solref = list(UP.OFFICIAL_SOLREF)
    g.solimp = list(UP.OFFICIAL_SOLIMP)
    g.margin = float(UP.OFFICIAL_MARGIN)
    g.gap = float(UP.OFFICIAL_GAP)
    model = spec.compile()
    model.opt.timestep = DT
    model.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    model.opt.solver = mujoco.mjtSolver.mjSOL_NEWTON
    model.opt.iterations = solver_iters
    model.opt.ls_iterations = ls_iters
    model.opt.tolerance = 1e-6
    model.opt.cone = mujoco.mjtCone.mjCONE_PYRAMIDAL
    if xml_actual.resolve() == RPO_XML.resolve():
        # Same official contact entry for every production mode / viewer / headless.
        UP.apply_unified_official(model)
    return model


def robot_params(cfg: dict, kind: str):
    """Normalize the Stage-2 profile or PartyMimic deploy YAML into arrays."""
    if kind in ("velocity", "amp"):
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
        xml_path: Path | None = None,
    ):
        self.xml_path = Path(xml_path) if xml_path is not None else RPO_XML
        self.model = build_model(solver_iters, ls_iters, self.xml_path)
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
        self.reset_count = 0
        self.reset(np.array([0.0, 0.0, 0.75]), np.array([1.0, 0.0, 0.0, 0.0]))

    # -- state ---------------------------------------------------------------
    def reset(self, root_pos, root_quat, joints=None):
        self.reset_count += 1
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
        self.safety_invalid = False
        self.last_substep_fault_reason = None
        # Ground-truth diagnostics only: never used for control/safety latching.
        self.diag_root_pos_finite = True
        self.diag_lin_vel_w_finite = True
        self.diag_root_pos_nonfinite_count = 0
        self.diag_lin_vel_w_nonfinite_count = 0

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

    def resync_targets(self, q=None):
        """Synchronize target/LPF/command-delay queues to current measured q.

        Called only by explicit hard-safety re-arm; clears any pre-fault old target
        so a delayed/LPF path cannot replay it on the first post-rearm tick.
        """
        if q is None:
            q = self.state()["q"]
        q = np.asarray(q, dtype=np.float64).copy()
        if q.shape != (self.n,) or not np.isfinite(q).all():
            raise ValueError("resync_targets requires finite current joint positions")
        self.target = q.copy()
        self.target_filt = q.copy()
        self.delay_buf = deque([q.copy() for _ in range(self.delay + 1)], maxlen=self.delay + 1)
        return q.copy()

    def _update_sim_diagnostics(self, s):
        """Simulation-layer truth diagnostics; strictly not part of control latching."""
        rp = np.asarray(s.get("root_pos", np.array([np.nan])), dtype=np.float64)
        lv = np.asarray(s.get("lin_vel_w", np.array([np.nan])), dtype=np.float64)
        rp_ok = bool(rp.size > 0 and np.isfinite(rp).all())
        lv_ok = bool(lv.size > 0 and np.isfinite(lv).all())
        self.diag_root_pos_finite = rp_ok
        self.diag_lin_vel_w_finite = lv_ok
        if not rp_ok:
            self.diag_root_pos_nonfinite_count += 1
        if not lv_ok:
            self.diag_lin_vel_w_nonfinite_count += 1
        return rp_ok, lv_ok

    # -- one 50 Hz control step (4 physics substeps) --------------------------
    def _validate_substep_state(self, s):
        """Control-latch finite check: proprioception only (q, qd, IMU quat/gyro/gravity/tilt).

        Ground-truth root_pos / lin_vel_w are NOT checked here; they are recorded by
        _update_sim_diagnostics as simulation diagnostics and never gate control.
        """
        for key in ("q", "qd", "ang_vel_b", "root_quat", "g_b"):
            arr = np.asarray(s.get(key, np.array([np.nan])), dtype=np.float64)
            if arr.size == 0 or not np.isfinite(arr).all():
                return False, f"substep_{key}_nonfinite"
        tilt = float(s.get("tilt", np.nan))
        if not math.isfinite(tilt):
            return False, "substep_tilt_nonfinite"
        qn = float(np.linalg.norm(np.asarray(s["root_quat"], float)))
        if not math.isfinite(qn) or qn < 1e-6:
            return False, "substep_quat_invalid"
        return True, ""

    def _record_fault(self, reasons, reason):
        reasons.append(reason)
        self.safety_invalid = True
        self.last_substep_fault_reason = reason

    def _finish_substep_out(self, out, s_post, post_fault_reason=None):
        if post_fault_reason is not None:
            self.safety_invalid = True
            self.last_substep_fault_reason = post_fault_reason
            out["safety_invalid"] = True
            out.setdefault("safety_reasons", []).append(post_fault_reason)
            out["post_state_valid"] = False
            out["post_state_reason"] = post_fault_reason
        else:
            post_ok, post_reason = self._validate_substep_state(s_post)
            if not post_ok:
                self.safety_invalid = True
                self.last_substep_fault_reason = post_reason
                out["post_state_valid"] = False
                out["post_state_reason"] = post_reason
            else:
                out["post_state_valid"] = True
                out["post_state_reason"] = ""
            out.setdefault("safety_invalid", False)
            out.setdefault("safety_reasons", [])
        return out

    def _execute_target(self, target, record_substeps: bool = False):
        target = np.asarray(target, float)
        if self.lpf > 0.0:
            self.target_filt = self.lpf * self.target_filt + (1.0 - self.lpf) * target
            target = self.target_filt
        applied = target.copy()
        tau = np.zeros(self.n)
        pre_list, post_list, applied_list, mj_time_after = [], [], [], []
        safety_reasons = []
        last_safe_target = np.zeros(self.n)
        post_fault_reason = None
        faulted = False
        diag_rp, diag_lv = [], []
        for _ in range(DECIMATION):
            self.delay_buf.append(target)
            applied = self.delay_buf.popleft()
            if faulted:
                tau = np.zeros(self.n)
                rp_ok, lv_ok = self._update_sim_diagnostics(self.state())
                diag_rp.append(rp_ok); diag_lv.append(lv_ok)
                if record_substeps:
                    pre_list.append(tau.copy())
                    post_list.append(tau.copy())
                    applied_list.append(tau.copy())
                self.data.qfrc_applied[self.dadr] = 0.0
                mj_time_after.append(float(self.data.time))
                continue
            s = self.state()
            rp_ok, lv_ok = self._update_sim_diagnostics(s)
            diag_rp.append(rp_ok); diag_lv.append(lv_ok)
            state_ok, state_reason = self._validate_substep_state(s)
            target_ok = bool(np.isfinite(applied).all())
            if not state_ok or not target_ok:
                reason = state_reason if not state_ok else "substep_target_nonfinite"
                pre = np.zeros(self.n)
                tau = np.zeros(self.n)
                if record_substeps:
                    pre_list.append(pre.copy())
                    post_list.append(tau.copy())
                    applied_list.append(np.zeros(self.n))
                self.data.qfrc_applied[self.dadr] = 0.0
                self._record_fault(safety_reasons, reason)
                faulted = True
                mj_time_after.append(float(self.data.time))
                continue
            if not self.fallen and s["tilt"] > self.tilt_stop:
                self.fallen = True
            if self.fallen:
                pre = -5.0 * s["qd"]
            else:
                pre = self.kp * (applied - s["q"]) - self.kd * s["qd"]
            if not np.isfinite(pre).all():
                reason = "substep_torque_nonfinite"
                pre = np.zeros(self.n)
                tau = np.zeros(self.n)
                if record_substeps:
                    pre_list.append(pre.copy())
                    post_list.append(tau.copy())
                    applied_list.append(np.asarray(applied, float).copy())
                self.data.qfrc_applied[self.dadr] = 0.0
                self._record_fault(safety_reasons, reason)
                faulted = True
                mj_time_after.append(float(self.data.time))
                continue
            tau = np.clip(pre, -self.lim, self.lim)
            if not np.isfinite(tau).all():
                reason = "substep_tau_postclip_nonfinite"
                pre = np.zeros(self.n)
                tau = np.zeros(self.n)
                if record_substeps:
                    pre_list.append(pre.copy())
                    post_list.append(tau.copy())
                    applied_list.append(np.asarray(applied, float).copy())
                self.data.qfrc_applied[self.dadr] = 0.0
                self._record_fault(safety_reasons, reason)
                faulted = True
                mj_time_after.append(float(self.data.time))
                continue
            if record_substeps:
                pre_list.append(np.asarray(pre, float).copy())
                post_list.append(np.asarray(tau, float).copy())
                applied_list.append(np.asarray(applied, float).copy())
            last_safe_target = np.asarray(applied, float).copy()
            self.data.qfrc_applied[self.dadr] = tau
            mujoco.mj_step(self.model, self.data)
            mj_time_after.append(float(self.data.time))
        self.ctrl_steps += 1
        safe_out_target = np.zeros(self.n) if safety_reasons else np.asarray(applied, float)
        if not np.isfinite(safe_out_target).all():
            safe_out_target = np.zeros(self.n)
        out = {"target": safe_out_target, "tau": tau, "fallen": self.fallen,
               "safety_invalid": bool(safety_reasons),
               "safety_reasons": list(safety_reasons),
               "diag_root_pos_finite": bool(all(diag_rp)) if diag_rp else True,
               "diag_lin_vel_w_finite": bool(all(diag_lv)) if diag_lv else True,
               "mj_time_after": np.asarray(mj_time_after, dtype=np.float64)}
        if record_substeps:
            out["tau_preclip"] = np.asarray(pre_list)
            out["tau_postclip"] = np.asarray(post_list)
            out["applied_substeps"] = np.asarray(applied_list)
        s_post = self.state()
        out = self._finish_substep_out(out, s_post, post_fault_reason=None)
        return out

    def step_policy(self, action_raw: np.ndarray):
        a = np.clip(np.asarray(action_raw, float), -100.0, 100.0)
        target = self.default + self.scale * a
        return self._execute_target(target, record_substeps=False)

    def step_target(self, q_target: np.ndarray, record_substeps: bool = False):
        """Execute a joint-position target given directly (unified controller mode)."""
        return self._execute_target(np.asarray(q_target, float), record_substeps=record_substeps)

    def step_damping(self, gain: float = 5.0, record_substeps: bool = True):
        """Hard-safety independent bounded damping torque (no delay/LPF/target).

        Every substep validates q/qd/IMU and the computed torque.  Any non-finite
        entry is replaced by finite zero torque, the invalid substep does not
        integrate, and the caller latches HARD_SAFETY permanently.
        """
        tau = np.zeros(self.n)
        pre_list, post_list, mj_time_after = [], [], []
        safety_reasons = []
        faulted = False
        diag_rp, diag_lv = [], []
        for _ in range(DECIMATION):
            if faulted:
                tau = np.zeros(self.n)
                rp_ok, lv_ok = self._update_sim_diagnostics(self.state())
                diag_rp.append(rp_ok); diag_lv.append(lv_ok)
                if record_substeps:
                    pre_list.append(tau.copy())
                    post_list.append(tau.copy())
                self.data.qfrc_applied[self.dadr] = 0.0
                mj_time_after.append(float(self.data.time))
                continue
            s = self.state()
            rp_ok, lv_ok = self._update_sim_diagnostics(s)
            diag_rp.append(rp_ok); diag_lv.append(lv_ok)
            state_ok, state_reason = self._validate_substep_state(s)
            if not state_ok or not math.isfinite(float(gain)):
                reason = state_reason if not state_ok else "substep_damping_gain_nonfinite"
                pre = np.zeros(self.n)
                tau = np.zeros(self.n)
                if record_substeps:
                    pre_list.append(pre.copy())
                    post_list.append(tau.copy())
                self.data.qfrc_applied[self.dadr] = 0.0
                self._record_fault(safety_reasons, reason)
                faulted = True
                mj_time_after.append(float(self.data.time))
                continue
            pre = -float(gain) * s["qd"]
            if not np.isfinite(pre).all():
                reason = "substep_damping_torque_nonfinite"
                pre = np.zeros(self.n)
                tau = np.zeros(self.n)
                if record_substeps:
                    pre_list.append(pre.copy())
                    post_list.append(tau.copy())
                self.data.qfrc_applied[self.dadr] = 0.0
                self._record_fault(safety_reasons, reason)
                faulted = True
                mj_time_after.append(float(self.data.time))
                continue
            tau = np.clip(pre, -self.lim, self.lim)
            if not np.isfinite(tau).all():
                reason = "substep_damping_postclip_nonfinite"
                pre = np.zeros(self.n)
                tau = np.zeros(self.n)
                if record_substeps:
                    pre_list.append(pre.copy())
                    post_list.append(tau.copy())
                self.data.qfrc_applied[self.dadr] = 0.0
                self._record_fault(safety_reasons, reason)
                faulted = True
                mj_time_after.append(float(self.data.time))
                continue
            if record_substeps:
                pre_list.append(np.asarray(pre, float).copy())
                post_list.append(np.asarray(tau, float).copy())
            self.data.qfrc_applied[self.dadr] = tau
            mujoco.mj_step(self.model, self.data)
            mj_time_after.append(float(self.data.time))
        self.ctrl_steps += 1
        out = {"target": None, "tau": tau, "fallen": self.fallen,
               "safety_invalid": bool(safety_reasons),
               "safety_reasons": list(safety_reasons),
               "diag_root_pos_finite": bool(all(diag_rp)) if diag_rp else True,
               "diag_lin_vel_w_finite": bool(all(diag_lv)) if diag_lv else True,
               "mj_time_after": np.asarray(mj_time_after, dtype=np.float64)}
        if record_substeps:
            out["tau_preclip"] = np.asarray(pre_list)
            out["tau_postclip"] = np.asarray(post_list)
        s_post = self.state()
        out = self._finish_substep_out(out, s_post, post_fault_reason=None)
        return out

    def step_zero(self, record_substeps: bool = True):
        """Independent finite zero-torque safety tick (used while latching an invalid path)."""
        tau = np.zeros(self.n)
        pre_list, post_list, applied_list, mj_time_after = [], [], [], []
        safety_reasons = []
        diag_rp, diag_lv = [], []
        for _ in range(DECIMATION):
            s = self.state()
            rp_ok, lv_ok = self._update_sim_diagnostics(s)
            diag_rp.append(rp_ok); diag_lv.append(lv_ok)
            state_ok, state_reason = self._validate_substep_state(s)
            if not state_ok:
                self._record_fault(safety_reasons, state_reason)
            if record_substeps:
                pre_list.append(tau.copy())
                post_list.append(tau.copy())
                applied_list.append(tau.copy())
            self.data.qfrc_applied[self.dadr] = 0.0
            if state_ok:
                mujoco.mj_step(self.model, self.data)
            mj_time_after.append(float(self.data.time))
        self.ctrl_steps += 1
        out = {"target": np.zeros(self.n), "tau": tau, "fallen": self.fallen,
               "safety_invalid": bool(safety_reasons),
               "safety_reasons": list(safety_reasons),
               "diag_root_pos_finite": bool(all(diag_rp)) if diag_rp else True,
               "diag_lin_vel_w_finite": bool(all(diag_lv)) if diag_lv else True,
               "mj_time_after": np.asarray(mj_time_after, dtype=np.float64)}
        if record_substeps:
            out["tau_preclip"] = np.asarray(pre_list)
            out["tau_postclip"] = np.asarray(post_list)
            out["applied_substeps"] = np.asarray(applied_list)
        s_post = self.state()
        out = self._finish_substep_out(out, s_post, post_fault_reason=None)
        return out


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
    if len(tau) and alive > 0:
        idx = {n: i for i, n in enumerate(names)}
        lp, rp_ = idx.get("left_ankle_pitch_joint"), idx.get("right_ankle_pitch_joint")
        lr, rr = idx.get("left_ankle_roll_joint"), idx.get("right_ankle_roll_joint")
        sat = np.abs(tau[:alive]) >= 26.99
        if lp is not None and rp_ is not None:
            out["ankle_pitch_sat_LR"] = [float(sat[:, lp].mean()), float(sat[:, rp_].mean())]
        if None not in (lp, rp_, lr, rr):
            out["ankle_any_sat_LR"] = [
                float(sat[:, [lp, lr]].any(axis=1).mean()),
                float(sat[:, [rp_, rr]].any(axis=1).mean()),
            ]
            out["ankle_sat_LR"] = out["ankle_any_sat_LR"]
    return out


def heading_velocity_metrics(log: dict, cmd, alive: int) -> dict:
    """Measured velocity in the robot heading frame + command MAE (velocity/amp modes)."""
    q = log["imu_quat"][:alive]
    v = log["root_vel"][:alive]
    w = log["imu_ang_vel"][:alive]
    yaw = np.array([math.atan2(quat_to_mat(x)[1, 0], quat_to_mat(x)[0, 0]) for x in q]) if len(q) else np.zeros(0)
    c, s_ = np.cos(yaw), np.sin(yaw)
    vx = c * v[:, 0] + s_ * v[:, 1] if len(q) else np.zeros(0)
    vy = -s_ * v[:, 0] + c * v[:, 1] if len(q) else np.zeros(0)
    wz = w[:, 2] if len(q) else np.zeros(0)
    return {
        "cmd": [float(cmd[0]), float(cmd[1]), float(cmd[2])],
        "vx_mean": float(vx.mean()) if len(vx) else float("nan"),
        "vy_mean": float(vy.mean()) if len(vy) else float("nan"),
        "wz_mean": float(wz.mean()) if len(wz) else float("nan"),
        "vx_mae": float(np.mean(np.abs(vx - cmd[0]))) if len(vx) else float("nan"),
        "vy_mae": float(np.mean(np.abs(vy - cmd[1]))) if len(vy) else float("nan"),
        "wz_mae": float(np.mean(np.abs(wz - cmd[2]))) if len(wz) else float("nan"),
    }


# --------------------------------------------------------------------------- viewer keyboard
class ViewerKeyLock:
    """Key callback for mujoco.viewer.launch_passive that disables all MuJoCo UI shortcuts.

    MuJoCo's built-in viewer processes its own keyboard shortcuts before calling the Python
    key_callback (W=wireframe, S=shadow, A=auto-connect, D=static-body, Q=camera, E=equality,
    arrows/Tab/Esc/F6/F7/-/= ...), which conflicts with WASD/QE joystick control. MuJoCo has
    no setting to turn these shortcuts off. On the first key event we replace the GLFW key
    callback of the viewer window with a pure-Python callback, so from then on no key event
    reaches MuJoCo's UI shortcuts anymore (mouse camera and mouse UI panels still work).
    Any visualization/render flag toggled by that first key press is restored.
    """

    def __init__(self, handler):
        # handler(key, repeat: bool)
        self.handler = handler
        self.vw = None
        self.hijacked = False
        self._opt0 = None
        self._scn0 = None
        self._restore_pending = False

    def attach(self, vw):
        self.vw = vw
        try:
            self._opt0 = np.array(vw.opt.flags, copy=True)
            scn = getattr(vw, "user_scn", None)
            self._scn0 = np.array(scn.flags, copy=True) if scn is not None else None
        except Exception:
            self._opt0 = self._scn0 = None

    def __call__(self, key):
        if not self.hijacked:
            try:
                import glfw

                win = glfw.get_current_context()
                if win is not None:
                    glfw.set_key_callback(win, self._on_glfw_key)
                    self.hijacked = True
                    self._restore_pending = True
            except Exception:
                pass
        self.handler(key, False)

    def _on_glfw_key(self, window, key, scancode, action, mods):
        import glfw

        if action == glfw.PRESS or action == glfw.REPEAT:
            self.handler(key, action == glfw.REPEAT)

    def service(self):
        """Finish restoring viewer flags after the first key; call frequently in the loop."""
        if not self._restore_pending:
            return
        self._restore_pending = False
        if self.vw is None or self._opt0 is None:
            return
        try:
            self.vw.opt.flags[:] = self._opt0
            scn = getattr(self.vw, "user_scn", None)
            if scn is not None and self._scn0 is not None:
                # Two synchronous Syncs push the snapshot into the internal render scene:
                # the first sets a known value, the second changes every bit to the snapshot.
                scn.flags[:] = self._scn0 ^ 1
                self.vw.sync()
                scn.flags[:] = self._scn0
                self.vw.sync()
        except Exception:
            pass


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
        xml_path=getattr(args, "xml", None),
    )
    sess, sess_meta = _make_ort_session(onnx_path)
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
        metrics.update(heading_velocity_metrics(log, cmd, int(metrics["survived_steps"])))
        metrics["runtime_physics"] = runtime_physics_metadata(sim, onnx_path, sess_meta)
        return log, metrics

    # -- interactive viewer ---------------------------------------------------
    import glfw

    def on_key(k, repeat=False):
        if repeat and k not in (glfw.KEY_W, glfw.KEY_S, glfw.KEY_A, glfw.KEY_D, glfw.KEY_Q, glfw.KEY_E):
            return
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
        if not repeat:
            print(f"cmd = vx {key['cmd'][0]:+.1f}  vy {key['cmd'][1]:+.1f}  wz {key['cmd'][2]:+.1f}", flush=True)

    lock = ViewerKeyLock(on_key)
    print("Viewer keys: W/S vx, A/D vy, Q/E wz, Space stop, Esc quit", flush=True)
    print("Keyboard lock: after the first key press all keys go to Sim2Sim; MuJoCo UI shortcuts are disabled (mouse UI works).",
          flush=True)
    with mujoco.viewer.launch_passive(sim.model, sim.data, key_callback=lock) as vw:
        lock.attach(vw)
        with vw.lock():
            vw.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            vw.cam.trackbodyid = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
            vw.cam.distance = 2.7
            vw.cam.azimuth = 135
            vw.cam.elevation = -15
        next_t = time.monotonic()
        k = 0
        while vw.is_running() and not key["stop"]:
            lock.service()
            now = time.monotonic()
            if now >= next_t:
                one_step(k)
                k += 1
                next_t = now + CTRL_DT
                vw.sync()
                lock.service()
            time.sleep(0.001)
    return logger.arrays(), summarize_common(logger.arrays(), "velocity", max(k, 1), names)


# --------------------------------------------------------------------------- amp
AMP_PRESETS = {
    "1": (0.0, 0.0, 0.0),      # stand
    "2": (0.6, 0.0, 0.0),      # slow walk
    "3": (1.5, 0.0, 0.0),      # fast run
    "4": (-0.6, 0.0, 0.0),     # backward
    "5": (0.0, 0.5, 0.0),      # strafe left
    "6": (0.0, -0.5, 0.0),     # strafe right
    "7": (0.0, 0.0, 1.2),      # turn left
    "8": (0.0, 0.0, -1.2),     # turn right
}


def resolve_amp_paths(args):
    if args.onnx is None and args.deploy_yaml is None:
        return DEFAULT_AMP_ONNX, DEFAULT_AMP_YAML
    if args.deploy_yaml is not None:
        yaml_path = Path(args.deploy_yaml)
        if args.onnx is not None:
            return Path(args.onnx), yaml_path
        cand = yaml_path.with_name(yaml_path.stem + ".onnx")
        if cand.exists():
            return cand, yaml_path
        prof = yaml.safe_load(open(yaml_path)) or {}
        mp = prof.get("model_path")
        if mp:
            p = Path(mp)
            if not p.is_absolute():
                p = (yaml_path.parent / p).resolve()
            if p.exists():
                return p, yaml_path
        return cand, yaml_path
    onnx_path = Path(args.onnx)
    return onnx_path, onnx_path.with_suffix(".yaml")


def parse_clip_cmd(spec):
    if spec is None:
        return None
    arr = np.asarray(spec, dtype=float)
    if arr.shape == (3, 2):
        return arr
    if arr.ndim == 1 and arr.size == 6:
        return arr.reshape(3, 2)
    raise ValueError(f"clip_cmd must be 3 pairs or 6 numbers, got {spec!r}")


def clamp_command(cmd, clip_cmd):
    cmd = np.asarray(cmd, float)
    if clip_cmd is None:
        return cmd
    return np.clip(cmd, clip_cmd[:, 0], clip_cmd[:, 1])


def _apply_profile_timing(prof: dict):
    """Honor optional physics_dt / decimation from an AMP profile (matches official 250 Hz config)."""
    global DT, DECIMATION, CTRL_DT
    old = (DT, DECIMATION, CTRL_DT)
    dt = float(prof.get("physics_dt", DT))
    dec = int(prof.get("decimation", DECIMATION))
    DT, DECIMATION, CTRL_DT = dt, dec, dt * dec
    return old


def run_amp(args, cmd0, viewer=None):
    global DT, DECIMATION, CTRL_DT
    onnx_path, yaml_path = resolve_amp_paths(args)
    prof = yaml.safe_load(open(yaml_path))
    if prof.get("mode") not in (None, "amp"):
        raise ValueError(f"{yaml_path}: mode is {prof.get('mode')!r}, expected 'amp'")
    names, default, kp, kd, scale, lim = robot_params(prof, "amp")
    old_timing = _apply_profile_timing(prof)
    sim = RobotSim(
        names, default, kp, kd, scale, lim,
        delay_substeps=args.delay_substeps, lpf=args.lpf, tilt_stop=args.tilt_stop,
        solver_iters=args.solver_iters or 100, ls_iters=args.ls_iters or 50,
        xml_path=getattr(args, "xml", None),
    )
    # The old silent per-YAML contact overwrite is removed.  Production default
    # is the unified official plant from build_model/RobotSim.  Historical profile
    # contact_condim/contact_solref (e.g. shared3) is only honored when the caller
    # explicitly opts in with --legacy-profile-contact.
    if bool(getattr(args, "legacy_profile_contact", False)):
        condim = prof.get("contact_condim")
        solref = prof.get("contact_solref")
        for i in range(sim.model.ngeom):
            if sim.model.geom_contype[i] or sim.model.geom_conaffinity[i]:
                if condim is not None:
                    sim.model.geom_condim[i] = int(condim)
                if solref is not None:
                    sim.model.geom_solref[i] = [float(x) for x in solref]
    sess, sess_meta = _make_ort_session(onnx_path)
    in_name = prof["onnx"]["input_name"]
    clip = prof.get("clip_actions")
    max_action = None if clip is None else float(clip)
    clip_cmd = parse_clip_cmd(prof.get("clip_cmd"))
    cmd = clamp_command(cmd0, clip_cmd)
    obs = VelocityObs(prof)
    key = {"cmd": cmd.copy(), "stop": False}
    sim.reset(
        np.array([0.0, 0.0, float(prof.get("initial_root_height_m", 0.75))]),
        np.array([1.0, 0.0, 0.0, 0.0]),
        default,
    )
    a_prev = np.zeros(len(names))
    obs.reset(velocity_frame(sim.state(), a_prev, cmd, default))

    total = int(round(args.seconds / CTRL_DT))
    logger = Logger()

    def one_step(k):
        nonlocal a_prev
        a = sess.run(None, {in_name: obs.assemble()[None]})[0][0].astype(np.float64)
        if max_action is not None:
            a = np.clip(a, -max_action, max_action)
        out = sim.step_policy(a)
        a_prev = a
        s2 = sim.state()
        logger.add(k * CTRL_DT, s2, out, out["fallen"])
        c = clamp_command(key["cmd"] if viewer is not None else cmd, clip_cmd)
        obs.push(velocity_frame(s2, a_prev, c, default))
        return out

    if viewer is None:
        for k in range(total):
            out = one_step(k)
            if out["fallen"]:
                break
        log = logger.arrays()
        metrics = summarize_common(log, "amp", total, names)
        metrics.update(heading_velocity_metrics(log, cmd, int(metrics["survived_steps"])))
        metrics["clip_actions"] = max_action
        if clip_cmd is not None:
            metrics["clip_cmd"] = clip_cmd.tolist()
        metrics["runtime_physics"] = runtime_physics_metadata(sim, onnx_path, sess_meta)
        DT, DECIMATION, CTRL_DT = old_timing
        return log, metrics

    # -- interactive viewer ---------------------------------------------------
    import glfw

    STEP = 0.15
    if clip_cmd is not None:
        LIMITS = {"vx": (float(clip_cmd[0, 0]), float(clip_cmd[0, 1])),
                  "vy": (float(clip_cmd[1, 0]), float(clip_cmd[1, 1])),
                  "wz": (float(clip_cmd[2, 0]), float(clip_cmd[2, 1]))}
    else:
        LIMITS = {ax: (float(HYBRID_CMD_LIMITS[ax][0]), float(HYBRID_CMD_LIMITS[ax][1]))
                  for ax in HYBRID_CMD_AXIS_NAMES}
    key_presets = {getattr(glfw, f"KEY_{d}"): np.asarray(v, float) for d, v in AMP_PRESETS.items()}

    def print_cmd():
        c = key["cmd"]
        print(f"cmd = vx {c[0]:+.2f}  vy {c[1]:+.2f}  wz {c[2]:+.2f}", flush=True)

    def on_key(k, repeat=False):
        if repeat and k not in (glfw.KEY_W, glfw.KEY_S, glfw.KEY_A, glfw.KEY_D, glfw.KEY_Q, glfw.KEY_E):
            return
        c = key["cmd"]
        handled = True
        if k == glfw.KEY_W:
            c[0] = min(c[0] + STEP, LIMITS["vx"][1])
        elif k == glfw.KEY_S:
            c[0] = max(c[0] - STEP, LIMITS["vx"][0])
        elif k == glfw.KEY_D:
            c[1] = max(c[1] - STEP, LIMITS["vy"][0])
        elif k == glfw.KEY_A:
            c[1] = min(c[1] + STEP, LIMITS["vy"][1])
        elif k == glfw.KEY_E:
            c[2] = min(c[2] + STEP, LIMITS["wz"][1])
        elif k == glfw.KEY_Q:
            c[2] = max(c[2] - STEP, LIMITS["wz"][0])
        elif k == glfw.KEY_SPACE or k == glfw.KEY_0:
            c[:] = 0.0
        elif k in key_presets:
            c[:] = clamp_command(key_presets[k], clip_cmd)
        elif k == glfw.KEY_ESCAPE:
            key["stop"] = True
        else:
            handled = False
        if handled and not key["stop"] and not repeat:
            print_cmd()

    lock = ViewerKeyLock(on_key)
    print(
        "AMP viewer keys: W/S vx, A/D vy, Q/E wz (step 0.15; "
        f"vx {LIMITS['vx'][0]:+.2f}..{LIMITS['vx'][1]:+.2f}, vy ±{LIMITS['vy'][1]:.2f}, "
        f"wz ±{LIMITS['wz'][1]:.2f}), Space/0 stop, Esc quit",
        flush=True,
    )
    print(
        "Presets: 1 stand | 2 slow-walk 0.6 | 3 fast-run 1.5 | 4 backward -0.6 | "
        "5 strafe-left +0.5 | 6 strafe-right -0.5 | 7 turn-left +1.2 | 8 turn-right -1.2",
        flush=True,
    )
    print("Keyboard lock: after the first key press all keys go to Sim2Sim; MuJoCo UI shortcuts are disabled (mouse UI works).",
          flush=True)
    with mujoco.viewer.launch_passive(sim.model, sim.data, key_callback=lock) as vw:
        lock.attach(vw)
        with vw.lock():
            vw.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            vw.cam.trackbodyid = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
            vw.cam.distance = 2.7
            vw.cam.azimuth = 135
            vw.cam.elevation = -15
        next_t = time.monotonic()
        next_print = 0.0
        k = 0
        while vw.is_running() and not key["stop"]:
            lock.service()
            now = time.monotonic()
            if now >= next_t:
                one_step(k)
                k += 1
                next_t = now + CTRL_DT
                if now >= next_print:
                    s = sim.state()
                    c = key["cmd"]
                    R = quat_to_mat(s["root_quat"])
                    yaw = math.atan2(R[1, 0], R[0, 0])
                    cy, sy = math.cos(yaw), math.sin(yaw)
                    vx = cy * s["lin_vel_w"][0] + sy * s["lin_vel_w"][1]
                    vy = -sy * s["lin_vel_w"][0] + cy * s["lin_vel_w"][1]
                    wz = s["ang_vel_b"][2]
                    print(
                        f"t={k * CTRL_DT:5.2f}s cmd=({c[0]:+.2f},{c[1]:+.2f},{c[2]:+.2f}) "
                        f"meas=({vx:+.2f},{vy:+.2f},{wz:+.2f}) tilt={s['tilt']:.1f}deg"
                        + (" FALLEN" if sim.fallen else ""),
                        flush=True,
                    )
                    next_print = now + 0.25
                vw.sync()
                lock.service()
            time.sleep(0.001)
    m = summarize_common(logger.arrays(), "amp", max(k, 1), names)
    DT, DECIMATION, CTRL_DT = old_timing
    return logger.arrays(), m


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
        xml_path=getattr(args, "xml", None),
    )
    sess, sess_meta = _make_ort_session(onnx_path)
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
            metrics["runtime_physics"] = runtime_physics_metadata(sim, onnx_path, sess_meta)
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

    def on_key(k, repeat=False):
        if repeat:
            return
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

    lock = ViewerKeyLock(on_key)
    print("Viewer keys: Left/Right switch motion, Space pause, Esc quit", flush=True)
    print("Keyboard lock: after the first key press all keys go to Sim2Sim; MuJoCo UI shortcuts are disabled (mouse UI works).",
          flush=True)
    st, current = reset_current()
    with mujoco.viewer.launch_passive(sim.model, sim.data, key_callback=lock) as vw:
        lock.attach(vw)
        with vw.lock():
            vw.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            vw.cam.trackbodyid = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
            vw.cam.distance = 2.7
            vw.cam.azimuth = 135
            vw.cam.elevation = -15
        next_t = time.monotonic()
        k = 0
        while vw.is_running() and not state["quit"]:
            lock.service()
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
                lock.service()
            time.sleep(0.001)
    return []


# --------------------------------------------------------------------------- hybrid viewer
def run_hybrid_viewer(args):
    """Interactive AMP <-> SuperMimic viewer in one MuJoCo window (no reset)."""
    import glfw
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from hybrid_controller import HybridController, MAX_TARGET_DELTA_RAD, BLEND_IN_S, END_HOLD_S

    core = sys.modules[__name__]
    amp_yaml = Path(args.amp_yaml) if args.amp_yaml is not None else DEFAULT_HYBRID_AMP_YAML
    mimic_yaml = Path(args.mimic_yaml) if args.mimic_yaml is not None else DEFAULT_HYBRID_MIMIC_YAML
    ctrl = HybridController(
        core, amp_yaml, mimic_yaml,
        amp_onnx=args.amp_onnx, mimic_onnx=args.mimic_onnx,
        delay_substeps=args.delay_substeps, lpf=args.lpf,
        max_target_delta=float(args.target_rate_limit),
        normal_amp_target_delta=float(args.normal_amp_target_rate_limit),
        blend_in_s=float(args.blend_seconds), blend_out_s=float(args.blend_seconds),
        end_hold_s=float(args.end_hold_seconds),
        motion_override=args.motion,
        xml_path=args.xml,
    )
    sim = ctrl.sim
    key = {"cmd": np.zeros(3), "stop": False}
    ctrl.set_user_cmd(key["cmd"])
    STEP = 0.15
    LIMITS = {ax: (float(HYBRID_CMD_LIMITS[ax][0]), float(HYBRID_CMD_LIMITS[ax][1]))
              for ax in HYBRID_CMD_AXIS_NAMES}
    cmd_presets = {getattr(glfw, f"KEY_{d}"): np.asarray(v, float) for d, v in AMP_PRESETS.items()}
    slot_keys = {
        glfw.KEY_G: "wave", glfw.KEY_H: "reach", glfw.KEY_J: "dance0",
        glfw.KEY_K: "dance1", glfw.KEY_L: "kneel_getup",
    }

    def print_cmd():
        c = key["cmd"]
        print(f"AMP cmd = vx {c[0]:+.2f} vy {c[1]:+.2f} wz {c[2]:+.2f}", flush=True)

    def on_key(k, repeat=False):
        if repeat and k not in (glfw.KEY_W, glfw.KEY_S, glfw.KEY_A, glfw.KEY_D, glfw.KEY_Q, glfw.KEY_E):
            return
        c = key["cmd"]
        handled = True
        changed_cmd = False
        if k == glfw.KEY_W:
            c[0] = min(c[0] + STEP, LIMITS["vx"][1]); changed_cmd = True
        elif k == glfw.KEY_S:
            c[0] = max(c[0] - STEP, LIMITS["vx"][0]); changed_cmd = True
        elif k == glfw.KEY_D:
            c[1] = max(c[1] - STEP, LIMITS["vy"][0]); changed_cmd = True
        elif k == glfw.KEY_A:
            c[1] = min(c[1] + STEP, LIMITS["vy"][1]); changed_cmd = True
        elif k == glfw.KEY_E:
            c[2] = min(c[2] + STEP, LIMITS["wz"][1]); changed_cmd = True
        elif k == glfw.KEY_Q:
            c[2] = max(c[2] - STEP, LIMITS["wz"][0]); changed_cmd = True
        elif k == glfw.KEY_SPACE or k == glfw.KEY_0:
            c[:] = 0.0; changed_cmd = True
        elif k in cmd_presets:
            c[:] = cmd_presets[k]; changed_cmd = True
        elif k in slot_keys and not repeat:
            slot = slot_keys[k]
            ok, reason = ctrl.request_action(slot)
            print(f"trigger SuperMimic slot '{slot}': {reason}", flush=True)
        elif k == glfw.KEY_ESCAPE:
            key["stop"] = True
        else:
            handled = False
        if changed_cmd:
            ctrl.set_user_cmd(key["cmd"])
            if not repeat:
                print_cmd()

    lock = ViewerKeyLock(on_key)
    print(
        f"Hybrid startup model: amp_yaml={ctrl.amp_yaml} amp_onnx={ctrl.amp_onnx} "
        f"amp_onnx_sha256={ctrl.ort_sessions['amp']['onnx_sha256']} "
        f"mimic_yaml={ctrl.mimic_yaml} mimic_onnx={ctrl.mimic_onnx} "
        f"mimic_onnx_sha256={ctrl.ort_sessions['mimic']['onnx_sha256']} "
        f"xml={ctrl.xml_path} xml_sha256={ctrl.xml_sha256}",
        flush=True,
    )
    print(
        "Hybrid official physics: "
        f"mode={ctrl.frozen_contact['mode']} geoms={ctrl.frozen_contact['geoms']} "
        f"(robot={ctrl.frozen_contact['robot_geoms']},ground={ctrl.frozen_contact['ground_geoms']},"
        f"capsules={ctrl.frozen_contact.get('robot_capsule_geoms')},"
        f"meshes={ctrl.frozen_contact.get('robot_mesh_geoms')},plane={ctrl.frozen_contact.get('ground_plane_geoms')}) "
        f"condim={ctrl.frozen_contact['condim']} friction={ctrl.frozen_contact['friction']} "
        f"solref={ctrl.frozen_contact['solref']} solimp={ctrl.frozen_contact['solimp']} "
        f"priority={ctrl.frozen_contact['priority']} margin={ctrl.frozen_contact.get('margin')} "
        f"gap={ctrl.frozen_contact.get('gap')} excludes={ctrl.frozen_contact['excludes']} "
        f"assertions_pass={ctrl.frozen_contact['all_assertions_pass']} shared3_fallback={ctrl.frozen_contact['shared3_fallback']}",
        flush=True,
    )
    print(
        "Hybrid motion slots: " + ", ".join(
            f"{k}={ctrl.slots[k]} (sha256={ctrl.motion_slot_sha256.get(k)})" for k in ctrl.slots
        ),
        flush=True,
    )
    print(
        "Hybrid viewer keys: W/S vx, A/D vy, Q/E wz, Space/0 stop, 1-8 AMP presets; "
        "G wave, H reach, J dance0, K dance1, L kneel_getup; Esc quit",
        flush=True,
    )
    print(
        "After a first key press ViewerKeyLock routes all keys to the controller "
        "(MuJoCo UI keyboard shortcuts disabled; mouse camera/UI works).",
        flush=True,
    )
    with mujoco.viewer.launch_passive(sim.model, sim.data, key_callback=lock) as vw:
        lock.attach(vw)
        with vw.lock():
            vw.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            vw.cam.trackbodyid = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
            vw.cam.distance = 2.7
            vw.cam.azimuth = 135
            vw.cam.elevation = -15
        next_t = time.monotonic()
        next_print = 0.0
        while vw.is_running() and not key["stop"]:
            lock.service()
            now = time.monotonic()
            if now >= next_t:
                ctrl.tick()
                next_t = now + ctrl.ctrl_dt
                vw.sync()
                lock.service()
                if now >= next_print:
                    st = ctrl.get_status()
                    s = ctrl.sim.state()
                    c = key["cmd"]
                    print(
                        f"t={ctrl.control_steps * ctrl.ctrl_dt:6.2f}s state={st['state']:15s} "
                        f"action={str(st['active_action']):11s} ref={st['ref_f']:4d} "
                        f"gate={int(st['stand_gate_met'])} tilt={s['tilt']:5.1f}deg "
                        f"cmd=({c[0]:+.2f},{c[1]:+.2f},{c[2]:+.2f}) "
                        f"pending={st['pending_action']} soft/hard={st['soft_events']}/{st['hard_events']}"
                        + (" HARD_SAFETY_LATCHED" if st['hard_latched'] else ""),
                        flush=True,
                    )
                    next_print = now + 0.25
            time.sleep(0.001)
    if args.log_out:
        Path(args.log_out).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.log_out, **ctrl.get_log())
    if getattr(args, "metrics_out", None):
        Path(args.metrics_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.metrics_out).write_text(json.dumps(ctrl.compute_metrics(driver_meta={
            "mode": "viewer", "viewer": True, "hybrid_cycles": int(getattr(args, "hybrid_cycles", 1)),
        }), indent=1) + "\n")
    return None


# --------------------------------------------------------------------------- main
def hybrid_headless_failed(metrics: dict, push_enabled: bool = False):
    """Return (failed, detail) for direct `--mode hybrid` headless CLI exit status."""
    headless = metrics.get("headless") or {}
    failures = list(headless.get("failures") or [])
    cycles_requested = int(headless.get("cycles_requested", 0) or 0)
    cycles_completed = int(metrics.get("cycles_completed", 0) or 0)
    cycles_completed_controller = int(headless.get("cycles_completed_controller", cycles_completed) or 0)
    cycles_ok = bool(
        cycles_requested > 0
        and cycles_completed == cycles_requested
        and cycles_completed_controller == cycles_requested
    )
    push = headless.get("push") or {}
    events = push.get("events") or []
    expected_events = 2 * cycles_requested
    expected_windows = ["stable_amp_walk", "stable_wave_play"] * max(0, cycles_requested)
    expected_signs = [1 if i % 2 == 0 else -1 for i in range(expected_events)]
    push_ok = True
    push_reason = ""
    if push_enabled:
        actual_windows = [str(e.get("window", "")) for e in events]
        actual_signs = [int(e.get("sign", 0)) for e in events]
        push_ok = bool(
            push.get("enabled") is True
            and len(events) == expected_events
            and int(push.get("events_count", 0) or 0) == expected_events
            and actual_windows == expected_windows
            and actual_signs == expected_signs
            and bool(push.get("all_events_valid"))
            and bool(push.get("alternating_signs"))
        )
        if not push_ok:
            push_reason = (
                f"push_protocol_incomplete:events={len(events)}/{expected_events},"
                f"all_events_valid={push.get('all_events_valid')},alternating={push.get('alternating_signs')}"
            )
    failed = bool(failures or not cycles_ok or not push_ok)
    detail = {
        "failures": failures,
        "cycles_requested": cycles_requested,
        "cycles_completed": cycles_completed,
        "cycles_completed_controller": cycles_completed_controller,
        "cycles_ok": cycles_ok,
        "push_enabled": bool(push_enabled),
        "push_ok": bool(push_ok),
        "push_reason": push_reason,
        "push_events_count": len(events),
    }
    return failed, detail


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=("velocity", "amp", "mimic", "hybrid"), default="mimic")
    ap.add_argument("--xml", type=Path, default=None,
                    help="robot MJCF override; production default src/partymimic/rpo/assets/rpo_capsule_official.xml. Legacy rpo_capsule_v1.xml / rpo_box.xml only via this explicit option.")
    ap.add_argument("--onnx", type=Path, default=None)
    ap.add_argument("--amp-yaml", type=Path, default=None, help="hybrid mode: AMP deployment YAML (default checkpoints/rpo_amp_v6_unified.yaml)")
    ap.add_argument("--mimic-yaml", type=Path, default=None, help="hybrid mode: SuperMimic deploy YAML (default checkpoints/rpo_stage2_v6_capsule_30k.yaml)")
    ap.add_argument("--amp-onnx", type=Path, default=None, help="hybrid mode: AMP ONNX override")
    ap.add_argument("--mimic-onnx", type=Path, default=None, help="hybrid mode: SuperMimic ONNX override")
    ap.add_argument("--hybrid-cycles", type=int, default=1, help="hybrid headless: AMP drive -> stop -> action cycles")
    ap.add_argument("--hybrid-action", type=str, default="wave", help="hybrid headless: action slot (wave/reach/dance0/dance1/kneel_getup)")
    ap.add_argument("--hybrid-push", action="store_true", default=False, help="hybrid headless: enable alternating +/-5 N*s torso lateral push protocol (used by gate_hybrid --hybrid-push)")
    ap.add_argument("--drive-cmd", type=str, default="0.6,0,0", help="hybrid headless: AMP drive vx,vy,wz (clamped at controller entry to vx[-0.75,2.0], vy[-0.6,0.6], wz[-1.5,1.5])")
    ap.add_argument("--drive-seconds", type=float, default=2.0, help="hybrid headless: AMP drive seconds per cycle")
    ap.add_argument("--target-rate-limit", type=float, default=0.18, help="hybrid: non-AMP/switching/settle/display max executed target change per 50 Hz tick (rad); strict cap 0.18")
    ap.add_argument("--normal-amp-target-rate-limit", type=float, default=0.25, help="hybrid: normal stable AMP_CONTROL max executed target change per 50 Hz tick (rad); strict cap 0.25")
    ap.add_argument("--blend-seconds", type=float, default=0.8, help="hybrid: AMP<->Mimic smooth blend duration (0.6-1.0 s)")
    ap.add_argument("--end-hold-seconds", type=float, default=0.2, help="hybrid: hold last reference frame before return")
    ap.add_argument("--legacy-profile-contact", action="store_true", default=False,
                    help="Single-AMP historical-regression only: allow legacy YAML contact_condim/contact_solref overrides. Strictly rejected for --mode hybrid (and mimic/velocity); Hybrid always uses unified official contact with assertions.")
    ap.add_argument("--velocity-profile", type=Path, default=None)
    ap.add_argument("--deploy-yaml", type=Path, default=None,
                    help="RPO-AMP profile YAML (amp) or PartyMimic deploy YAML (mimic)")
    ap.add_argument("--motion", nargs="+", type=Path, default=None, help="reference .npz (mimic)")
    ap.add_argument("--speed", type=float, default=1.0, help="reference playback speed (mimic)")
    ap.add_argument("--max-seconds", type=float, default=0.0,
                    help="mimic: clip length limit in seconds (0 = full clip)")
    ap.add_argument("--cmd", type=str, default="0,0,0", help="velocity/amp mode: vx,vy,wz")
    ap.add_argument("--seconds", type=float, default=8.0, help="velocity/amp mode: rollout length")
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
    if args.legacy_profile_contact and args.mode != "amp":
        ap.error(
            "--legacy-profile-contact is only allowed with --mode amp for single-AMP historical "\
            "regression; --mode hybrid always uses unified official contact and rejects legacy "\
            "condim=3/profile contact overrides."
        )

    headless = not args.viewer
    if args.mode == "hybrid":
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        if args.viewer:
            run_hybrid_viewer(args)
            return
        from hybrid_controller import run_hybrid_headless
        log, metrics = run_hybrid_headless(sys.modules[__name__], args)
        if args.log_out:
            Path(args.log_out).parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(args.log_out, **log)
        if args.metrics_out:
            Path(args.metrics_out).parent.mkdir(parents=True, exist_ok=True)
            args.metrics_out.write_text(json.dumps(metrics, indent=1) + "\n")
        print(json.dumps(metrics, indent=1), flush=True)
        failed, fail_detail = hybrid_headless_failed(metrics, bool(args.hybrid_push))
        if failed:
            print(
                "HYBRID_HEADLESS_FAIL exit_code=1 " + json.dumps(fail_detail, sort_keys=True),
                file=sys.stderr, flush=True,
            )
            raise SystemExit(1)
        return
    if args.mode in ("velocity", "amp"):
        cmd = np.asarray([float(x) for x in args.cmd.split(",")], dtype=float)
        if cmd.shape != (3,):
            raise SystemExit("--cmd must be vx,vy,wz")
        runner = run_velocity if args.mode == "velocity" else run_amp
        if args.viewer:
            runner(args, cmd, viewer=True)
            return
        log, metrics = runner(args, cmd)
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
