#!/usr/bin/env python3
"""Unified AMP <-> SuperMimic motion controller for native CPU MuJoCo Sim2Sim.

Pure CPU runtime (numpy/yaml/onnxruntime + the core RobotSim/math in sim2sim.py).
Unified official runtime contact physics on default rpo_capsule_official.xml
(91 geoms = 76 capsule + 14 mesh + 1 ground; condim=4,
friction=[0.9,0.2,0.2], solref=[0.001,2.0], solimp=[0.9,0.95,0.001,0.5,2.0],
priority=0, margin=0, gap=0; exact 8 exclude body-name pairs; no legacy
profile-contact fallback), one MjData for the whole session, strictly no robot
reset after initialization.  All state-machine
and policy decisions use only proprioception (IMU quaternion/angular velocity,
joint positions/velocities) plus reference trajectory and internal action/target
history.  Ground-truth root position/velocity and contacts are logged for
evaluation only.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import deque
from pathlib import Path

import numpy as np
import onnxruntime as ort
import yaml

import unified_physics as UP

# ---------------------------------------------------------------- constants
HIST = 10
GOAL_FRAMES = 10
N_JOINT = 23
PHASE_CODES = {
    "AMP": 1,
    "MIMIC_BLEND_IN": 2,
    "MIMIC_PLAY": 3,
    "MIMIC_END_HOLD": 4,
    "AMP_BLEND_OUT": 5,
    "AMP_SETTLE": 6,
    "HARD_SAFETY": 7,
    "REARM_SETTLE": 8,
}
MIMIC_PHASES = ("MIMIC_BLEND_IN", "MIMIC_PLAY", "MIMIC_END_HOLD")
AMP_PHASES = ("AMP", "AMP_BLEND_OUT", "AMP_SETTLE", "REARM_SETTLE")

STAND_TILT_DEG = 8.0
STAND_GYRO_RADS = 0.15
STAND_QD_RMS_RADS = 0.25
STAND_HOLD_S = 0.4

SOFT_TILT_DEG = 20.0
SOFT_GYRO_RADS = 6.0
HARD_TILT_DEG = 30.0  # above this no longer "still standable" -> HARD_SAFETY
STANDABLE_TILT_LIMIT_DEG = HARD_TILT_DEG  # compatibility alias

BLEND_IN_S = 0.8
BLEND_OUT_S = 0.8
END_HOLD_S = 0.2
MAX_TARGET_DELTA_RAD = 0.18  # non-AMP / switching / settle / display cap per 50 Hz tick
AMP_CONTROL_TARGET_DELTA_RAD = 0.25  # only normal stable AMP_CONTROL phase
FORWARD_CMD_ACCEL_MPS2 = 1.5
FORWARD_CMD_RAMP_PER_TICK = 0.03  # +1.5 m/s^2 * 20 ms (50 Hz control tick)
# Single source of truth for three-axis Hybrid command limits (Viewer/CLI/programmatic set_user_cmd).
COMMAND_AXIS_NAMES = ("vx", "vy", "wz")
COMMAND_LIMIT_VX = (-0.75, 2.0)
COMMAND_LIMIT_VY = (-0.60, 0.60)
COMMAND_LIMIT_WZ = (-1.50, 1.50)
COMMAND_LIMITS_DICT = {
    "vx": COMMAND_LIMIT_VX,
    "vy": COMMAND_LIMIT_VY,
    "wz": COMMAND_LIMIT_WZ,
}
COMMAND_LIMITS = (
    COMMAND_LIMIT_VX,
    COMMAND_LIMIT_VY,
    COMMAND_LIMIT_WZ,
)
COMMAND_LIMIT_LOW = np.asarray([b[0] for b in COMMAND_LIMITS], dtype=np.float64)
COMMAND_LIMIT_HIGH = np.asarray([b[1] for b in COMMAND_LIMITS], dtype=np.float64)


def clamp_user_cmd(cmd):
    """Clamp a 3-axis Hybrid command to COMMAND_LIMIT_LOW/HIGH (single source).

    Returns (clamped, requested, out_of_range_mask, invalid_input).
    If ANY axis is non-finite (NaN / +Inf / -Inf), the ENTIRE clamped command is
    immediately forced to [0.0, 0.0, 0.0] (matching legacy whole-command zeroing)
    and invalid_input=True; requested preserves the original raw values (including
    NaN/Inf) for diagnostics. Wrong-shape input is likewise zeroed + invalid.
    """
    arr = np.asarray(cmd, dtype=np.float64).reshape(-1)
    if arr.size != 3:
        return (np.zeros(3, dtype=np.float64), np.zeros(3, dtype=np.float64),
                np.array([True, True, True], dtype=bool), True)
    raw = arr.copy()
    finite = np.isfinite(raw)
    invalid = bool((~finite).any())
    if invalid:
        clamped = np.zeros(3, dtype=np.float64)
        requested = raw.copy()
        out = np.ones(3, dtype=bool)
        return clamped, requested, out, True
    clamped = np.clip(raw, COMMAND_LIMIT_LOW, COMMAND_LIMIT_HIGH)
    out = np.abs(clamped - raw) > 1e-12
    requested = raw.copy()
    return clamped, requested, out, False
NON_AMP_RATE_LIMIT_PHASES = (
    "MIMIC_BLEND_IN", "MIMIC_PLAY", "MIMIC_END_HOLD", "AMP_BLEND_OUT",
    "AMP_SETTLE", "REARM_SETTLE", "HARD_SAFETY",
)
HYBRID_PUSH_IMPULSE_NS = 5.0  # alternating torso lateral impulse magnitude per event
HYBRID_PUSH_DURATION_S = 0.10  # 5 control ticks = 20 physics substeps
HYBRID_PUSH_BODY = "torso_link"
GROUND_ACTION_SLOTS = ("kneel_getup",)

COMPAT_JOINT_MAX_RAD = 0.90
COMPAT_JOINT_RMS_RAD = 0.35
COMPAT_TILT_DEG = 25.0
COMPAT_MAX_REF_TILT_DEG = 15.0  # standing-display slots only; kneel/getup slots need a ground mode

HARD_ABS_ACTION_MAX = 25.0
HARD_TARGET_LIMIT_MARGIN_RAD = 0.60  # raw/blended/executed target tolerance outside MJCF limit
HARD_DAMPING_GAIN = 5.0
HARD_JOINT_LIMIT_MARGIN_RAD = 0.05  # measured joint tolerance outside MJCF mechanical limit

V6_MOTION_DIR = "data/rpo_stage2_v6_train"
V6_MOTION_SLOT_FILES = {
    "wave": "official_wave_mjlab.npz",
    "reach": "official_reach_mjlab.npz",
    "dance0": "official_dance0_mjlab.npz",
    "dance1": "official_dance1_mjlab.npz",
    "kneel_getup": "kneel_double_l01.npz",
}
V6_MOTION_SLOT_SHA256 = {
    "wave": "586aef2af40c6ef38141b407ba0af0dabdfe19484252f25a3b9ecd449217d91b",
    "reach": "fe522fecf713e22a0f5d4cea57313d074168734ab631792933c3fd4d82515f73",
    "dance0": "3e3a62f3a37970dd75931a4323fa2d0577994ef73e20dbb3c7ac802dd8e75a92",
    "dance1": "80bb90cf1f2fdb425e8c1b7995656f6622e8b60ed684ab7f18743d8af3b4843e",
    "kneel_getup": "e99fcdb80d338e24bb2aaf4f0acde5d67de4aeaede3ffc72ab0c8528cedb2273",
}
V6_MANIFEST_REL = "data/rpo_stage2_v6_train/manifest_v6.json"
V6_MANIFEST_SHA256 = "53276aad7f93b842e8cf77c3718a3ca94c226e3ec6e4f0b1d1e3bb552a010860"


def _sha256_file(path: Path):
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
        "onnx_sha256": _sha256_file(Path(onnx_path)),
        "intra_op_num_threads": int(so.intra_op_num_threads),
        "inter_op_num_threads": int(so.inter_op_num_threads),
        "graph_optimization_level": "ORT_ENABLE_ALL",
        "providers": ["CPUExecutionProvider"],
    }
    return sess, meta


# ---------------------------------------------------------------- math
def quat_mul(q1, q2):
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], dtype=np.float64)


def quat_conj(q):
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=np.float64)


def quat_normalize(q):
    q = np.asarray(q, dtype=np.float64)
    n = float(np.linalg.norm(q))
    if not math.isfinite(n) or n < 1e-9:
        return np.array([1.0, 0.0, 0.0, 0.0])
    return q / n


def quat_yaw(q, core):
    R = core.quat_to_mat(quat_normalize(q))
    return math.atan2(R[1, 0], R[0, 0])


def quat_angle_deg(q1, q2):
    """Full quaternion rotation angle in degrees (same as Phase 1 rel_ori metric)."""
    q1 = quat_normalize(q1)
    q2 = quat_normalize(q2)
    dot = float(np.clip(abs(float(np.dot(q1, q2))), 0.0, 1.0))
    return float(math.degrees(2.0 * math.acos(dot)))


def wrap_pi(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def smoothstep(u):
    u = float(np.clip(u, 0.0, 1.0))
    return u * u * (3.0 - 2.0 * u)


def _to_jsonable(x):
    if isinstance(x, dict):
        return {str(k): _to_jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_to_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return [_to_jsonable(v) for v in x.tolist()]
    if isinstance(x, (np.bool_, bool)):
        return bool(x)
    if isinstance(x, (np.floating, float)):
        return float(x)
    if isinstance(x, (np.integer, int)):
        return int(x)
    return x


def default_motion_slots(repo: Path) -> dict:
    base = repo / V6_MOTION_DIR
    return {slot: base / fname for slot, fname in V6_MOTION_SLOT_FILES.items()}


def _resolve_onnx(yaml_path: Path, override):
    if override is not None:
        p = Path(override)
        if not p.is_file():
            raise FileNotFoundError(p)
        return p
    cand = yaml_path.with_name(yaml_path.stem + ".onnx")
    if cand.is_file():
        return cand
    prof = yaml.safe_load(Path(yaml_path).read_text()) or {}
    mp = prof.get("model_path")
    if mp:
        p = Path(mp)
        if not p.is_absolute():
            p = (Path(yaml_path).parent / p).resolve()
        if p.is_file():
            return p
    raise FileNotFoundError(cand)


class HybridController:
    """State machine + shared ring buffer + dual policy inference on one MjData."""

    def __init__(
        self,
        core,
        amp_yaml: Path,
        mimic_yaml: Path,
        amp_onnx=None,
        mimic_onnx=None,
        delay_substeps: int = 0,
        lpf: float = 0.0,
        max_target_delta: float = MAX_TARGET_DELTA_RAD,
        normal_amp_target_delta: float = AMP_CONTROL_TARGET_DELTA_RAD,
        blend_in_s: float = BLEND_IN_S,
        blend_out_s: float = BLEND_OUT_S,
        end_hold_s: float = END_HOLD_S,
        motion_override=None,
        xml_path=None,
        compat_joint_max=COMPAT_JOINT_MAX_RAD,
        compat_joint_rms=COMPAT_JOINT_RMS_RAD,
        compat_tilt_deg=COMPAT_TILT_DEG,
    ):
        self.core = core
        self.dt = float(core.DT)
        self.dec = int(core.DECIMATION)
        self.ctrl_dt = float(core.CTRL_DT)
        self.amp_yaml = Path(amp_yaml)
        self.mimic_yaml = Path(mimic_yaml)
        self.amp_cfg = yaml.safe_load(self.amp_yaml.read_text())
        self.mimic_cfg = yaml.safe_load(self.mimic_yaml.read_text())
        if self.amp_cfg.get("mode") not in (None, "amp"):
            raise ValueError(f"{self.amp_yaml}: mode {self.amp_cfg.get('mode')!r}")
        self.amp_onnx = _resolve_onnx(self.amp_yaml, amp_onnx)
        self.mimic_onnx = _resolve_onnx(self.mimic_yaml, mimic_onnx)

        amp_names, amp_default, amp_kp, amp_kd, amp_scale, amp_lim = core.robot_params(
            self.amp_cfg, "amp"
        )
        self.sim_names, self.mimic_default, mimic_kp, mimic_kd, self.mimic_scale, self.mimic_lim = (
            core.robot_params(self.mimic_cfg, "mimic")
        )
        motion_names = list(self.mimic_cfg["motion"]["joint_names"])
        if motion_names != self.sim_names:
            raise ValueError("mimic deploy YAML motion.joint_names != policy_joint_names")
        self.amp_names = list(amp_names)
        self.n = len(self.sim_names)
        if self.n != N_JOINT:
            raise ValueError(f"expected 23 joints, got {self.n}")
        if set(amp_names) != set(self.sim_names):
            raise ValueError("AMP and SuperMimic joint name sets differ")
        self.amp_to_sim = [self.sim_names.index(n) for n in self.amp_names]
        self.sim_to_amp = [self.amp_names.index(n) for n in self.sim_names]
        self.amp_default = np.asarray(amp_default, float)
        self.amp_scale = np.asarray(amp_scale, float)
        # Verify per-name alignment (defaults / gains / limits / scales).
        mapped_amp_def = np.zeros(self.n)
        mapped_amp_kp = np.zeros(self.n)
        mapped_amp_kd = np.zeros(self.n)
        mapped_amp_lim = np.zeros(self.n)
        mapped_amp_def[self.amp_to_sim] = self.amp_default
        mapped_amp_kp[self.amp_to_sim] = np.asarray(amp_kp, float)
        mapped_amp_kd[self.amp_to_sim] = np.asarray(amp_kd, float)
        mapped_amp_lim[self.amp_to_sim] = np.asarray(amp_lim, float)
        alignment = {
            "default_max_abs_diff": float(np.max(np.abs(mapped_amp_def - self.mimic_default))),
            "kp_max_abs_diff": float(np.max(np.abs(mapped_amp_kp - mimic_kp))),
            "kd_max_abs_diff": float(np.max(np.abs(mapped_amp_kd - mimic_kd))),
            "lim_max_abs_diff": float(np.max(np.abs(mapped_amp_lim - self.mimic_lim))),
        }
        alignment["assertions"] = {
            "joint_names_count_23": bool(self.n == N_JOINT),
            "amp_mimic_joint_name_sets_equal": bool(set(amp_names) == set(self.sim_names)),
            "default_by_name_equal": bool(alignment["default_max_abs_diff"] <= 1e-9),
            "kp_by_name_equal": bool(alignment["kp_max_abs_diff"] <= 1e-9),
            "kd_by_name_equal": bool(alignment["kd_max_abs_diff"] <= 1e-9),
            "effort_limit_by_name_equal": bool(alignment["lim_max_abs_diff"] <= 1e-9),
        }
        alignment["all_assertions_pass"] = bool(all(alignment["assertions"].values()))
        if not alignment["all_assertions_pass"]:
            raise AssertionError(f"AMP/SuperMimic joint alignment assertion failed: {alignment}")
        self.alignment = alignment

        # ONNX sessions / contracts (both sessions explicitly intra=inter=1).
        self.amp_sess, self.amp_ort_meta = _make_ort_session(self.amp_onnx)
        self.mimic_sess, self.mimic_ort_meta = _make_ort_session(self.mimic_onnx)
        self.ort_sessions = {"amp": self.amp_ort_meta, "mimic": self.mimic_ort_meta}
        self.amp_in_name = self.amp_cfg["onnx"]["input_name"]
        if self.amp_in_name not in [i.name for i in self.amp_sess.get_inputs()]:
            raise ValueError(f"AMP ONNX missing input {self.amp_in_name}")
        self.mimic_in_names = [i.name for i in self.mimic_sess.get_inputs()]
        if set(self.mimic_in_names) != {"proprio", "root_quat_hist", "ref_joint_pos", "ref_root"}:
            raise ValueError(f"unexpected mimic ONNX inputs: {self.mimic_in_names}")
        self.amp_fields = list(self.amp_cfg["observation_fields"])
        self.amp_stacks = int(self.amp_cfg["frame_stacks"][0])
        if self.amp_stacks != 3:
            raise ValueError(f"AMP stacked obs expected 3 frames, got {self.amp_stacks}")
        if self.amp_cfg.get("obs_stack_order", "term_major") != "term_major":
            raise ValueError("AMP obs contract expected term_major")
        self.amp_obs_dim = int(self.amp_cfg["onnx"]["input_dim"])
        if self.amp_obs_dim != 234:
            raise ValueError(f"AMP obs expected 234-D, got {self.amp_obs_dim}")

        # YAML amplitude/history/timing contract assertions.
        amp_field_sizes = {"base_ang_vel": 3, "projected_gravity": 3, "command": 3, "joint_pos": 23, "joint_vel": 23, "actions": 23}
        amp_fields_ok = (
            len(self.amp_fields) == 6
            and all(f.get("source") in amp_field_sizes and int(f.get("size", -1)) == amp_field_sizes[f.get("source")] for f in self.amp_fields)
            and sum(int(f["size"]) for f in self.amp_fields) * self.amp_stacks == self.amp_obs_dim
        )
        amp_scale_ok = bool(len(self.amp_scale) == N_JOINT and np.isfinite(self.amp_scale).all() and np.all(self.amp_scale > 0.0))
        mimic_scale_ok = bool(len(self.mimic_scale) == N_JOINT and np.isfinite(self.mimic_scale).all() and np.all(self.mimic_scale > 0.0))
        expected_future = list(range(-1, GOAL_FRAMES + 1))
        mimic_obs = self.mimic_cfg.get("observation", {})
        mimic_hist_proprio = int(mimic_obs.get("proprio", {}).get("proprio", {}).get("history_steps", -1))
        mimic_hist_root = int(mimic_obs.get("root_quat_hist", {}).get("root_quat_hist", {}).get("history_steps", -1))
        mimic_future_jp = list(mimic_obs.get("ref_joint_pos", {}).get("ref_joint_pos", {}).get("future_steps", []))
        mimic_future_root = list(mimic_obs.get("ref_root", {}).get("ref_root", {}).get("future_steps", []))
        mimic_motion_future = list(self.mimic_cfg.get("motion", {}).get("future_steps", []))
        mimic_input_shapes = {i.name: list(i.shape) for i in self.mimic_sess.get_inputs()}
        def _rest_dim(sh):
            try:
                sh = list(sh)
                if len(sh) == 1:
                    return int(sh[0]) if isinstance(sh[0], (int, np.integer)) else None
                vals = [int(x) for x in sh[1:]]
                return int(np.prod(vals)) if vals else None
            except Exception:
                return None
        expected_mimic_dims = {
            "proprio": HIST * 75, "root_quat_hist": HIST * 8,
            "ref_joint_pos": (GOAL_FRAMES + 2) * N_JOINT, "ref_root": (GOAL_FRAMES + 2) * 7,
        }
        mimic_shapes_ok = all(_rest_dim(mimic_input_shapes.get(n, [])) == dim for n, dim in expected_mimic_dims.items())
        amp_onnx_inputs = {i.name: list(i.shape) for i in self.amp_sess.get_inputs()}
        amp_onnx_outputs = {o.name: list(o.shape) for o in self.amp_sess.get_outputs()}
        mimic_onnx_outputs = {o.name: list(o.shape) for o in self.mimic_sess.get_outputs()}
        amp_in_dim_ok = _rest_dim(amp_onnx_inputs.get(self.amp_in_name, [])) == self.amp_obs_dim
        amp_out_dim_ok = all(_rest_dim(sh) in (None, N_JOINT) for sh in amp_onnx_outputs.values())
        mimic_out_dim_ok = all(_rest_dim(sh) in (None, N_JOINT) for sh in mimic_onnx_outputs.values())
        yaml_contract_assertions = {
            "runtime_dt_5ms": bool(abs(self.dt - 0.005) < 1e-12),
            "runtime_decimation_4": bool(self.dec == 4),
            "runtime_control_dt_20ms": bool(abs(self.ctrl_dt - 0.02) < 1e-12),
            "amp_yaml_physics_dt_5ms": bool(abs(float(self.amp_cfg.get("physics_dt", -1.0)) - 0.005) < 1e-12),
            "amp_yaml_decimation_4": bool(int(self.amp_cfg.get("decimation", -1)) == 4),
            "amp_yaml_frame_stacks_3": bool(self.amp_stacks == 3),
            "amp_yaml_obs_stack_term_major": bool(self.amp_cfg.get("obs_stack_order", "term_major") == "term_major"),
            "amp_yaml_observation_fields_sizes_234d": bool(amp_fields_ok),
            "amp_yaml_action_scale_23_finite_positive": amp_scale_ok,
            "amp_yaml_onnx_234d_input_23d_output": bool(amp_in_dim_ok and amp_out_dim_ok),
            "mimic_yaml_histories_10": bool(mimic_hist_proprio == HIST == mimic_hist_root),
            "mimic_yaml_future_steps_match_goal_frames": bool(mimic_future_jp == expected_future and mimic_future_root == expected_future and mimic_motion_future == expected_future),
            "mimic_yaml_action_scale_23_finite_positive": mimic_scale_ok,
            "mimic_yaml_onnx_input_histories_match": bool(mimic_shapes_ok),
            "mimic_yaml_onnx_output_23d": bool(mimic_out_dim_ok),
            "amp_ort_intra_inter_1": bool(self.amp_ort_meta["intra_op_num_threads"] == 1 and self.amp_ort_meta["inter_op_num_threads"] == 1),
            "mimic_ort_intra_inter_1": bool(self.mimic_ort_meta["intra_op_num_threads"] == 1 and self.mimic_ort_meta["inter_op_num_threads"] == 1),
        }
        if not all(yaml_contract_assertions.values()):
            raise AssertionError(f"YAML/timing/ORT contract assertion failed: {yaml_contract_assertions}")
        self.yaml_contract_assertions = yaml_contract_assertions
        self.yaml_contract_details = {
            "amp_scale_from_yaml_scalar": float(self.amp_cfg.get("action_scale", float("nan"))),
            "mimic_scale_from_yaml": {n: float(s) for n, s in zip(self.sim_names, self.mimic_scale)},
            "amp_field_sizes": [int(f["size"]) for f in self.amp_fields],
            "amp_obs_dim": int(self.amp_obs_dim), "amp_stacks": int(self.amp_stacks),
            "mimic_hist_proprio": mimic_hist_proprio, "mimic_hist_root": mimic_hist_root,
            "mimic_future_steps": mimic_future_jp, "mimic_input_shapes": mimic_input_shapes,
        }

        # Unified official-contact robot simulation: single RobotSim on the
        # official capsule XML by default, one initial reset only, explicit runtime assertions.
        self.xml_path = Path(xml_path) if xml_path is not None else Path(core.RPO_XML)
        self.xml_sha256 = _sha256_file(self.xml_path)
        self.sim = core.RobotSim(
            self.sim_names, self.mimic_default, mimic_kp, mimic_kd,
            self.mimic_scale, self.mimic_lim,
            delay_substeps=delay_substeps, lpf=lpf, tilt_stop=180.0,
            solver_iters=100, ls_iters=50, xml_path=self.xml_path,
        )
        m = self.sim.model
        if abs(float(m.opt.timestep) - self.dt) > 1e-12:
            raise AssertionError(f"compiled model timestep {m.opt.timestep} != runtime DT {self.dt}")
        # Hybrid ALWAYS applies/asserts unified official contact for default or
        # explicit YAML combinations. There is no legacy profile-contact branch.
        self.contact_effective = UP.apply_unified_official(m)
        self.frozen_contact = UP.frozen_contact_metrics(self.contact_effective)
        self.reset_count_at_start = int(self.sim.reset_count)

        # Runtime actual foot-ground contact probe for before/during/after switching.
        # Sampled from compiled MjData.contact (dim/friction/solref/solimp), not from metadata.
        mujoco_mod = getattr(core, "mujoco", None)
        self._ground_gid = -1
        self._foot_geom_ids = set()
        if mujoco_mod is not None:
            try:
                self._ground_gid = int(mujoco_mod.mj_name2id(
                    m, mujoco_mod.mjtObj.mjOBJ_GEOM, UP.OFFICIAL_GROUND_NAME))
            except Exception:
                self._ground_gid = -1
            for side in ("left", "right"):
                try:
                    bid = int(mujoco_mod.mj_name2id(
                        m, mujoco_mod.mjtObj.mjOBJ_BODY, f"{side}_ankle_roll_link"))
                except Exception:
                    bid = -1
                if bid < 0:
                    continue
                for gi in range(m.ngeom):
                    if int(m.geom_bodyid[gi]) == bid and (int(m.geom_contype[gi]) or int(m.geom_conaffinity[gi])):
                        self._foot_geom_ids.add(int(gi))
        self._contact_probe = {
            b: {
                "contact_instances": 0, "ticks_with_contact": 0,
                "dim_set": set(), "friction_set": set(), "solref_set": set(), "solimp_set": set(),
            }
            for b in ("before_switch", "during_switch", "after_switch", "after_return_amp")
        }

        # Model joint limits (for hard over-limit checks).
        self.joint_lo = np.full(self.n, -np.inf)
        self.joint_hi = np.full(self.n, np.inf)
        for i, name in enumerate(self.sim_names):
            jid = core.mujoco.mj_name2id(m, core.mujoco.mjtObj.mjOBJ_JOINT, name)
            if jid >= 0 and bool(m.jnt_limited[jid]):
                self.joint_lo[i] = float(m.jnt_range[jid, 0])
                self.joint_hi[i] = float(m.jnt_range[jid, 1])

        # Phased target rate limit: normal stable AMP_CONTROL = 0.25 rad/tick;
        # all switching / blend / settle / display / safety phases stay at 0.18.
        mt = float(max_target_delta)
        if not math.isfinite(mt) or mt <= 0.0:
            mt = MAX_TARGET_DELTA_RAD
        self.max_target_delta = min(mt, MAX_TARGET_DELTA_RAD)
        nat = float(normal_amp_target_delta)
        if not math.isfinite(nat) or nat <= 0.0:
            nat = AMP_CONTROL_TARGET_DELTA_RAD
        self.normal_amp_target_delta = min(nat, AMP_CONTROL_TARGET_DELTA_RAD)
        self.forward_cmd_ramp_per_tick = float(FORWARD_CMD_RAMP_PER_TICK)
        self._last_tick_rate_limit = self.max_target_delta
        self._last_tick_normal_amp_control = False
        self.blend_in_steps = max(1, int(round(float(blend_in_s) / self.ctrl_dt)))
        self.blend_out_steps = max(1, int(round(float(blend_out_s) / self.ctrl_dt)))
        self.end_hold_steps = max(1, int(round(float(end_hold_s) / self.ctrl_dt)))
        self.stand_hold_steps = max(1, int(round(STAND_HOLD_S / self.ctrl_dt)))
        self.compat_joint_max = float(compat_joint_max)
        self.compat_joint_rms = float(compat_joint_rms)
        self.compat_tilt_deg = float(compat_tilt_deg)

        # Motion slots.
        self.slots = default_motion_slots(Path(core.REPO))
        if motion_override:
            keys = list(self.slots.keys())
            for idx, mp in enumerate(motion_override):
                if idx < len(keys):
                    self.slots[keys[idx]] = Path(mp)
        self.motion_cache = {}
        self.motion_override = [str(Path(p)) for p in motion_override] if motion_override else None
        self.motion_slot_sha256 = {
            slot: _sha256_file(Path(path)) for slot, path in self.slots.items()
        }
        override_slots = set(list(self.slots.keys())[: len(motion_override)]) if motion_override else set()
        slot_hash_assertions = {}
        for slot, path in self.slots.items():
            if slot in override_slots:
                slot_hash_assertions[f"{slot}_override_file_present"] = bool(Path(path).is_file())
            else:
                slot_hash_assertions[f"{slot}_v6_file_present"] = bool(Path(path).is_file())
                slot_hash_assertions[f"{slot}_v6_sha256_matches_manifest"] = bool(
                    self.motion_slot_sha256.get(slot) == V6_MOTION_SLOT_SHA256[slot]
                )
        v6_manifest_path = Path(core.REPO) / V6_MANIFEST_REL
        self.v6_motion_manifest = {
            "path": str(v6_manifest_path),
            "sha256": _sha256_file(v6_manifest_path),
            "registered_sha256": V6_MANIFEST_SHA256,
        }
        self.v6_motion_manifest["sha256_matches_registered"] = bool(
            self.v6_motion_manifest["sha256"] == V6_MANIFEST_SHA256
        )
        slot_hash_assertions["v6_manifest_sha256_matches_registered"] = bool(
            self.v6_motion_manifest["sha256_matches_registered"]
        )
        self.motion_slot_hash_assertions = slot_hash_assertions
        if not all(slot_hash_assertions.values()):
            raise AssertionError(f"V6 motion slot SHA256 assertion failed: {slot_hash_assertions}")

        # Shared proprio/target ring buffer (50 Hz), initialized with H copies
        # of the initial standing state (no reset afterwards).
        s0 = self.sim.state()
        self.prev_executed = self.mimic_default.copy()
        self.ring = deque(maxlen=HIST)
        zero3 = np.zeros(3)
        for _ in range(HIST):
            self.ring.append(self._ring_entry(s0, self.prev_executed, zero3))

        # Runtime state.
        self.state = "AMP"
        self.user_cmd = np.zeros(3)
        self.user_cmd_requested = np.zeros(3)
        self._cmd_input_clamped = False
        self._cmd_input_out_of_range_mask = np.zeros(3, dtype=bool)
        self._cmd_input_invalid = False
        self._cmd_input_invalid_mask = np.zeros(3, dtype=bool)
        self.command_clamp_event_count = 0
        self.command_clamp_axis_event_counts = np.zeros(3, dtype=np.int64)
        self.command_invalid_event_count = 0
        self.command_invalid_axis_event_counts = np.zeros(3, dtype=np.int64)
        self.effective_amp_cmd = np.zeros(3)
        self._forward_cmd_vx = 0.0
        self.forward_cmd_ramp_activations = 0
        self.forward_cmd_ramp_max_up_step = 0.0
        self.pending_action = None
        self.active_action = None
        self.joystick_enabled = True
        self.stand_gate_steps = 0
        self.stand_gate_met = False
        self.blend_step = 0
        self.blend_total = self.blend_in_steps
        self.blend_start_target = self.prev_executed.copy()
        self.hold_step = 0
        self.ref_f = 0
        self.aligned = None
        self.mimic_hist = deque(maxlen=HIST)
        self.hard_latched = False
        self.action_aborted = False
        self.entry_count = 0
        self.completed_actions = 0
        self.control_steps = 0
        self._amp_return_event_pending = False
        self._amp_return_reason = None
        self.pending_return = None
        self._rearm_first_tick_pending = False

        self.events = []
        self.entry_attempts = []
        self.soft_events = []
        self.hard_events = []
        self.action_complete_events = []
        self.rate_limit_activations = 0
        self.rate_limit_activations_by_phase = {}
        self._init_logs()

    # ------------------------------------------------------------ contact probe
    def _sample_foot_ground_contacts(self, phase_tick):
        if self._ground_gid < 0 or not self._foot_geom_ids:
            return
        if phase_tick in ("MIMIC_BLEND_IN", "AMP_BLEND_OUT"):
            bucket = "during_switch"
        elif phase_tick in ("MIMIC_PLAY", "MIMIC_END_HOLD"):
            bucket = "after_switch"
        elif phase_tick in ("AMP", "AMP_SETTLE", "REARM_SETTLE"):
            if self.entry_count == 0 and self.completed_actions == 0:
                bucket = "before_switch"
            else:
                bucket = "after_return_amp"
        else:
            return
        rec = self._contact_probe[bucket]
        d = self.sim.data
        found = 0
        for ci in range(int(d.ncon)):
            c = d.contact[ci]
            g1, g2 = int(c.geom1), int(c.geom2)
            if g1 == self._ground_gid:
                other = g2
            elif g2 == self._ground_gid:
                other = g1
            else:
                continue
            if other not in self._foot_geom_ids:
                continue
            found += 1
            rec["contact_instances"] += 1
            rec["dim_set"].add(int(c.dim))
            rec["friction_set"].add(tuple(round(float(x), 6) for x in np.asarray(c.friction).reshape(-1)))
            rec["solref_set"].add(tuple(round(float(x), 6) for x in np.asarray(c.solref).reshape(-1)))
            rec["solimp_set"].add(tuple(round(float(x), 6) for x in np.asarray(c.solimp).reshape(-1)))
        if found:
            rec["ticks_with_contact"] += 1

    def _contact_runtime_metrics(self):
        def _sorted(vals):
            return [list(x) if isinstance(x, tuple) else int(x) for x in sorted(vals)]
        buckets = {}
        for b, rec in self._contact_probe.items():
            buckets[b] = {
                "contact_instances": int(rec["contact_instances"]),
                "ticks_with_contact": int(rec["ticks_with_contact"]),
                "dim_set": sorted(int(x) for x in rec["dim_set"]),
                "friction_set": [list(x) for x in sorted(rec["friction_set"])],
                "solref_set": [list(x) for x in sorted(rec["solref_set"])],
                "solimp_set": [list(x) for x in sorted(rec["solimp_set"])],
            }
        exp = {
            "dim_set": [UP.OFFICIAL_CONDIM],
            "friction_set": [[0.9, 0.9, 0.2, 0.2, 0.2]],
            "solref_set": [[0.001, 2.0]],
            "solimp_set": [[0.9, 0.95, 0.001, 0.5, 2.0]],
        }
        def exact(bucket):
            v = buckets[bucket]
            return bool(
                v["contact_instances"] > 0
                and v["dim_set"] == exp["dim_set"]
                and v["friction_set"] == exp["friction_set"]
                and v["solref_set"] == exp["solref_set"]
                and v["solimp_set"] == exp["solimp_set"]
            )
        assertions = {
            "before_switch_has_contacts": bool(buckets["before_switch"]["contact_instances"] > 0),
            "during_switch_has_contacts": bool(buckets["during_switch"]["contact_instances"] > 0),
            "after_switch_has_contacts": bool(buckets["after_switch"]["contact_instances"] > 0),
            "after_return_amp_has_contacts": bool(buckets["after_return_amp"]["contact_instances"] > 0),
            "before_switch_exact_official": exact("before_switch"),
            "during_switch_exact_official": exact("during_switch"),
            "after_switch_exact_official": exact("after_switch"),
            "after_return_amp_exact_official": exact("after_return_amp"),
            "same_contact_sets_before_during_after_return": bool(
                buckets["before_switch"]["dim_set"] == buckets["during_switch"]["dim_set"] == buckets["after_switch"]["dim_set"] == buckets["after_return_amp"]["dim_set"] == exp["dim_set"]
                and buckets["before_switch"]["friction_set"] == buckets["during_switch"]["friction_set"] == buckets["after_switch"]["friction_set"] == buckets["after_return_amp"]["friction_set"] == exp["friction_set"]
                and buckets["before_switch"]["solref_set"] == buckets["during_switch"]["solref_set"] == buckets["after_switch"]["solref_set"] == buckets["after_return_amp"]["solref_set"] == exp["solref_set"]
                and buckets["before_switch"]["solimp_set"] == buckets["during_switch"]["solimp_set"] == buckets["after_switch"]["solimp_set"] == buckets["after_return_amp"]["solimp_set"] == exp["solimp_set"]
            ),
        }
        observed = [buckets[b] for b in buckets if buckets[b]["contact_instances"] > 0]
        observed_exact = bool(
            all(
                v["dim_set"] == exp["dim_set"] and v["friction_set"] == exp["friction_set"]
                and v["solref_set"] == exp["solref_set"] and v["solimp_set"] == exp["solimp_set"]
                for v in observed
            )
        )
        return {
            "mode": "unified_official",
            "expected_official": exp,
            "buckets": buckets,
            "assertions": assertions,
            "all_assertions_pass": bool(all(assertions.values())),
            "unchanged_across_switch": bool(all(assertions.values())),
            "observed_contact_buckets_count": len(observed),
            "observed_contacts_exact_official": bool(observed_exact),
            "note": "Actual compiled MjData.contact foot-ground dim/friction/solref/solimp sampled during before/during/after/after-return phases.",
        }

    # ------------------------------------------------------------ logging init
    def _init_logs(self):
        self.log_ctrl = {k: [] for k in (
            "t", "phase", "policy", "cycle", "cmd", "user_cmd", "user_cmd_requested",
            "cmd_clamp_applied", "cmd_invalid_applied", "raw_action",
            "raw_target", "blended_target", "executed_target", "applied_target",
            "blend_alpha", "ref_frame", "tilt_deg", "gyro_norm", "qd_rms",
            "stand_gate_met", "joystick_enabled", "rate_limited", "mj_time",
            "rate_limit_rad", "normal_amp_control",
            "diag_root_pos_finite", "diag_lin_vel_w_finite",
            "q", "qd", "root_pos", "root_quat", "root_vel", "imu_ang_vel",
        )}
        self.log_sub = {k: [] for k in (
            "t", "mj_time_sub", "tau_preclip", "tau_postclip", "applied_sub_target", "phase_sub",
        )}

    def _ring_entry(self, s, executed, cmd):
        return {
            "q": np.asarray(s["q"], float).copy(),
            "qd": np.asarray(s["qd"], float).copy(),
            "ang_vel_b": np.asarray(s["ang_vel_b"], float).copy(),
            "g_b": np.asarray(s["g_b"], float).copy(),
            "root_quat": np.asarray(s["root_quat"], float).copy(),
            "executed": np.asarray(executed, float).copy(),
            "cmd": np.asarray(cmd, float).copy(),
        }

    # ------------------------------------------------------------ public API
    def set_user_cmd(self, cmd):
        """Set three-axis Hybrid command through the single clamped entry point.

        Out-of-range requested values are clamped to COMMAND_LIMITS_DICT:
        vx [-0.75, 2.0] m/s, vy [-0.6, 0.6] m/s, wz [-1.5, 1.5] rad/s.
        Raw requested + clamped actual + clamp flag/counters are logged and
        reported in metrics; zero/brake/safety immediate behavior is unchanged.
        """
        clamped, requested, out_mask, invalid = clamp_user_cmd(cmd)
        requested = np.asarray(requested, dtype=np.float64).reshape(-1)
        self.user_cmd_requested = requested.copy()
        self.user_cmd = np.asarray(clamped, dtype=np.float64).reshape(3).copy()
        self._cmd_input_clamped = bool(out_mask.any())
        self._cmd_input_out_of_range_mask = np.asarray(out_mask, dtype=bool).reshape(3).copy()
        self._cmd_input_invalid = bool(invalid)
        nf_mask = ~np.isfinite(requested) if requested.size == 3 else np.ones(3, dtype=bool)
        if invalid and not nf_mask.any():
            nf_mask = np.ones(3, dtype=bool)
        self._cmd_input_invalid_mask = nf_mask.astype(bool) if invalid else np.zeros(3, dtype=bool)
        if invalid:
            self.command_invalid_event_count += 1
            self.command_invalid_axis_event_counts += self._cmd_input_invalid_mask.astype(np.int64)
        if self._cmd_input_clamped:
            self.command_clamp_event_count += 1
            self.command_clamp_axis_event_counts += self._cmd_input_out_of_range_mask.astype(np.int64)

    def request_action(self, slot: str) -> tuple[bool, str]:
        if self.hard_latched or self.state == "HARD_SAFETY":
            return False, "hard_safety_latched"
        if self.state != "AMP":
            return False, f"busy:{self.state}"
        if self.pending_action is not None:
            return False, f"pending:{self.pending_action}"
        if slot not in self.slots:
            return False, f"unknown_slot:{slot}"
        if Path(self.slots[slot]).is_file() is False:
            return False, f"missing_motion:{self.slots[slot]}"
        self.pending_action = slot
        return True, "queued"

    def get_status(self) -> dict:
        return {
            "state": self.state, "pending_action": self.pending_action,
            "active_action": self.active_action, "stand_gate_met": self.stand_gate_met,
            "joystick_enabled": self.joystick_enabled, "hard_latched": self.hard_latched,
            "ref_f": self.ref_f, "user_cmd": self.user_cmd.copy(),
            "user_cmd_requested": np.asarray(self.user_cmd_requested, dtype=np.float64).copy(),
            "cmd_clamp_applied": bool(self._cmd_input_clamped),
            "cmd_out_of_range_mask": [bool(x) for x in np.asarray(self._cmd_input_out_of_range_mask).reshape(-1)],
            "cmd_invalid_applied": bool(self._cmd_input_invalid),
            "cmd_invalid_axis_mask": [bool(x) for x in np.asarray(self._cmd_input_invalid_mask).reshape(-1)],
            "effective_amp_cmd": np.asarray(self.effective_amp_cmd, dtype=np.float64).copy(),
            "forward_cmd_ramp_vx": float(self._forward_cmd_vx),
            "entry_count": self.entry_count, "completed_actions": self.completed_actions,
            "soft_events": len(self.soft_events), "hard_events": len(self.hard_events),
        }

    def explicit_rearm(self, confirm: bool = False) -> tuple[bool, str]:
        """Explicit operator re-enable after HARD_SAFETY (never called automatically).

        Requires confirm=True, a valid in-range proprioceptive state AND the stand
        gate conditions (tilt / gyro / joint-speed RMS) at the moment of re-arm.
        Then rebuilds delay/LPF/target/previous-executed/observation history from
        the current measured q, clears old commands/action/pending-return state,
        and enters the independent REARM_SETTLE hold state.  Raw MjData is not reset
        and completed_actions is never incremented by re-arm release.
        """
        if not confirm:
            return False, "explicit_rearm_requires_confirm_true"
        if not (self.hard_latched or self.state == "HARD_SAFETY"):
            return False, "not_in_hard_safety"
        s = self.sim.state()
        ok, reason = self._validate_state(s)
        if ok:
            ok, reason = self._validate_measured_joint_limits(s["q"])
        if not ok:
            return False, f"cannot_rearm:{reason}"
        stand_cond, tilt, gyro, qd_rms = self._stand_conditions(s)
        if not stand_cond:
            return False, (
                f"cannot_rearm:not_standable:tilt={tilt:.3f},gyro={gyro:.3f},qd_rms={qd_rms:.3f}"
            )
        q_now = np.asarray(s["q"], dtype=np.float64).copy()
        # Immediately synchronize the simulator target/LPF/delay queues and
        # controller execution/history buffers to the current measured q so no
        # pre-fault delayed target can replay after rearm.
        self.sim.resync_targets(q_now)
        zero3 = np.zeros(3)
        self.hard_latched = False
        self.state = "REARM_SETTLE"
        self.pending_action = None
        self.active_action = None
        self.joystick_enabled = False
        self.pending_return = None
        self._amp_return_event_pending = False
        self._amp_return_reason = None
        self.stand_gate_steps = 0
        self.stand_gate_met = False
        self.blend_step = 0
        self.blend_total = self.blend_in_steps
        self.blend_start_target = q_now.copy()
        self.hold_step = 0
        self.ref_f = 0
        self.user_cmd = np.zeros(3)
        self.user_cmd_requested = np.zeros(3)
        self._cmd_input_clamped = False
        self._cmd_input_out_of_range_mask = np.zeros(3, dtype=bool)
        self._cmd_input_invalid = False
        self._cmd_input_invalid_mask = np.zeros(3, dtype=bool)
        self.effective_amp_cmd = np.zeros(3)
        self._reset_forward_cmd_ramp()
        self.action_aborted = False
        self.aligned = None
        self.mimic_hist = deque(maxlen=HIST)
        self.prev_executed = q_now.copy()
        self._rearm_first_tick_pending = True
        self.ring = deque(maxlen=HIST)
        for _ in range(HIST):
            self.ring.append(self._ring_entry(s, self.prev_executed, zero3))
        self._record_event(
            "explicit_rearm", self.entry_count, self.control_steps,
            self.control_steps * self.ctrl_dt, len(self.log_sub["t"]),
            {"from": "HARD_SAFETY", "confirm": True, "state": "REARM_SETTLE",
             "tilt_deg": float(tilt), "gyro_norm": float(gyro), "qd_rms": float(qd_rms)},
        )
        return True, "rearmed_to_REARM_SETTLE"

    # ------------------------------------------------------------ helpers
    def _load_motion(self, slot):
        if slot in self.motion_cache:
            return self.motion_cache[slot]
        path = Path(self.slots[slot])
        jp, rp, rq = self.core.load_motion(path)
        self.motion_cache[slot] = (jp, rp, rq)
        return jp, rp, rq

    def _inverse_amp(self, executed):
        q_amp = np.asarray(executed, float)[self.amp_to_sim]
        return (q_amp - self.amp_default) / self.amp_scale

    def _inverse_mimic(self, executed):
        return (np.asarray(executed, float) - self.mimic_default) / self.mimic_scale

    def _align_reference(self, jp, rp, rq, s, slot=None):
        jp = np.asarray(jp, float)
        rp = np.asarray(rp, float)
        rq = np.asarray(rq, float)
        finite_ok = bool(np.isfinite(jp).all() and np.isfinite(rp).all() and np.isfinite(rq).all())
        if finite_ok and len(jp) < 2:
            finite_ok = False
        if not finite_ok:
            return {
                "accepted": False, "reason": "invalid_reference_data",
                "joint_max_rad": float("nan"), "joint_rms_rad": float("nan"),
                "ref_tilt_deg": float("nan"), "rel_tilt_deg": float("nan"),
                "ref_max_tilt_deg": float("nan"),
                "yaw_delta_rad": float("nan"),
            }
        rq_norms = np.linalg.norm(rq, axis=1)
        if rq.ndim != 2 or rq.shape[1] != 4 or np.any(~np.isfinite(rq_norms)) or np.any(rq_norms < 1e-6):
            return {
                "accepted": False, "reason": "invalid_reference_quat_norm",
                "joint_max_rad": float("nan"), "joint_rms_rad": float("nan"),
                "ref_tilt_deg": float("nan"), "rel_tilt_deg": float("nan"),
                "ref_max_tilt_deg": float("nan"),
                "yaw_delta_rad": float("nan"),
            }
        rqn = rq / rq_norms[:, None]
        yaw_robot = quat_yaw(s["root_quat"], self.core)
        yaw_ref0 = quat_yaw(rqn[0], self.core)
        dyaw = wrap_pi(yaw_robot - yaw_ref0)
        qy = np.array([math.cos(dyaw / 2.0), 0.0, 0.0, math.sin(dyaw / 2.0)])
        rq_a = np.array([quat_normalize(quat_mul(qy, q)) for q in rqn])
        rp_a = rp.copy()
        rel_xy = rp[:, :2] - rp[0, :2]
        c, sn = math.cos(dyaw), math.sin(dyaw)
        rp_a[:, 0] = c * rel_xy[:, 0] - sn * rel_xy[:, 1]
        rp_a[:, 1] = sn * rel_xy[:, 0] + c * rel_xy[:, 1]
        rp_a[:, 2] = rp[:, 2]
        dq = np.asarray(s["q"], float) - jp[0]
        joint_max = float(np.max(np.abs(dq)))
        joint_rms = float(np.sqrt(np.mean(np.square(dq))))
        rel_q = quat_normalize(quat_mul(quat_conj(quat_normalize(s["root_quat"])), rq_a[0]))
        rel_tilt = float(self.core.tilt_deg(rel_q))
        ref_tilt = float(self.core.tilt_deg(rq_a[0]))
        ref_max_tilt = float(max(self.core.tilt_deg(q) for q in rq_a))
        reasons = []
        if joint_max > self.compat_joint_max:
            reasons.append(f"joint_max>{self.compat_joint_max}")
        if joint_rms > self.compat_joint_rms:
            reasons.append(f"joint_rms>{self.compat_joint_rms}")
        if ref_tilt > self.compat_tilt_deg:
            reasons.append(f"ref_tilt>{self.compat_tilt_deg}")
        if rel_tilt > self.compat_tilt_deg:
            reasons.append(f"rel_tilt>{self.compat_tilt_deg}")
        ref_max_tilt_limit = float(HARD_TILT_DEG if slot == "kneel_getup" else COMPAT_MAX_REF_TILT_DEG)
        if ref_max_tilt > ref_max_tilt_limit:
            reasons.append(f"ref_max_tilt>{ref_max_tilt_limit}")
        return {
            "jp": jp, "rp": rp_a, "rq": rq_a,
            "joint_max_rad": joint_max, "joint_rms_rad": joint_rms,
            "ref_tilt_deg": ref_tilt, "rel_tilt_deg": rel_tilt,
            "ref_max_tilt_deg": ref_max_tilt,
            "ref_max_tilt_limit_deg": ref_max_tilt_limit,
            "slot": slot,
            "ground_action_slot_compat": bool(slot == "kneel_getup"),
            "yaw_delta_rad": float(dyaw), "accepted": len(reasons) == 0,
            "reason": ",".join(reasons) if reasons else "accepted",
        }

    def _build_amp_obs(self, current_cmd):
        ring = list(self.ring)
        # entries: ring[-3]=state S_{i-2}, ring[-2]=S_{i-1}, ring[-1]=S_i
        st_frames = [ring[-3], ring[-2], ring[-1]]
        cmd_frames = [ring[-2]["cmd"], ring[-1]["cmd"], np.asarray(current_cmd, float)]
        act_frames = [
            self._inverse_amp(ring[-3]["executed"]),
            self._inverse_amp(ring[-2]["executed"]),
            self._inverse_amp(ring[-1]["executed"]),
        ]
        source_frames = {
            "base_ang_vel": [f["ang_vel_b"] for f in st_frames],
            "projected_gravity": [f["g_b"] for f in st_frames],
            "command": cmd_frames,
            "joint_pos": [
                f["q"][self.amp_to_sim] - self.amp_default for f in st_frames
            ],
            "joint_vel": [f["qd"][self.amp_to_sim] for f in st_frames],
            "actions": act_frames,
        }
        chunks = []
        for fld in self.amp_fields:
            src = fld["source"]
            if src not in source_frames:
                raise ValueError(f"unsupported AMP obs source {src!r}")
            frames = source_frames[src]
            if len(frames) != self.amp_stacks:
                raise ValueError("AMP frame stack length mismatch")
            for v in frames:
                arr = np.asarray(v, float).reshape(-1)
                if arr.size != int(fld["size"]):
                    raise ValueError(f"AMP field {fld['name']} size mismatch")
                chunks.append(arr)
        obs = np.concatenate(chunks).astype(np.float32)
        if obs.size != self.amp_obs_dim:
            raise ValueError(f"AMP obs dim {obs.size} != {self.amp_obs_dim}")
        return obs

    def _build_mimic_inputs(self):
        if self.aligned is None or len(self.mimic_hist) != HIST:
            raise ValueError("mimic history/reference not initialized")
        proprio = np.concatenate([
            np.concatenate((
                h["q"] - self.mimic_default,
                h["qd"],
                h["ang_vel_b"],
                h["g_b"],
                h["action"],
            )) for h in self.mimic_hist
        ]).astype(np.float32)
        root_quat_hist = np.concatenate([
            np.concatenate((h["robot_quat"], h["ref_quat"])) for h in self.mimic_hist
        ]).astype(np.float32)
        ref_jp, ref_root = self.core.ref_window(
            self.aligned["jp"], self.aligned["rp"], self.aligned["rq"], self.ref_f, GOAL_FRAMES
        )
        return {
            "proprio": proprio,
            "root_quat_hist": root_quat_hist,
            "ref_joint_pos": ref_jp,
            "ref_root": ref_root,
        }

    def _infer_amp(self, obs):
        out = self.amp_sess.run(None, {self.amp_in_name: obs[None, :]})[0]
        a = np.asarray(out, dtype=np.float64).reshape(-1)
        if a.size != N_JOINT:
            raise ValueError(f"AMP ONNX returned {a.size} actions, expected 23")
        target_amp = self.amp_default + self.amp_scale * a
        raw_target = np.empty(self.n, dtype=np.float64)
        raw_target[self.amp_to_sim] = target_amp
        return a, raw_target

    def _infer_mimic(self, inp):
        out = self.mimic_sess.run(None, {name: inp[name] for name in self.mimic_in_names})[0]
        a = np.asarray(out, dtype=np.float64).reshape(-1)
        if a.size != N_JOINT:
            raise ValueError(f"mimic ONNX returned {a.size} actions, expected 23")
        raw_target = self.mimic_default + self.mimic_scale * a
        return a, raw_target

    def _reset_forward_cmd_ramp(self):
        """Clear positive-forward command ramp state (leave AMP / non-control / rearm)."""
        self._forward_cmd_vx = 0.0

    def _phase_target_rate_limit(self, normal_amp_control: bool) -> float:
        return float(self.normal_amp_target_delta if normal_amp_control else self.max_target_delta)

    def _rate_limit(self, blended, prev, limit=None):
        lim = float(self.max_target_delta if limit is None else limit)
        delta = np.asarray(blended, float) - np.asarray(prev, float)
        limited = np.clip(delta, -lim, lim)
        clipped = bool(np.any(np.abs(delta) > lim + 1e-12))
        self._last_rate_limit_used = lim
        return np.asarray(prev, float) + limited, clipped

    def _apply_forward_cmd_ramp(self, requested, normal_amp_control: bool):
        """Uniform forward positive-vx ramp at the actual AMP command entry.

        Positive forward vx increases are capped at +0.03 m/s per 50 Hz tick
        (+1.5 m/s^2).  Zero command, deceleration/reduction, negative/reverse
        command and safety forced-zero take effect immediately with no ramp.
        The returned command (not the raw requested user_cmd) is what enters
        policy observations/history and the shared ring buffer.
        """
        if not normal_amp_control:
            self._reset_forward_cmd_ramp()
            return np.zeros(3)
        req = np.asarray(requested, float).reshape(3).copy()
        prev = float(self._forward_cmd_vx)
        target_vx = float(req[0])
        new_vx = target_vx
        if math.isfinite(target_vx) and target_vx > 0.0 and target_vx > prev + 1e-12:
            cap = prev + self.forward_cmd_ramp_per_tick
            if cap < target_vx:
                new_vx = cap
                self.forward_cmd_ramp_activations += 1
                if (new_vx - prev) > self.forward_cmd_ramp_max_up_step:
                    self.forward_cmd_ramp_max_up_step = float(new_vx - prev)
            else:
                new_vx = target_vx
        else:
            # zero, braking/deceleration, negative/reverse: immediate (no ramp)
            new_vx = target_vx
        self._forward_cmd_vx = float(new_vx)
        out = req.copy()
        out[0] = float(new_vx)
        return out

    def _stand_conditions(self, s):
        tilt = float(s["tilt"])
        gyro = float(np.linalg.norm(s["ang_vel_b"]))
        qd_rms = float(np.sqrt(np.mean(np.square(s["qd"]))))
        ok = (tilt < STAND_TILT_DEG) and (gyro < STAND_GYRO_RADS) and (qd_rms < STAND_QD_RMS_RADS)
        return ok, tilt, gyro, qd_rms

    def _safe_state_for_log(self, s):
        """Finite copy of a state snapshot for fault-path telemetry (raw MjData is untouched)."""
        out = {}
        for k, v in s.items():
            arr = np.asarray(v, dtype=np.float64)
            if arr.ndim == 0:
                val = float(arr)
                if k == "tilt":
                    out[k] = val if math.isfinite(val) else 180.0
                else:
                    out[k] = val if math.isfinite(val) else 0.0
            else:
                out[k] = np.nan_to_num(arr.copy(), nan=0.0, posinf=0.0, neginf=0.0)
        return out

    def _validate_state(self, s):
        for key in ("q", "qd", "ang_vel_b", "root_quat", "g_b"):
            arr = np.asarray(s.get(key, np.array([np.nan])), dtype=np.float64)
            if arr.size == 0 or not np.isfinite(arr).all():
                return False, "state_nonfinite"
        if not math.isfinite(float(s.get("tilt", np.nan))):
            return False, "state_nonfinite"
        qn = float(np.linalg.norm(np.asarray(s["root_quat"], float)))
        if not math.isfinite(qn) or qn < 0.5:
            return False, "quat_invalid"
        return True, ""

    def _validate_measured_joint_limits(self, q):
        """Hard check of measured joint positions against MJCF ranges + tolerance."""
        q = np.asarray(q, dtype=np.float64)
        below = q < (self.joint_lo - HARD_JOINT_LIMIT_MARGIN_RAD)
        above = q > (self.joint_hi + HARD_JOINT_LIMIT_MARGIN_RAD)
        bad = np.flatnonzero(below | above)
        if bad.size:
            j = int(bad[0])
            side = "lower" if bool(below[j]) else "upper"
            return False, f"joint_over_limit:{self.sim_names[j]}:{side}"
        return True, ""

    def _validate_target_bounds(self, target, label):
        target = np.asarray(target, dtype=np.float64)
        if not np.isfinite(target).all():
            return False, f"{label}_target_nonfinite"
        below = target < (self.joint_lo - HARD_TARGET_LIMIT_MARGIN_RAD)
        above = target > (self.joint_hi + HARD_TARGET_LIMIT_MARGIN_RAD)
        bad = np.flatnonzero(below | above)
        if bad.size:
            j = int(bad[0])
            side = "lower" if bool(below[j]) else "upper"
            return False, f"{label}_target_over_joint_limit:{self.sim_names[j]}:{side}"
        return True, ""

    def _validate_policy_output(self, action, raw_target, active):
        action = np.asarray(action, dtype=np.float64)
        raw_target = np.asarray(raw_target, dtype=np.float64)
        if not (np.isfinite(action).all() and np.isfinite(raw_target).all()):
            return False, f"{active}_nonfinite_output"
        if float(np.max(np.abs(action))) > HARD_ABS_ACTION_MAX:
            return False, f"{active}_action_over_limit"
        ok, _ = self._validate_target_bounds(raw_target, f"{active}_raw")
        if not ok:
            return False, f"{active}_target_over_joint_limit"
        return True, ""

    def _init_mimic_history_from_ring(self):
        self.mimic_hist = deque(maxlen=HIST)
        ref0 = self.aligned["rq"][0]
        for ent in list(self.ring)[-HIST:]:
            self.mimic_hist.append({
                "q": ent["q"].copy(),
                "qd": ent["qd"].copy(),
                "ang_vel_b": ent["ang_vel_b"].copy(),
                "g_b": ent["g_b"].copy(),
                "robot_quat": ent["root_quat"].copy(),
                "ref_quat": np.asarray(ref0, float).copy(),
                "action": self._inverse_mimic(ent["executed"]).copy(),
            })

    def _push_mimic_history(self, s_after, executed_target, ref_f, ref_quat):
        self.mimic_hist.append({
            "q": np.asarray(s_after["q"], float).copy(),
            "qd": np.asarray(s_after["qd"], float).copy(),
            "ang_vel_b": np.asarray(s_after["ang_vel_b"], float).copy(),
            "g_b": np.asarray(s_after["g_b"], float).copy(),
            "robot_quat": np.asarray(s_after["root_quat"], float).copy(),
            "ref_quat": np.asarray(ref_quat, float).copy(),
            "action": self._inverse_mimic(executed_target).copy(),
        })

    def _record_event(self, etype, cycle, tick, time_s, substep_idx, extra=None):
        ev = {
            "type": etype,
            "cycle": int(cycle),
            "control_tick": int(tick),
            "time_s": float(time_s),
            "substep_index": int(substep_idx),
        }
        if extra:
            ev.update(extra)
        self.events.append(ev)

    @staticmethod
    def _is_nonfinite_or_invalid_reason(reason):
        reason = str(reason)
        return any(tok in reason for tok in (
            "state_nonfinite", "quat_invalid", "gravity_nonfinite", "joint_over_limit",
            "_nonfinite", "nonfinite_", "_action_over_limit", "_target_over_joint_limit",
            "target_nonfinite", "inference_exception", "substep_", "invalid_reference",
        ))

    def _trigger_hard(self, reason, k, t, s, phase_before, zero_torque=None):
        if zero_torque is None:
            zero_torque = self._is_nonfinite_or_invalid_reason(reason)
        self.hard_latched = True
        self.state = "HARD_SAFETY"
        self.pending_action = None
        self.active_action = None
        self.joystick_enabled = False
        self.effective_amp_cmd = np.zeros(3)
        self._reset_forward_cmd_ramp()
        self._last_tick_rate_limit = self.max_target_delta
        self._last_tick_normal_amp_control = False
        ev = {
            "reason": reason, "control_tick": int(k), "time_s": float(t),
            "substep_index": len(self.log_sub["t"]), "phase_before": phase_before,
            "zero_torque_trigger_tick": bool(zero_torque),
        }
        self.hard_events.append(ev)
        self._record_event("hard_safety", self.entry_count, k, t, len(self.log_sub["t"]), {"reason": reason})
        self._hard_step(reason, k, t, s, phase_before, zero_torque=bool(zero_torque))

    def _hard_step(self, reason, k, t, s, phase_before, zero_torque=False):
        if zero_torque:
            res = self.sim.step_zero(record_substeps=True)
        else:
            res = self.sim.step_damping(gain=HARD_DAMPING_GAIN, record_substeps=True)
        self._append_substeps(k, res, "HARD_SAFETY")
        s_after_raw = self.sim.state()
        s_safe = self._safe_state_for_log(s)
        s_after = self._safe_state_for_log(s_after_raw)
        executed = np.asarray(self.prev_executed, float).copy()
        if not np.isfinite(executed).all():
            executed = np.zeros(self.n)
        self.ring.append(self._ring_entry(s_after, executed, np.zeros(3)))
        applied_target = res["target"] if res.get("target") is not None else np.zeros(self.n)
        applied_target = np.asarray(applied_target, float)
        if not np.isfinite(applied_target).all():
            applied_target = np.zeros(self.n)
        self._append_control(
            k, t, phase_before="HARD_SAFETY", policy=0, cycle=self.entry_count,
            cmd=np.zeros(3), raw_action=np.zeros(N_JOINT),
            raw_target=executed, blended_target=executed, executed_target=executed,
            applied_target=applied_target,
            blend_alpha=0.0, ref_frame=-1, s=s_safe, s_after=s_after,
            stand_ok=False, rate_limited=False,
        )
        self.control_steps += 1

    def _finish_hard_after_step(self, reason, k, t, phase_before, s, s_after, res):
        """Latch hard safety after a normal path substep fault without a second step."""
        self.hard_latched = True
        self.state = "HARD_SAFETY"
        self.pending_action = None
        self.active_action = None
        self.joystick_enabled = False
        self.effective_amp_cmd = np.zeros(3)
        self._reset_forward_cmd_ramp()
        self._last_tick_rate_limit = self.max_target_delta
        self._last_tick_normal_amp_control = False
        ev = {
            "reason": reason, "control_tick": int(k), "time_s": float(t),
            "substep_index": max(0, len(self.log_sub["t"]) - self.dec),
            "phase_before": phase_before, "zero_torque_trigger_tick": True,
        }
        self.hard_events.append(ev)
        self._record_event("hard_safety", self.entry_count, k, t, len(self.log_sub["t"]), {"reason": reason})
        s_safe = self._safe_state_for_log(s)
        s_after_safe = self._safe_state_for_log(s_after)
        executed = np.asarray(self.prev_executed, float).copy()
        if not np.isfinite(executed).all():
            executed = np.zeros(self.n)
        applied_target = res.get("target") if res.get("target") is not None else np.zeros(self.n)
        applied_target = np.asarray(applied_target, float)
        if not np.isfinite(applied_target).all():
            applied_target = np.zeros(self.n)
        self.ring.append(self._ring_entry(s_after_safe, executed, np.zeros(3)))
        self._append_control(
            k, t, phase_before=phase_before, policy=0, cycle=self.entry_count,
            cmd=np.zeros(3), raw_action=np.zeros(N_JOINT),
            raw_target=executed, blended_target=executed, executed_target=executed,
            applied_target=applied_target, blend_alpha=0.0, ref_frame=-1,
            s=s_safe, s_after=s_after_safe, stand_ok=False, rate_limited=False,
        )
        self.prev_executed = executed
        self.control_steps += 1

    def _append_substeps(self, k, res, phase_name):
        nsub = len(res["tau_preclip"])
        mj_times = res.get("mj_time_after")
        for j in range(nsub):
            t_sub = (k * self.dec + j) * self.dt
            self.log_sub["t"].append(t_sub)
            self.log_sub["mj_time_sub"].append(
                float(mj_times[j]) if mj_times is not None and j < len(mj_times)
                else float(self.sim.data.time)
            )
            self.log_sub["tau_preclip"].append(np.asarray(res["tau_preclip"][j], np.float32))
            self.log_sub["tau_postclip"].append(np.asarray(res["tau_postclip"][j], np.float32))
            if "applied_substeps" in res:
                self.log_sub["applied_sub_target"].append(
                    np.asarray(res["applied_substeps"][j], np.float32)
                )
            else:
                self.log_sub["applied_sub_target"].append(np.zeros(self.n, np.float32))
            self.log_sub["phase_sub"].append(PHASE_CODES.get(phase_name, 0))

    def _append_control(
        self, k, t, phase_before, policy, cycle, cmd, raw_action, raw_target,
        blended_target, executed_target, applied_target, blend_alpha, ref_frame,
        s, s_after, stand_ok, rate_limited,
    ):
        lc = self.log_ctrl
        lc["t"].append(float(t))
        lc["phase"].append(PHASE_CODES.get(phase_before, 0))
        lc["policy"].append(int(policy))
        lc["cycle"].append(int(cycle))
        lc["cmd"].append(np.asarray(cmd, np.float32).copy())
        lc["user_cmd"].append(np.asarray(self.user_cmd, np.float32).copy())
        lc["user_cmd_requested"].append(np.asarray(self.user_cmd_requested, np.float32).copy())
        lc["cmd_clamp_applied"].append(bool(self._cmd_input_clamped))
        lc["cmd_invalid_applied"].append(bool(self._cmd_input_invalid))
        lc["raw_action"].append(np.asarray(raw_action, np.float32).copy())
        lc["raw_target"].append(np.asarray(raw_target, np.float32).copy())
        lc["blended_target"].append(np.asarray(blended_target, np.float32).copy())
        lc["executed_target"].append(np.asarray(executed_target, np.float32).copy())
        lc["applied_target"].append(np.asarray(applied_target, np.float32).copy())
        lc["blend_alpha"].append(float(blend_alpha))
        lc["ref_frame"].append(int(ref_frame))
        lc["tilt_deg"].append(float(s["tilt"]))
        lc["gyro_norm"].append(float(np.linalg.norm(s["ang_vel_b"])))
        lc["qd_rms"].append(float(np.sqrt(np.mean(np.square(s["qd"])))))
        lc["stand_gate_met"].append(bool(stand_ok))
        lc["joystick_enabled"].append(bool(self.joystick_enabled))
        lc["rate_limited"].append(bool(rate_limited))
        lc["rate_limit_rad"].append(float(getattr(self, "_last_tick_rate_limit", self.max_target_delta)))
        lc["normal_amp_control"].append(bool(getattr(self, "_last_tick_normal_amp_control", False)))
        lc["mj_time"].append(float(self.sim.data.time))
        lc["diag_root_pos_finite"].append(bool(getattr(self.sim, "diag_root_pos_finite", True)))
        lc["diag_lin_vel_w_finite"].append(bool(getattr(self.sim, "diag_lin_vel_w_finite", True)))
        lc["q"].append(np.asarray(s["q"], np.float32).copy())
        lc["qd"].append(np.asarray(s["qd"], np.float32).copy())
        lc["root_pos"].append(np.asarray(s["root_pos"], np.float32).copy())
        lc["root_quat"].append(np.asarray(s["root_quat"], np.float32).copy())
        lc["root_vel"].append(np.asarray(s["lin_vel_w"], np.float32).copy())
        lc["imu_ang_vel"].append(np.asarray(s["ang_vel_b"], np.float32).copy())

    # ------------------------------------------------------------ main control tick
    def tick(self):
        k = self.control_steps
        t = k * self.ctrl_dt
        self._last_tick_rate_limit = self.max_target_delta
        self._last_tick_normal_amp_control = False
        self.effective_amp_cmd = np.zeros(3)
        s = self.sim.state()
        state_valid, invalid_reason = self._validate_state(s)
        if state_valid:
            joints_ok, joint_reason = self._validate_measured_joint_limits(s["q"])
            if not joints_ok:
                state_valid, invalid_reason = False, joint_reason

        # Already latched hard safety: no auto restart, bounded damping/zero forever.
        if self.state == "HARD_SAFETY" or self.hard_latched:
            if not self.hard_latched:
                self.hard_latched = True
            self._hard_step(invalid_reason or "latched", k, t, s, "HARD_SAFETY", zero_torque=False)
            return

        if not state_valid:
            self._trigger_hard(invalid_reason, k, t, s, self.state, zero_torque=True)
            return

        state_start = self.state
        # Amp-return policy switch at the start of a tick (created at the end of
        # the previous MIMIC_END_HOLD tick) is logged before substeps are appended.
        if self._amp_return_event_pending:
            self._amp_return_event_pending = False
            self._record_event(
                "amp_return", self.entry_count, k, t, len(self.log_sub["t"]),
                {"state": "AMP_BLEND_OUT", "reason": getattr(self, "_amp_return_reason", "action_end")},
            )

        # AMP command for this tick (joystick only when AMP ready, no pending action).
        if self.state == "AMP" and self.pending_action is None and self.joystick_enabled:
            amp_cmd = self.user_cmd.copy()
        else:
            amp_cmd = np.zeros(3)

        # AMP_SETTLE / independent REARM_SETTLE -> AMP release once stand gate met.
        stand_cond, tilt, gyro, qd_rms = self._stand_conditions(s)
        gate_eligible = (
            self.state in ("AMP", "AMP_SETTLE", "REARM_SETTLE")
            and float(np.linalg.norm(amp_cmd)) < 1e-9
        )
        if gate_eligible and stand_cond:
            self.stand_gate_steps += 1
        else:
            self.stand_gate_steps = 0
        self.stand_gate_met = self.stand_gate_steps >= self.stand_hold_steps
        if self.state in ("AMP_SETTLE", "REARM_SETTLE") and self.stand_gate_met:
            prev_settle_state = self.state
            self.state = "AMP"
            self.joystick_enabled = True
            self.stand_gate_steps = 0
            self.stand_gate_met = True
            if prev_settle_state == "AMP_SETTLE" and not self.action_aborted:
                self.completed_actions += 1
                self.action_complete_events.append({
                    "cycle": int(self.entry_count), "control_tick": int(k),
                    "time_s": float(t), "substep_index": len(self.log_sub["t"]),
                })
                self._record_event("action_complete", self.entry_count, k, t,
                                   len(self.log_sub["t"]), {"action": self.active_action})
            self.active_action = None
            self.action_aborted = False
            self.aligned = None
            amp_cmd = self.user_cmd.copy() if self.pending_action is None else np.zeros(3)

        # AMP -> MIMIC entry: pending action + stand gate satisfied.
        if self.state == "AMP" and self.pending_action is not None and self.stand_gate_met:
            slot = self.pending_action
            try:
                jp, rp, rq = self._load_motion(slot)
                align = self._align_reference(jp, rp, rq, s, slot=slot)
            except Exception as exc:  # malformed/missing reference data: reject entry safely
                align = {
                    "accepted": False, "reason": f"invalid_reference:{type(exc).__name__}",
                    "joint_max_rad": float("nan"), "joint_rms_rad": float("nan"),
                    "ref_tilt_deg": float("nan"), "rel_tilt_deg": float("nan"),
                    "ref_max_tilt_deg": float("nan"),
                    "yaw_delta_rad": float("nan"),
                }
            attempt = {
                "attempt": len(self.entry_attempts) + 1,
                "time_s": float(t), "control_tick": int(k),
                "slot": slot, "action": slot,
                **{kk: vv for kk, vv in align.items() if kk not in ("jp", "rp", "rq")},
            }
            self.entry_attempts.append(attempt)
            self.pending_action = None
            if align.get("accepted"):
                self.entry_count += 1
                self.active_action = slot
                self.action_aborted = False
                self.aligned = align
                self.state = "MIMIC_BLEND_IN"
                self.blend_step = 0
                self.blend_total = self.blend_in_steps
                self.blend_start_target = self.prev_executed.copy()
                self.ref_f = 0
                self.hold_step = 0
                self.joystick_enabled = False
                self._init_mimic_history_from_ring()
                self._record_event(
                    "mimic_enter", self.entry_count, k, t, len(self.log_sub["t"]),
                    {"action": slot, "state": "MIMIC_BLEND_IN",
                     "entry_attempt": attempt["attempt"]},
                )
            else:
                # Stay AMP; joystick remains released/resumes current user command.
                if self.state == "AMP" and self.joystick_enabled:
                    amp_cmd = self.user_cmd.copy()

        # Phase-aware tilt safety for ground-action slots: use the existing
        # numeric SOFT/HARD thresholds unchanged, but in low/ground reference
        # phases evaluate orientation relative to the aligned reference (Phase 1
        # relative-reference posture) instead of absolute root tilt.  Standing
        # display slots and all upright phases keep absolute-tilt checks.
        safety_tilt = float(tilt)
        safety_tilt_basis = "absolute_tilt"
        safety_ref_phase = "upright_or_non_mimic"
        if (
            self.state in MIMIC_PHASES and self.active_action in GROUND_ACTION_SLOTS
            and self.aligned is not None
        ):
            t_len = len(self.aligned["jp"])
            idx = min(int(self.ref_f), max(0, t_len - 1))
            rq_ref = np.asarray(self.aligned["rq"][idx], dtype=np.float64)
            rp_ref = np.asarray(self.aligned["rp"][idx], dtype=np.float64)
            ref_tilt = float(self.core.tilt_deg(rq_ref))
            ref_z = float(rp_ref[2]) if rp_ref.size >= 3 else float("nan")
            if bool(ref_tilt < HARD_TILT_DEG and ref_z > 0.62):
                safety_tilt = float(tilt)
                safety_tilt_basis = "absolute_upright_ref"
                safety_ref_phase = "upright_ref"
            else:
                safety_tilt = float(quat_angle_deg(s["root_quat"], rq_ref))
                safety_tilt_basis = "relative_ground_ref"
                safety_ref_phase = "ground_ref"

        # Soft anomaly only while still standable: controlled return to AMP zero.
        if self.state in MIMIC_PHASES:
            soft_cond = (
                (safety_tilt > SOFT_TILT_DEG and safety_tilt <= HARD_TILT_DEG)
                or (gyro > SOFT_GYRO_RADS and safety_tilt <= HARD_TILT_DEG)
            )
            if soft_cond:
                self.soft_events.append({
                    "time_s": float(t), "control_tick": int(k), "tilt_deg": float(tilt),
                    "safety_tilt_deg": float(safety_tilt),
                    "safety_tilt_basis": safety_tilt_basis,
                    "safety_ref_phase": safety_ref_phase,
                    "gyro_norm": float(gyro), "state_before": self.state,
                    "cycle": int(self.entry_count),
                })
                self.action_aborted = True
                self.state = "AMP_BLEND_OUT"
                self.blend_step = 0
                self.blend_total = self.blend_out_steps
                self.blend_start_target = self.prev_executed.copy()
                self.joystick_enabled = False
                self._amp_return_reason = "soft_protection"
                self._amp_return_event_pending = False
                self._record_event(
                    "amp_return", self.entry_count, k, t, len(self.log_sub["t"]),
                    {"state": "AMP_BLEND_OUT", "reason": "soft_protection"},
                )
                self.aligned = None
                self.active_action = None
                amp_cmd = np.zeros(3)

        # Hard anomaly: tilt > 30 deg is no longer standable; latched bounded damping.
        if safety_tilt > HARD_TILT_DEG:
            self._trigger_hard("tilt_over_limit", k, t, s, state_start, zero_torque=False)
            return

        # Active policy selection for this tick.
        # Normal stable AMP_CONTROL requires state START and END this tick in AMP,
        # no pending action, joystick enabled, no hard latch.  Any switch/blend,
        # settle/rearm, display or safety forcing uses zero/other-phase 0.18.
        normal_amp_control_tick = bool(
            state_start == "AMP" and self.state == "AMP"
            and self.pending_action is None and self.joystick_enabled
            and not self.hard_latched
        )
        recovery_hold = (self.state == "REARM_SETTLE" and self._rearm_first_tick_pending)
        if self.state in MIMIC_PHASES:
            active = "mimic"
            self._reset_forward_cmd_ramp()
            amp_cmd = np.zeros(3)
        else:
            active = "amp"
            amp_cmd = self._apply_forward_cmd_ramp(self.user_cmd, normal_amp_control_tick)
        self.effective_amp_cmd = np.asarray(amp_cmd, dtype=np.float64).copy()
        if not normal_amp_control_tick and self.state in MIMIC_PHASES:
            self._reset_forward_cmd_ramp()

        if recovery_hold:
            # First tick after re-arm: force target = current measured q so all 4
            # delayed/LPF substeps are exactly q (no old-target replay or jump).
            raw_action = np.zeros(N_JOINT)
            raw_target = np.asarray(s["q"], dtype=np.float64).copy()
        else:
            try:
                if active == "mimic":
                    obs_m = self._build_mimic_inputs()
                    raw_action, raw_target = self._infer_mimic(obs_m)
                else:
                    obs_a = self._build_amp_obs(amp_cmd)
                    raw_action, raw_target = self._infer_amp(obs_a)
            except Exception as exc:
                self._trigger_hard(f"inference_exception:{type(exc).__name__}", k, t, s, state_start, zero_torque=True)
                return
            ok, reason = self._validate_policy_output(raw_action, raw_target, active)
            if not ok:
                self._trigger_hard(reason, k, t, s, state_start, zero_torque=True)
                return

        # State-machine blend layer.
        blended = raw_target.copy()
        alpha = 1.0
        if self.state == "MIMIC_BLEND_IN":
            alpha = smoothstep((self.blend_step + 1) / float(self.blend_total))
            blended = (1.0 - alpha) * self.blend_start_target + alpha * raw_target
        elif self.state == "AMP_BLEND_OUT":
            alpha = smoothstep((self.blend_step + 1) / float(self.blend_total))
            blended = (1.0 - alpha) * self.blend_start_target + alpha * raw_target
        # Executed target = blended after phased per-tick target-angle delta limit.
        self._last_tick_normal_amp_control = bool(normal_amp_control_tick)
        tick_rate_limit = self._phase_target_rate_limit(normal_amp_control_tick)
        self._last_tick_rate_limit = float(tick_rate_limit)
        executed, rate_clipped = self._rate_limit(blended, self.prev_executed, limit=tick_rate_limit)
        ok_b, reason_b = self._validate_target_bounds(blended, "blended")
        if not ok_b:
            self._trigger_hard(reason_b, k, t, s, state_start, zero_torque=True)
            return
        if rate_clipped:
            self.rate_limit_activations += 1
            _rate_phase_key = "AMP_CONTROL" if normal_amp_control_tick else self.state
            self.rate_limit_activations_by_phase[_rate_phase_key] = (
                self.rate_limit_activations_by_phase.get(_rate_phase_key, 0) + 1
            )
        ok_e, reason_e = self._validate_target_bounds(executed, "executed")
        if not ok_e:
            self._trigger_hard(reason_e, k, t, s, state_start, zero_torque=True)
            return

        # Execute on shared MjData (single path; no reset).
        phase_tick = self.state
        policy_code = 1 if active == "mimic" else 0
        ref_frame_log = int(self.ref_f) if active == "mimic" else -1
        res = self.sim.step_target(executed, record_substeps=True)
        self._append_substeps(k, res, phase_tick)
        self._sample_foot_ground_contacts(phase_tick)
        s_after = self.sim.state()
        post_ok, post_reason = self._validate_state(s_after)
        if post_ok:
            post_j_ok, post_j_reason = self._validate_measured_joint_limits(s_after["q"])
            if not post_j_ok:
                post_ok, post_reason = False, post_j_reason
        step_fault = None
        if res.get("safety_invalid"):
            reasons = res.get("safety_reasons") or [res.get("last_substep_fault_reason") or "substep_fault"]
            step_fault = str(reasons[0])
        elif not res.get("post_state_valid", True):
            step_fault = str(res.get("post_state_reason") or "post_state_invalid")
        elif not post_ok:
            step_fault = post_reason
        if step_fault is not None:
            self._finish_hard_after_step(step_fault, k, t, phase_tick, s, s_after, res)
            return

        # Push shared ring entry after the step (state after action + target/cmd used).
        self.ring.append(self._ring_entry(s_after, executed, amp_cmd))

        # Update state-machine timers and next-tick mimic history.
        t_len = len(self.aligned["jp"]) if self.aligned is not None else 0
        if self.state == "MIMIC_BLEND_IN":
            self.blend_step += 1
            if self.blend_step >= self.blend_total:
                self.state = "MIMIC_PLAY"
                self.ref_f = min(1, t_len - 1)
                self.blend_step = 0
                next_ref = self.ref_f
            else:
                next_ref = 0
            self._push_mimic_history(
                s_after, executed, next_ref, self.aligned["rq"][min(next_ref, t_len - 1)]
            )
        elif self.state == "MIMIC_PLAY":
            if self.ref_f >= t_len - 1:
                self.state = "MIMIC_END_HOLD"
                self.hold_step = 0
                next_ref = t_len - 1
            else:
                self.ref_f += 1
                next_ref = self.ref_f
            self._push_mimic_history(
                s_after, executed, next_ref, self.aligned["rq"][min(next_ref, t_len - 1)]
            )
        elif self.state == "MIMIC_END_HOLD":
            self.hold_step += 1
            next_ref = t_len - 1
            if self.hold_step >= self.end_hold_steps:
                self.state = "AMP_BLEND_OUT"
                self.blend_step = 0
                self.blend_total = self.blend_out_steps
                self.blend_start_target = executed.copy()
                self.joystick_enabled = False
                self._amp_return_reason = "action_end"
                self._amp_return_event_pending = True
            else:
                self._push_mimic_history(
                    s_after, executed, next_ref, self.aligned["rq"][min(next_ref, t_len - 1)]
                )
        elif self.state == "AMP_BLEND_OUT":
            self.blend_step += 1
            if self.blend_step >= self.blend_total:
                self.state = "AMP_SETTLE"
                self.blend_step = 0
        # AMP / AMP_SETTLE stay in state; AMP_SETTLE -> AMP handled next tick at gate.

        self._append_control(
            k, t, phase_before=phase_tick, policy=policy_code, cycle=self.entry_count,
            cmd=amp_cmd, raw_action=raw_action, raw_target=raw_target,
            blended_target=blended, executed_target=executed,
            applied_target=res["target"], blend_alpha=alpha, ref_frame=ref_frame_log,
            s=s, s_after=s_after, stand_ok=self.stand_gate_met, rate_limited=rate_clipped,
        )
        self.prev_executed = executed.copy()
        if recovery_hold:
            self._rearm_first_tick_pending = False
        self.control_steps += 1

    # ------------------------------------------------------------ log / metrics
    def get_log(self):
        out = {}
        for k, v in self.log_ctrl.items():
            if k in ("t", "phase", "policy", "cycle", "blend_alpha", "ref_frame",
                     "tilt_deg", "gyro_norm", "qd_rms", "stand_gate_met",
                     "joystick_enabled", "rate_limited", "mj_time",
                     "diag_root_pos_finite", "diag_lin_vel_w_finite"):
                if k in ("stand_gate_met", "joystick_enabled", "rate_limited",
                         "normal_amp_control", "cmd_clamp_applied", "cmd_invalid_applied",
                         "diag_root_pos_finite", "diag_lin_vel_w_finite"):
                    out[k] = np.asarray(v, dtype=bool)
                elif k == "mj_time":
                    out[k] = np.asarray(v, dtype=np.float64)
                else:
                    out[k] = np.asarray(v, dtype=np.float32 if k not in ("phase", "policy", "cycle", "ref_frame") else np.int64)
            else:
                out[k] = np.asarray(v, dtype=np.float32)
        for k, v in self.log_sub.items():
            out_key = "t_sub" if k == "t" else k
            if k in ("phase_sub",):
                out[out_key] = np.asarray(v, dtype=np.int64)
            elif k == "mj_time_sub":
                out[out_key] = np.asarray(v, dtype=np.float64)
            else:
                out[out_key] = np.asarray(v, dtype=np.float32)
        out["phase_names"] = np.asarray(list(PHASE_CODES.keys()))
        out["joint_names"] = np.asarray(self.sim_names)
        return out

    def compute_metrics(self, driver_meta=None):
        log_c = self.get_log()
        n_ctrl = len(log_c["t"])
        n_sub = len(log_c["t_sub"]) if "t_sub" in log_c else len(self.log_sub["t"])
        t = log_c["t"].astype(np.float64)
        t_sub = np.asarray(self.log_sub["t"], dtype=np.float64)
        tau_pre = np.asarray(self.log_sub["tau_preclip"], dtype=np.float64)
        tau_post = np.asarray(self.log_sub["tau_postclip"], dtype=np.float64)
        lim = np.asarray(self.sim.lim, dtype=np.float64)
        D = self.dec
        if n_sub != n_ctrl * D:
            # Only possible if interrupted mid-tick (not expected).
            pass
        continuous_time = bool(
            n_ctrl > 0 and n_sub == n_ctrl * D
            and np.allclose(t, np.arange(n_ctrl) * self.ctrl_dt, atol=1e-6)
            and np.allclose(t_sub, np.arange(n_sub) * self.dt, atol=1e-7)
        )
        mj_t_sub = np.asarray(log_c.get("mj_time_sub", []), dtype=np.float64)
        mj_t_ctrl = np.asarray(log_c.get("mj_time", []), dtype=np.float64)
        mj_time_continuous = bool(
            n_ctrl > 0 and n_sub == n_ctrl * D
            and len(mj_t_sub) == n_sub and len(mj_t_ctrl) == n_ctrl
            and np.isfinite(mj_t_sub).all() and np.isfinite(mj_t_ctrl).all()
            and np.allclose(np.diff(mj_t_sub), self.dt, atol=1e-9)
            and np.allclose(np.diff(mj_t_ctrl), self.ctrl_dt, atol=1e-9)
            and np.allclose(mj_t_sub, np.arange(1, n_sub + 1) * self.dt, atol=1e-7)
            and np.allclose(mj_t_ctrl, np.arange(1, n_ctrl + 1) * self.ctrl_dt, atol=1e-7)
            and np.allclose(mj_t_ctrl, mj_t_sub[self.dec - 1::self.dec], atol=1e-7)
        )
        reset_count = int(self.sim.reset_count)
        no_reset = bool(reset_count == self.reset_count_at_start == 1 and continuous_time and mj_time_continuous)

        tilt = log_c["tilt_deg"].astype(np.float64)
        max_tilt_all = float(np.max(tilt)) if len(tilt) else float("nan")
        root_pos = log_c["root_pos"].astype(np.float64)
        root_z_min = float(np.min(root_pos[:, 2])) if len(root_pos) else float("nan")
        fall_detected = bool(
            self.hard_latched or (len(tilt) and max_tilt_all >= 45.0)
            or (len(root_pos) and root_z_min < 0.35)
        )

        # Raw / blended / executed target per-tick max changes (virtual initial stand target).
        def max_delta(arr):
            if len(arr) == 0:
                return float("nan"), float("nan")
            prev0 = np.vstack([self.mimic_default[None, :], arr.astype(np.float64)])
            d = np.abs(np.diff(prev0, axis=0))
            return float(d.max()), float(np.max(d, axis=1).max())
        raw_d, raw_tick = max_delta(log_c["raw_target"])
        blend_d, blend_tick = max_delta(log_c["blended_target"])
        exec_d, exec_tick = max_delta(log_c["executed_target"])
        # Phased executed-target delta accounting (visible in gate_hybrid).
        exec_arr = np.asarray(log_c["executed_target"], dtype=np.float64)
        prev0_exec = np.vstack([self.mimic_default[None, :], exec_arr])
        exec_tick_by_sample = (np.max(np.abs(np.diff(prev0_exec, axis=0)), axis=1)
                               if len(exec_arr) else np.zeros(0, dtype=np.float64))
        normal_amp_flags = np.asarray(
            log_c.get("normal_amp_control", np.zeros(len(exec_arr), dtype=bool)), dtype=bool
        )
        phase_codes_arr = np.asarray(log_c["phase"], dtype=np.int64)
        inv_phase_codes = {v: k for k, v in PHASE_CODES.items()}
        max_delta_by_phase = {}
        for i in range(len(exec_tick_by_sample)):
            if normal_amp_flags[i]:
                lab = "AMP_CONTROL"
            else:
                lab = inv_phase_codes.get(int(phase_codes_arr[i]), str(int(phase_codes_arr[i])))
                if lab == "AMP":
                    lab = "AMP_NON_CONTROL"
            max_delta_by_phase[lab] = max(float(max_delta_by_phase.get(lab, 0.0)), float(exec_tick_by_sample[i]))
        normal_amp_max_delta = (
            float(np.max(exec_tick_by_sample[normal_amp_flags])) if normal_amp_flags.any() else 0.0
        )
        non_amp_control_max_delta = (
            float(np.max(exec_tick_by_sample[~normal_amp_flags])) if (~normal_amp_flags).any() else 0.0
        )
        cmd_log = np.asarray(log_c["cmd"], dtype=np.float64)
        if len(cmd_log):
            cmd_prev0 = np.vstack([np.zeros((1, 3), dtype=np.float64), cmd_log])
            cmd_vx_up = np.diff(cmd_prev0[:, 0])
            max_effective_vx_up_step = float(np.max(cmd_vx_up[cmd_vx_up > 0.0])) if np.any(cmd_vx_up > 0.0) else 0.0
            ramp_applied_ticks = int(np.sum(
                (np.asarray(log_c["user_cmd"], dtype=np.float64)[:, 0] > cmd_log[:, 0] + 1e-9)
                & (cmd_log[:, 0] > 0.0)
            ))
        else:
            max_effective_vx_up_step = 0.0
            ramp_applied_ticks = 0

        # Torque statistics over every physics substep (pre and post clamp).
        pre_abs = np.abs(tau_pre) if n_sub else np.zeros((0, self.n))
        post_abs = np.abs(tau_post) if n_sub else np.zeros((0, self.n))
        pre_over = pre_abs > (lim[None, :] + 1e-9)
        post_at_lim = post_abs >= (lim[None, :] - 1e-5)
        pre_excess = np.maximum(pre_abs - lim[None, :], 0.0)
        post_excess = np.maximum(post_abs - lim[None, :], 0.0)
        pre_finite = bool(np.isfinite(tau_pre).all()) if n_sub else True
        post_finite = bool(np.isfinite(tau_post).all()) if n_sub else True
        if n_sub >= 2 and pre_finite and post_finite:
            dpre = np.abs(np.diff(tau_pre, axis=0))
            dpost = np.abs(np.diff(tau_post, axis=0))
            torque_jump_stats = {
                "tau_preclip_substep_delta_max_Nm": float(dpre.max()),
                "tau_preclip_substep_delta_p99_Nm": float(np.percentile(dpre, 99)),
                "tau_preclip_substep_delta_mean_Nm": float(dpre.mean()),
                "tau_postclip_substep_delta_max_Nm": float(dpost.max()),
                "tau_postclip_substep_delta_p99_Nm": float(np.percentile(dpost, 99)),
                "tau_postclip_substep_delta_mean_Nm": float(dpost.mean()),
            }
        else:
            torque_jump_stats = {
                "tau_preclip_substep_delta_max_Nm": None,
                "tau_preclip_substep_delta_p99_Nm": None,
                "tau_preclip_substep_delta_mean_Nm": None,
                "tau_postclip_substep_delta_max_Nm": None,
                "tau_postclip_substep_delta_p99_Nm": None,
                "tau_postclip_substep_delta_mean_Nm": None,
            }
        torque_stats = {
            "substeps": int(n_sub),
            **torque_jump_stats,
            "tau_preclip_all_finite": pre_finite,
            "tau_postclip_all_finite": post_finite,
            "tau_postclip_within_limits": bool(post_finite and not np.any(post_excess > 1e-6)) if n_sub else True,
            "tau_preclip_max_abs_Nm": float(pre_abs.max()) if n_sub and pre_finite else None,
            "tau_postclip_max_abs_Nm": float(post_abs.max()) if n_sub and post_finite else None,
            "tau_preclip_max_excess_over_limit_Nm": float(pre_excess.max()) if n_sub and pre_finite else None,
            "tau_postclip_max_excess_over_limit_Nm": float(post_excess.max()) if n_sub and post_finite else None,
            "tau_preclip_clipped_entry_count": int(pre_over.sum()) if n_sub else 0,
            "tau_preclip_rms_Nm": float(np.sqrt(np.mean(tau_pre ** 2))) if n_sub else None,
            "tau_postclip_rms_Nm": float(np.sqrt(np.mean(tau_post ** 2))) if n_sub else None,
            "tau_preclip_saturation_rate": float(pre_over.mean()) if n_sub else None,
            "tau_postclip_at_limit_rate": float(post_at_lim.mean()) if n_sub else None,
            "tau_preclip_any_joint_over_rate": float(pre_over.any(axis=1).mean()) if n_sub else None,
            "tau_postclip_any_joint_at_limit_rate": float(post_at_lim.any(axis=1).mean()) if n_sub else None,
            "tau_preclip_max_excess_by_joint_Nm": (
                pre_excess.max(axis=0).tolist() if n_sub else []
            ),
            "tau_preclip_max_abs_by_joint_Nm": (
                pre_abs.max(axis=0).tolist() if n_sub else []
            ),
            "tau_postclip_max_abs_by_joint_Nm": (
                post_abs.max(axis=0).tolist() if n_sub and post_finite else []
            ),
            "tau_postclip_max_excess_by_joint_Nm": (
                post_excess.max(axis=0).tolist() if n_sub and post_finite else []
            ),
            "effort_limits_Nm": lim.tolist(),
            "joint_names": list(self.sim_names),
        }

        # Switch torque checks: legacy +/-0.5 s stats PLUS full 0.8 s blend
        # windows, exit jumps and amp-return release-to-AMP settle windows.
        win = max(1, int(round(0.5 / self.dt)))

        def _wstats(arr):
            if len(arr) < 2:
                return {"samples": int(len(arr)), "abs_mean_Nm": None, "rms_Nm": None,
                        "max_abs_Nm": None, "substep_delta_rms_Nm": None,
                        "substep_delta_max_Nm": None}
            da = np.diff(arr, axis=0)
            return {
                "samples": int(len(arr)),
                "abs_mean_Nm": float(np.mean(np.abs(arr))),
                "rms_Nm": float(np.sqrt(np.mean(arr ** 2))),
                "max_abs_Nm": float(np.max(np.abs(arr))),
                "substep_delta_rms_Nm": float(np.sqrt(np.mean(np.sum(da ** 2, axis=1)))),
                "substep_delta_max_Nm": float(np.max(np.abs(da))),
            }

        def _window_torque_stats(arr, require_within_limits=False):
            limv = lim[None, :]
            if len(arr) == 0:
                return {
                    "samples": 0, "finite": True,
                    "max_abs_Nm": 0.0, "max_excess_over_limit_Nm": 0.0,
                    "any_joint_over_limit_rate": 0.0,
                    "max_abs_by_joint_Nm": [0.0] * self.n,
                    "max_excess_by_joint_Nm": [0.0] * self.n,
                    "within_limits": True,
                    "require_within_limits": bool(require_within_limits),
                }
            finite = bool(np.isfinite(arr).all())
            if not finite:
                absarr = np.nan_to_num(np.abs(arr), nan=np.inf, posinf=np.inf, neginf=np.inf)
            else:
                absarr = np.abs(arr)
            excess = np.maximum(absarr - limv, 0.0)
            over = absarr > (limv + 1e-9)
            return {
                "samples": int(len(arr)),
                "finite": finite,
                "max_abs_Nm": float(np.max(absarr)) if finite else None,
                "max_excess_over_limit_Nm": float(np.max(excess)) if finite else None,
                "any_joint_over_limit_rate": float(np.mean(np.any(over, axis=1))) if finite else None,
                "max_abs_by_joint_Nm": [float(x) for x in np.max(absarr, axis=0)],
                "max_excess_by_joint_Nm": [float(x) for x in np.max(excess, axis=0)],
                "within_limits": bool(finite and np.all(absarr <= limv + 1e-5)),
                "require_within_limits": bool(require_within_limits),
            }

        def _jump_stats(jump):
            return {
                "max_abs_Nm": float(np.max(np.abs(jump))),
                "rms_Nm": float(np.sqrt(np.mean(jump ** 2))),
                "by_joint_Nm": np.abs(jump).tolist(),
            }

        switch_events = []
        for ev in self.events:
            if ev["type"] not in ("mimic_enter", "amp_return"):
                continue
            e = int(ev["substep_index"])
            rec = dict(ev)
            blend_steps = self.blend_in_steps if ev["type"] == "mimic_enter" else self.blend_out_steps
            blend_sub = blend_steps * self.dec
            full_end = min(len(tau_pre), e + blend_sub)
            for label, arr in (("preclip", tau_pre), ("postclip", tau_post)):
                b0, b1 = max(0, e - win), min(e, len(arr))
                a0, a1 = min(e, len(arr)), min(e + win, len(arr))
                before = arr[b0:b1]
                after = arr[a0:a1]
                rec[label] = {
                    "before": _wstats(before),
                    "after": _wstats(after),
                    "mean_torque_shift_rms_Nm": (
                        float(np.sqrt(np.mean((after.mean(axis=0) - before.mean(axis=0)) ** 2)))
                        if len(before) and len(after) else None
                    ),
                }
                if 0 < e < len(arr):
                    rec[label]["boundary_jump"] = _jump_stats(arr[e] - arr[e - 1])
                else:
                    rec[label]["boundary_jump"] = None
                window = arr[e:full_end]
                rec[label]["full_blend_window"] = {
                    "start_substep": int(e), "end_substep": int(full_end),
                    "duration_s": float((full_end - e) * self.dt),
                    "expected_duration_s": float(blend_sub * self.dt),
                    "stats": _window_torque_stats(window, require_within_limits=(label == "postclip")),
                }
                if 0 < full_end < len(arr):
                    rec[label]["exit_boundary_jump"] = _jump_stats(arr[full_end] - arr[full_end - 1])
                else:
                    rec[label]["exit_boundary_jump"] = None
                if ev["type"] == "amp_return":
                    comp = next(
                        (ce for ce in self.action_complete_events if ce.get("cycle") == ev.get("cycle")),
                        None,
                    )
                    rel_end = int(comp["substep_index"]) if comp is not None else full_end
                    rel_end = max(full_end, min(rel_end, len(arr)))
                    rel_window = arr[full_end:rel_end]
                    rec[label]["release_after_blend"] = {
                        "start_substep": int(full_end), "end_substep": int(rel_end),
                        "duration_s": float((rel_end - full_end) * self.dt),
                        "stats": _window_torque_stats(rel_window, require_within_limits=(label == "postclip")),
                    }
            switch_events.append(rec)

        def _mx(vals):
            vals = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
            return max(vals) if vals else None

        def _aggregate_switch(now_type):
            evs = [x for x in switch_events if x["type"] == now_type]
            if not evs:
                return {"count": 0}
            out = {"count": len(evs)}
            for label in ("preclip", "postclip"):
                out[label] = {}
                for side_key in ("before", "after"):
                    vals = [x[label][side_key] for x in evs]
                    for metric in ("abs_mean_Nm", "rms_Nm", "max_abs_Nm",
                                   "substep_delta_rms_Nm", "substep_delta_max_Nm"):
                        a = [v[metric] for v in vals if v[metric] is not None]
                        out[label][f"{side_key}_{metric}_mean"] = float(np.mean(a)) if a else None
                        out[label][f"{side_key}_{metric}_max"] = float(np.max(a)) if a else None
                shifts = [x[label]["mean_torque_shift_rms_Nm"] for x in evs
                          if x[label]["mean_torque_shift_rms_Nm"] is not None]
                jumps_max = [x[label]["boundary_jump"]["max_abs_Nm"] for x in evs
                             if x[label]["boundary_jump"] is not None]
                jumps_rms = [x[label]["boundary_jump"]["rms_Nm"] for x in evs
                             if x[label]["boundary_jump"] is not None]
                out[label]["mean_torque_shift_rms_Nm_mean"] = float(np.mean(shifts)) if shifts else None
                out[label]["mean_torque_shift_rms_Nm_max"] = float(np.max(shifts)) if shifts else None
                out[label]["boundary_jump_max_abs_Nm_max"] = float(np.max(jumps_max)) if jumps_max else None
                out[label]["boundary_jump_max_abs_Nm_mean"] = float(np.mean(jumps_max)) if jumps_max else None
                out[label]["boundary_jump_rms_Nm_mean"] = float(np.mean(jumps_rms)) if jumps_rms else None
                full = [x[label]["full_blend_window"] for x in evs]
                out[label]["full_blend_window"] = {
                    "all_finite": bool(all(f["stats"]["finite"] for f in full)),
                    "all_expected_duration": bool(all(
                        abs(f["duration_s"] - f["expected_duration_s"]) <= 1e-6 for f in full
                    )),
                    "max_abs_Nm_max": _mx(f["stats"]["max_abs_Nm"] for f in full),
                    "max_excess_over_limit_Nm_max": _mx(f["stats"]["max_excess_over_limit_Nm"] for f in full),
                    "any_joint_over_limit_rate_max": _mx(f["stats"]["any_joint_over_limit_rate"] for f in full),
                    "postclip_within_limits_all": bool(all(
                        f["stats"]["within_limits"] for f in full
                    )),
                    "exit_jump_max_abs_Nm_max": _mx(
                        x[label]["exit_boundary_jump"]["max_abs_Nm"] for x in evs
                        if x[label].get("exit_boundary_jump") is not None
                    ),
                }
                if now_type == "amp_return":
                    rel = [x[label]["release_after_blend"] for x in evs]
                    out[label]["release_after_blend"] = {
                        "all_finite": bool(all(r["stats"]["finite"] for r in rel)),
                        "postclip_within_limits_all": bool(all(r["stats"]["within_limits"] for r in rel)),
                        "postclip_max_excess_over_limit_Nm_max": _mx(
                            r["stats"]["max_excess_over_limit_Nm"] for r in rel
                        ),
                    }
            return out

        def _aggregate_all_switch_windows():
            recs = []
            for ev in switch_events:
                for label in ("preclip", "postclip"):
                    full = ev[label]["full_blend_window"]
                    recs.append((ev, label, full))
            pre_full = [f for e, l, f in recs if l == "preclip"]
            post_full = [f for e, l, f in recs if l == "postclip"]
            release_post = [
                ev["postclip"]["release_after_blend"]
                for ev in switch_events
                if ev["type"] == "amp_return" and "release_after_blend" in ev["postclip"]
            ]
            release_pre = [
                ev["preclip"]["release_after_blend"]
                for ev in switch_events
                if ev["type"] == "amp_return" and "release_after_blend" in ev["preclip"]
            ]
            return {
                "event_count": len(switch_events),
                "mimic_enter_count": sum(1 for e in switch_events if e["type"] == "mimic_enter"),
                "amp_return_count": sum(1 for e in switch_events if e["type"] == "amp_return"),
                "all_finite": bool(
                    all(f["stats"]["finite"] for f in pre_full)
                    and all(f["stats"]["finite"] for f in post_full)
                ),
                "all_expected_blend_duration": bool(all(
                    abs(f["duration_s"] - f["expected_duration_s"]) <= 1e-6 for f in pre_full + post_full
                )),
                "postclip_within_limits_all": bool(
                    all(f["stats"]["within_limits"] for f in post_full)
                    and all(r["stats"]["within_limits"] for r in release_post)
                ),
                "postclip_release_within_limits_all": bool(
                    all(r["stats"]["within_limits"] for r in release_post)
                ),
                "preclip_max_abs_Nm_max": _mx(f["stats"]["max_abs_Nm"] for f in pre_full),
                "preclip_max_excess_over_limit_Nm_max": _mx(
                    f["stats"]["max_excess_over_limit_Nm"] for f in pre_full
                ),
                "preclip_any_joint_over_limit_rate_max": _mx(
                    f["stats"]["any_joint_over_limit_rate"] for f in pre_full
                ),
                "preclip_boundary_jump_max_Nm_max": _mx(
                    ev["preclip"]["boundary_jump"]["max_abs_Nm"] for ev in switch_events
                    if ev["preclip"].get("boundary_jump") is not None
                ),
                "preclip_exit_jump_max_Nm_max": _mx(
                    ev["preclip"]["exit_boundary_jump"]["max_abs_Nm"] for ev in switch_events
                    if ev["preclip"].get("exit_boundary_jump") is not None
                ),
                "postclip_boundary_jump_max_Nm_max": _mx(
                    ev["postclip"]["boundary_jump"]["max_abs_Nm"] for ev in switch_events
                    if ev["postclip"].get("boundary_jump") is not None
                ),
                "postclip_exit_jump_max_Nm_max": _mx(
                    ev["postclip"]["exit_boundary_jump"]["max_abs_Nm"] for ev in switch_events
                    if ev["postclip"].get("exit_boundary_jump") is not None
                ),
                "postclip_release_max_excess_over_limit_Nm_max": _mx(
                    r["stats"]["max_excess_over_limit_Nm"] for r in release_post
                ),
                "postclip_max_excess_by_joint_Nm_max": [
                    max((f["stats"]["max_excess_by_joint_Nm"][j] for f in post_full), default=0.0)
                    for j in range(self.n)
                ],
                "full_blend_window_expected_s": float(self.blend_in_steps * self.ctrl_dt),
                "blend_substeps": int(self.blend_in_steps * self.dec),
            }

        # Per-cycle summaries (entry attempt -> release).
        per_cycle = []
        accepted = [a for a in self.entry_attempts if a.get("accepted")]
        for a in accepted:
            cyc = a["attempt"]  # attempt index for the accepted entry (cycle id separate)
            pass
        # Use controller entry/event cycle ids for robust 1..N mapping.
        cycle_entries = {}
        for a in self.entry_attempts:
            cycle_entries.setdefault(len([x for x in self.entry_attempts[:self.entry_attempts.index(a)+1] if x.get("accepted")]), a)
        # Simpler: accepted attempt order == entry_count order.
        acc_list = [a for a in self.entry_attempts if a.get("accepted")]
        enter_by_cycle = {ev["cycle"]: ev for ev in self.events if ev["type"] == "mimic_enter"}
        ret_by_cycle = {ev["cycle"]: ev for ev in self.events if ev["type"] == "amp_return"}
        comp_by_cycle = {ev["cycle"]: ev for ev in self.events if ev["type"] == "action_complete"}
        mimic_phase_ids = {PHASE_CODES[p] for p in MIMIC_PHASES}
        for ci, (cycle_id, ent_ev) in enumerate(sorted(enter_by_cycle.items()), start=1):
            ret_ev = ret_by_cycle.get(cycle_id)
            comp_ev = comp_by_cycle.get(cycle_id)
            i0 = int(ent_ev["control_tick"])
            i1 = int(comp_ev["control_tick"]) + 1 if comp_ev is not None else n_ctrl
            mimic_i1 = int(ret_ev["control_tick"]) if ret_ev is not None else i1
            i0 = max(0, min(i0, n_ctrl))
            i1 = max(i0, min(i1, n_ctrl))
            mimic_i1 = max(i0, min(mimic_i1, n_ctrl))
            phases_slice = log_c["phase"][i0:i1]
            tilt_slice = tilt[i0:i1]
            mimic_mask = np.isin(phases_slice, list(mimic_phase_ids))
            acc_info = acc_list[ci - 1] if ci - 1 < len(acc_list) else {}
            rec = {
                "cycle": int(ci),
                "action": ent_ev.get("action"),
                "entry_attempt": acc_info,
                "mimic_enter_time_s": float(ent_ev["time_s"]),
                "amp_return_time_s": float(ret_ev["time_s"]) if ret_ev else None,
                "action_complete_time_s": float(comp_ev["time_s"]) if comp_ev else None,
                "mimic_active_duration_s": (
                    float(ret_ev["time_s"] - ent_ev["time_s"]) if ret_ev else None
                ),
                "total_action_duration_s": (
                    float(comp_ev["time_s"] - ent_ev["time_s"]) if comp_ev else None
                ),
                "mimic_phase_max_tilt_deg": (
                    float(np.max(tilt_slice[mimic_mask])) if mimic_mask.any() else None
                ),
                "display_window_max_tilt_deg": float(np.max(tilt_slice)) if len(tilt_slice) else None,
                "ref_frames_played": int(np.max(log_c["ref_frame"][i0:i1])) if i1 > i0 else None,
            }
            per_cycle.append(rec)

        display_max_tilt = None
        mimic_max_tilt = None
        if per_cycle:
            dm = [c["display_window_max_tilt_deg"] for c in per_cycle if c["display_window_max_tilt_deg"] is not None]
            mm = [c["mimic_phase_max_tilt_deg"] for c in per_cycle if c["mimic_phase_max_tilt_deg"] is not None]
            display_max_tilt = float(max(dm)) if dm else None
            mimic_max_tilt = float(max(mm)) if mm else None

        protection = {
            "soft_count": len(self.soft_events),
            "hard_count": len(self.hard_events),
            "hard_latched": bool(self.hard_latched),
            "no_trigger": bool(len(self.soft_events) == 0 and len(self.hard_events) == 0 and not self.hard_latched),
            "soft_events": self.soft_events,
            "hard_events": self.hard_events,
        }
        metrics = {
            "controller": "hybrid_amp_supermimic",
            "amp_yaml": str(self.amp_yaml),
            "amp_onnx": str(self.amp_onnx),
            "xml": str(self.xml_path),
            "xml_sha256": self.xml_sha256,
            "xml_expected_official_sha256": UP.OFFICIAL_XML_SHA256,
            "amp_onnx_sha256": self.ort_sessions["amp"]["onnx_sha256"],
            "mimic_onnx_sha256": self.ort_sessions["mimic"]["onnx_sha256"],
            "mimic_yaml": str(self.mimic_yaml),
            "mimic_onnx": str(self.mimic_onnx),
            "motion_slots": {k: str(v) for k, v in self.slots.items()},
            "motion_slot_sha256": dict(self.motion_slot_sha256),
            "motion_slot_hash_assertions": dict(self.motion_slot_hash_assertions),
            "v6_motion_manifest": dict(self.v6_motion_manifest),
            "physics_dt": self.dt,
            "control_dt": self.ctrl_dt,
            "decimation": self.dec,
            "delay_substeps": int(self.sim.delay),
            "lpf": float(self.sim.lpf),
            "frozen_contact": dict(self.frozen_contact),
            "contact_effective": dict(self.contact_effective),
            "runtime_contact": self._contact_runtime_metrics(),
            "ort_sessions": dict(self.ort_sessions),
            "yaml_contract_assertions": dict(self.yaml_contract_assertions),
            "yaml_contract_details": dict(self.yaml_contract_details),
            "slot_compatibility_policy": {
                "standing_display_ref_max_tilt_deg": float(COMPAT_MAX_REF_TILT_DEG),
                "kneel_getup_ground_action_ref_max_tilt_deg": float(HARD_TILT_DEG),
                "runtime_soft_tilt_deg": float(SOFT_TILT_DEG),
                "runtime_hard_tilt_deg": float(HARD_TILT_DEG),
                "ground_action_slots": list(GROUND_ACTION_SLOTS),
                "ground_action_safety_tilt_basis": "upright_ref:absolute_tilt; ground_ref:reference_relative_quat_angle with unchanged 20/30 thresholds",
                "safety_thresholds_unchanged": True,
            },
            "command_limits": {
                "vx": list(COMMAND_LIMIT_VX),
                "vy": list(COMMAND_LIMIT_VY),
                "wz": list(COMMAND_LIMIT_WZ),
                "source": "tools/sim2sim/hybrid_controller.py:COMMAND_LIMITS_DICT",
            },
            "command_clamp": {
                "limits": {k: list(v) for k, v in COMMAND_LIMITS_DICT.items()},
                "out_of_range_set_calls": int(self.command_clamp_event_count),
                "out_of_range_axis_event_counts": {
                    ax: int(self.command_clamp_axis_event_counts[i])
                    for i, ax in enumerate(COMMAND_AXIS_NAMES)
                },
                "ticks_with_clamped_request": int(np.sum(
                    np.asarray(log_c.get("cmd_clamp_applied", np.zeros(n_ctrl, dtype=bool)), dtype=bool)
                )) if n_ctrl else 0,
                "any_out_of_range": bool(
                    self.command_clamp_event_count > 0
                    or (n_ctrl and bool(np.any(
                        np.asarray(log_c.get("cmd_clamp_applied", np.zeros(n_ctrl, dtype=bool)), dtype=bool)
                    )))
                ),
                "invalid_input_set_calls": int(self.command_invalid_event_count),
                "invalid_input_axis_event_counts": {
                    ax: int(self.command_invalid_axis_event_counts[i])
                    for i, ax in enumerate(COMMAND_AXIS_NAMES)
                },
                "ticks_with_invalid_request": int(np.sum(
                    np.asarray(log_c.get("cmd_invalid_applied", np.zeros(n_ctrl, dtype=bool)), dtype=bool)
                )) if n_ctrl else 0,
                "last_requested": [
                    (float(x) if math.isfinite(float(x)) else
                     ("NaN" if math.isnan(float(x)) else ("Infinity" if float(x) > 0 else "-Infinity")))
                    for x in np.asarray(self.user_cmd_requested, dtype=float).reshape(-1)
                ],
                "last_requested_nonfinite_mask": [
                    bool(x) for x in (~np.isfinite(np.asarray(self.user_cmd_requested, dtype=float))).reshape(-1)
                ],
                "last_requested_finite_components": [
                    (float(x) if math.isfinite(float(x)) else None)
                    for x in np.asarray(self.user_cmd_requested, dtype=float).reshape(-1)
                ],
                "last_clamped": [float(x) for x in np.asarray(self.user_cmd, dtype=float).reshape(-1)],
                "last_out_of_range_mask": [bool(x) for x in np.asarray(self._cmd_input_out_of_range_mask).reshape(-1)],
                "last_invalid_input": bool(self._cmd_input_invalid),
                "last_invalid_input_axis_mask": [bool(x) for x in np.asarray(self._cmd_input_invalid_mask).reshape(-1)],
                "requested_log_key": "user_cmd_requested",
                "clamped_log_key": "user_cmd",
                "clamp_flag_log_key": "cmd_clamp_applied",
                "invalid_flag_log_key": "cmd_invalid_applied",
            },
            "target_rate_limit_rad_per_tick": self.max_target_delta,
            "normal_amp_target_rate_limit_rad_per_tick": self.normal_amp_target_delta,
            "target_rate_limit_by_phase": {
                "AMP_CONTROL": float(self.normal_amp_target_delta),
                "AMP_NON_CONTROL": float(self.max_target_delta),
                **{p: float(self.max_target_delta) for p in NON_AMP_RATE_LIMIT_PHASES},
            },
            "forward_cmd_ramp": {
                "enabled": True,
                "accel_mps2": float(FORWARD_CMD_ACCEL_MPS2),
                "per_tick_mps": float(self.forward_cmd_ramp_per_tick),
                "activations": int(self.forward_cmd_ramp_activations),
                "max_internal_up_step_mps": float(self.forward_cmd_ramp_max_up_step),
            },
            "blend_in_s": self.blend_in_steps * self.ctrl_dt,
            "blend_out_s": self.blend_out_steps * self.ctrl_dt,
            "end_hold_s": self.end_hold_steps * self.ctrl_dt,
            "stand_gate": {
                "tilt_deg": STAND_TILT_DEG, "gyro_radps": STAND_GYRO_RADS,
                "qd_rms_radps": STAND_QD_RMS_RADS, "hold_s": STAND_HOLD_S,
            },
            "safety_thresholds": {
                "soft_tilt_deg": SOFT_TILT_DEG,
                "soft_gyro_radps": SOFT_GYRO_RADS,
                "hard_tilt_deg": HARD_TILT_DEG,
                "hard_joint_limit_margin_rad": HARD_JOINT_LIMIT_MARGIN_RAD,
                "hard_target_limit_margin_rad": HARD_TARGET_LIMIT_MARGIN_RAD,
                "hard_abs_action_max": HARD_ABS_ACTION_MAX,
                "hard_damping_gain": HARD_DAMPING_GAIN,
                "soft_fallback": "MIMIC phases only -> AMP_BLEND_OUT with zero command; stand gate re-releases",
                "hard_fallback": "latched HARD_SAFETY: nonfinite/invalid trigger tick zero torque; latched ticks bounded damping; no auto restart; explicit_rearm(confirm=True) only",
            },
            "alignment_by_name": self.alignment,
            "reset_count_at_start": self.reset_count_at_start,
            "reset_count_final": reset_count,
            "continuous_time": continuous_time,
            "mj_time_continuous": mj_time_continuous,
            "mj_time_final_s": float(mj_t_ctrl[-1]) if len(mj_t_ctrl) else None,
            "sim_diagnostics": {
                "root_pos_finite_all": bool(np.asarray(log_c.get("diag_root_pos_finite", [True]), dtype=bool).all()),
                "lin_vel_w_finite_all": bool(np.asarray(log_c.get("diag_lin_vel_w_finite", [True]), dtype=bool).all()),
                "root_pos_nonfinite_substeps": int(getattr(self.sim, "diag_root_pos_nonfinite_count", 0)),
                "lin_vel_w_nonfinite_substeps": int(getattr(self.sim, "diag_lin_vel_w_nonfinite_count", 0)),
                "control_latch_inputs": "proprioception only (q, qd, IMU quat/ang_vel/projected_gravity/tilt) + target/PD torque; root_pos/lin_vel_w diagnostic only",
            },
            "no_reset": no_reset,
            "control_steps": int(n_ctrl),
            "substeps": int(n_sub),
            "final_time_s": float(t[-1] + self.ctrl_dt) if len(t) else 0.0,
            "cycles_completed": int(self.completed_actions),
            "entries_accepted": int(self.entry_count),
            "entry_attempts_total": len(self.entry_attempts),
            "entry_rejections": int(len(self.entry_attempts) - len(acc_list)),
            "entry_attempts": self.entry_attempts,
            "survived": bool(not fall_detected and not self.hard_latched),
            "fall_detected": fall_detected,
            "root_z_min_m": root_z_min,
            "max_tilt_all_deg": max_tilt_all,
            "mimic_phase_max_tilt_deg": mimic_max_tilt,
            "display_window_max_tilt_deg": display_max_tilt,
            "display_tilt_le_15": bool(display_max_tilt is not None and display_max_tilt <= 15.0),
            "protection": protection,
            "target_changes": {
                "max_delta_raw_per_tick_rad": raw_tick,
                "max_delta_blended_per_tick_rad": blend_tick,
                "max_delta_executed_per_tick_rad": exec_tick,
                "max_delta_executed_per_tick_rad_amp_control": normal_amp_max_delta,
                "max_delta_executed_per_tick_rad_non_amp_control": non_amp_control_max_delta,
                "max_delta_executed_by_phase": max_delta_by_phase,
                "max_effective_cmd_vx_up_step_mps": max_effective_vx_up_step,
                "forward_cmd_ramp_applied_ticks": ramp_applied_ticks,
                "max_delta_raw_element": raw_d,
                "max_delta_blended_element": blend_d,
                "max_delta_executed_element": exec_d,
                "rate_limit_activations": int(self.rate_limit_activations),
                "rate_limit_activations_by_phase": self.rate_limit_activations_by_phase,
            },
            "torque": torque_stats,
            "switch_events": switch_events,
            "switch_torque_summary": {
                "mimic_enter": _aggregate_switch("mimic_enter"),
                "amp_return": _aggregate_switch("amp_return"),
                "all_switch_windows": _aggregate_all_switch_windows(),
            },
            "per_cycle": per_cycle,
            "events": self.events,
            "action_complete_events": self.action_complete_events,
        }
        if driver_meta:
            metrics["headless"] = driver_meta
        return _to_jsonable(metrics)


# ---------------------------------------------------------------- headless batch
def run_hybrid_headless(core, args):
    default_amp = getattr(core, "DEFAULT_HYBRID_AMP_YAML", core.REPO / "checkpoints/rpo_amp_v6_unified.yaml")
    amp_yaml = Path(getattr(args, "amp_yaml", None) or default_amp)
    mimic_yaml = Path(getattr(args, "mimic_yaml", None) or getattr(core, "DEFAULT_HYBRID_MIMIC_YAML", core.REPO / "checkpoints/rpo_stage2_v6_capsule_30k.yaml"))
    motion_override = getattr(args, "motion", None)
    ctrl = HybridController(
        core, amp_yaml, mimic_yaml,
        amp_onnx=getattr(args, "amp_onnx", None),
        mimic_onnx=getattr(args, "mimic_onnx", None),
        delay_substeps=int(getattr(args, "delay_substeps", 0)),
        lpf=float(getattr(args, "lpf", 0.0)),
        max_target_delta=float(getattr(args, "target_rate_limit", MAX_TARGET_DELTA_RAD)),
        normal_amp_target_delta=float(getattr(args, "normal_amp_target_rate_limit", AMP_CONTROL_TARGET_DELTA_RAD)),
        blend_in_s=float(getattr(args, "blend_seconds", BLEND_IN_S)),
        blend_out_s=float(getattr(args, "blend_seconds", BLEND_OUT_S)),
        end_hold_s=float(getattr(args, "end_hold_seconds", END_HOLD_S)),
        motion_override=motion_override,
        xml_path=getattr(args, "xml", None),
    )
    cycles = int(getattr(args, "hybrid_cycles", 1))
    action_slot = getattr(args, "hybrid_action", "wave") or "wave"
    if action_slot not in ctrl.slots:
        raise ValueError(f"unknown --hybrid-action {action_slot!r}; available={list(ctrl.slots)}")
    drive_cmd = np.asarray(
        [float(x) for x in str(getattr(args, "drive_cmd", "0.6,0,0")).split(",")], float
    )
    if drive_cmd.shape != (3,):
        raise ValueError("--drive-cmd must be vx,vy,wz")
    drive_steps = max(1, int(round(float(getattr(args, "drive_seconds", 2.0)) / ctrl.ctrl_dt)))
    max_settle_steps = int(round(5.0 / ctrl.ctrl_dt))
    max_action_steps = int(round(90.0 / ctrl.ctrl_dt))
    driver = {
        "cycles_requested": cycles,
        "action_slot": action_slot,
        "drive_cmd": drive_cmd.tolist(),
        "drive_seconds": float(getattr(args, "drive_seconds", 2.0)),
        "drive_steps": drive_steps,
        "cycle_timings": [],
        "failures": [],
    }

    # Optional alternating torso lateral push protocol (enabled by --hybrid-push).
    push_enabled = bool(getattr(args, "hybrid_push", False))
    push_impulse_ns = float(HYBRID_PUSH_IMPULSE_NS)
    push_duration_s = float(HYBRID_PUSH_DURATION_S)
    push_duration_steps = max(1, int(round(push_duration_s / ctrl.ctrl_dt)))
    if abs(push_duration_steps * ctrl.ctrl_dt - push_duration_s) > 1e-9:
        raise ValueError("push duration must align to 50 Hz control ticks")
    push_duration_substeps_expected = push_duration_steps * ctrl.dec
    push_force_magnitude_N = push_impulse_ns / push_duration_s
    torso_body_id = None
    push_events = []
    push_active = None
    push_lateral_world = np.zeros(3)
    push_initial_yaw = None
    try:
        torso_body_id = int(ctrl.sim.model.body(HYBRID_PUSH_BODY).id)
    except Exception as exc:
        if push_enabled:
            raise RuntimeError(f"push body {HYBRID_PUSH_BODY!r} not in model: {exc}") from exc
    if push_enabled:
        s_init = ctrl.sim.state()
        R_init = core.quat_to_mat(np.asarray(s_init["root_quat"], dtype=np.float64))
        push_initial_yaw = math.atan2(float(R_init[1, 0]), float(R_init[0, 0]))
        # Fixed horizontal lateral axis from the initial standing heading (+left).
        push_lateral_world = np.array([-math.sin(push_initial_yaw), math.cos(push_initial_yaw), 0.0], dtype=np.float64)
        ctrl.sim.data.xfrc_applied[:] = 0.0

    def _clear_push_force():
        ctrl.sim.data.xfrc_applied[:] = 0.0

    def _forward_speed_now():
        s_now = ctrl.sim.state()
        R = core.quat_to_mat(np.asarray(s_now["root_quat"], dtype=np.float64))
        yaw = math.atan2(float(R[1, 0]), float(R[0, 0]))
        cy, sy = math.cos(yaw), math.sin(yaw)
        vx = cy * float(s_now["lin_vel_w"][0]) + sy * float(s_now["lin_vel_w"][1])
        vy = -sy * float(s_now["lin_vel_w"][0]) + cy * float(s_now["lin_vel_w"][1])
        return vx, vy

    def _begin_push(window, cyc):
        nonlocal push_active
        if not push_enabled or push_active is not None:
            return None
        ev_index = len(push_events)
        sign = 1.0 if ev_index % 2 == 0 else -1.0
        # Fixed torso lateral axis at event start: horizontal projection of the
        # torso body local +Y axis in world.  This keeps AMP-window (+5 N*s) and
        # wave-window (-5 N*s) pushes lateral to the torso even if heading drifted.
        try:
            R_torso = np.asarray(ctrl.sim.data.xmat[int(torso_body_id)], dtype=np.float64).reshape(3, 3)
            event_lateral = R_torso[:, 1].copy()
            event_lateral[2] = 0.0
            n_lat = float(np.linalg.norm(event_lateral))
            if (not math.isfinite(n_lat)) or n_lat < 1e-6:
                event_lateral = np.asarray(push_lateral_world, dtype=np.float64).copy()
            else:
                event_lateral /= n_lat
        except Exception:
            event_lateral = np.asarray(push_lateral_world, dtype=np.float64).copy()
        force_world = sign * push_force_magnitude_N * event_lateral
        s_pre = ctrl.sim.state()
        vx_pre, vy_pre = _forward_speed_now()
        ev = {
            "event_index": int(ev_index),
            "cycle": int(cyc + 1),
            "window": window,
            "sign": int(sign),
            "direction": "left" if sign > 0 else "right",
            "body": HYBRID_PUSH_BODY,
            "body_id": int(torso_body_id),
            "lateral_unit_world": [float(x) for x in event_lateral],
            "force_world_N": [float(x) for x in force_world],
            "force_magnitude_N": float(push_force_magnitude_N),
            "duration_s": float(push_duration_s),
            "duration_control_ticks": int(push_duration_steps),
            "duration_substeps_expected": int(push_duration_substeps_expected),
            "duration_substeps": int(push_duration_substeps_expected),
            "requested_impulse_world_Ns": [float(x) for x in (force_world * push_duration_s)],
            "requested_impulse_norm_Ns": float(push_impulse_ns),
            "start_control_tick": int(ctrl.control_steps),
            "start_substep": int(len(ctrl.log_sub["t"])),
            "pre_state": str(ctrl.state),
            "pre_ref_frame": int(ctrl.ref_f),
            "pre_tilt_deg": float(s_pre["tilt"]),
            "pre_vx_mps": float(vx_pre),
            "pre_vy_mps": float(vy_pre),
            "pre_root_pos": [float(x) for x in s_pre["root_pos"]],
        }
        push_active = {"ev": ev, "ticks_remaining": int(push_duration_steps), "ticks_applied": 0, "force_world": force_world}
        return ev

    def _finalize_push():
        nonlocal push_active
        if push_active is None:
            return None
        ev = dict(push_active["ev"])
        ev["end_control_tick"] = int(ctrl.control_steps)
        ev["end_substep"] = int(len(ctrl.log_sub["t"]))
        ev["applied_control_ticks"] = int(push_active["ticks_applied"])
        ev["applied_substeps"] = int(ev["end_substep"] - ev["start_substep"])
        ev["actual_impulse_world_Ns"] = [
            float(x) for x in (np.asarray(ev["force_world_N"], dtype=np.float64) * ctrl.dt * ev["applied_substeps"])
        ]
        ev["impulse_norm_Ns"] = float(np.linalg.norm(ev["actual_impulse_world_Ns"]))
        s_end = ctrl.sim.state()
        ev["end_state"] = str(ctrl.state)
        ev["end_ref_frame"] = int(ctrl.ref_f)
        ev["post_tilt_deg"] = float(s_end["tilt"])
        expected_pre_state = "AMP" if ev["window"] == "stable_amp_walk" else "MIMIC_PLAY"
        ev["pre_window_state_ok"] = bool(ev["pre_state"] == expected_pre_state)
        ev["duration_ok"] = bool(
            ev["applied_control_ticks"] == push_duration_steps
            and ev["applied_substeps"] == push_duration_substeps_expected
            and abs(float(ev["end_control_tick"] - ev["start_control_tick"]) - push_duration_steps) == 0
        )
        ev["impulse_ok"] = bool(abs(ev["impulse_norm_Ns"] - push_impulse_ns) <= 1e-4)
        ev["ok"] = bool(
            ev["duration_ok"] and ev["impulse_ok"] and ev["pre_window_state_ok"]
            and not ctrl.hard_latched and not ctrl.soft_events and push_active["ticks_remaining"] <= 0
        )
        push_events.append(ev)
        push_active = None
        _clear_push_force()
        return ev

    def step_ctrl():
        nonlocal push_active
        if push_active is not None:
            ctrl.sim.data.xfrc_applied[:] = 0.0
            ctrl.sim.data.xfrc_applied[int(torso_body_id), 0:3] = np.asarray(push_active["force_world"], dtype=np.float64)
            ctrl.sim.data.xfrc_applied[int(torso_body_id), 3:6] = 0.0
        else:
            ctrl.sim.data.xfrc_applied[:] = 0.0
        ctrl.tick()
        if push_active is not None:
            push_active["ticks_remaining"] -= 1
            push_active["ticks_applied"] += 1
            if push_active["ticks_remaining"] <= 0:
                _finalize_push()

    amp_push_offset = max(1, drive_steps // 2 - push_duration_steps // 2)
    amp_push_offset = min(amp_push_offset, max(1, drive_steps - push_duration_steps - 1))
    wave_push_ref_frame = 40
    # Initial settle: wait for AMP zero-command stand gate.
    guard = 0
    while not (ctrl.state == "AMP" and ctrl.stand_gate_met and ctrl.joystick_enabled):
        step_ctrl()
        guard += 1
        if ctrl.hard_latched or guard > max_settle_steps:
            driver["failures"].append("initial_stand_gate_timeout_or_hard")
            break
    driver["startup_wait_s"] = ctrl.control_steps * ctrl.ctrl_dt

    for cyc in range(cycles):
        if ctrl.hard_latched:
            driver["failures"].append(f"hard_before_cycle_{cyc+1}")
            break
        c0 = ctrl.control_steps
        t0 = c0 * ctrl.ctrl_dt
        # 1) AMP drive with optional stable-walk torso lateral push.
        ctrl.set_user_cmd(drive_cmd)
        amp_push_done = False
        for di in range(drive_steps):
            if (
                push_enabled and not amp_push_done and di == amp_push_offset
                and ctrl.state == "AMP" and not ctrl.hard_latched
            ):
                _begin_push("stable_amp_walk", cyc)
                amp_push_done = True
            step_ctrl()
            if ctrl.hard_latched:
                break
        drive_end = ctrl.control_steps
        # 2) Stop and settle the stand gate (AMP zero command).
        ctrl.set_user_cmd(np.zeros(3))
        settle_start = ctrl.control_steps
        guard = 0
        while not (ctrl.state == "AMP" and ctrl.stand_gate_met and ctrl.joystick_enabled):
            step_ctrl()
            guard += 1
            if ctrl.hard_latched or guard > max_settle_steps:
                driver["failures"].append(f"settle_timeout_or_hard_cycle_{cyc+1}")
                break
        settle_end = ctrl.control_steps
        # 3) Request SuperMimic slot.
        req_ok, req_reason = ctrl.request_action(action_slot)
        if not req_ok:
            driver["failures"].append(f"request_rejected_cycle_{cyc+1}:{req_reason}")
            break
        prev_completed = ctrl.completed_actions
        prev_entries = ctrl.entry_count
        guard = 0
        wave_push_done = False
        while ctrl.completed_actions == prev_completed and ctrl.entry_count == prev_entries or (
            ctrl.state != "AMP" and ctrl.completed_actions == prev_completed
        ):
            if (
                push_enabled and not wave_push_done and action_slot == "wave"
                and ctrl.state == "MIMIC_PLAY" and ctrl.active_action == action_slot
                and int(ctrl.ref_f) >= wave_push_ref_frame and not ctrl.hard_latched
            ):
                _begin_push("stable_wave_play", cyc)
                wave_push_done = True
            step_ctrl()
            guard += 1
            if ctrl.hard_latched:
                driver["failures"].append(f"hard_during_action_cycle_{cyc+1}")
                break
            if guard > max_action_steps:
                driver["failures"].append(f"action_timeout_cycle_{cyc+1}:state={ctrl.state}")
                break
            if ctrl.pending_action is None and ctrl.completed_actions == prev_completed and ctrl.entry_count == prev_entries and ctrl.state == "AMP" and guard > 2:
                # Entry rejected; cycle failed.
                if len(ctrl.entry_attempts) > 0 and not ctrl.entry_attempts[-1].get("accepted"):
                    driver["failures"].append(f"entry_rejected_cycle_{cyc+1}:{ctrl.entry_attempts[-1].get('reason')}")
                    break

        action_end = ctrl.control_steps
        driver["cycle_timings"].append({
            "cycle": cyc + 1,
            "drive_start_s": t0,
            "drive_end_s": drive_end * ctrl.ctrl_dt,
            "settle_end_s": settle_end * ctrl.ctrl_dt,
            "action_end_s": action_end * ctrl.ctrl_dt,
            "drive_steps": drive_end - c0,
            "settle_steps": settle_end - settle_start,
            "action_steps": action_end - settle_end,
        })
        if ctrl.hard_latched or driver["failures"]:
            # If this cycle failed only due to timeout, continue breaking.
            if driver["failures"]:
                break
        # Allow a couple of post-release AMP ticks with zero command? No reset; next cycle continues directly.
    if push_active is not None:
        _finalize_push()
    _clear_push_force()
    # Final "walk again" after the last (e.g. 10th) wave return: explicit AMP
    # re-walk and velocity-response check, still continuous on the same MjData.
    rewalk = {
        "requested": False, "ok": False, "steps": 0, "seconds": 0.0,
        "start_time_s": None, "end_time_s": None,
        "mean_vx_mps": None, "tail_mean_vx_mps": None, "max_speed_mps": None,
        "displacement_m": None, "failed_reason": None,
    }
    if not driver["failures"] and not ctrl.hard_latched and ctrl.completed_actions == cycles:
        rewalk["requested"] = True
        rewalk_seconds = float(getattr(args, "rewalk_seconds", getattr(args, "drive_seconds", 2.0)))
        rewalk_steps = max(1, int(round(rewalk_seconds / ctrl.ctrl_dt)))
        s0 = ctrl.sim.state()
        root_p0 = np.asarray(s0["root_pos"], dtype=np.float64).copy()
        c0 = ctrl.control_steps
        ctrl.set_user_cmd(drive_cmd)
        vx_list, speed_list = [], []
        failed_reason = None
        for _ in range(rewalk_steps):
            ctrl.tick()
            s_now = ctrl.sim.state()
            R = core.quat_to_mat(np.asarray(s_now["root_quat"], dtype=np.float64))
            yaw = math.atan2(float(R[1, 0]), float(R[0, 0]))
            cy, sy = math.cos(yaw), math.sin(yaw)
            vx = cy * float(s_now["lin_vel_w"][0]) + sy * float(s_now["lin_vel_w"][1])
            vy = -sy * float(s_now["lin_vel_w"][0]) + cy * float(s_now["lin_vel_w"][1])
            if not (math.isfinite(vx) and math.isfinite(vy)):
                failed_reason = "rewalk_nonfinite_velocity"
                break
            vx_list.append(vx)
            speed_list.append(math.hypot(vx, vy))
            if ctrl.hard_latched:
                failed_reason = f"rewalk_hard_safety:{ctrl.hard_events[-1].get('reason') if ctrl.hard_events else ''}"
                break
            if len(ctrl.soft_events):
                failed_reason = "rewalk_soft_protection"
                break
        ctrl.set_user_cmd(np.zeros(3))
        s1 = ctrl.sim.state()
        root_p1 = np.asarray(s1["root_pos"], dtype=np.float64).copy()
        displacement = float(np.linalg.norm(root_p1[:2] - root_p0[:2]))
        tail_n = max(1, len(vx_list) // 2) if vx_list else 0
        tail_mean = float(np.mean(vx_list[-tail_n:])) if tail_n else None
        mean_vx = float(np.mean(vx_list)) if vx_list else None
        max_speed = float(np.max(speed_list)) if speed_list else None
        ok = bool(
            failed_reason is None and len(vx_list) == rewalk_steps
            and mean_vx is not None and tail_mean is not None and max_speed is not None
            and tail_mean >= 0.25 and max_speed >= 0.25 and displacement >= 0.10
            and not ctrl.hard_latched and len(ctrl.soft_events) == 0
        )
        if not ok and failed_reason is None:
            failed_reason = (
                f"velocity_response_too_low:tail_mean_vx={tail_mean},"
                f"max_speed={max_speed},disp={displacement}"
            )
        rewalk.update({
            "ok": ok, "steps": len(vx_list), "seconds": len(vx_list) * ctrl.ctrl_dt,
            "start_time_s": float(c0 * ctrl.ctrl_dt),
            "end_time_s": float((c0 + len(vx_list)) * ctrl.ctrl_dt),
            "mean_vx_mps": mean_vx, "tail_mean_vx_mps": tail_mean,
            "max_speed_mps": max_speed, "displacement_m": displacement,
            "failed_reason": failed_reason,
        })
        if not ok:
            driver["failures"].append(f"final_rewalk:{failed_reason}")
    driver["rewalk"] = rewalk
    driver["cycles_logged"] = len(driver["cycle_timings"])
    driver["cycles_completed_controller"] = int(ctrl.completed_actions)
    driver["sim_reset_count"] = int(ctrl.sim.reset_count)
    _clear_push_force()
    push_signs = [int(ev["sign"]) for ev in push_events]
    push_summary = {
        "enabled": bool(push_enabled),
        "protocol": {
            "impulse_magnitude_Ns": float(push_impulse_ns),
            "duration_s": float(push_duration_s),
            "duration_control_ticks": int(push_duration_steps),
            "duration_substeps_expected": int(push_duration_substeps_expected),
            "force_magnitude_N": float(push_force_magnitude_N),
            "body": HYBRID_PUSH_BODY,
            "body_id": torso_body_id,
            "direction_axis": "torso_lateral_world_horizontal_at_event_start",
            "initial_yaw_rad": push_initial_yaw,
            "lateral_unit_world": [float(x) for x in push_lateral_world],
            "signs": "alternating +,-,+,-,... per event",
            "windows": ["stable_amp_walk", "stable_wave_play"],
            "amp_push_offset_tick": int(amp_push_offset),
            "wave_push_ref_frame": int(wave_push_ref_frame),
        },
        "events": push_events,
        "events_count": len(push_events),
        "alternating_signs": bool(len(push_signs) >= 2 and all(push_signs[i] == -push_signs[i - 1] for i in range(1, len(push_signs)))),
        "all_events_valid": bool(push_events and all(bool(ev.get("ok")) for ev in push_events)),
        "applied_substeps_total": int(sum(int(ev.get("applied_substeps", 0)) for ev in push_events)),
        "start_substeps": [int(ev.get("start_substep", -1)) for ev in push_events],
        "end_substeps": [int(ev.get("end_substep", -1)) for ev in push_events],
    }
    driver["push"] = push_summary
    log = ctrl.get_log()
    if push_enabled:
        n_ev = len(push_events)
        log["push_event_start_substep"] = np.asarray([int(ev["start_substep"]) for ev in push_events], dtype=np.int64)
        log["push_event_end_substep"] = np.asarray([int(ev["end_substep"]) for ev in push_events], dtype=np.int64)
        log["push_event_sign"] = np.asarray([int(ev["sign"]) for ev in push_events], dtype=np.int64)
        log["push_event_cycle"] = np.asarray([int(ev["cycle"]) for ev in push_events], dtype=np.int64)
        log["push_event_window"] = np.asarray([str(ev["window"]) for ev in push_events], dtype="U24")
        log["push_event_force_world_N"] = np.asarray([ev["force_world_N"] for ev in push_events], dtype=np.float64).reshape(n_ev, 3)
        log["push_event_impulse_world_Ns"] = np.asarray([ev["actual_impulse_world_Ns"] for ev in push_events], dtype=np.float64).reshape(n_ev, 3)
        log["push_event_impulse_norm_Ns"] = np.asarray([ev["impulse_norm_Ns"] for ev in push_events], dtype=np.float64).reshape(n_ev)
    metrics = ctrl.compute_metrics(driver_meta=driver)
    return log, metrics
