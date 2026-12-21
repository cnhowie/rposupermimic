#!/usr/bin/env python3
"""Fault-injection + alignment unit tests for unified AMP<->SuperMimic controller (CPU).

Run:  .venv/bin/python tools/sim2sim/test_hybrid_safety.py -v
"""
from __future__ import annotations

import inspect
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
import sim2sim as S  # noqa: E402
import hybrid_controller as HC  # noqa: E402
from hybrid_controller import HybridController  # noqa: E402

AMP_YAML = REPO / "checkpoints/rpo_amp_v6_unified.yaml"
MIMIC_YAML = REPO / "checkpoints/rpo_stage2_v6_capsule_30k.yaml"


def make_ctrl(delay_substeps=0):
    return HybridController(S, AMP_YAML, MIMIC_YAML, delay_substeps=delay_substeps)


def yaw_quat(yaw):
    return np.array([math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)], dtype=np.float64)


class HybridSafetyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        assert HC.HARD_TILT_DEG == 30.0
        assert HC.STANDABLE_TILT_LIMIT_DEG == 30.0
        assert HC.HARD_JOINT_LIMIT_MARGIN_RAD < HC.HARD_TARGET_LIMIT_MARGIN_RAD
        cls._wave = S.load_motion(REPO / "data/rpo_stage2_v6_train/official_wave_mjlab.npz")

    @staticmethod
    def _clean_cpu_env():
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["OMP_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "1"
        return env

    def test_zero_norm_reference_quat_rejected(self):
        c = make_ctrl()
        jp, rp, rq = self._wave
        jp, rp, rq = jp.copy(), rp.copy(), rq.copy()
        rq[0] = 0.0
        s = c.sim.state()
        # make joint compatibility pass so failure is unambiguously quaternion norm
        jp[0] = s["q"]
        out = c._align_reference(jp, rp, rq, s)
        self.assertFalse(out["accepted"])
        self.assertEqual(out["reason"], "invalid_reference_quat_norm")

    def test_nonzero_heading_alignment(self):
        c = make_ctrl()
        jp, rp, rq = self._wave
        jp, rp, rq = jp.copy(), rp.copy(), rq.copy()
        s = c.sim.state()
        s["root_quat"] = yaw_quat(0.7)
        jp[0] = s["q"]
        # Rotate the exported reference globally by an arbitrary yaw (-0.35 rad).
        qrot = yaw_quat(-0.35)
        rq = np.array([HC.quat_mul(qrot, q) for q in rq])
        rp[:, :2] += np.array([0.4, -0.2])
        out = c._align_reference(jp, rp, rq, s)
        self.assertTrue(out["accepted"], out["reason"])
        yaw_robot = 0.7
        yaw_aligned = HC.quat_yaw(out["rq"][0], c.core)
        self.assertAlmostEqual(HC.wrap_pi(yaw_aligned - yaw_robot), 0.0, places=5)
        # root translation is relative to frame 0 and rotated by the same yaw delta
        dyaw = HC.wrap_pi(yaw_robot - HC.quat_yaw(rq[0], c.core))
        rel = rp[:, :2] - rp[0, :2]
        cs, sn = math.cos(dyaw), math.sin(dyaw)
        exp_x = cs * rel[:, 0] - sn * rel[:, 1]
        exp_y = sn * rel[:, 0] + cs * rel[:, 1]
        np.testing.assert_allclose(out["rp"][:, 0], exp_x, atol=1e-9)
        np.testing.assert_allclose(out["rp"][:, 1], exp_y, atol=1e-9)
        np.testing.assert_allclose(out["rp"][0, :2], 0.0, atol=1e-12)

    def test_step_damping_qd_nan_zero_finite(self):
        c = make_ctrl()
        sim = c.sim
        sim.data.qvel[sim.dadr[0]] = np.nan
        res = sim.step_damping(gain=HC.HARD_DAMPING_GAIN, record_substeps=True)
        pre = np.asarray(res["tau_preclip"])
        post = np.asarray(res["tau_postclip"])
        self.assertEqual(pre.shape, (4, 23))
        self.assertEqual(post.shape, (4, 23))
        self.assertTrue(np.isfinite(pre).all())
        self.assertTrue(np.isfinite(post).all())
        self.assertTrue(np.all(pre == 0.0))
        self.assertTrue(np.all(post == 0.0))
        self.assertTrue(np.isfinite(sim.data.qfrc_applied).all())
        self.assertTrue(np.all(sim.data.qfrc_applied == 0.0))
        self.assertTrue(res["safety_invalid"])
        self.assertTrue(sim.safety_invalid)

    def test_controller_qd_nan_zero_torque_latch_no_auto_restart(self):
        c = make_ctrl()
        sim = c.sim
        sim.data.qvel[sim.dadr[0]] = np.nan
        c.tick()
        self.assertTrue(c.hard_latched)
        self.assertEqual(c.state, "HARD_SAFETY")
        self.assertEqual(len(c.log_sub["tau_postclip"]), 4)
        pre = np.asarray(c.log_sub["tau_preclip"])
        post = np.asarray(c.log_sub["tau_postclip"])
        self.assertTrue(np.isfinite(pre).all())
        self.assertTrue(np.isfinite(post).all())
        self.assertTrue(np.all(pre == 0.0))
        self.assertTrue(np.all(post == 0.0))
        self.assertTrue(np.isfinite(sim.data.qfrc_applied).all())
        self.assertTrue(np.all(sim.data.qfrc_applied == 0.0))
        self.assertIn("state_nonfinite", c.hard_events[-1]["reason"])
        for key in ("q", "qd", "root_pos", "root_quat"):
            arr = np.asarray(c.log_ctrl[key])
            self.assertTrue(np.isfinite(arr).all(), key)
        n_events = len(c.hard_events)
        # restore finite state; controller must stay latched and keep finite safe torques
        sim.data.qvel[sim.dadr[0]] = 0.0
        c.tick()
        c.tick()
        self.assertTrue(c.hard_latched)
        self.assertEqual(c.state, "HARD_SAFETY")
        self.assertEqual(len(c.hard_events), n_events)
        post = np.asarray(c.log_sub["tau_postclip"])
        self.assertTrue(np.isfinite(post).all())
        self.assertTrue(np.all(np.abs(post) <= sim.lim[None, :] + 1e-6))
        self.assertFalse(c.explicit_rearm(confirm=False)[0])
        # still moving after damping ticks -> explicit rearm must reject on stand gate
        ok, reason = c.explicit_rearm(confirm=True)
        if ok:
            self.assertEqual(c.state, "REARM_SETTLE")
        else:
            self.assertIn("cannot_rearm:", reason)
            self.assertEqual(c.state, "HARD_SAFETY")

    def test_normal_path_torque_nonfinite_substep_fault(self):
        c = make_ctrl()
        # corrupt a PD gain after construction: normal control path computes NaN torque
        c.sim.kp[0] = np.nan
        c.tick()
        self.assertTrue(c.hard_latched)
        self.assertEqual(c.state, "HARD_SAFETY")
        self.assertIn("substep_torque_nonfinite", c.hard_events[-1]["reason"])
        post = np.asarray(c.log_sub["tau_postclip"])
        pre = np.asarray(c.log_sub["tau_preclip"])
        self.assertEqual(post.shape, (4, 23))
        self.assertTrue(np.isfinite(post).all() and np.isfinite(pre).all())
        self.assertTrue(np.all(post == 0.0) and np.all(pre == 0.0))
        self.assertTrue(np.isfinite(c.sim.data.qfrc_applied).all())
        self.assertTrue(np.all(c.sim.data.qfrc_applied == 0.0))

    def test_policy_nonfinite_output_hard_latch(self):
        c = make_ctrl()
        c._infer_amp = lambda obs: (np.full(23, np.nan), np.full(23, np.nan))
        c.tick()
        self.assertTrue(c.hard_latched)
        self.assertEqual(c.state, "HARD_SAFETY")
        self.assertIn("amp_nonfinite_output", c.hard_events[-1]["reason"])
        post = np.asarray(c.log_sub["tau_postclip"])
        pre = np.asarray(c.log_sub["tau_preclip"])
        self.assertEqual(post.shape, (4, 23))
        self.assertTrue(np.isfinite(post).all() and np.isfinite(pre).all())
        self.assertTrue(np.all(post == 0.0) and np.all(pre == 0.0))
        self.assertTrue(np.isfinite(c.sim.data.qfrc_applied).all())
        self.assertTrue(np.all(c.sim.data.qfrc_applied == 0.0))
        # restore a valid policy; hard safety must not auto-restart
        c._infer_amp = lambda obs: (np.zeros(23), c.amp_default.copy())
        c.tick()
        self.assertTrue(c.hard_latched)
        self.assertEqual(c.state, "HARD_SAFETY")
        self.assertEqual(len(c.hard_events), 1)

    def test_raw_target_over_limit_hard_latch(self):
        c = make_ctrl()
        a = np.zeros(23)
        bad_q = c.amp_default.copy()
        j_hi = np.argmax(c.joint_hi - c.amp_default)
        bad_amp = bad_q.copy()
        bad_amp[j_hi] = c.joint_hi[j_hi] + HC.HARD_TARGET_LIMIT_MARGIN_RAD + 0.3
        # inverse-map AMP target into sim canonical order
        raw = np.zeros(23)
        raw[c.amp_to_sim] = bad_amp
        c._infer_amp = lambda obs: (a, raw)
        c.tick()
        self.assertTrue(c.hard_latched)
        self.assertEqual(c.state, "HARD_SAFETY")
        self.assertIn("target_over_joint_limit", c.hard_events[-1]["reason"])
        post = np.asarray(c.log_sub["tau_postclip"])
        self.assertEqual(post.shape, (4, 23))
        self.assertTrue(np.isfinite(post).all() and np.all(post == 0.0))

    def test_measured_joint_over_limit_hard_latch(self):
        c = make_ctrl()
        j = 3  # left knee
        adr = int(c.sim.qadr[j])
        c.sim.data.qpos[adr] = float(c.joint_hi[j] + HC.HARD_JOINT_LIMIT_MARGIN_RAD + 0.25)
        c.tick()
        self.assertTrue(c.hard_latched)
        self.assertEqual(c.state, "HARD_SAFETY")
        self.assertTrue(c.hard_events[-1]["reason"].startswith("joint_over_limit:"))
        post = np.asarray(c.log_sub["tau_postclip"])
        self.assertEqual(post.shape, (4, 23))
        self.assertTrue(np.isfinite(post).all())
        self.assertTrue(np.all(post == 0.0))

    def test_hard_tilt_threshold_30_and_damping(self):
        c = make_ctrl()
        orig = c._stand_conditions
        c._stand_conditions = lambda s: (True, 31.0, 0.1, 0.1)
        try:
            c.tick()
        finally:
            c._stand_conditions = orig
        self.assertTrue(c.hard_latched)
        self.assertEqual(c.state, "HARD_SAFETY")
        self.assertEqual(c.hard_events[-1]["reason"], "tilt_over_limit")
        post = np.asarray(c.log_sub["tau_postclip"])
        self.assertEqual(post.shape, (4, 23))
        self.assertTrue(np.isfinite(post).all())
        self.assertTrue(np.all(np.abs(post) <= c.sim.lim[None, :] + 1e-6))


    def test_explicit_rearm_walking_policy_nan_delay10_lpf_no_old_replay(self):
        import mujoco
        c = make_ctrl(delay_substeps=2)
        c.sim.lpf = 0.25
        d = c.sim.data
        qpos0 = d.qpos.copy()
        qvel0 = d.qvel.copy()
        c.sim.data.qfrc_applied[:] = 0.0
        orig_infer = c._infer_amp
        old_yaml_default = S.DEFAULT_HYBRID_AMP_YAML.name
        self.assertEqual(old_yaml_default, "rpo_amp_v6_unified.yaml")
        self.assertEqual(S.DEFAULT_HYBRID_AMP_YAML.parent.name, "checkpoints")
        # Walk forward so the delayed/LPF target queue is far from a fresh stand pose.
        c.set_user_cmd([0.6, 0.0, 0.0])
        for _ in range(35):
            c.tick()
            self.assertFalse(c.hard_latched)
        old_delay = [np.asarray(x, float).copy() for x in c.sim.delay_buf]
        # Fault injection during walking: policy output NaN -> hard latch, zero torque.
        c._infer_amp = lambda obs: (np.full(23, np.nan), np.full(23, np.nan))
        completed_before = c.completed_actions
        c.tick()
        self.assertTrue(c.hard_latched)
        self.assertEqual(c.state, "HARD_SAFETY")
        # Bring robot to a valid standing snapshot (not via sim.reset; reset_count stays 1).
        d.qpos[:] = qpos0
        d.qvel[:] = qvel0
        d.qfrc_applied[:] = 0.0
        mujoco.mj_forward(c.sim.model, d)
        c._infer_amp = orig_infer
        s_now = c.sim.state()
        stand_cond, tilt, gyro, qd_rms = c._stand_conditions(s_now)
        self.assertTrue(stand_cond, (tilt, gyro, qd_rms))
        q_rearm = s_now["q"].copy()
        # Ensure old queue really differs from current q (would otherwise be a trivial test).
        old_max_diff = max(float(np.max(np.abs(x - q_rearm))) for x in old_delay)
        self.assertGreater(old_max_diff, 0.05)
        reset_before = c.sim.reset_count
        ok, reason = c.explicit_rearm(confirm=True)
        self.assertTrue(ok, reason)
        self.assertEqual(c.state, "REARM_SETTLE")
        self.assertFalse(c.hard_latched)
        self.assertEqual(c.sim.reset_count, reset_before)
        self.assertEqual(c.completed_actions, completed_before)
        self.assertIsNone(c.pending_action)
        self.assertIsNone(c.active_action)
        self.assertFalse(c._amp_return_event_pending)
        self.assertIsNone(c.pending_return)
        self.assertEqual(len(c.mimic_hist), 0)
        np.testing.assert_allclose(c.sim.target, q_rearm, atol=1e-12)
        np.testing.assert_allclose(c.sim.target_filt, q_rearm, atol=1e-12)
        self.assertEqual(len(c.sim.delay_buf), 3)
        for x in c.sim.delay_buf:
            np.testing.assert_allclose(x, q_rearm, atol=1e-12)
        np.testing.assert_allclose(c.prev_executed, q_rearm, atol=1e-12)
        # First tick after rearm: all 4 substeps applied targets == current q, no old target.
        nsub0 = len(c.log_sub["t"])
        c.tick()
        self.assertFalse(c.hard_latched)
        self.assertEqual(c.state, "REARM_SETTLE")
        applied = np.asarray(c.log_sub["applied_sub_target"][nsub0:nsub0 + 4], dtype=np.float64)
        self.assertEqual(applied.shape, (4, 23))
        np.testing.assert_allclose(applied, np.tile(q_rearm, (4, 1)), atol=1e-9)
        post = np.asarray(c.log_sub["tau_postclip"][nsub0:nsub0 + 4])
        self.assertTrue(np.isfinite(post).all())
        self.assertEqual(c.completed_actions, completed_before)
        # Wait through rearm stand gate release; completed_actions must not increment.
        n_comp_events = len(c.action_complete_events)
        guard = 0
        while c.state != "AMP":
            c.tick()
            guard += 1
            self.assertLess(guard, 120, f"rearm stand gate timeout: {c.state}")
            self.assertFalse(c.hard_latched)
        self.assertTrue(c.joystick_enabled)
        self.assertEqual(c.completed_actions, completed_before)
        self.assertEqual(len(c.action_complete_events), n_comp_events)

    def test_root_truth_nonfinite_is_diagnostic_not_control_latch(self):
        c = make_ctrl()
        orig_state = c.sim.state
        c.sim.data.qpos[c.sim.qadr[0]] += 0.15  # ensure nonzero finite PD torque

        def diag_bad_state():
            s = orig_state()
            s["root_pos"] = np.full(3, np.nan)
            s["lin_vel_w"] = np.full(3, np.nan)
            return s

        c.sim.state = diag_bad_state
        c.tick()
        self.assertFalse(c.hard_latched)
        self.assertNotEqual(c.state, "HARD_SAFETY")
        self.assertFalse(c.sim.safety_invalid)
        self.assertFalse(c.sim.diag_root_pos_finite)
        self.assertFalse(c.sim.diag_lin_vel_w_finite)
        self.assertFalse(bool(c.log_ctrl["diag_root_pos_finite"][-1]))
        self.assertFalse(bool(c.log_ctrl["diag_lin_vel_w_finite"][-1]))
        post = np.asarray(c.log_sub["tau_postclip"][-4:], dtype=np.float64)
        pre = np.asarray(c.log_sub["tau_preclip"][-4:], dtype=np.float64)
        self.assertTrue(np.isfinite(post).all() and np.isfinite(pre).all())
        self.assertGreater(float(np.max(np.abs(post))), 0.0)  # real PD path, not safety zero
        self.assertTrue(np.isfinite(c.sim.data.qfrc_applied).all())

    def test_default_hybrid_amp_yaml_is_v6_unified_official(self):
        self.assertEqual(S.DEFAULT_HYBRID_AMP_YAML.name, "rpo_amp_v6_unified.yaml")
        self.assertEqual(S.DEFAULT_HYBRID_AMP_YAML.parent.name, "checkpoints")
        self.assertTrue(S.DEFAULT_HYBRID_AMP_YAML.is_file())
        self.assertEqual(S.DEFAULT_HYBRID_AMP_ONNX.name if hasattr(S, "DEFAULT_HYBRID_AMP_ONNX") else S.DEFAULT_AMP_ONNX.name, "rpo_amp_v6_unified.onnx")
        self.assertEqual(S.DEFAULT_HYBRID_MIMIC_YAML.name, "rpo_stage2_v6_capsule_30k.yaml")
        self.assertTrue(S.DEFAULT_HYBRID_MIMIC_YAML.is_file())
        self.assertEqual(S.DEFAULT_MIMIC_ONNX.name, "rpo_stage2_v6_capsule_30k.onnx")
        self.assertEqual(S.RPO_XML.name, "rpo_capsule_official.xml")
        ctrl = make_ctrl()
        fc = ctrl.frozen_contact
        self.assertEqual(fc["mode"], "unified_official")
        self.assertEqual(fc["geoms"], 91)
        self.assertEqual(fc["robot_geoms"], 90)
        self.assertEqual(fc["ground_geoms"], 1)
        self.assertEqual(fc["robot_capsule_geoms"], 76)
        self.assertEqual(fc["robot_mesh_geoms"], 14)
        self.assertEqual(fc["ground_plane_geoms"], 1)
        self.assertEqual(fc["condim"], 4)
        self.assertEqual(fc["friction"], [0.9, 0.2, 0.2])
        self.assertEqual(fc["solref"], [0.001, 2.0])
        self.assertEqual(fc["solimp"], [0.9, 0.95, 0.001, 0.5, 2.0])
        self.assertEqual(fc["priority"], 0)
        self.assertEqual(fc["margin"], 0.0)
        self.assertEqual(fc["gap"], 0.0)
        self.assertEqual(fc["excludes"], 8)
        self.assertEqual(int(ctrl.sim.model.nexclude), 8)
        self.assertEqual(ctrl.xml_path.name, "rpo_capsule_official.xml")
        self.assertEqual(ctrl.xml_sha256, S.EXPECTED_OFFICIAL_XML_SHA256)
        self.assertEqual(ctrl.ort_sessions["amp"]["onnx_sha256"], S.EXPECTED_AMP_V6_ONNX_SHA256)
        self.assertEqual(ctrl.ort_sessions["mimic"]["onnx_sha256"], S.EXPECTED_MIMIC_V6_ONNX_SHA256)
        self.assertTrue(fc["all_assertions_pass"])
        self.assertTrue(all(fc["assertions"].values()))
        self.assertFalse(fc["shared3_fallback"])
        # Runtime contact probe on compiled MjData.contact (before first switch so far).
        for _ in range(10):
            ctrl.tick()
        rc = ctrl._contact_runtime_metrics()
        self.assertIn("before_switch", rc["buckets"])
        self.assertGreater(rc["buckets"]["before_switch"]["contact_instances"], 0)
        self.assertEqual(rc["buckets"]["before_switch"]["dim_set"], [4])
        self.assertEqual(rc["buckets"]["before_switch"]["friction_set"], [[0.9, 0.9, 0.2, 0.2, 0.2]])
        self.assertEqual(rc["buckets"]["before_switch"]["solref_set"], [[0.001, 2.0]])
        self.assertTrue(ctrl.alignment["all_assertions_pass"])
        self.assertTrue(all(ctrl.yaml_contract_assertions.values()))
        self.assertTrue(all(ctrl.motion_slot_hash_assertions.values()))
        self.assertEqual(ctrl.ort_sessions["amp"]["intra_op_num_threads"], 1)
        self.assertEqual(ctrl.ort_sessions["amp"]["inter_op_num_threads"], 1)
        self.assertEqual(ctrl.ort_sessions["mimic"]["intra_op_num_threads"], 1)
        self.assertEqual(ctrl.ort_sessions["mimic"]["inter_op_num_threads"], 1)
        self.assertIn("data/rpo_stage2_v6_train", ctrl.slots["wave"].as_posix())
        self.assertEqual(ctrl.slots["dance1"].name, "official_dance1_mjlab.npz")
        self.assertEqual(ctrl.slots["kneel_getup"].name, "kneel_double_l01.npz")

    def test_legacy_profile_contact_rejected_for_hybrid(self):
        self.assertNotIn("legacy_contact_profile", inspect.signature(HybridController).parameters)
        r = subprocess.run(
            [sys.executable, str(HERE / "sim2sim.py"), "--mode", "hybrid",
             "--legacy-profile-contact", "--hybrid-cycles", "1"],
            cwd=str(REPO), env=self._clean_cpu_env(), capture_output=True, text=True, timeout=30,
        )
        msg = (r.stdout or "") + (r.stderr or "")
        self.assertNotEqual(r.returncode, 0, msg)
        self.assertIn("--legacy-profile-contact", msg)
        self.assertIn("only allowed with --mode amp", msg)
        self.assertIn("--mode hybrid", msg)
        self.assertIn("unified official contact", msg)

    def test_excludes_exact_8_body_name_pairs(self):
        expected = [
            ("left_arm_yaw_link", "left_elbow_yaw_link"),
            ("right_arm_yaw_link", "right_elbow_yaw_link"),
            ("base_link", "left_thigh_pitch_link"),
            ("base_link", "right_thigh_pitch_link"),
            ("left_knee_link", "left_ankle_roll_link"),
            ("right_knee_link", "right_ankle_roll_link"),
            ("left_thigh_yaw_link", "left_thigh_pitch_link"),
            ("right_thigh_yaw_link", "right_thigh_pitch_link"),
        ]
        ctrl = make_ctrl()
        fc = ctrl.frozen_contact
        pairs = fc.get("exclude_body_pairs", [])
        self.assertEqual(len(pairs), 8)
        self.assertEqual(sorted((p["body1"], p["body2"]) for p in pairs), sorted(expected))
        self.assertEqual(fc.get("exclude_body_names"), [list(x) for x in expected])
        self.assertTrue(fc["assertions"]["explicit_excludes_8"])
        self.assertTrue(fc["assertions"]["exclude_pairs_exact_8_body_names"])
        self.assertEqual(int(ctrl.sim.model.nexclude), 8)
        model = ctrl.sim.model
        actual_sigs = sorted(int(x) for x in np.asarray(model.exclude_signature).reshape(-1)[: int(model.nexclude)])
        expected_sigs = sorted((min(p["body1_id"], p["body2_id"]) << 16) + max(p["body1_id"], p["body2_id"]) for p in pairs)
        self.assertEqual(actual_sigs, expected_sigs)
        self.assertEqual(fc.get("exclude_signatures_expected"), expected_sigs)
        self.assertEqual(fc.get("exclude_signatures_actual"), actual_sigs)
        # Explicit YAML paths must also go through unified official assertions.
        explicit = HybridController(S, AMP_YAML, MIMIC_YAML)
        ef = explicit.frozen_contact
        self.assertEqual(ef["mode"], "unified_official")
        self.assertTrue(ef["all_assertions_pass"])
        self.assertTrue(all(ef["assertions"].values()))
        self.assertTrue(ef["assertions"]["exclude_pairs_exact_8_body_names"])
        self.assertFalse(ef["shared3_fallback"])

    def test_direct_hybrid_cli_failure_nonzero_artifacts(self):
        for label, extra in (("plain", []), ("push", ["--hybrid-push"])):
            with self.subTest(label=label), tempfile.TemporaryDirectory() as td:
                td = Path(td)
                bad_motion = td / "bad_motion.npz"
                np.savez(bad_motion, dummy=np.arange(2, dtype=np.float32))
                log_path = td / "failed.npz"
                met_path = td / "failed.json"
                cmd = [
                    sys.executable, str(HERE / "sim2sim.py"), "--mode", "hybrid",
                    "--hybrid-action", "wave", "--hybrid-cycles", "1",
                    "--drive-seconds", "0.2", "--motion", str(bad_motion),
                    "--log-out", str(log_path), "--metrics-out", str(met_path),
                ] + extra
                r = subprocess.run(cmd, cwd=str(REPO), env=self._clean_cpu_env(),
                                   capture_output=True, text=True, timeout=60)
                self.assertEqual(r.returncode, 1, (r.stdout[-1000:], r.stderr[-1000:]))
                self.assertTrue(log_path.is_file() and log_path.stat().st_size > 0)
                self.assertTrue(met_path.is_file())
                m = json.loads(met_path.read_text())
                self.assertTrue(m["headless"]["failures"])
                self.assertTrue(len(m["headless"]["failures"]) >= 1)
                self.assertNotEqual(m["cycles_completed"], m["headless"]["cycles_requested"])
                self.assertIn("HYBRID_HEADLESS_FAIL exit_code=1", r.stderr)
                if extra:
                    self.assertTrue(m["headless"]["push"]["enabled"])
                    self.assertLess(m["headless"]["push"]["events_count"], 2)

    def test_gate_hybrid_deliberate_failure_nonzero(self):
        box_xml = REPO / "src/partymimic/rpo/assets/rpo_box.xml"
        with tempfile.TemporaryDirectory() as td:
            r = subprocess.run(
                [sys.executable, str(HERE / "run_gates.py"), "gate_hybrid", "--workers", "1",
                 "--xml", str(box_xml), "--out-dir", td],
                cwd=str(REPO), env=self._clean_cpu_env(), capture_output=True, text=True, timeout=90,
            )
        msg = (r.stdout or "") + (r.stderr or "")
        self.assertNotEqual(r.returncode, 0, msg)
        self.assertTrue(("FAILED" in msg) or ("91" in msg) or ("Error" in msg), msg[-2000:])

    def test_soft_protection_returns_amp_without_hard_latch(self):
        c = make_ctrl()
        # settle in AMP zero command
        guard = 0
        while not (c.state == "AMP" and c.stand_gate_met and c.joystick_enabled):
            c.tick()
            guard += 1
            self.assertLess(guard, 300, "initial stand gate timeout")
            self.assertFalse(c.hard_latched)
        ok, why = c.request_action("wave")
        self.assertTrue(ok, why)
        guard = 0
        while c.state != "MIMIC_PLAY":
            c.tick()
            guard += 1
            self.assertLess(guard, 400, f"did not reach MIMIC_PLAY: {c.state}")
            self.assertFalse(c.hard_latched)
        orig = c._stand_conditions
        c._stand_conditions = lambda s: (True, 25.0, 0.1, 0.1)
        try:
            c.tick()
        finally:
            c._stand_conditions = orig
        self.assertFalse(c.hard_latched)
        self.assertEqual(c.state, "AMP_BLEND_OUT")
        self.assertEqual(len(c.soft_events), 1)
        self.assertAlmostEqual(c.soft_events[0]["tilt_deg"], 25.0, places=3)
        guard = 0
        while not (c.state == "AMP" and c.joystick_enabled):
            c.tick()
            guard += 1
            self.assertLess(guard, 200, f"soft return timeout: {c.state}")
            self.assertFalse(c.hard_latched)
        self.assertEqual(c.completed_actions, 0)  # aborted action not counted complete
        self.assertTrue(np.isfinite(np.asarray(c.log_sub["tau_postclip"])).all())

    def test_forward_positive_cmd_ramp_0p03_and_obs_history_effective(self):
        c = make_ctrl()
        obs_log = []

        def fake_amp(obs):
            obs_log.append(np.asarray(obs, dtype=np.float64).copy())
            return np.zeros(23), c.amp_default.copy()

        c._infer_amp = fake_amp
        self.assertAlmostEqual(c.forward_cmd_ramp_per_tick, 0.03, places=12)
        c.set_user_cmd([1.5, 0.0, 0.0])
        for i in range(10):
            c.tick()
            expected = 0.03 * (i + 1)
            self.assertAlmostEqual(float(c.log_ctrl["cmd"][-1][0]), expected, places=6)
            # AMP observation newest command slot is the effective ramped command.
            self.assertAlmostEqual(float(obs_log[-1][24]), expected, places=5)
            self.assertAlmostEqual(float(c.ring[-1]["cmd"][0]), expected, places=6)
            self.assertEqual(float(c.log_ctrl["rate_limit_rad"][-1]), 0.25)
            self.assertTrue(bool(c.log_ctrl["normal_amp_control"][-1]))
        # Pure command-ramp helper reaches +1.5 only after 50 ticks at +0.03/tick.
        c2 = make_ctrl()
        out = None
        for i in range(50):
            out = c2._apply_forward_cmd_ramp(np.array([1.5, 0.0, 0.0]), True)
            self.assertAlmostEqual(float(out[0]), min(1.5, 0.03 * (i + 1)), places=9)
        self.assertAlmostEqual(float(out[0]), 1.5, places=12)
        for _ in range(5):
            out = c2._apply_forward_cmd_ramp(np.array([1.5, 0.0, 0.0]), True)
            self.assertAlmostEqual(float(out[0]), 1.5, places=12)

    def test_forward_ramp_zero_decel_reverse_immediate_and_safety(self):
        c = make_ctrl()
        c._infer_amp = lambda obs: (np.zeros(23), c.amp_default.copy())
        c.set_user_cmd([1.5, 0.0, 0.0])
        for _ in range(10):
            c.tick()
        self.assertAlmostEqual(float(c.log_ctrl["cmd"][-1][0]), 0.30, places=6)
        # zero command immediate (no ramp-down)
        c.set_user_cmd([0.0, 0.0, 0.0])
        c.tick()
        self.assertEqual(float(c.log_ctrl["cmd"][-1][0]), 0.0)
        # positive acceleration restarts ramp from zero
        c.set_user_cmd([1.5, 0.0, 0.0])
        for _ in range(10):
            c.tick()
        self.assertAlmostEqual(float(c.log_ctrl["cmd"][-1][0]), 0.30, places=6)
        # deceleration/reduction immediate
        c.set_user_cmd([0.10, 0.0, 0.0])
        c.tick()
        self.assertAlmostEqual(float(c.log_ctrl["cmd"][-1][0]), 0.10, places=6)
        # negative/reverse immediate
        c.set_user_cmd([-0.50, 0.0, 0.0])
        c.tick()
        self.assertAlmostEqual(float(c.log_ctrl["cmd"][-1][0]), -0.50, places=6)
        # positive increase from negative ramps at +0.03/tick from previous effective vx
        c.set_user_cmd([1.5, 0.0, 0.0])
        c.tick()
        self.assertAlmostEqual(float(c.log_ctrl["cmd"][-1][0]), -0.47, places=6)
        # safety hard latch forces zero immediately and clears ramp state
        c.set_user_cmd([1.5, 0.0, 0.0])
        c._forward_cmd_vx = 0.80
        c.sim.data.qvel[c.sim.dadr[0]] = np.nan
        c.tick()
        self.assertTrue(c.hard_latched)
        self.assertEqual(c.state, "HARD_SAFETY")
        self.assertEqual(float(c._forward_cmd_vx), 0.0)
        self.assertEqual(float(c.log_ctrl["cmd"][-1][0]), 0.0)
        self.assertEqual(float(c.get_status()["effective_amp_cmd"][0]), 0.0)
        self.assertEqual(float(c.log_ctrl["rate_limit_rad"][-1]), 0.18)

    def test_forward_ramp_reset_on_leave_amp_and_explicit_rearm(self):
        import mujoco
        # Real wave cycle: set positive user command during Mimic; after return to
        # normal AMP the effective command must ramp from zero (not jump to 0.6).
        c = make_ctrl()
        guard = 0
        while not (c.state == "AMP" and c.stand_gate_met and c.joystick_enabled):
            c.tick(); guard += 1
            self.assertLess(guard, 300)
        ok, why = c.request_action("wave")
        self.assertTrue(ok, why)
        guard = 0
        while c.state != "MIMIC_PLAY":
            c.tick(); guard += 1
            self.assertLess(guard, 400)
        c.set_user_cmd([0.6, 0.0, 0.0])
        for _ in range(5):
            c.tick()
            self.assertEqual(float(c.log_ctrl["cmd"][-1][0]), 0.0)
            self.assertEqual(float(c._forward_cmd_vx), 0.0)
        guard = 0
        while c.completed_actions < 1:
            c.tick(); guard += 1
            self.assertLess(guard, 1200, f"wave did not complete: state={c.state}")
        # First tick in normal AMP after release must start ramp at 0.03.
        c.tick()
        idx = len(c.log_ctrl["cmd"]) - 1
        self.assertEqual(c.state, "AMP")
        self.assertTrue(bool(c.log_ctrl["normal_amp_control"][idx]))
        self.assertAlmostEqual(float(c.log_ctrl["cmd"][idx][0]), 0.03, places=6)
        self.assertAlmostEqual(float(c.log_ctrl["rate_limit_rad"][idx]), 0.25, places=12)
        c.tick()
        self.assertAlmostEqual(float(c.log_ctrl["cmd"][-1][0]), 0.06, places=6)
        # explicit_rearm clears ramp state.
        c2 = make_ctrl()
        d = c2.sim.data
        qpos0 = d.qpos.copy(); qvel0 = d.qvel.copy()
        c2._infer_amp = lambda obs: (np.zeros(23), c2.amp_default.copy())
        c2.set_user_cmd([0.6, 0.0, 0.0])
        c2.tick()
        self.assertAlmostEqual(float(c2._forward_cmd_vx), 0.03, places=6)
        d.qvel[c2.sim.dadr[0]] = np.nan
        c2.tick()
        self.assertTrue(c2.hard_latched)
        d.qpos[:] = qpos0; d.qvel[:] = qvel0; d.qfrc_applied[:] = 0.0
        mujoco.mj_forward(c2.sim.model, d)
        c2._forward_cmd_vx = 0.42  # ensure explicit_rearm itself clears non-zero state
        ok, why = c2.explicit_rearm(confirm=True)
        self.assertTrue(ok, why)
        self.assertEqual(c2.state, "REARM_SETTLE")
        self.assertEqual(float(c2._forward_cmd_vx), 0.0)
        self.assertEqual(float(c2.get_status()["forward_cmd_ramp_vx"]), 0.0)
        c2.tick()
        self.assertEqual(float(c2.log_ctrl["cmd"][-1][0]), 0.0)
        self.assertFalse(bool(c2.log_ctrl["normal_amp_control"][-1]))
        self.assertEqual(float(c2.log_ctrl["rate_limit_rad"][-1]), 0.18)

    def test_phased_target_rate_limit_0p25_normal_amp_vs_0p18_other_phases(self):
        c = make_ctrl()
        self.assertAlmostEqual(c.max_target_delta, 0.18, places=12)
        self.assertAlmostEqual(c.normal_amp_target_delta, 0.25, places=12)
        self.assertAlmostEqual(c._phase_target_rate_limit(True), 0.25, places=12)
        self.assertAlmostEqual(c._phase_target_rate_limit(False), 0.18, places=12)
        # Normal AMP tick clips target jump to 0.25 (not 0.18).
        j = int(np.argmax(c.joint_hi - c.mimic_default))
        target = c.amp_default.copy()
        target[j] = c.mimic_default[j] + min(0.50, float(c.joint_hi[j] - c.mimic_default[j] - 0.05))
        self.assertGreater(target[j] - c.mimic_default[j], 0.30)
        c._infer_amp = lambda obs: (np.zeros(23), target)
        c.tick()
        delta = np.abs(np.asarray(c.log_ctrl["executed_target"][-1]) - c.mimic_default)
        self.assertAlmostEqual(float(np.max(delta)), 0.25, places=5)
        self.assertEqual(float(c.log_ctrl["rate_limit_rad"][-1]), 0.25)
        self.assertTrue(bool(c.log_ctrl["normal_amp_control"][-1]))
        # Real wave: blend/play/return/settle phases stay strictly at 0.18;
        # only normal AMP control ticks use 0.25.
        c2 = make_ctrl()
        guard = 0
        while not (c2.state == "AMP" and c2.stand_gate_met and c2.joystick_enabled):
            c2.tick(); guard += 1
            self.assertLess(guard, 300)
        ok, why = c2.request_action("wave")
        self.assertTrue(ok, why)
        guard = 0
        while not (c2.completed_actions == 1 and c2.state == "AMP" and c2.joystick_enabled):
            c2.tick(); guard += 1
            self.assertLess(guard, 1500, f"wave timeout: {c2.state}")
        for _ in range(5):
            c2.tick()
        log = c2.log_ctrl
        phases = np.asarray(log["phase"], dtype=int)
        normal = np.asarray(log["normal_amp_control"], dtype=bool)
        rlim = np.asarray(log["rate_limit_rad"], dtype=float)
        inv = {v: k for k, v in HC.PHASE_CODES.items()}
        phase_names = [inv.get(int(p), str(int(p))) for p in phases]
        self.assertTrue(normal.any())
        self.assertTrue((~normal).any())
        self.assertTrue(np.allclose(rlim[normal], 0.25, atol=1e-12))
        self.assertTrue(np.allclose(rlim[~normal], 0.18, atol=1e-12))
        for req_phase in ("MIMIC_BLEND_IN", "MIMIC_PLAY", "MIMIC_END_HOLD", "AMP_BLEND_OUT", "AMP_SETTLE"):
            self.assertIn(req_phase, phase_names)
            mask = np.array([n == req_phase for n in phase_names])
            self.assertTrue(np.allclose(rlim[mask], 0.18, atol=1e-12), req_phase)
        # Per-tick executed target delta respects phased cap.
        exec_arr = np.asarray(log["executed_target"], dtype=np.float64)
        prev0 = np.vstack([c2.mimic_default[None, :], exec_arr])
        tick_delta = np.max(np.abs(np.diff(prev0, axis=0)), axis=1)
        self.assertTrue(np.all(tick_delta[normal] <= 0.25 + 1e-5))
        self.assertTrue(np.all(tick_delta[~normal] <= 0.18 + 1e-5))

    def test_user_cmd_three_axis_clamp_requested_clamped_logs_and_zero_brake_immediate(self):
        # Shared single-source constants between controller and sim2sim Viewer/CLI.
        self.assertIs(HC.COMMAND_LIMITS_DICT, S.HYBRID_CMD_LIMITS)
        self.assertEqual(HC.COMMAND_LIMITS_DICT, {
            "vx": (-0.75, 2.0), "vy": (-0.60, 0.60), "wz": (-1.50, 1.50),
        })
        self.assertEqual(tuple(HC.COMMAND_AXIS_NAMES), ("vx", "vy", "wz"))
        c = make_ctrl()
        c._infer_amp = lambda obs: (np.zeros(23), c.amp_default.copy())
        # Lower-side out-of-range request: raw -1.5,2.5,-3.0 -> clamped -0.75,0.6,-1.5.
        c.set_user_cmd([-1.5, 2.5, -3.0])
        np.testing.assert_allclose(c.user_cmd_requested, [-1.5, 2.5, -3.0], atol=1e-12)
        np.testing.assert_allclose(c.user_cmd, [-0.75, 0.6, -1.5], atol=1e-12)
        st = c.get_status()
        self.assertTrue(st["cmd_clamp_applied"])
        self.assertEqual(st["cmd_out_of_range_mask"], [True, True, True])
        c.tick()
        idx = len(c.log_ctrl["user_cmd"]) - 1
        np.testing.assert_allclose(c.log_ctrl["user_cmd_requested"][idx], [-1.5, 2.5, -3.0], atol=1e-6)
        np.testing.assert_allclose(c.log_ctrl["user_cmd"][idx], [-0.75, 0.6, -1.5], atol=1e-6)
        self.assertTrue(bool(c.log_ctrl["cmd_clamp_applied"][idx]))
        m = c.compute_metrics(driver_meta={"mode": "unit"})
        self.assertEqual(m["command_limits"]["vx"], [-0.75, 2.0])
        self.assertEqual(m["command_limits"]["vy"], [-0.6, 0.6])
        self.assertEqual(m["command_limits"]["wz"], [-1.5, 1.5])
        self.assertEqual(m["command_clamp"]["out_of_range_set_calls"], 1)
        self.assertEqual(m["command_clamp"]["out_of_range_axis_event_counts"], {"vx": 1, "vy": 1, "wz": 1})
        self.assertEqual(m["command_clamp"]["ticks_with_clamped_request"], 1)
        self.assertTrue(m["command_clamp"]["any_out_of_range"])
        self.assertEqual(m["command_clamp"]["last_requested"], [-1.5, 2.5, -3.0])
        self.assertEqual(m["command_clamp"]["last_clamped"], [-0.75, 0.6, -1.5])
        # Upper-side out-of-range request: raw 3,-2,4 -> clamped 2,-0.6,1.5.
        c.set_user_cmd([3.0, -2.0, 4.0])
        np.testing.assert_allclose(c.user_cmd_requested, [3.0, -2.0, 4.0], atol=1e-12)
        np.testing.assert_allclose(c.user_cmd, [2.0, -0.6, 1.5], atol=1e-12)
        c.tick()
        m = c.compute_metrics(driver_meta={"mode": "unit"})
        self.assertEqual(m["command_clamp"]["out_of_range_set_calls"], 2)
        self.assertEqual(m["command_clamp"]["out_of_range_axis_event_counts"], {"vx": 2, "vy": 2, "wz": 2})
        # In-range request unchanged and flag clears.
        c.set_user_cmd([0.6, 0.2, -0.4])
        np.testing.assert_allclose(c.user_cmd, [0.6, 0.2, -0.4], atol=1e-12)
        np.testing.assert_allclose(c.user_cmd_requested, [0.6, 0.2, -0.4], atol=1e-12)
        self.assertFalse(c.get_status()["cmd_clamp_applied"])
        c.tick()
        idx = len(c.log_ctrl["user_cmd"]) - 1
        self.assertFalse(bool(c.log_ctrl["cmd_clamp_applied"][idx]))
        # Zero/brake and clamped negative reverse remain immediate (no ramp).
        c2 = make_ctrl()
        c2._infer_amp = lambda obs: (np.zeros(23), c2.amp_default.copy())
        c2.set_user_cmd([2.5, 0.0, 0.0])  # clamped 2.0
        np.testing.assert_allclose(c2.user_cmd, [2.0, 0.0, 0.0], atol=1e-12)
        for _ in range(10):
            c2.tick()
        self.assertAlmostEqual(float(c2.log_ctrl["cmd"][-1][0]), 0.30, places=6)
        c2.set_user_cmd([-1.5, 2.0, -2.0])  # clamped [-0.75, 0.6, -1.5]
        c2.tick()
        idx = len(c2.log_ctrl["cmd"]) - 1
        np.testing.assert_allclose(c2.log_ctrl["user_cmd_requested"][idx], [-1.5, 2.0, -2.0], atol=1e-6)
        np.testing.assert_allclose(c2.log_ctrl["user_cmd"][idx], [-0.75, 0.6, -1.5], atol=1e-6)
        self.assertAlmostEqual(float(c2.log_ctrl["cmd"][idx][0]), -0.75, places=6)
        self.assertAlmostEqual(float(c2.log_ctrl["cmd"][idx][1]), 0.6, places=6)
        self.assertAlmostEqual(float(c2.log_ctrl["cmd"][idx][2]), -1.5, places=6)
        self.assertTrue(bool(c2.log_ctrl["cmd_clamp_applied"][idx]))
        # Zero command immediate.
        c2.set_user_cmd([0.0, 0.0, 0.0])
        c2.tick()
        self.assertEqual(float(c2.log_ctrl["cmd"][-1][0]), 0.0)
        self.assertEqual(float(c2.log_ctrl["cmd"][-1][1]), 0.0)
        self.assertEqual(float(c2.log_ctrl["cmd"][-1][2]), 0.0)
        self.assertFalse(c2.hard_latched)
        self.assertEqual(len(c2.soft_events), 0)
        self.assertEqual(len(c2.hard_events), 0)
        m2 = c2.compute_metrics(driver_meta={"mode": "unit"})
        self.assertTrue(m2["command_clamp"]["any_out_of_range"])
        self.assertEqual(m2["command_clamp"]["out_of_range_set_calls"], 2)

    def test_clamp_user_cmd_nonfinite_any_axis_zeros_entire_and_records_invalid(self):
        cases = [
            ([1.5, np.nan, 0.0], [False, True, False]),
            ([1.5, 0.0, np.inf], [False, False, True]),
            ([-np.inf, 0.2, 0.0], [True, False, False]),
            ([np.nan, np.inf, 0.0], [True, True, False]),
        ]
        for cmd, expected_nf_mask in cases:
            clamped, requested, out_mask, invalid = HC.clamp_user_cmd(cmd)
            self.assertTrue(bool(invalid), repr(cmd))
            self.assertEqual(float(np.max(np.abs(clamped))), 0.0, repr(cmd))
            np.testing.assert_allclose(clamped, [0.0, 0.0, 0.0], atol=1e-12)
            self.assertTrue(bool(np.all(out_mask)))
            self.assertEqual([bool(x) for x in (~np.isfinite(requested)).tolist()], expected_nf_mask)
            for got, exp in zip(requested, cmd):
                if np.isfinite(exp):
                    self.assertTrue(np.isclose(got, exp, atol=1e-12))
                else:
                    self.assertFalse(np.isfinite(got))
        c = make_ctrl()
        c._infer_amp = lambda obs: (np.zeros(23), c.amp_default.copy())
        # Establish a nonzero forward command first.
        c.set_user_cmd([1.5, 0.0, 0.0])
        for _ in range(10):
            c.tick()
        self.assertAlmostEqual(float(c.log_ctrl["cmd"][-1][0]), 0.30, places=6)
        # Any single non-finite axis zeros the entire command immediately.
        c.set_user_cmd([1.5, np.nan, 0.0])
        np.testing.assert_allclose(c.user_cmd, [0.0, 0.0, 0.0], atol=1e-12)
        self.assertTrue(np.isnan(c.user_cmd_requested[1]))
        self.assertTrue(c.get_status()["cmd_invalid_applied"])
        self.assertEqual(c.get_status()["cmd_invalid_axis_mask"], [False, True, False])
        c.tick()
        idx = len(c.log_ctrl["cmd"]) - 1
        np.testing.assert_allclose(c.log_ctrl["cmd"][idx], [0.0, 0.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(c.log_ctrl["user_cmd"][idx], [0.0, 0.0, 0.0], atol=1e-12)
        self.assertTrue(np.isnan(c.log_ctrl["user_cmd_requested"][idx][1]))
        self.assertTrue(bool(c.log_ctrl["cmd_invalid_applied"][idx]))
        self.assertTrue(bool(c.log_ctrl["cmd_clamp_applied"][idx]))
        # ±Inf single-axis and multi-axis mixed inputs also zero entire command.
        for cmd in ([1.5, 0.0, np.inf], [-np.inf, 0.2, 0.0], [np.nan, np.inf, 0.0]):
            c.set_user_cmd(cmd)
            np.testing.assert_allclose(c.user_cmd, [0.0, 0.0, 0.0], atol=1e-12)
            c.tick()
            idx = len(c.log_ctrl["cmd"]) - 1
            np.testing.assert_allclose(c.log_ctrl["cmd"][idx], [0.0, 0.0, 0.0], atol=1e-12)
            self.assertTrue(bool(c.log_ctrl["cmd_invalid_applied"][idx]))
            self.assertTrue(bool(c.get_status()["cmd_invalid_applied"]))
        m = c.compute_metrics(driver_meta={"mode": "unit"})
        cc = m["command_clamp"]
        self.assertEqual(cc["invalid_input_set_calls"], 4)
        self.assertEqual(cc["invalid_input_axis_event_counts"], {"vx": 2, "vy": 2, "wz": 1})
        self.assertEqual(cc["ticks_with_invalid_request"], 4)
        self.assertTrue(cc["last_invalid_input"])
        self.assertEqual(cc["last_invalid_input_axis_mask"], [True, True, False])
        self.assertEqual(cc["last_clamped"], [0.0, 0.0, 0.0])
        self.assertEqual(cc["last_requested"][0], "NaN")
        self.assertEqual(cc["last_requested"][1], "Infinity")
        self.assertEqual(cc["last_requested"][2], 0.0)
        self.assertEqual(cc["last_requested_nonfinite_mask"], [True, True, False])
        # Valid command recovers after invalid input; zero command remains immediate.
        c.set_user_cmd([0.6, 0.0, 0.0])
        self.assertFalse(c.get_status()["cmd_invalid_applied"])
        c.tick()
        self.assertAlmostEqual(float(c.log_ctrl["cmd"][-1][0]), 0.03, places=6)
        c.set_user_cmd([0.0, 0.0, 0.0])
        c.tick()
        self.assertEqual(float(c.log_ctrl["cmd"][-1][0]), 0.0)
        self.assertFalse(c.hard_latched)
        self.assertEqual(len(c.soft_events), 0)
        self.assertEqual(len(c.hard_events), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
