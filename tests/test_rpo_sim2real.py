import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from partymimic.dr import XiLayout
from partymimic.env import TrackingSim, make_sim
from partymimic.kinematics import Kinematics
from partymimic.mdp import MDP, RewardCfg
from partymimic.mirror import Mirror
from partymimic.motion import MotionLib
from partymimic.rpo.rpo_constants import SPEC


class RpoSim2RealTest(unittest.TestCase):
    def test_profile_covers_hardware_variation_and_pushes(self):
        dr = SPEC.dr
        for name in ("com_mass_range", "link_mass_range", "armature_range",
                     "damping_range", "solref_geoms", "push_interval_s"):
            self.assertIsNotNone(getattr(dr, name), name)
        self.assertTrue(dr.static)
        self.assertEqual(dr.pd_gain_scale[0][0], (0, 1, 2, 3, 4))
        self.assertGreater(dr.push_velocity[0], 0)

    def test_mirror_swaps_link_mass_and_flips_torso_yaw(self):
        spec = replace(SPEC, dr=replace(SPEC.dr, com_mass_range=(.9, 1.1), link_mass_range=(.9, 1.1)))
        layout = XiLayout(spec, "cpu")
        mirror = Mirror(spec, layout, "cpu")
        xi = torch.arange(layout.dim, dtype=torch.float32).unsqueeze(0)
        mirrored = mirror.xi(xi)
        a, b = [layout.link_bodies.index(f"{s}_knee_link") for s in ("left", "right")]
        mass = layout.slices["link_mass"].start
        self.assertEqual(mirrored[0, mass + a].item(), xi[0, mass + b].item())
        self.assertEqual(mirrored[0, mass + b].item(), xi[0, mass + a].item())
        torch.testing.assert_close(mirrored[:, layout.slices["com_mass"]], xi[:, layout.slices["com_mass"]])
        torch.testing.assert_close(mirror.xi(mirrored), xi)
        torso = spec.joint_names.index("torso_joint")
        self.assertEqual(mirror.joints(torch.ones(1, spec.num_joints))[0, torso].item(), -1)

    def test_push_cuts_replay_and_episode_reset_preserves_static_dr(self):
        torch.manual_seed(7)
        kin = Kinematics(SPEC, "cpu")
        default_q = torch.tensor(SPEC.default_joint_pos_list())
        with TemporaryDirectory() as directory:
            path = Path(directory) / "standing.npz"
            np.savez(
                path,
                fps=[50],
                body_pos_w=np.tile([0.0, 0.0, 0.75], (12, 1, 1)),
                body_quat_w=np.tile([1.0, 0.0, 0.0, 0.0], (12, 1, 1)),
                joint_pos=np.tile(default_q.numpy(), (12, 1)),
            )
            motion = MotionLib([str(path)], kin, "cpu", SPEC.load_motion)
        layout = XiLayout(SPEC, "cpu")
        mdp = MDP(kin, motion, default_q, layout.dim, SPEC.sensing, RewardCfg(w_wrist=0, w_wrist_ori=0))
        env = TrackingSim(make_sim(SPEC), 4, SPEC, motion, mdp, "cpu", max_episode_steps=3, reset_noise=False)
        self.assertFalse(env.supports_collection_graph)
        env.reset(torch.arange(4), torch.zeros(4, dtype=torch.long))
        xi = env.xi.clone()
        self.assertTrue(torch.isfinite(xi).all())
        for key in ("com_mass", "link_mass", "kp", "kd", "armature", "damping"):
            self.assertTrue((layout.get(xi, key) != 1.0).all(), key)
        env.push_timer[:] = 100.0
        env.push_timer[0] = 0.0
        action = torch.zeros(4, SPEC.num_joints)
        out = env.step(action)
        self.assertEqual(out["cut"].tolist(), [True, False, False, False])
        self.assertFalse(out["done"].any())
        env.step(action)
        self.assertTrue(env.step(action)["done"].all())
        self.assertFalse(env.ep_step.any())
        for key in layout.slices.keys() - {"joint_offset"}:
            torch.testing.assert_close(layout.get(env.xi, key), layout.get(xi, key))


if __name__ == "__main__":
    unittest.main()
