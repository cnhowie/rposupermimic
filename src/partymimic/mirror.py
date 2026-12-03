"""Left-right (sagittal-plane) mirror of states, actions and sim context, for world-model data augmentation.

The mirror is the reflection M = diag(1, -1, 1) of the world y axis: positions and linear velocities
map to M x, rotations to M R M, angular velocities (pseudo-vectors) to -M w, and joints to their
left/right partner, with the sign flipped for roll and yaw joints (and the waist's roll and yaw).
"""

from __future__ import annotations

import torch

from . import terrain
from .dr import XiLayout
from .robot import RobotSpec

_FLIP_TYPES = ("roll", "yaw")
_PER_JOINT = ("kp", "kd", "armature", "damping")  # per-joint scales: the partner's value, no sign


def _partner(name: str) -> str:
    return name.replace("left_", "@").replace("right_", "left_").replace("@", "right_")


class Mirror:
    def __init__(self, robot: RobotSpec, layout: XiLayout, device: str):
        names = list(robot.joint_names)
        perm, sign = [], []
        for n in names:
            perm.append(names.index(_partner(n)))
            sign.append(-1.0 if any(f"_{t}_" in n for t in _FLIP_TYPES) else 1.0)
        self.perm = torch.tensor(perm, device=device)
        self.sign = torch.tensor(robot.mirror_sign or sign, device=device)
        self.M = torch.diag(torch.tensor([1.0, -1.0, 1.0], device=device))
        self.xi_slices = layout.slices
        self.link_perm = torch.tensor(
            [layout.link_bodies.index(_partner(n)) for n in layout.link_bodies], device=device, dtype=torch.long,
        )
        unknown = set(self.xi_slices) - {
            "friction", "joint_offset", "com", "com_mass", "link_mass", "payload", "terrain", "solref", *_PER_JOINT,
        }
        assert not unknown, f"mirror of sim-context entries {unknown} not defined"

    def joints(self, x: torch.Tensor) -> torch.Tensor:
        return x[..., self.perm] * self.sign

    def state(self, S):
        p, R, v, w, q, qd = S
        M = self.M
        return (p @ M, M @ R @ M, v @ M, -(w @ M), self.joints(q), self.joints(qd))

    def xi(self, xi: torch.Tensor) -> torch.Tensor:
        out = xi.clone()
        sl = self.xi_slices["joint_offset"]
        out[..., sl] = self.joints(xi[..., sl])
        c = self.xi_slices["com"]
        out[..., c.start + 1] = -xi[..., c.start + 1]  # lateral COM offset
        for n in _PER_JOINT:
            if n in self.xi_slices:
                out[..., self.xi_slices[n]] = xi[..., self.xi_slices[n]][..., self.perm]
        if "link_mass" in self.xi_slices:
            sl = self.xi_slices["link_mass"]
            out[..., sl] = xi[..., sl][..., self.link_perm]
        if "payload" in self.xi_slices:  # left / right wrist
            out[..., self.xi_slices["payload"]] = xi[..., self.xi_slices["payload"]].flip(-1)
        if "terrain" in self.xi_slices:
            out[..., self.xi_slices["terrain"]] = terrain.mirror(xi[..., self.xi_slices["terrain"]])
        return out
