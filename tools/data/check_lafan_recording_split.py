"""Reject train/held-out motion directories that share a LaFAN1 recording."""

import argparse
import re
import sys
from collections import defaultdict
from pathlib import Path


# See the Ubisoft LaFAN1 c3d/c3d_readme.txt for the two BVH naming exceptions.
RECORDING_ALIASES = {
    "walk4_subject1": "fallAndGetUp2",
    "push1_subject2": "fallAndGetUp3",
}
NATIVE_RPO_CLIPS = {
    "getup_supin2prone_mjlab",
    "run_change_direction_1x_clean_mjlab",
    "walk_turn_left_90_mjlab",
    "yundong0_mjlab",
    "yundong1_mjlab",
}


def recording_id(stem: str) -> str:
    if stem in NATIVE_RPO_CLIPS:
        return f"rpo/{stem}"
    match = re.fullmatch(r"([A-Za-z][A-Za-z0-9]*)_subject[1-5]", stem)
    if match is None:
        raise ValueError(f"recording provenance is missing for {stem}")
    return f"lafan1/{RECORDING_ALIASES.get(stem, match[1])}"


def recordings(directory: Path) -> dict[str, list[str]]:
    clips = sorted(directory.glob("*.npz"))
    if not clips:
        raise ValueError(f"no NPZ clips in {directory}")
    groups = defaultdict(list)
    for clip in clips:
        if not clip.is_file():
            raise ValueError(f"cannot read clip {clip}")
        groups[recording_id(clip.stem)].append(clip.stem)
    return dict(groups)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path)
    parser.add_argument("heldout", type=Path)
    args = parser.parse_args()
    try:
        train = recordings(args.train)
        heldout = recordings(args.heldout)
    except ValueError as exc:
        parser.error(str(exc))
    overlap = train.keys() & heldout.keys()
    if overlap:
        for group in sorted(overlap):
            print(f"{group}: train={', '.join(train[group])}; heldout={', '.join(heldout[group])}", file=sys.stderr)
        return 1

    print(f"Train: {sum(map(len, train.values()))} clips in {len(train)} recordings")
    print(f"Held-out: {sum(map(len, heldout.values()))} clips in {len(heldout)} recordings")
    print("Recording overlap: 0")
    return 0


if __name__ == "__main__":
    sys.exit(main())
