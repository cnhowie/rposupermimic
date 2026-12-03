import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory


CHECK = Path(__file__).resolve().parents[1] / "tools/data/check_lafan_recording_split.py"


class LafanRecordingSplitTest(unittest.TestCase):
    def run_check(self, train, heldout):
        with TemporaryDirectory() as root:
            train_dir = Path(root) / "train"
            heldout_dir = Path(root) / "heldout"
            for folder, clips in ((train_dir, train), (heldout_dir, heldout)):
                folder.mkdir()
                for clip in clips:
                    (folder / f"{clip}.npz").touch()
            return subprocess.run(
                [sys.executable, str(CHECK), str(train_dir), str(heldout_dir)],
                capture_output=True,
                text=True,
            )

    def test_different_subjects_from_same_recording_are_rejected(self):
        result = self.run_check(["walk1_subject1"], ["walk1_subject5"])
        self.assertEqual(result.returncode, 1)
        self.assertIn("walk1_subject1", result.stderr)
        self.assertIn("walk1_subject5", result.stderr)

    def test_c3d_aliases_are_rejected(self):
        result = self.run_check(
            ["fallAndGetUp2_subject2", "fallAndGetUp3_subject1"],
            ["walk4_subject1", "push1_subject2"],
        )
        self.assertEqual(result.returncode, 1)
        self.assertIn("walk4_subject1", result.stderr)
        self.assertIn("push1_subject2", result.stderr)

    def test_disjoint_recordings_pass(self):
        result = self.run_check(
            ["walk1_subject1", "walk1_subject5", "fallAndGetUp2_subject2", "walk4_subject1", "yundong1_mjlab"],
            ["walk2_subject1", "walk2_subject4", "fallAndGetUp3_subject1"],
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_unknown_derivative_name_requires_provenance(self):
        result = self.run_check(["walk2_subject1_window000"], ["walk2_subject4"])
        self.assertEqual(result.returncode, 2)
        self.assertIn("walk2_subject1_window000", result.stderr)
