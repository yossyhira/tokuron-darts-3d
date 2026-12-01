import tempfile
import unittest
from pathlib import Path

import numpy as np

from ros_style_charuco_calibrator import (
    commit_calibration,
    coverage_parameters,
    coverage_progress,
    good_enough,
    help_instruction,
    is_novel_sample,
    mean_shared_motion,
    validate_calibration_yaml,
    write_calibration_yaml,
)


class CoverageTests(unittest.TestCase):
    def rectangle(self, x1, y1, x2, y2):
        return np.array([[[x1, y1]], [[x2, y1]], [[x2, y2]], [[x1, y2]]], np.float32)

    def test_position_size_and_skew_are_finite(self):
        params = coverage_parameters(self.rectangle(100, 80, 500, 480), 1280, 720)
        self.assertTrue(np.all(np.isfinite(params)))
        self.assertGreater(params[2], 0)
        self.assertAlmostEqual(params[3], 0.0, places=6)

    def test_novelty_matches_ros_l1_threshold(self):
        first = np.array([0.1, 0.1, 0.2, 0.0])
        self.assertFalse(is_novel_sample(first + np.array([0.05, 0.05, 0, 0]), [first]))
        self.assertTrue(is_novel_sample(first + np.array([0.11, 0.11, 0, 0]), [first]))

    def test_progress_and_good_enough(self):
        samples = [
            np.array([0.05, 0.05, 0.10, 0.00]),
            np.array([0.80, 0.80, 0.45, 0.55]),
        ]
        _, _, progress = coverage_progress(samples)
        np.testing.assert_allclose(progress, np.ones(4))
        self.assertTrue(good_enough(samples))
        self.assertTrue(good_enough([np.zeros(4) for _ in range(40)]))

    def test_help_returns_exactly_one_instruction(self):
        self.assertEqual(help_instruction([]), "Move board RIGHT")
        samples = [np.array([0.0, 0.0, 0.1, 0.0]), np.array([0.8, 0.8, 0.1, 0.6])]
        self.assertIn("CLOSER", help_instruction(samples))

    def test_shared_motion(self):
        ids = np.array([[1], [2]], np.int32)
        a = np.array([[[10.0, 10.0]], [[20.0, 20.0]]], np.float32)
        b = a + 1.0
        self.assertAlmostEqual(mean_shared_motion(b, ids, a, ids), np.sqrt(2), places=6)


class CommitTests(unittest.TestCase):
    def calibration(self, path: Path, fx: float):
        k = np.array([[fx, 0, 640], [0, fx, 360], [0, 0, 1]], np.float64)
        d = np.zeros(5)
        r = np.eye(3)
        p = np.column_stack((k, np.zeros(3)))
        write_calibration_yaml(path, 1280, 720, k, d, r, p, 0.2, 20, 0.0)

    def test_validate_and_commit_with_backup(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            active = root / "active.yaml"
            candidate = root / "candidate.yaml"
            self.calibration(active, 900)
            self.calibration(candidate, 950)
            validate_calibration_yaml(candidate, (1280, 720))
            backup = commit_calibration(candidate, active, (1280, 720))
            self.assertIsNotNone(backup)
            self.assertTrue(backup.exists())
            validate_calibration_yaml(active, (1280, 720))

    def test_bad_candidate_does_not_replace_active(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            active = root / "active.yaml"
            candidate = root / "bad.yaml"
            self.calibration(active, 900)
            candidate.write_text("bad", encoding="utf-8")
            before = active.read_bytes()
            with self.assertRaises(ValueError):
                commit_calibration(candidate, active, (1280, 720))
            self.assertEqual(active.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
