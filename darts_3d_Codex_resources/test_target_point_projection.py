import unittest

import numpy as np

from target_pose_preview import (
    parse_camera_relative_point,
    point_is_in_frame,
    project_camera_relative_point,
)


class TargetPointProjectionTests(unittest.TestCase):
    def setUp(self):
        self.camera_matrix = np.array([
            [1000.0, 0.0, 640.0],
            [0.0, 1000.0, 360.0],
            [0.0, 0.0, 1.0],
        ])
        self.distortion = np.zeros((1, 5))

    def test_optical_axis_projects_to_principal_point(self):
        pixel = project_camera_relative_point(
            (2500.0, 0.0, 0.0), self.camera_matrix, self.distortion
        )
        np.testing.assert_allclose(pixel, (640.0, 360.0), atol=1e-9)

    def test_positive_y_moves_right_and_positive_z_moves_up(self):
        right = project_camera_relative_point(
            (1000.0, 100.0, 0.0), self.camera_matrix, self.distortion
        )
        up = project_camera_relative_point(
            (1000.0, 0.0, 100.0), self.camera_matrix, self.distortion
        )
        self.assertGreater(right[0], 640.0)
        self.assertLess(up[1], 360.0)

    def test_parser_accepts_spaces_and_commas(self):
        self.assertEqual(parse_camera_relative_point("2500, 0, 455"), (2500.0, 0.0, 455.0))

    def test_parser_rejects_invalid_or_behind_camera_points(self):
        for text in ("1 2", "abc 0 0", "nan 0 0", "0 0 0", "-1 0 0"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_camera_relative_point(text)

    def test_frame_bounds(self):
        self.assertTrue(point_is_in_frame((0.0, 0.0), 1280, 720))
        self.assertFalse(point_is_in_frame((1280.0, 360.0), 1280, 720))
        self.assertFalse(point_is_in_frame((640.0, -1.0), 1280, 720))


if __name__ == "__main__":
    unittest.main()
