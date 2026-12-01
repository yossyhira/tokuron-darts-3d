"""Regression tests for target-marker separation and printable PDF IDs."""
import unittest
from pathlib import Path

import cv2
import pymupdf
import numpy as np

from target_marker_detection import (
    DuplicateMarkerError,
    load_target_marker_ids,
    select_target_detections,
)


ROOT = Path(__file__).parent


class TargetMarkerTests(unittest.TestCase):
    def test_configuration_is_target_only(self):
        allowed, config = load_target_marker_ids(ROOT / "geometry_config.yaml")
        self.assertEqual(allowed, (40, 41, 42, 43))
        self.assertEqual(set(map(int, config["markers"])), set(allowed))
        self.assertTrue(set(allowed).isdisjoint(range(35)))

    def test_duplicate_target_id_stops_measurement(self):
        corners = [np.zeros((1, 4, 2), np.float32)] * 2
        ids = np.array([[40], [40]], np.int32)
        with self.assertRaisesRegex(DuplicateMarkerError, "Measurement stopped"):
            select_target_detections(corners, ids, (40, 41, 42, 43))

    def test_target_pdf_contains_exact_ids(self):
        document = pymupdf.open(ROOT / "aruco_4markers_A4_150mm.pdf")
        self.assertEqual(document.page_count, 4)
        detected_by_page = []
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        detector = cv2.aruco.ArucoDetector(dictionary)
        for page in document:
            pixmap = page.get_pixmap(
                matrix=pymupdf.Matrix(2, 2), colorspace=pymupdf.csGRAY
            )
            image = np.frombuffer(pixmap.samples, np.uint8).reshape(pixmap.height, pixmap.width)
            _, ids, _ = detector.detectMarkers(image)
            self.assertIsNotNone(ids)
            page_ids = [int(value) for value in ids.reshape(-1)]
            self.assertEqual(len(page_ids), 1)
            detected_by_page.append(page_ids[0])
        self.assertEqual(detected_by_page, [40, 41, 42, 43])
        self.assertTrue(set(detected_by_page).isdisjoint({0, 1, 2, 3}))

    def test_charuco_pdf_remains_calibration_only(self):
        document = pymupdf.open(ROOT / "charuco_calibration_A4_7x10_24mm.pdf")
        self.assertEqual(document.page_count, 1)
        page = document[0]
        pixmap = page.get_pixmap(
            matrix=pymupdf.Matrix(3, 3), colorspace=pymupdf.csGRAY
        )
        image = np.frombuffer(pixmap.samples, np.uint8).reshape(
            pixmap.height, pixmap.width
        )
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        detector = cv2.aruco.ArucoDetector(dictionary)
        _, ids, _ = detector.detectMarkers(image)
        self.assertIsNotNone(ids)
        detected = {int(value) for value in ids.reshape(-1)}
        self.assertEqual(detected, set(range(35)))
        self.assertTrue(detected.isdisjoint({40, 41, 42, 43}))


if __name__ == "__main__":
    unittest.main()
