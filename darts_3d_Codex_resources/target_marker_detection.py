"""Target-only ArUco detection and validation.

ChArUco calibration is intentionally handled elsewhere.  This module only
accepts target IDs declared in geometry_config.yaml for PnP correspondences.
"""
from collections import Counter
from pathlib import Path

import cv2
import yaml


class DuplicateMarkerError(RuntimeError):
    """Raised when the same target marker ID occurs more than once."""


def load_target_marker_ids(config_path="geometry_config.yaml"):
    config = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    allowed = tuple(int(value) for value in config["target_marker_ids"])
    configured = tuple(int(value) for value in config["markers"])
    if len(allowed) != len(set(allowed)):
        raise ValueError("target_marker_ids contains duplicate IDs")
    if set(allowed) != set(configured):
        raise ValueError("target_marker_ids and markers keys do not match")
    if set(allowed) & set(range(4)):
        raise ValueError("IDs 0-3 are reserved for ChArUco calibration")
    return allowed, config


def select_target_detections(corners, ids, allowed_ids):
    """Return configured target detections; stop on duplicate target IDs."""
    if ids is None:
        return {}
    flat_ids = [int(value) for value in ids.reshape(-1)]
    allowed = set(allowed_ids)
    duplicates = sorted(
        marker_id for marker_id, count in Counter(flat_ids).items()
        if count > 1
    )
    if duplicates:
        raise DuplicateMarkerError(
            "Measurement stopped: duplicate ArUco marker ID(s): "
            + ", ".join(map(str, duplicates))
        )
    return {
        marker_id: corner
        for marker_id, corner in zip(flat_ids, corners)
        if marker_id in allowed
    }


def detect_target_markers(image, config_path="geometry_config.yaml"):
    allowed_ids, config = load_target_marker_ids(config_path)
    dictionary_id = getattr(cv2.aruco, config["marker_dictionary"])
    dictionary = cv2.aruco.getPredefinedDictionary(dictionary_id)
    parameters = cv2.aruco.DetectorParameters()
    # Refine each detected corner at sub-pixel precision. This reduces pose
    # jitter and makes small marker/board tilts less sensitive to pixel rounding.
    parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    parameters.cornerRefinementWinSize = 5
    parameters.cornerRefinementMaxIterations = 30
    parameters.cornerRefinementMinAccuracy = 0.01
    detector = cv2.aruco.ArucoDetector(dictionary, parameters)
    corners, ids, rejected = detector.detectMarkers(image)
    selected = select_target_detections(corners, ids, allowed_ids)
    return selected, rejected
