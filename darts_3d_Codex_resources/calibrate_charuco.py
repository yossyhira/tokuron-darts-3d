"""Calibrate a camera from this project's printed ChArUco board images."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", type=Path, default=Path("calibration_images_C922"))
    parser.add_argument("--output", type=Path, default=Path("camera_calibration_C922.yaml"))
    parser.add_argument("--min-corners", type=int, default=6)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    board = cv2.aruco.CharucoBoard((7, 10), 0.024, 0.017, dictionary)
    detector = cv2.aruco.CharucoDetector(board)

    paths = sorted(args.images.glob("*.png"))
    if not paths:
        raise SystemExit(f"No PNG images found in {args.images}")

    all_corners: list[np.ndarray] = []
    all_ids: list[np.ndarray] = []
    used: list[tuple[Path, int]] = []
    rejected: list[tuple[Path, int]] = []
    image_size: tuple[int, int] | None = None

    for path in paths:
        image = cv2.imread(str(path))
        if image is None:
            rejected.append((path, 0))
            continue
        size = (image.shape[1], image.shape[0])
        if image_size is None:
            image_size = size
        elif size != image_size:
            raise SystemExit(f"Mixed image sizes: {path} is {size}, expected {image_size}")

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        corners, ids, _, _ = detector.detectBoard(gray)
        count = 0 if ids is None else len(ids)
        if count < args.min_corners:
            rejected.append((path, count))
            continue
        all_corners.append(corners)
        all_ids.append(ids)
        used.append((path, count))

    if image_size is None or len(used) < 10:
        raise SystemExit(f"Only {len(used)} usable images; at least 10 are required")

    flags = 0
    result = cv2.aruco.calibrateCameraCharucoExtended(
        all_corners,
        all_ids,
        board,
        image_size,
        None,
        None,
        flags=flags,
    )
    rms, camera_matrix, dist_coeffs, rvecs, tvecs, _, _, per_view = result

    fs = cv2.FileStorage(str(args.output), cv2.FILE_STORAGE_WRITE)
    fs.write("camera_model", "C922 Pro Stream Webcam")
    fs.write("image_width", image_size[0])
    fs.write("image_height", image_size[1])
    fs.write("dictionary", "DICT_4X4_50")
    fs.write("squares_x", 7)
    fs.write("squares_y", 10)
    fs.write("square_length_m", 0.024)
    fs.write("marker_length_m", 0.017)
    fs.write("used_image_count", len(used))
    fs.write("rms_reprojection_error_px", float(rms))
    fs.write("camera_matrix", camera_matrix)
    fs.write("distortion_coefficients", dist_coeffs)
    fs.write("per_view_errors_px", per_view)
    fs.release()

    print(f"total_images={len(paths)}")
    print(f"used_images={len(used)}")
    print(f"rejected_images={len(rejected)}")
    for path, count in rejected:
        print(f"rejected={path.name} charuco_corners={count}")
    print(f"image_size={image_size[0]}x{image_size[1]}")
    print(f"rms_reprojection_error_px={rms:.6f}")
    print("camera_matrix=")
    print(camera_matrix)
    print("distortion_coefficients=")
    print(dist_coeffs)
    print(f"max_per_view_error_px={float(np.max(per_view)):.6f}")
    print(f"output={args.output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
