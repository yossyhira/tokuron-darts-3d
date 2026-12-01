"""Capture one C922 frame and save original/undistorted verification images."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", type=int, default=1)
    parser.add_argument("--calibration", type=Path, default=Path("camera_calibration_C922.yaml"))
    parser.add_argument("--output-dir", type=Path, default=Path("undistortion_check_C922"))
    args = parser.parse_args()

    fs = cv2.FileStorage(str(args.calibration), cv2.FILE_STORAGE_READ)
    if not fs.isOpened():
        raise SystemExit(f"Cannot open {args.calibration}")
    camera_matrix = fs.getNode("camera_matrix").mat()
    distortion = fs.getNode("distortion_coefficients").mat()
    expected_size = (
        int(fs.getNode("image_width").real()),
        int(fs.getNode("image_height").real()),
    )
    fs.release()

    camera = cv2.VideoCapture(args.index, cv2.CAP_DSHOW)
    if not camera.isOpened():
        raise SystemExit(f"Cannot open C922 at camera index {args.index}")
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, expected_size[0])
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, expected_size[1])
    camera.set(cv2.CAP_PROP_FPS, 60)
    camera.set(cv2.CAP_PROP_ZOOM, 100)
    camera.set(cv2.CAP_PROP_AUTOFOCUS, 1)
    frame = None
    try:
        for _ in range(30):
            ok, candidate = camera.read()
            if ok:
                frame = candidate
    finally:
        camera.release()
    if frame is None:
        raise SystemExit("C922 did not return a frame")
    actual_size = (frame.shape[1], frame.shape[0])
    if actual_size != expected_size:
        raise SystemExit(f"Frame is {actual_size}, calibration expects {expected_size}")

    corrected = cv2.undistort(frame, camera_matrix, distortion)
    comparison = cv2.hconcat([frame, corrected])
    cv2.putText(comparison, "ORIGINAL", (20, 45), cv2.FONT_HERSHEY_SIMPLEX,
                1.1, (0, 255, 0), 3, cv2.LINE_AA)
    cv2.putText(comparison, "UNDISTORTED", (expected_size[0] + 20, 45),
                cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 0), 3, cv2.LINE_AA)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    original_path = args.output_dir / "original.png"
    corrected_path = args.output_dir / "undistorted.png"
    comparison_path = args.output_dir / "comparison.png"
    cv2.imwrite(str(original_path), frame)
    cv2.imwrite(str(corrected_path), corrected)
    cv2.imwrite(str(comparison_path), comparison)
    print(f"size={actual_size[0]}x{actual_size[1]}")
    print(f"original={original_path.resolve()}")
    print(f"undistorted={corrected_path.resolve()}")
    print(f"comparison={comparison_path.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
