"""Low-latency C922 preview with saved lens-distortion correction applied."""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import cv2

from camera_preview import LatestFrameStream


WINDOW_NAME = "C922 Undistorted Preview - Q/Esc: quit"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", type=int, default=1)
    parser.add_argument("--calibration", type=Path, default=Path("camera_calibration_C922.yaml"))
    args = parser.parse_args()

    fs = cv2.FileStorage(str(args.calibration), cv2.FILE_STORAGE_READ)
    if not fs.isOpened():
        raise SystemExit(f"Cannot open {args.calibration}")
    matrix = fs.getNode("camera_matrix").mat()
    distortion = fs.getNode("distortion_coefficients").mat()
    width = int(fs.getNode("image_width").real())
    height = int(fs.getNode("image_height").real())
    fs.release()

    camera = cv2.VideoCapture(args.index, cv2.CAP_DSHOW)
    if not camera.isOpened():
        raise SystemExit(f"Cannot open C922 at camera index {args.index}")
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    camera.set(cv2.CAP_PROP_FPS, 60)
    camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    camera.set(cv2.CAP_PROP_ZOOM, 100)
    camera.set(cv2.CAP_PROP_AUTOFOCUS, 1)

    map_x, map_y = cv2.initUndistortRectifyMap(
        matrix, distortion, None, matrix, (width, height), cv2.CV_16SC2
    )
    stream = LatestFrameStream(camera)
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, width, height)
    last_sequence = -1
    frames = 0
    shown_fps = 0.0
    started = time.perf_counter()
    try:
        while True:
            if stream.error:
                raise stream.error
            sequence, frame = stream.latest()
            if frame is None or sequence == last_sequence:
                cv2.waitKey(1)
                continue
            last_sequence = sequence
            corrected = cv2.remap(frame, map_x, map_y, cv2.INTER_LINEAR)
            frames += 1
            elapsed = time.perf_counter() - started
            if elapsed >= 1.0:
                shown_fps = frames / elapsed
                frames = 0
                started = time.perf_counter()
            cv2.putText(corrected, f"UNDISTORTED  {width}x{height}  {shown_fps:.1f} FPS",
                        (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.85,
                        (0, 0, 0), 5, cv2.LINE_AA)
            cv2.putText(corrected, f"UNDISTORTED  {width}x{height}  {shown_fps:.1f} FPS",
                        (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.85,
                        (80, 255, 80), 2, cv2.LINE_AA)
            cv2.imshow(WINDOW_NAME, corrected)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        stream.close()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
