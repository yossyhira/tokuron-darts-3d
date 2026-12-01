"""Interactive ChArUco calibration-image capture for Logitech webcams.

Controls:
  Space or C: save the current frame as a lossless PNG
  Q or Esc: quit
"""
from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import time

import cv2

from camera_preview import (
    LatestFrameStream,
    choose_index,
    directshow_devices,
    open_camera,
)


WINDOW_NAME = "C922 ChArUco Calibration Capture - SPACE/C: save, Q/Esc: quit"


def draw_text(frame, text, row, color=(80, 255, 80)):
    y = 38 + row * 38
    cv2.putText(frame, text, (22, y), cv2.FONT_HERSHEY_SIMPLEX,
                0.82, (0, 0, 0), 5, cv2.LINE_AA)
    cv2.putText(frame, text, (22, y), cv2.FONT_HERSHEY_SIMPLEX,
                0.82, color, 2, cv2.LINE_AA)


def main() -> int:
    parser = argparse.ArgumentParser(description="Capture C922 ChArUco images")
    parser.add_argument("--index", type=int, help="override camera index")
    parser.add_argument("--device", default="C922", help="preferred camera name")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=int, default=60)
    parser.add_argument("--focus", type=float, default=0.0,
                        help="manual focus value; 0 is the infinity end")
    parser.add_argument("--output", type=Path, default=Path("calibration_images"))
    args = parser.parse_args()

    devices = directshow_devices()
    index, name = choose_index(devices, args.index, args.device)
    print(f"Selected [{index}] {name}", flush=True)
    camera, backend = open_camera(
        index, args.width, args.height, args.fps,
        autofocus=False, focus=args.focus,
    )
    camera.set(cv2.CAP_PROP_ZOOM, 100)
    print(f"Capture backend: {backend}", flush=True)
    print(
        f"Lens controls: autofocus={camera.get(cv2.CAP_PROP_AUTOFOCUS):.1f}, "
        f"focus={camera.get(cv2.CAP_PROP_FOCUS):.1f}, "
        f"zoom={camera.get(cv2.CAP_PROP_ZOOM):.1f}",
        flush=True,
    )
    stream = LatestFrameStream(camera)

    args.output.mkdir(parents=True, exist_ok=True)
    existing = sorted(args.output.glob("charuco_*.png"))
    saved_count = len(existing)
    flash_until = 0.0
    flash_message = ""

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, 1280, 720)
    last_sequence = -1
    shown_frames = 0
    displayed_fps = 0.0
    fps_started = time.perf_counter()
    try:
        while True:
            if stream.error:
                raise stream.error
            sequence, raw_frame = stream.latest()
            if raw_frame is None or sequence == last_sequence:
                cv2.waitKey(1)
                continue
            last_sequence = sequence
            shown_frames += 1
            fps_elapsed = time.perf_counter() - fps_started
            if fps_elapsed >= 1.0:
                displayed_fps = shown_frames / fps_elapsed
                shown_frames = 0
                fps_started = time.perf_counter()
            display = raw_frame.copy()
            height, width = raw_frame.shape[:2]
            draw_text(display, f"Device: {name}  ({backend}, index {index})", 0)
            draw_text(display, f"Capture: {width} x {height}   Display FPS: {displayed_fps:.1f}", 1)
            draw_text(display, f"Saved: {saved_count}   SPACE/C: save   Q/Esc: quit", 2)
            draw_text(display, f"Manual focus: {args.focus:.0f} (autofocus OFF)", 3)
            draw_text(display, "Keep the entire ChArUco board visible and sharp", 4)
            if time.perf_counter() < flash_until:
                draw_text(display, flash_message, 5, (0, 255, 255))
            cv2.imshow(WINDOW_NAME, display)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            if key in (ord("c"), ord("C"), 32):
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                path = args.output / f"charuco_{timestamp}.png"
                if not cv2.imwrite(str(path), raw_frame):
                    raise RuntimeError(f"Failed to save {path}")
                saved_count += 1
                flash_message = f"SAVED: {path.name}"
                flash_until = time.perf_counter() + 1.0
                print(f"Saved {path} ({width} x {height})", flush=True)
            if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        stream.close()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
