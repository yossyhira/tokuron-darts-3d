"""Low-latency live preview for Logitech webcams on Windows.

The DirectShow device name is used to prefer the C615 when multiple cameras
exist. Press Q or Esc in the preview window to quit.
"""
from __future__ import annotations

import argparse
import gc
import os
import sys
import threading
import time

# Avoid a known slow/hanging MSMF hardware-transform initialization path.
os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")
import cv2


WINDOW_NAME = "Logitech Webcam - Low-latency Live Preview (Q/Esc to quit)"


def directshow_devices() -> list[str]:
    try:
        from pygrabber.dshow_graph import FilterGraph

        graph = FilterGraph()
        devices = list(graph.get_input_devices())
        del graph
        gc.collect()
        return devices
    except Exception as exc:  # pragma: no cover - hardware/runtime dependent
        print(f"Camera-name enumeration unavailable: {exc}", file=sys.stderr)
        return []


def choose_index(
    devices: list[str], requested: int | None, preferred: str = "C922"
) -> tuple[int, str]:
    if requested is not None:
        name = devices[requested] if requested < len(devices) else "unknown camera"
        return requested, name            
    preferred_text = preferred.casefold()
    for index, name in enumerate(devices):
        if preferred_text in name.casefold():
            return index, name
    for index, name in enumerate(devices):
        normalized = name.casefold()
        if "c615" in normalized or ("logi" in normalized and "webcam" in normalized):
            return index, name
    return 0, devices[0] if devices else "camera index 0"


def open_camera(
    index: int, width: int, height: int, fps: int = 60,
    *, autofocus: bool = True, focus: float | None = None,
) -> tuple[cv2.VideoCapture, str]:
    attempts = [
        (cv2.CAP_MSMF, "Media Foundation"),
        (cv2.CAP_DSHOW, "DirectShow"),
        (cv2.CAP_ANY, "automatic backend"),
    ]
    errors = []
    for backend, backend_name in attempts:
        camera = cv2.VideoCapture(index, backend)
        if not camera.isOpened():
            errors.append(backend_name)
            camera.release()
            continue
        # C922/C615 can deliver MJPG over USB much more smoothly than the
        # default uncompressed format at 1080p.
        camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        camera.set(cv2.CAP_PROP_FPS, fps)
        camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        camera.set(cv2.CAP_PROP_AUTOFOCUS, 1 if autofocus else 0)
        if focus is not None:
            camera.set(cv2.CAP_PROP_FOCUS, focus)
        return camera, backend_name
    raise RuntimeError(
        f"Could not open camera index {index}; attempted: {', '.join(errors)}"
    )


class LatestFrameStream:
    """Read continuously and expose only the newest frame to keep latency low."""

    def __init__(self, camera: cv2.VideoCapture):
        self.camera = camera
        self.lock = threading.Lock()
        self.frame = None
        self.sequence = 0
        self.error = None
        self.running = True
        self.thread = threading.Thread(target=self._reader, daemon=True)
        self.thread.start()

    def _reader(self):
        failures = 0
        while self.running:
            ok, frame = self.camera.read()
            if not ok:
                failures += 1
                if failures >= 60:
                    self.error = RuntimeError("Camera returned 60 empty frames")
                    self.running = False
                continue
            failures = 0
            with self.lock:
                self.frame = frame
                self.sequence += 1

    def latest(self):
        with self.lock:
            # The reader replaces the ndarray reference; it does not mutate a
            # previously published frame, so a second full-frame copy is not needed.
            return self.sequence, self.frame

    def close(self):
        self.running = False
        self.thread.join(timeout=1.0)
        self.camera.release()


def main() -> int:
    parser = argparse.ArgumentParser(description="Display a live C615 preview")
    parser.add_argument("--index", type=int, help="override DirectShow camera index")
    parser.add_argument("--device", default="C922", help="preferred camera name")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=int, default=60)
    args = parser.parse_args()

    devices = directshow_devices()
    print("DirectShow cameras:")
    for index, name in enumerate(devices):
        print(f"  [{index}] {name}")
    index, name = choose_index(devices, args.index, args.device)
    print(f"Selected [{index}] {name}")

    camera, backend_name = open_camera(index, args.width, args.height, args.fps)
    print(f"Capture backend: {backend_name}")
    stream = LatestFrameStream(camera)
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, 1280, 720)

    frames = 0
    fps = 0.0
    period_start = time.perf_counter()
    last_sequence = -1
    try:
        while True:
            if stream.error:
                raise stream.error
            sequence, frame = stream.latest()
            if frame is None or sequence == last_sequence:
                cv2.waitKey(1)
                continue
            last_sequence = sequence
            frames += 1
            elapsed = time.perf_counter() - period_start
            if elapsed >= 1.0:
                fps = frames / elapsed
                frames = 0
                period_start = time.perf_counter()

            height, width = frame.shape[:2]
            lines = [
                f"Device: {name}  (index {index}, {backend_name})",
                f"Capture: {width} x {height}   FPS: {fps:.1f}",
                "Q / Esc: close preview",
            ]
            for row, text in enumerate(lines):
                y = 38 + row * 38
                cv2.putText(frame, text, (22, y), cv2.FONT_HERSHEY_SIMPLEX,
                            0.85, (0, 0, 0), 5, cv2.LINE_AA)
                cv2.putText(frame, text, (22, y), cv2.FONT_HERSHEY_SIMPLEX,
                            0.85, (80, 255, 80), 2, cv2.LINE_AA)
            cv2.imshow(WINDOW_NAME, frame)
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
