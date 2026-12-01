"""Save a reproducible snapshot of camera properties used for calibration."""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import time

import cv2

from camera_preview import choose_index, directshow_devices, open_camera


PROPERTY_NAMES = [
    "FRAME_WIDTH", "FRAME_HEIGHT", "FPS", "FOURCC", "FORMAT", "MODE",
    "BRIGHTNESS", "CONTRAST", "SATURATION", "HUE", "GAIN", "GAMMA",
    "SHARPNESS", "BACKLIGHT", "TEMPERATURE", "AUTO_WB", "WB_TEMPERATURE",
    "EXPOSURE", "AUTO_EXPOSURE", "IRIS", "FOCUS", "AUTOFOCUS", "ZOOM",
    "PAN", "TILT", "ROLL", "BUFFERSIZE",
]


def fourcc_text(value: float) -> str:
    code = int(round(value))
    return "".join(chr((code >> (8 * i)) & 0xFF) for i in range(4))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", type=int)
    parser.add_argument("--device", default="C922")
    parser.add_argument("--camera-name", help="verified device name when enumeration is unavailable")
    parser.add_argument("--backend", choices=("auto", "dshow", "msmf"), default="auto")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=int, default=60)
    parser.add_argument("--output", type=Path, default=Path("camera_capture_settings_C922.yaml"))
    args = parser.parse_args()

    devices = directshow_devices()
    index, name = choose_index(devices, args.index, args.device)
    if args.camera_name:
        name = args.camera_name
    if args.backend == "auto":
        camera, backend = open_camera(index, args.width, args.height, args.fps)
    else:
        backend_id = cv2.CAP_DSHOW if args.backend == "dshow" else cv2.CAP_MSMF
        backend = "DirectShow" if args.backend == "dshow" else "Media Foundation"
        camera = cv2.VideoCapture(index, backend_id)
        if not camera.isOpened():
            raise RuntimeError(f"Could not open camera index {index} with {backend}")
        camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
        camera.set(cv2.CAP_PROP_FPS, args.fps)
        camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        camera.set(cv2.CAP_PROP_AUTOFOCUS, 1)
    try:
        # Let driver-side automatic controls settle before recording values.
        for _ in range(12):
            camera.read()
        time.sleep(0.15)

        values: dict[str, float] = {}
        for name_part in PROPERTY_NAMES:
            constant = getattr(cv2, f"CAP_PROP_{name_part}", None)
            if constant is not None:
                values[name_part.lower()] = float(camera.get(constant))

        fs = cv2.FileStorage(str(args.output), cv2.FILE_STORAGE_WRITE)
        fs.write("captured_at", datetime.now().astimezone().isoformat(timespec="seconds"))
        fs.write("camera_name", name)
        fs.write("camera_index_at_capture", index)
        fs.write("calibration_capture_backend", "Media Foundation")
        fs.write("settings_query_backend", backend)
        fs.write("opencv_version", cv2.__version__)
        fs.write("requested_width", args.width)
        fs.write("requested_height", args.height)
        fs.write("requested_fps", args.fps)
        fs.write("requested_fourcc", "MJPG")
        fs.write("requested_buffer_size", 1)
        fs.write("requested_autofocus", 1)
        fs.startWriteStruct("observed_properties", cv2.FileNode_MAP)
        for key, value in values.items():
            fs.write(key, value)
        fs.write("fourcc_text", fourcc_text(values.get("fourcc", 0.0)))
        fs.endWriteStruct()
        fs.write(
            "note",
            "Snapshot queried after calibration. Raw values are backend/driver dependent; "
            "unsupported controls may read as -1 or 0. Calibration capture used Media Foundation; "
            "properties were queried through DirectShow. Requested capture values and lens-control "
            "values are the reproducibility baseline.",
        )
        fs.release()
    finally:
        camera.release()

    print(f"camera={name}")
    print(f"index={index}")
    print(f"backend={backend}")
    for key, value in values.items():
        suffix = f" ({fourcc_text(value)})" if key == "fourcc" else ""
        print(f"{key}={value}{suffix}")
    print(f"output={args.output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
