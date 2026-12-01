"""ROS-style standalone ChArUco camera calibrator for Windows.

The X/Y/Size/Skew coverage model and UI workflow are an independent
Windows/OpenCV implementation based on the BSD-licensed ROS image_pipeline
camera_calibration package:
https://github.com/ros-perception/image_pipeline/tree/rolling/camera_calibration
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime
import math
import os
from pathlib import Path
import queue
import shutil
import threading
import time

import cv2
import numpy as np

from camera_preview import LatestFrameStream, choose_index, directshow_devices


WINDOW = "ROS-style ChArUco Calibrator"
PARAM_NAMES = ("X", "Y", "Size", "Skew")
PARAM_RANGES = np.array((0.7, 0.7, 0.4, 0.5), dtype=np.float64)
NOVELTY_THRESHOLD = 0.2
PANEL_WIDTH = 240


def _quad_from_corners(corners: np.ndarray) -> np.ndarray:
    points = np.asarray(corners, dtype=np.float64).reshape(-1, 2)
    if len(points) < 4 or not np.all(np.isfinite(points)):
        raise ValueError("at least four finite corners are required")
    sums = points[:, 0] + points[:, 1]
    diffs = points[:, 0] - points[:, 1]
    quad = np.array([
        points[np.argmin(sums)], points[np.argmax(diffs)],
        points[np.argmax(sums)], points[np.argmin(diffs)],
    ], dtype=np.float64)
    if len(np.unique(np.round(quad, 6), axis=0)) != 4:
        raise ValueError("could not determine four outside corners")
    return quad


def coverage_parameters(corners: np.ndarray, width: int, height: int) -> np.ndarray:
    """Return ROS-compatible normalized [X, Y, Size, Skew] parameters."""
    points = np.asarray(corners, dtype=np.float64).reshape(-1, 2)
    quad = _quad_from_corners(points)
    area = abs(float(cv2.contourArea(quad.astype(np.float32))))
    if area <= 0 or width <= 0 or height <= 0:
        raise ValueError("invalid board area or image size")
    border = math.sqrt(area)
    denom_x = max(float(width) - border, 1.0)
    denom_y = max(float(height) - border, 1.0)
    px = float(np.clip((np.mean(points[:, 0]) - border / 2.0) / denom_x, 0.0, 1.0))
    py = float(np.clip((np.mean(points[:, 1]) - border / 2.0) / denom_y, 0.0, 1.0))
    size = float(math.sqrt(area / float(width * height)))
    tl, tr, br, _ = quad
    a = tl - tr
    b = br - tr
    cosine = float(np.dot(a, b) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-12))
    angle = math.acos(float(np.clip(cosine, -1.0, 1.0)))
    skew = min(1.0, 2.0 * abs(math.pi / 2.0 - angle))
    return np.array((px, py, size, skew), dtype=np.float64)


def coverage_progress(samples: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not samples:
        zeros = np.zeros(4, dtype=np.float64)
        return zeros.copy(), zeros.copy(), zeros.copy()
    values = np.asarray(samples, dtype=np.float64)
    lo = np.min(values, axis=0)
    hi = np.max(values, axis=0)
    effective_lo = lo.copy()
    effective_lo[2:] = 0.0  # ROS does not reward small Size or Skew.
    progress = np.minimum((hi - effective_lo) / PARAM_RANGES, 1.0)
    return lo, hi, progress


def good_enough(samples: list[np.ndarray]) -> bool:
    _, _, progress = coverage_progress(samples)
    return len(samples) >= 40 or bool(len(samples) and np.all(progress >= 1.0))


def is_novel_sample(params: np.ndarray, samples: list[np.ndarray]) -> bool:
    if not samples:
        return True
    distances = [float(np.sum(np.abs(params - sample))) for sample in samples]
    return min(distances) > NOVELTY_THRESHOLD


def mean_shared_motion(
    corners: np.ndarray, ids: np.ndarray,
    previous_corners: np.ndarray | None, previous_ids: np.ndarray | None,
) -> float:
    if previous_corners is None or previous_ids is None:
        return math.inf
    current = {int(i): c for i, c in zip(ids.reshape(-1), corners.reshape(-1, 2))}
    previous = {
        int(i): c for i, c in zip(previous_ids.reshape(-1), previous_corners.reshape(-1, 2))
    }
    shared = sorted(set(current) & set(previous))
    if not shared:
        return math.inf
    return float(np.mean([np.linalg.norm(current[i] - previous[i]) for i in shared]))


def help_instruction(samples: list[np.ndarray]) -> str:
    if good_enough(samples):
        return "Coverage complete - press CALIBRATE"
    lo, hi, progress = coverage_progress(samples)
    index = int(np.argmin(progress))  # deterministic X, Y, Size, Skew tie order
    if index == 0:
        return "Move board LEFT" if lo[0] > 1.0 - hi[0] else "Move board RIGHT"
    if index == 1:
        return "Move board UP" if lo[1] > 1.0 - hi[1] else "Move board DOWN"
    if index == 2:
        return "Move board CLOSER so it fills more of the image"
    return "TILT board left/right or up/down"


def write_calibration_yaml(
    path: Path, width: int, height: int, matrix: np.ndarray, distortion: np.ndarray,
    rectification: np.ndarray, projection: np.ndarray, rms: float, image_count: int,
    focus: float,
) -> None:
    fs = cv2.FileStorage(str(path), cv2.FILE_STORAGE_WRITE)
    if not fs.isOpened():
        raise RuntimeError(f"cannot write {path}")
    fs.write("camera_model", "C922 Pro Stream Webcam")
    fs.write("calibration_source", "ROS-style Windows ChArUco calibrator")
    fs.write("image_width", width)
    fs.write("image_height", height)
    fs.write("dictionary", "DICT_4X4_50")
    fs.write("squares_x", 7)
    fs.write("squares_y", 10)
    fs.write("square_length_m", 0.024)
    fs.write("marker_length_m", 0.017)
    fs.write("used_image_count", image_count)
    fs.write("rms_reprojection_error_px", rms)
    fs.write("autofocus", 0)
    fs.write("manual_focus", focus)
    fs.write("zoom", 100)
    fs.write("camera_matrix", matrix)
    fs.write("distortion_coefficients", distortion.reshape(1, -1))
    fs.write("rectification_matrix", rectification)
    fs.write("projection_matrix", projection)
    fs.release()


def validate_calibration_yaml(path: Path, expected_size: tuple[int, int]) -> None:
    try:
        fs = cv2.FileStorage(str(path), cv2.FILE_STORAGE_READ)
    except (cv2.error, SystemError) as exc:
        raise ValueError(f"invalid calibration file: {path}") from exc
    if not fs.isOpened():
        raise ValueError(f"cannot read {path}")
    width = int(fs.getNode("image_width").real())
    height = int(fs.getNode("image_height").real())
    matrices = {
        "K": fs.getNode("camera_matrix").mat(),
        "D": fs.getNode("distortion_coefficients").mat(),
        "R": fs.getNode("rectification_matrix").mat(),
        "P": fs.getNode("projection_matrix").mat(),
    }
    fs.release()
    if (width, height) != expected_size:
        raise ValueError(f"resolution is {(width, height)}, expected {expected_size}")
    expected_shapes = {"K": (3, 3), "R": (3, 3), "P": (3, 4)}
    for name, shape in expected_shapes.items():
        if matrices[name] is None or matrices[name].shape != shape:
            raise ValueError(f"{name} shape is invalid")
    if matrices["D"] is None or matrices["D"].size != 5:
        raise ValueError("D must contain five coefficients")
    if not all(np.all(np.isfinite(value)) for value in matrices.values()):
        raise ValueError("calibration contains non-finite values")


def commit_calibration(candidate: Path, active: Path, expected_size: tuple[int, int]) -> Path | None:
    validate_calibration_yaml(candidate, expected_size)
    backup = None
    if active.exists():
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        backup = active.with_name(f"{active.stem}_backup_{stamp}{active.suffix}")
        shutil.copy2(active, backup)
    temporary = active.with_suffix(active.suffix + ".tmp")
    try:
        shutil.copy2(candidate, temporary)
        validate_calibration_yaml(temporary, expected_size)
        os.replace(temporary, active)
    finally:
        if temporary.exists():
            temporary.unlink()
    return backup


@dataclass
class CalibrationResult:
    rms: float
    matrix: np.ndarray
    distortion: np.ndarray
    rectification: np.ndarray
    projection: np.ndarray
    per_view: np.ndarray
    sample_names: list[str]


class CalibratorApp:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.board = cv2.aruco.CharucoBoard(
            (args.squares_x, args.squares_y), args.square_mm / 1000.0,
            args.marker_mm / 1000.0,
            cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50),
        )
        detector_params = cv2.aruco.DetectorParameters()
        detector_params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self.detector = cv2.aruco.CharucoDetector(self.board, detectorParams=detector_params)
        # Device-name enumeration can block in some Windows DirectShow setups.
        # An explicit index is deterministic and must bypass enumeration entirely.
        if args.index is not None:
            index, name = args.index, f"{args.device} (camera index {args.index})"
        else:
            devices = directshow_devices()
            index, name = choose_index(devices, None, args.device)
        self.camera = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        if not self.camera.isOpened():
            raise RuntimeError(f"cannot open {name}")
        self.backend = "DirectShow"
        self.camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
        self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
        self.camera.set(cv2.CAP_PROP_FPS, args.fps)
        self.camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.camera.set(cv2.CAP_PROP_AUTOFOCUS, 0)
        self.camera.set(cv2.CAP_PROP_FOCUS, args.focus)
        self.camera.set(cv2.CAP_PROP_ZOOM, 100)
        self.stream = LatestFrameStream(self.camera)
        self.device_name = name
        self.samples: list[dict] = []
        self.last_corners = None
        self.last_ids = None
        self.stable_frames = 0
        self.last_accept_time = 0.0
        self.result: CalibrationResult | None = None
        self.calibrating = False
        self.saved = False
        self.status = "Move the ChArUco board through the full field of view"
        self.help_text = ""
        self.alpha = 0
        self.buttons: dict[str, tuple[int, int, int, int, bool]] = {}
        self.result_queue: queue.Queue = queue.Queue()
        self.new_session()

    def new_session(self) -> None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        self.session_dir = self.args.output / f"session_{stamp}"
        self.images_dir = self.session_dir / "images"
        self.images_dir.mkdir(parents=True, exist_ok=False)
        self.samples = []
        self.result = None
        self.saved = False
        self.help_text = ""
        self.status = f"New session: {self.session_dir.name}"

    def detect(self, frame: np.ndarray):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        corners, ids, marker_corners, marker_ids = self.detector.detectBoard(gray)
        count = 0 if ids is None else len(ids)
        return corners, ids, marker_corners, marker_ids, count

    def maybe_accept(self, frame: np.ndarray, corners: np.ndarray, ids: np.ndarray) -> bool:
        motion = mean_shared_motion(corners, ids, self.last_corners, self.last_ids)
        self.stable_frames = self.stable_frames + 1 if motion <= self.args.still_px else 0
        self.last_corners = corners.copy()
        self.last_ids = ids.copy()
        if self.stable_frames < self.args.still_frames:
            return False
        params = coverage_parameters(corners, self.args.width, self.args.height)
        existing = [sample["params"] for sample in self.samples]
        if not is_novel_sample(params, existing):
            return False
        if time.perf_counter() - self.last_accept_time < 0.5:
            return False
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        name = f"charuco_{stamp}.png"
        path = self.images_dir / name
        if not cv2.imwrite(str(path), frame):
            raise RuntimeError(f"failed to save {path}")
        self.samples.append({
            "params": params, "corners": corners.copy(), "ids": ids.copy(), "name": name,
        })
        self.last_accept_time = time.perf_counter()
        self.stable_frames = 0
        self.write_sample_log()
        self.status = f"AUTO CAPTURED {name} ({len(self.samples)} samples)"
        return True

    def write_sample_log(self) -> None:
        with (self.session_dir / "samples.csv").open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow(("image", "x", "y", "size", "skew", "corner_count"))
            for sample in self.samples:
                writer.writerow((sample["name"], *sample["params"], len(sample["ids"])))

    def start_calibration(self) -> None:
        if self.calibrating or not good_enough([s["params"] for s in self.samples]):
            return
        snapshots = [
            (s["corners"].copy(), s["ids"].copy(), s["name"]) for s in self.samples
        ]
        self.calibrating = True
        self.status = "CALIBRATING... live preview remains active"
        threading.Thread(target=self.calibration_worker, args=(snapshots,), daemon=True).start()

    def calibration_worker(self, snapshots: list[tuple]) -> None:
        try:
            corners = [item[0] for item in snapshots]
            ids = [item[1] for item in snapshots]
            output = cv2.aruco.calibrateCameraCharucoExtended(
                corners, ids, self.board, (self.args.width, self.args.height), None, None
            )
            rms, matrix, distortion, _, _, _, _, per_view = output
            distortion = np.asarray(distortion, dtype=np.float64).reshape(-1)[:5]
            if distortion.size < 5:
                distortion = np.pad(distortion, (0, 5 - distortion.size))
            rectification = np.eye(3, dtype=np.float64)
            new_matrix, _ = cv2.getOptimalNewCameraMatrix(
                matrix, distortion, (self.args.width, self.args.height), 0.0,
                (self.args.width, self.args.height), centerPrincipalPoint=False,
            )
            projection = np.column_stack((new_matrix, np.zeros(3, dtype=np.float64)))
            result = CalibrationResult(
                float(rms), matrix, distortion, rectification, projection,
                np.asarray(per_view).reshape(-1), [item[2] for item in snapshots],
            )
            self.result_queue.put((result, None))
        except Exception as exc:
            self.result_queue.put((None, exc))

    def poll_calibration(self) -> None:
        try:
            result, error = self.result_queue.get_nowait()
        except queue.Empty:
            return
        self.calibrating = False
        if error is not None:
            self.status = f"CALIBRATION FAILED: {error}"
            return
        self.result = result
        self.saved = False
        self.status = f"CALIBRATED: RMS={result.rms:.4f} px - inspect, then SAVE"

    def save_result(self) -> None:
        if self.result is None:
            return
        candidate = self.session_dir / "camera_calibration_candidate.yaml"
        write_calibration_yaml(
            candidate, self.args.width, self.args.height, self.result.matrix,
            self.result.distortion, self.result.rectification, self.result.projection,
            self.result.rms, len(self.result.sample_names), self.args.focus,
        )
        validate_calibration_yaml(candidate, (self.args.width, self.args.height))
        with (self.session_dir / "per_view_errors.csv").open(
            "w", newline="", encoding="utf-8-sig"
        ) as f:
            writer = csv.writer(f)
            writer.writerow(("image", "reprojection_error_px"))
            writer.writerows(zip(self.result.sample_names, self.result.per_view))
        (self.session_dir / "used_images.txt").write_text(
            "\n".join(self.result.sample_names) + "\n", encoding="utf-8"
        )
        settings = (
            f"device={self.device_name}\nbackend={self.backend}\n"
            f"resolution={self.args.width}x{self.args.height}\nfps={self.args.fps}\n"
            f"fourcc=MJPG\nautofocus=OFF\nfocus={self.args.focus}\nzoom=100\n"
        )
        (self.session_dir / "camera_settings.txt").write_text(settings, encoding="utf-8")
        self.saved = True
        self.status = f"SAVED candidate: {candidate.name}"

    def commit_result(self) -> None:
        if not self.saved:
            return
        candidate = self.session_dir / "camera_calibration_candidate.yaml"
        backup = commit_calibration(
            candidate, self.args.active_calibration, (self.args.width, self.args.height)
        )
        self.status = f"COMMITTED; backup={backup.name if backup else 'none'}"

    def enabled(self, name: str) -> bool:
        if name == "HELP":
            return not self.calibrating and self.result is None
        if name == "CALIBRATE":
            return not self.calibrating and self.result is None and good_enough(
                [s["params"] for s in self.samples]
            )
        if name == "SAVE":
            return self.result is not None and not self.calibrating
        if name == "COMMIT":
            return self.result is not None and self.saved and not self.calibrating
        if name == "RESET":
            return not self.calibrating
        return True

    def on_mouse(self, event, x, y, _flags, _userdata) -> None:
        if event != cv2.EVENT_LBUTTONUP:
            return
        for name, (x1, y1, x2, y2, enabled) in self.buttons.items():
            if enabled and x1 <= x < x2 and y1 <= y < y2:
                if name == "HELP":
                    self.help_text = help_instruction([s["params"] for s in self.samples])
                elif name == "CALIBRATE":
                    self.start_calibration()
                elif name == "SAVE":
                    self.save_result()
                elif name == "COMMIT":
                    self.commit_result()
                elif name == "RESET":
                    self.new_session()
                elif name == "QUIT":
                    self.running = False
                return

    @staticmethod
    def text(image, text: str, point: tuple[int, int], scale=0.58, color=(40, 40, 40)):
        cv2.putText(image, text, point, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)

    def draw_panel(self, display: np.ndarray) -> None:
        x0 = self.args.width
        display[:, x0:].fill(245)
        self.text(display, "ROS-style calibration", (x0 + 12, 28), 0.58)
        lo, hi, progress = coverage_progress([s["params"] for s in self.samples])
        for index, label in enumerate(PARAM_NAMES):
            y = 62 + index * 42
            self.text(display, f"{label} {progress[index]*100:3.0f}%", (x0 + 12, y), 0.52)
            cv2.rectangle(display, (x0 + 12, y + 9), (x0 + 222, y + 21), (210, 210, 210), -1)
            end = x0 + 12 + int(210 * progress[index])
            color = (0, 190, 0) if progress[index] >= 1 else (0, 150, 255)
            cv2.rectangle(display, (x0 + 12, y + 9), (end, y + 21), color, -1)
        self.text(display, f"Samples: {len(self.samples)} / 40 max", (x0 + 12, 232), 0.52)
        self.buttons = {}
        for i, name in enumerate(("HELP", "CALIBRATE", "SAVE", "COMMIT", "RESET", "QUIT")):
            y1 = 250 + i * 70
            y2 = y1 + 56
            enabled = self.enabled(name)
            self.buttons[name] = (x0 + 12, y1, x0 + 228, y2, enabled)
            color = (90, 160, 90) if enabled else (205, 205, 205)
            cv2.rectangle(display, (x0 + 12, y1), (x0 + 228, y2), color, -1)
            cv2.rectangle(display, (x0 + 12, y1), (x0 + 228, y2), (120, 120, 120), 1)
            text_size = cv2.getTextSize(name, cv2.FONT_HERSHEY_SIMPLEX, 0.62, 2)[0]
            self.text(display, name, (x0 + 120 - text_size[0] // 2, y1 + 35), 0.62,
                      (255, 255, 255) if enabled else (140, 140, 140))

    def run(self) -> int:
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW, self.args.width + PANEL_WIDTH, self.args.height)
        cv2.setMouseCallback(WINDOW, self.on_mouse)
        cv2.createTrackbar("rectify alpha", WINDOW, 0, 100, lambda value: setattr(self, "alpha", value))
        self.running = True
        last_sequence = -1
        flash_until = 0.0
        try:
            while self.running:
                self.poll_calibration()
                sequence, frame = self.stream.latest()
                if frame is None or sequence == last_sequence:
                    cv2.waitKey(1)
                    continue
                last_sequence = sequence
                if frame.shape[1::-1] != (self.args.width, self.args.height):
                    raise RuntimeError(f"camera returned {frame.shape[1]}x{frame.shape[0]}")
                output_frame = frame
                if self.result is not None:
                    alpha = self.alpha / 100.0
                    new_matrix, _ = cv2.getOptimalNewCameraMatrix(
                        self.result.matrix, self.result.distortion,
                        (self.args.width, self.args.height), alpha,
                        (self.args.width, self.args.height), centerPrincipalPoint=False,
                    )
                    output_frame = cv2.undistort(
                        frame, self.result.matrix, self.result.distortion, None, new_matrix
                    )
                display = np.zeros(
                    (self.args.height, self.args.width + PANEL_WIDTH, 3), dtype=np.uint8
                )
                display[:, :self.args.width] = output_frame
                if self.result is None and not self.calibrating:
                    corners, ids, marker_corners, marker_ids, count = self.detect(frame)
                    if marker_ids is not None:
                        cv2.aruco.drawDetectedMarkers(display[:, :self.args.width], marker_corners, marker_ids)
                    if ids is not None:
                        cv2.aruco.drawDetectedCornersCharuco(
                            display[:, :self.args.width], corners, ids, (0, 255, 0)
                        )
                    if count >= self.args.min_corners:
                        if self.maybe_accept(frame, corners, ids):
                            flash_until = time.perf_counter() + 0.8
                    else:
                        self.stable_frames = 0
                        self.last_corners = corners
                        self.last_ids = ids
                if time.perf_counter() < flash_until:
                    cv2.rectangle(display, (0, 0), (self.args.width - 1, self.args.height - 1),
                                  (0, 255, 255), 8)
                if self.help_text:
                    cv2.rectangle(display, (15, self.args.height - 78),
                                  (self.args.width - 15, self.args.height - 18), (0, 0, 0), -1)
                    self.text(display, self.help_text, (32, self.args.height - 40), 0.82,
                              (0, 255, 255))
                self.text(display, self.status[:100], (18, 30), 0.62, (40, 255, 40))
                self.draw_panel(display)
                cv2.imshow(WINDOW, display)
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q"), ord("Q")):
                    break
                if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
        finally:
            self.stream.close()
            cv2.destroyAllWindows()
        return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ROS-style Windows ChArUco calibrator")
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--device", default="C922")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=int, default=60)
    parser.add_argument("--focus", type=float, default=0.0)
    parser.add_argument("--squares-x", type=int, default=7)
    parser.add_argument("--squares-y", type=int, default=10)
    parser.add_argument("--square-mm", type=float, default=24.0)
    parser.add_argument("--marker-mm", type=float, default=17.0)
    parser.add_argument("--min-corners", type=int, default=12)
    parser.add_argument("--still-frames", type=int, default=8)
    parser.add_argument("--still-px", type=float, default=1.5)
    parser.add_argument("--output", type=Path, default=Path("calibration_sessions_C922"))
    parser.add_argument("--active-calibration", type=Path,
                        default=Path("camera_calibration_C922.yaml"))
    return parser.parse_args()


def main() -> int:
    return CalibratorApp(parse_args()).run()


if __name__ == "__main__":
    raise SystemExit(main())
