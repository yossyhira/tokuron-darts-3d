"""Live target-center pose measurement using only ArUco IDs 40-43."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
from pathlib import Path
import queue
import threading
import time

import cv2
import numpy as np

from camera_preview import LatestFrameStream
from target_marker_detection import DuplicateMarkerError, detect_target_markers


WINDOW_NAME = "C922 Target Pose - Q/Esc: quit"
POINT_COLOR = (50, 255, 50)  # BGR: yellow-green


def parse_camera_relative_point(text: str) -> tuple[float, float, float]:
    """Parse user-facing X-forward, Y-right, Z-up coordinates in millimetres."""
    parts = text.replace(",", " ").split()
    if len(parts) != 3:
        raise ValueError("enter exactly three values: X Y Z")
    point = tuple(float(value) for value in parts)
    if not np.all(np.isfinite(point)):
        raise ValueError("X, Y and Z must be finite numbers")
    if point[0] <= 0:
        raise ValueError("X must be greater than 0 mm (in front of the camera)")
    return point


def project_camera_relative_point(
    point: tuple[float, float, float],
    camera_matrix: np.ndarray,
    distortion: np.ndarray,
) -> tuple[float, float]:
    """Project X-forward, Y-right, Z-up coordinates onto the raw camera image."""
    x_forward, y_right, z_up = point
    if not np.all(np.isfinite(point)) or x_forward <= 0:
        raise ValueError("the point must be finite and in front of the camera")
    # OpenCV camera coordinates are X-right, Y-down, Z-forward.
    object_point = np.array([[[y_right, -z_up, x_forward]]], dtype=np.float64)
    image_points, _ = cv2.projectPoints(
        object_point,
        np.zeros((3, 1), dtype=np.float64),
        np.zeros((3, 1), dtype=np.float64),
        camera_matrix,
        distortion,
    )
    u, v = image_points.reshape(2)
    return float(u), float(v)


def point_is_in_frame(pixel: tuple[float, float], width: int, height: int) -> bool:
    u, v = pixel
    return np.isfinite(u) and np.isfinite(v) and 0 <= u < width and 0 <= v < height


def coordinate_input_window(
    point_updates: queue.Queue,
    window_commands: queue.Queue,
) -> None:
    """Run the XYZ entry UI independently so camera capture never blocks."""
    import tkinter as tk
    from tkinter import ttk

    root = tk.Tk()
    root.title("Camera-relative XYZ point")
    root.resizable(False, False)
    root.attributes("-topmost", True)

    values: dict[str, tk.StringVar] = {
        "X": tk.StringVar(value="2500"),
        "Y": tk.StringVar(value="0"),
        "Z": tk.StringVar(value="455"),
    }
    ttk.Label(root, text="Camera-relative point (mm)").grid(
        row=0, column=0, columnspan=3, padx=12, pady=(12, 8)
    )
    for row, (axis, description) in enumerate(
        (("X", "forward"), ("Y", "right +"), ("Z", "up +")), start=1
    ):
        ttk.Label(root, text=f"{axis} ({description})").grid(
            row=row, column=0, padx=(12, 8), pady=4, sticky="e"
        )
        entry = ttk.Entry(root, textvariable=values[axis], width=14)
        entry.grid(row=row, column=1, padx=(0, 6), pady=4)
        ttk.Label(root, text="mm").grid(row=row, column=2, padx=(0, 12), pady=4)

    status = tk.StringVar(value="Enter XYZ and press Apply")

    def apply_point(*_args) -> None:
        try:
            point = parse_camera_relative_point(
                f"{values['X'].get()} {values['Y'].get()} {values['Z'].get()}"
            )
        except ValueError as exc:
            status.set(f"Invalid: {exc}")
            return
        point_updates.put(point)
        status.set(f"Applied: X={point[0]:.1f}, Y={point[1]:.1f}, Z={point[2]:.1f} mm")

    ttk.Button(root, text="Apply / 決定", command=apply_point).grid(
        row=4, column=0, columnspan=3, padx=12, pady=(10, 6), sticky="ew"
    )
    ttk.Label(root, textvariable=status, foreground="#247020").grid(
        row=5, column=0, columnspan=3, padx=12, pady=(2, 12)
    )
    root.bind("<Return>", apply_point)
    root.protocol("WM_DELETE_WINDOW", root.withdraw)

    def poll_commands() -> None:
        try:
            while True:
                command = window_commands.get_nowait()
                if command == "show":
                    root.deiconify()
                    root.lift()
                elif command == "close":
                    root.destroy()
                    return
        except queue.Empty:
            pass
        root.after(50, poll_commands)

    root.after(50, poll_commands)
    root.mainloop()


def marker_object_corners(marker: dict, side_mm: float) -> np.ndarray:
    cx, cy, cz = marker["x_mm"], marker["y_mm"], marker["z_mm"]
    half = side_mm / 2.0
    # Same order as OpenCV ArUco image corners: TL, TR, BR, BL.
    return np.array([
        [cx - half, cy - half, cz],
        [cx + half, cy - half, cz],
        [cx + half, cy + half, cz],
        [cx - half, cy + half, cz],
    ], dtype=np.float32)


def draw_line(image, text, row, color=(80, 255, 80)) -> None:
    y = 38 + 36 * row
    cv2.putText(image, text, (20, y), cv2.FONT_HERSHEY_SIMPLEX,
                0.78, (0, 0, 0), 5, cv2.LINE_AA)
    cv2.putText(image, text, (20, y), cv2.FONT_HERSHEY_SIMPLEX,
                0.78, color, 2, cv2.LINE_AA)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", type=int, default=1)
    parser.add_argument("--calibration", type=Path, default=Path("camera_calibration_C922.yaml"))
    parser.add_argument("--geometry", type=Path, default=Path("geometry_config.yaml"))
    parser.add_argument("--output", type=Path, default=Path("target_measurement_debug"))
    parser.add_argument("--focus", type=float, default=0.0,
                        help="C922 manual focus value; 0 is the infinity end")
    parser.add_argument(
        "--autofocus", action="store_true",
        help="Enable camera autofocus instead of forcing the manual focus value",
    )
    args = parser.parse_args()

    import yaml
    config = yaml.safe_load(args.geometry.read_text(encoding="utf-8"))
    allowed = [int(value) for value in config["target_marker_ids"]]
    side_mm = float(config["marker_black_square_side_mm"])
    object_by_id = {
        marker_id: marker_object_corners(config["markers"][marker_id], side_mm)
        for marker_id in allowed
    }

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
    camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    camera.set(cv2.CAP_PROP_FPS, 60)
    camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    camera.set(cv2.CAP_PROP_ZOOM, 100)
    camera.set(cv2.CAP_PROP_AUTOFOCUS, 1 if args.autofocus else 0)
    if not args.autofocus:
        camera.set(cv2.CAP_PROP_FOCUS, args.focus)
    print(
        "Camera settings: "
        f"{camera.get(cv2.CAP_PROP_FRAME_WIDTH):.0f}x"
        f"{camera.get(cv2.CAP_PROP_FRAME_HEIGHT):.0f}, "
        f"FPS={camera.get(cv2.CAP_PROP_FPS):.2f}, "
        f"FOURCC={int(camera.get(cv2.CAP_PROP_FOURCC))}, "
        f"zoom={camera.get(cv2.CAP_PROP_ZOOM):.1f}, "
        f"autofocus={camera.get(cv2.CAP_PROP_AUTOFOCUS):.1f}, "
        f"focus={camera.get(cv2.CAP_PROP_FOCUS):.1f}",
        flush=True,
    )
    stream = LatestFrameStream(camera)
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, width, height)
    args.output.mkdir(parents=True, exist_ok=True)
    csv_path = args.output / "measurements.csv"
    diagnostics_path = args.output / "measurement_diagnostics_v2.csv"
    last_sequence = -1
    duplicate_stop: str | None = None
    flash_message = ""
    flash_until = 0.0
    requested_point: tuple[float, float, float] | None = None
    point_updates: queue.Queue = queue.Queue()
    window_commands: queue.Queue = queue.Queue()
    input_thread = threading.Thread(
        target=coordinate_input_window,
        args=(point_updates, window_commands),
        name="xyz-input-window",
        daemon=True,
    )
    input_thread.start()
    try:
        while True:
            if stream.error:
                raise stream.error
            sequence, frame = stream.latest()
            if frame is None or sequence == last_sequence:
                cv2.waitKey(1)
                continue
            last_sequence = sequence
            try:
                while True:
                    requested_point = point_updates.get_nowait()
                    flash_message = (
                        f"POINT SET: X={requested_point[0]:.1f}, "
                        f"Y={requested_point[1]:.1f}, Z={requested_point[2]:.1f} mm"
                    )
                    flash_until = time.perf_counter() + 2.0
            except queue.Empty:
                pass
            actual_height, actual_width = frame.shape[:2]
            if (actual_width, actual_height) != (width, height):
                raise RuntimeError(
                    f"Camera returned {actual_width}x{actual_height}, "
                    f"but calibration requires {width}x{height}"
                )
            display = frame.copy()
            pose = None
            rotation = None
            user_pose = None
            camera_relative_pose = None
            target_fixed_pose = None
            target_center_pixel = None
            requested_point_pixel = None
            reprojection_rmse = None
            marker_rmse: dict[int, float] = {}
            target_normal_angle = None
            selected = {}
            if duplicate_stop is None:
                try:
                    selected, _ = detect_target_markers(frame, args.geometry)
                except DuplicateMarkerError as exc:
                    duplicate_stop = str(exc)
                    selected = {}
                if selected:
                    ids = np.array(list(selected), dtype=np.int32).reshape(-1, 1)
                    corners = [selected[marker_id] for marker_id in selected]
                    cv2.aruco.drawDetectedMarkers(display, corners, ids)
                if len(selected) == 4:
                    object_points = np.concatenate([object_by_id[i] for i in allowed])
                    image_points = np.concatenate([
                        np.asarray(selected[i], dtype=np.float32).reshape(4, 2)
                        for i in allowed
                    ])
                    ok, rvec, tvec = cv2.solvePnP(
                        object_points, image_points, matrix, distortion,
                        flags=cv2.SOLVEPNP_ITERATIVE,
                    )
                    if ok:
                        rvec, tvec = cv2.solvePnPRefineLM(
                            object_points, image_points, matrix, distortion, rvec, tvec
                        )
                        pose = tvec.reshape(3)
                        rotation, _ = cv2.Rodrigues(rvec)
                        camera_relative_pose = (
                            float(pose[2]), float(pose[0]), float(-pose[1])
                        )
                        center_points, _ = cv2.projectPoints(
                            np.zeros((1, 3), dtype=np.float32),
                            rvec, tvec, matrix, distortion,
                        )
                        center_u, center_v = center_points.reshape(2)
                        target_center_pixel = (float(center_u), float(center_v))
                        reprojected, _ = cv2.projectPoints(
                            object_points, rvec, tvec, matrix, distortion,
                        )
                        residuals = reprojected.reshape(-1, 2) - image_points.reshape(-1, 2)
                        reprojection_rmse = float(np.sqrt(np.mean(np.sum(residuals ** 2, axis=1))))
                        for marker_index, marker_id in enumerate(allowed):
                            marker_residuals = residuals[marker_index * 4:(marker_index + 1) * 4]
                            marker_rmse[marker_id] = float(np.sqrt(np.mean(
                                np.sum(marker_residuals ** 2, axis=1)
                            )))
                        target_normal = rotation[:, 2]
                        target_normal_angle = float(np.degrees(np.arccos(
                            np.clip(target_normal[2], -1.0, 1.0)
                        )))
                        cv2.drawFrameAxes(display, matrix, distortion, rvec, tvec, 200.0, 3)
                        if point_is_in_frame(target_center_pixel, width, height):
                            center_px = tuple(int(round(value)) for value in target_center_pixel)
                            cv2.circle(display, center_px, 8, (255, 0, 255), 3, cv2.LINE_AA)
                            cv2.putText(display, "PnP target center", (center_px[0] + 12, center_px[1] + 24),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 4, cv2.LINE_AA)
                            cv2.putText(display, "PnP target center", (center_px[0] + 12, center_px[1] + 24),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 0, 255), 2, cv2.LINE_AA)
                draw_line(display, f"Target markers: {len(selected)}/4  IDs: {sorted(selected)}", 0)
            if duplicate_stop is not None:
                draw_line(display, "MEASUREMENT STOPPED: DUPLICATE MARKER ID", 0, (0, 0, 255))
                draw_line(display, duplicate_stop, 1, (0, 0, 255))
                draw_line(display, "Press R to clear the error and retry", 2, (0, 0, 255))
            elif pose is None:
                draw_line(display, "Waiting for all IDs 40, 41, 42, 43", 1, (0, 200, 255))
            else:
                # Express the camera-to-target-center vector in the target-fixed
                # frame. This removes camera pitch/yaw/roll from the reported XYZ.
                target_fixed = rotation.T @ pose
                target_x, target_y, target_z = target_fixed
                target_fixed_pose = (
                    float(target_z), float(target_x), float(-target_y)
                )
                # Use the same camera-relative frame as the requested cross:
                # X = camera forward, Y = camera right, Z = camera up.
                x, y, z = camera_relative_pose
                user_pose = (float(x), float(y), float(z))
                distance = float(np.linalg.norm(pose))
                draw_line(display, f"X camera forward: {x:+.1f} mm", 1)
                draw_line(display, f"Y camera right: {y:+.1f} mm", 2)
                draw_line(display, f"Z camera up: {z:+.1f} mm", 3)
                draw_line(display, f"3D distance: {distance:.1f} mm", 4)
            draw_line(display, "SPACE/C: save debug image + XYZ", 5, (255, 220, 80))
            if time.perf_counter() < flash_until:
                draw_line(display, flash_message, 6, (0, 255, 255))
            if requested_point is None:
                draw_line(display, "XYZ window: enter point and press Apply (P: show)", 7, POINT_COLOR)
            else:
                point_pixel = project_camera_relative_point(requested_point, matrix, distortion)
                requested_point_pixel = point_pixel
                px, py = (int(round(value)) for value in point_pixel)
                x_req, y_req, z_req = requested_point
                if point_is_in_frame(point_pixel, width, height):
                    cv2.drawMarker(
                        display, (px, py), POINT_COLOR, cv2.MARKER_CROSS,
                        markerSize=40, thickness=3, line_type=cv2.LINE_AA,
                    )
                    label = f"X{x_req:.1f} Y{y_req:.1f} Z{z_req:.1f} mm"
                    label_x = min(max(px + 24, 5), max(5, width - 390))
                    label_y = min(max(py - 18, 28), height - 8)
                    cv2.putText(display, label, (label_x, label_y),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 5, cv2.LINE_AA)
                    cv2.putText(display, label, (label_x, label_y),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.65, POINT_COLOR, 2, cv2.LINE_AA)
                    draw_line(display, "XYZ window: edit and Apply (P: show)", 7, POINT_COLOR)
                else:
                    draw_line(
                        display,
                        f"POINT OUT OF VIEW: X{x_req:.1f} Y{y_req:.1f} Z{z_req:.1f} mm (P: change)",
                        7, (0, 200, 255),
                    )
            cv2.imshow(WINDOW_NAME, display)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            if key in (ord("r"), ord("R")) and duplicate_stop is not None:
                duplicate_stop = None
                flash_message = "RELOADED: marker detection resumed"
                flash_until = time.perf_counter() + 1.5
                print("Duplicate-marker stop cleared; detection resumed", flush=True)
                continue
            if key in (ord("p"), ord("P")):
                window_commands.put("show")
                continue
            if key in (ord("c"), ord("C"), 32):
                if user_pose is None or duplicate_stop is not None:
                    flash_message = "NOT SAVED: valid pose is unavailable"
                    flash_until = time.perf_counter() + 1.5
                else:
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                    x, y, z = user_pose
                    stem = f"target_{timestamp}_X{x:+.1f}_Y{y:+.1f}_Z{z:+.1f}"
                    image_name = f"{stem}.png"
                    raw_name = f"{stem}_raw.png"
                    cv2.imwrite(str(args.output / image_name), display)
                    cv2.imwrite(str(args.output / raw_name), frame)
                    write_header = not csv_path.exists() or csv_path.stat().st_size == 0
                    with csv_path.open("a", newline="", encoding="utf-8-sig") as handle:
                        writer = csv.DictWriter(handle, fieldnames=[
                            "timestamp", "image_filename", "raw_image_filename",
                            "x_distance_mm", "y_width_mm", "z_height_mm",
                            "distance_3d_mm", "detected_ids",
                        ])
                        if write_header:
                            writer.writeheader()
                        writer.writerow({
                            "timestamp": timestamp,
                            "image_filename": image_name,
                            "raw_image_filename": raw_name,
                            "x_distance_mm": f"{x:.3f}",
                            "y_width_mm": f"{y:.3f}",
                            "z_height_mm": f"{z:.3f}",
                            "distance_3d_mm": f"{distance:.3f}",
                            "detected_ids": " ".join(map(str, sorted(selected))),
                        })
                    diagnostics_header = [
                        "timestamp", "image_filename", "raw_image_filename",
                        "pnp_center_u_px", "pnp_center_v_px",
                        "camera_relative_x_mm", "camera_relative_y_mm", "camera_relative_z_mm",
                        "target_fixed_x_mm", "target_fixed_y_mm", "target_fixed_z_mm",
                        "requested_x_mm", "requested_y_mm", "requested_z_mm",
                        "requested_u_px", "requested_v_px",
                        "pixel_delta_u", "pixel_delta_v", "pixel_distance",
                        "reprojection_rmse_px", "id40_rmse_px", "id41_rmse_px",
                        "id42_rmse_px", "id43_rmse_px", "target_normal_angle_deg",
                        "autofocus", "manual_focus", "zoom", "detected_ids",
                    ]
                    diagnostics_write_header = (
                        not diagnostics_path.exists() or diagnostics_path.stat().st_size == 0
                    )
                    center_u, center_v = target_center_pixel or (None, None)
                    request_u, request_v = requested_point_pixel or (None, None)
                    camera_x, camera_y, camera_z = camera_relative_pose or (None, None, None)
                    fixed_x, fixed_y, fixed_z = target_fixed_pose or (None, None, None)
                    request_x, request_y, request_z = requested_point or (None, None, None)
                    delta_u = (
                        request_u - center_u
                        if request_u is not None and center_u is not None else None
                    )
                    delta_v = (
                        request_v - center_v
                        if request_v is not None and center_v is not None else None
                    )
                    pixel_distance = (
                        float(np.hypot(delta_u, delta_v))
                        if delta_u is not None and delta_v is not None else None
                    )
                    diagnostic_row = {
                        "timestamp": timestamp,
                        "image_filename": image_name,
                        "raw_image_filename": raw_name,
                        "pnp_center_u_px": center_u,
                        "pnp_center_v_px": center_v,
                        "camera_relative_x_mm": camera_x,
                        "camera_relative_y_mm": camera_y,
                        "camera_relative_z_mm": camera_z,
                        "target_fixed_x_mm": fixed_x,
                        "target_fixed_y_mm": fixed_y,
                        "target_fixed_z_mm": fixed_z,
                        "requested_x_mm": request_x,
                        "requested_y_mm": request_y,
                        "requested_z_mm": request_z,
                        "requested_u_px": request_u,
                        "requested_v_px": request_v,
                        "pixel_delta_u": delta_u,
                        "pixel_delta_v": delta_v,
                        "pixel_distance": pixel_distance,
                        "reprojection_rmse_px": reprojection_rmse,
                        "id40_rmse_px": marker_rmse.get(40),
                        "id41_rmse_px": marker_rmse.get(41),
                        "id42_rmse_px": marker_rmse.get(42),
                        "id43_rmse_px": marker_rmse.get(43),
                        "target_normal_angle_deg": target_normal_angle,
                        "autofocus": camera.get(cv2.CAP_PROP_AUTOFOCUS),
                        "manual_focus": camera.get(cv2.CAP_PROP_FOCUS),
                        "zoom": camera.get(cv2.CAP_PROP_ZOOM),
                        "detected_ids": " ".join(map(str, sorted(selected))),
                    }
                    with diagnostics_path.open("a", newline="", encoding="utf-8-sig") as handle:
                        writer = csv.DictWriter(handle, fieldnames=diagnostics_header)
                        if diagnostics_write_header:
                            writer.writeheader()
                        writer.writerow({
                            key: f"{value:.6f}" if isinstance(value, float) else value
                            for key, value in diagnostic_row.items()
                        })
                    flash_message = f"SAVED: {image_name}"
                    flash_until = time.perf_counter() + 1.5
                    print(f"Saved {image_name}: X={x:.3f}, Y={y:.3f}, Z={z:.3f} mm", flush=True)
            if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        window_commands.put("close")
        stream.close()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
