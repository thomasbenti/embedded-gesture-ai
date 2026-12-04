"""IMX519 checkerboard pointing test with guarded 3D hand poses.

Run from the embedded-gesture-ai project root on the Jetson desktop:
    .venv/bin/python calibration/pointing_target_test_v2.py

B: lock/refresh checkerboard pose. Q: quit.
The 2D finger is shown even when the 3D pose is rejected.
"""

import sys
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from collections import Counter

# Start with generous limits informed by our 150 recorded calibration samples.
# A passing pose is only a *candidate*, not a proven accurate 3D measurement.
MAX_HAND_RMS_PX = 50.0
MIN_HAND_Z_M = 0.15
MAX_HAND_Z_M = 3.0
MAX_BOARD_RMS_PX = 5.0
FOCUS_POSITION = 250
PREVIEW_SIZE = (1280, 720)


def reprojection_rms(object_points, image_points, rvec, tvec, K, distortion):
    """Compute the 2D RMS pixel mismatch for all supplied 3D/2D points."""
    projected, _ = cv2.projectPoints(object_points, rvec, tvec, K, distortion)
    projected = projected.reshape(-1, 2)
    if not np.isfinite(projected).all():
        return float("inf")
    errors = projected - image_points.reshape(-1, 2)
    return float(np.sqrt(np.mean(np.sum(errors * errors, axis=1))))


def estimate_hand_pose(hand_points, image_points, K, distortion):
    """Return (pose, reason, rms). Never return an unchecked hand pose."""
    if not np.isfinite(hand_points).all() or not np.isfinite(image_points).all():
        return None, "Non-finite hand landmarks", float("inf")

    try:
        solved, rvec, tvec = cv2.solvePnP(
            hand_points, image_points, K, distortion,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if not solved:
            return None, "solvePnP failed", float("inf")

        rms = reprojection_rms(
            hand_points, image_points, rvec, tvec, K, distortion
        )
        if not np.isfinite(rms):
            return None, "Invalid projection", rms
        if rms > MAX_HAND_RMS_PX:
            return None, f"PnP RMS {rms:.1f} > {MAX_HAND_RMS_PX:.0f} px", rms

        R, _ = cv2.Rodrigues(rvec)
        points_camera = (R @ hand_points.T).T + tvec.reshape(1, 3)
        tip = points_camera[8]
        pip = points_camera[6]
        direction = tip - pip
        magnitude = float(np.linalg.norm(direction))

        if not np.isfinite(points_camera).all() or not np.isfinite(magnitude):
            return None, "Invalid camera coordinates", rms
        if not (MIN_HAND_Z_M <= tip[2] <= MAX_HAND_Z_M):
            return None, f"Implausible tip depth: {tip[2]:.2f} m", rms
        if not np.all(points_camera[:, 2] > 0.05):
            return None, "Hand joints behind camera", rms
        if magnitude < 0.005:
            return None, "Index finger segment too short", rms

        direction /= magnitude
        return {"tip": tip, "pip": pip, "direction": direction}, "OK", rms

    except (cv2.error, ValueError, OverflowError, FloatingPointError) as error:
        return None, f"PnP numerical failure ({type(error).__name__})", float("inf")


def visible_pixel(point, width, height):
    """Only pass finite, in-frame pixel positions to OpenCV drawing routines."""
    p = np.asarray(point, dtype=np.float64).reshape(2)
    if np.isfinite(p).all() and 0 <= p[0] < width and 0 <= p[1] < height:
        return tuple(int(round(v)) for v in p)
    return None


def project_camera_point(point, K, distortion):
    """Project one camera-frame 3D point, or return None if invalid."""
    if not np.isfinite(point).all() or point[2] <= 0.05:
        return None
    pixels, _ = cv2.projectPoints(
        np.asarray(point, dtype=np.float64).reshape(1, 3),
        np.zeros(3), np.zeros(3), K, distortion,
    )
    result = pixels.reshape(2)
    return result if np.isfinite(result).all() else None


def find_board_pose(frame, board_points, cols, rows, K, distortion):
    """Find current checkerboard pose; reject a poorly fitted board."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    found, corners = cv2.findChessboardCorners(gray, (cols, rows))
    if found:
        corners = cv2.cornerSubPix(
            gray, corners, (11, 11), (-1, -1),
            (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001),
        )
    else:
        found, corners = cv2.findChessboardCornersSB(gray, (cols, rows))
    if not found:
        return None, "Could not detect all checkerboard corners"

    solved, rvec, tvec = cv2.solvePnP(
        board_points, corners, K, distortion, flags=cv2.SOLVEPNP_ITERATIVE
    )
    if not solved:
        return None, "Checkerboard solvePnP failed"

    rms = reprojection_rms(board_points, corners, rvec, tvec, K, distortion)
    if not np.isfinite(rms) or rms > MAX_BOARD_RMS_PX or tvec[2, 0] <= 0:
        return None, f"Checkerboard pose rejected (RMS {rms:.1f} px)"

    R, _ = cv2.Rodrigues(rvec)
    return {"rvec": rvec, "tvec": tvec, "R": R, "rms": rms}, "OK"


def write_line(frame, text, y, color=(255, 255, 255)):
    cv2.putText(
        frame, text, (20, y), cv2.FONT_HERSHEY_SIMPLEX,
        0.72, color, 2, cv2.LINE_AA,
    )


def main():
    root = Path.cwd()
    file_path = root / "calibration/imx519_calibration.npz"
    model_path = root / "models/hand_landmarker.task"
    if not file_path.is_file() or not model_path.is_file():
        raise SystemExit("Run from project root; camera .npz or hand .task is missing")

    data = np.load(file_path)
    K = data["camera_matrix"]
    distortion = data["distortion_coefficients"]
    cols, rows = map(int, data["checkerboard_size"])
    square_m = float(data["square_mm"]) / 1000.0
    board_points = np.zeros((cols * rows, 3), dtype=np.float64)
    board_points[:, :2] = (
        np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square_m
    )
    board_width = (cols - 1) * square_m
    board_height = (rows - 1) * square_m

    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=1,
    )
    pipeline = (
        "nvarguscamerasrc sensor-id=0 ! "
        "video/x-raw(memory:NVMM),width=1920,height=1080,"
        "format=NV12,framerate=60/1 ! "
        "nvvidconv ! video/x-raw,format=BGRx ! "
        "videoconvert ! video/x-raw,format=BGR ! "
        "appsink drop=true max-buffers=1 sync=false"
    )
    camera = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)
    if not camera.isOpened():
        raise RuntimeError("Could not open IMX519 camera")

    # The IMX519 autofocus motor can be controlled while Argus is streaming.
    try:
        focus_repo = Path.home() / "projects/Jetson_IMX519_Focus_Example"
        sys.path.insert(0, str(focus_repo))
        from Focuser import Focuser
        focuser = Focuser(10)
        focuser.set(Focuser.OPT_FOCUS, FOCUS_POSITION)
        print(f"Focus set to {FOCUS_POSITION}")
    except Exception as error:
        print(f"Automatic focus unavailable: {error}")
        print(f"Set IMX519 focus to {FOCUS_POSITION} manually if needed")

    board_pose = None
    board_message = "Press B to lock the checkerboard"
    last_timestamp = -1
    accepted = 0
    rejected = 0
    rejection_reasons = Counter()

    try:
        with mp.tasks.vision.HandLandmarker.create_from_options(options) as landmarker:
            while True:
                ok, frame = camera.read()
                if not ok:
                    print("Camera stopped returning frames")
                    break
                raw_frame = frame.copy()
                height, width = frame.shape[:2]

                if board_pose is not None:
                    cv2.drawFrameAxes(
                        frame, K, distortion,
                        board_pose["rvec"], board_pose["tvec"],
                        3 * square_m, 3,
                    )
                    corners_local = np.array([
                        [0, 0, 0], [board_width, 0, 0],
                        [board_width, board_height, 0], [0, board_height, 0],
                    ], dtype=np.float64)
                    outline, _ = cv2.projectPoints(
                        corners_local, board_pose["rvec"], board_pose["tvec"],
                        K, distortion,
                    )
                    cv2.polylines(
                        frame, [np.rint(outline.reshape(-1, 2)).astype(np.int32)],
                        True, (0, 200, 255), 2,
                    )

                rgb = cv2.cvtColor(raw_frame, cv2.COLOR_BGR2RGB)
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                timestamp_ms = max(
                    time.monotonic_ns() // 1_000_000, last_timestamp + 1
                )
                last_timestamp = timestamp_ms
                result = landmarker.detect_for_video(image, timestamp_ms)

                status = "No hand detected"
                details = ""
                raw_depth = ""
                if result.hand_landmarks and result.hand_world_landmarks:
                    normalized = result.hand_landmarks[0]
                    image_points = np.array([
                        [p.x * width, p.y * height] for p in normalized
                    ], dtype=np.float64)
                    hand_points = np.array([
                        [p.x, p.y, p.z] for p in result.hand_world_landmarks[0]
                    ], dtype=np.float64)

                    # 2D finger tracking is independent of solvePnP quality.
                    tip_px = visible_pixel(image_points[8], width, height)
                    pip_px = visible_pixel(image_points[6], width, height)
                    if tip_px is not None and pip_px is not None:
                        cv2.line(frame, pip_px, tip_px, (255, 0, 255), 3)
                        cv2.circle(frame, tip_px, 7, (0, 255, 255), -1)

                    norm_dz = normalized[8].z - normalized[6].z
                    world_dz = hand_points[8, 2] - hand_points[6, 2]
                    raw_depth = f"MediaPipe normalized dZ: {norm_dz:+.4f} | world dZ: {world_dz:+.4f} m"

                    pose, reason, rms = estimate_hand_pose(
                        hand_points, image_points, K, distortion
                    )
                    if pose is None: 
                        rejected += 1
                        if reason.startswith("PnP RMS"): rejection_reasons["High reprojection error"] += 1
                        elif reason.startswith("Implausible tip depth"): rejection_reasons["Incorrect depth"] += 1
                        else: rejection_reasons[reason] += 1

                        status = f"3D REJECTED: {reason}"

                    else:
                        accepted += 1
                        tip = pose["tip"]
                        direction = pose["direction"]
                        details = (
                            f"Tip Z: {tip[2]:.2f} m | Dir Z: {direction[2]:+.2f} "
                            f"| Hand PnP RMS: {rms:.1f} px"
                        )
                        status = "3D pose accepted (not yet accuracy validated)"
                        short_end = tip + 0.15 * direction
                        start_uv = project_camera_point(tip, K, distortion)
                        end_uv = project_camera_point(short_end, K, distortion)
                        start_px = (
                            visible_pixel(start_uv, width, height)
                            if start_uv is not None else None
                        )
                        end_px = (
                            visible_pixel(end_uv, width, height)
                            if end_uv is not None else None
                        )
                        if start_px is not None and end_px is not None:
                            cv2.arrowedLine(
                                frame, start_px, end_px, (255, 0, 255),
                                3, tipLength=0.20,
                            )

                        if board_pose is not None:
                            q = board_pose["tvec"].ravel()
                            normal = board_pose["R"][:, 2]
                            denominator = float(np.dot(normal, direction))
                            if abs(denominator) < 1e-3:
                                status = "3D accepted, ray nearly parallel to board"
                            else:
                                ray_distance = float(
                                    np.dot(normal, q - tip) / denominator
                                )
                                if not np.isfinite(ray_distance) or ray_distance <= 0:
                                    status = "3D accepted, ray points away from board"
                                else:
                                    hit = tip + ray_distance * direction
                                    local = board_pose["R"].T @ (hit - q)
                                    x_mm, y_mm = local[:2] * 1000.0
                                    inside = (
                                        0 <= local[0] <= board_width
                                        and 0 <= local[1] <= board_height
                                    )
                                    status = (
                                        f"Target X={x_mm:.0f} Y={y_mm:.0f} mm "
                                        + ("INSIDE" if inside else "OUTSIDE")
                                    )
                                    # An out-of-frame target is not drawable.
                                    uv = project_camera_point(hit, K, distortion)
                                    hit_px = (
                                        visible_pixel(uv, width, height)
                                        if uv is not None else None
                                    )
                                    if hit_px is not None:
                                        color = (0, 255, 0) if inside else (0, 165, 255)
                                        cv2.circle(frame, hit_px, 10, color, -1)
                                        if tip_px is not None:
                                            cv2.line(frame, tip_px, hit_px, color, 2)

                write_line(frame, board_message, 40, (0, 220, 255))
                write_line(frame, status, 80, (0, 220, 255))
                if details: write_line(frame, details, 120)
                if raw_depth: write_line(frame, raw_depth, 160)
                write_line(frame, f"Pose frames accepted: {accepted} | rejected: {rejected}", 200)
                write_line(frame, "B = lock board | Q = quit", height - 30)
                cv2.imshow(
                    "IMX519 Pointing Target v2 (quality guarded)",
                    cv2.resize(frame, PREVIEW_SIZE),
                )

                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"): break
                if key == ord("b"):
                    board_pose, board_reason = find_board_pose(
                        raw_frame, board_points, cols, rows, K, distortion
                    )
                    if board_pose is None:
                        board_message = board_reason
                        print(board_reason)
                    else:
                        z = board_pose["tvec"].ravel()[2]
                        board_message = (
                            f"Board locked Z={z:.2f} m | RMS={board_pose['rms']:.1f} px"
                        )
                        print(board_message)
    finally:
        camera.release()
        cv2.destroyAllWindows()
    print(f"Final frame counts: accepted={accepted}, rejected={rejected}")
    print("\nRejection reasons:")
    for reason, count in rejection_reasons.most_common():
        print(f"{reason}: {count}")


if __name__ == "__main__":
    main()
