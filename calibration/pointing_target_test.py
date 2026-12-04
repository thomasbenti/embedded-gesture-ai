"""Estimate where a camera-relative pointing ray meets a fixed checkerboard."""

import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

# Camera intrinsics and checkerboard dimensions from the successful calibration.
calibration = np.load("calibration/imx519_calibration.npz")
K = calibration["camera_matrix"]
distortion = calibration["distortion_coefficients"]
cols, rows = map(int, calibration["checkerboard_size"])
square_m = float(calibration["square_mm"]) / 1000.0

board_points = np.zeros((cols * rows, 3), dtype=np.float64)
board_points[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square_m
board_width = (cols - 1) * square_m
board_height = (rows - 1) * square_m


def find_board_pose(frame):
    """Return the board-to-camera rotation and translation, in meters."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    found, corners = cv2.findChessboardCorners(gray, (cols, rows))

    if found:
        corners = cv2.cornerSubPix(
            gray,
            corners,
            (11, 11),
            (-1, -1),
            (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001),
        )
    else:
        found, corners = cv2.findChessboardCornersSB(gray, (cols, rows))

    if not found:
        return None

    solved, rvec, tvec = cv2.solvePnP(
        board_points, corners, K, distortion, flags=cv2.SOLVEPNP_ITERATIVE
    )
    if not solved:
        return None

    R, _ = cv2.Rodrigues(rvec)
    return {"rvec": rvec, "tvec": tvec, "R": R}


def camera_points_to_pixels(points):
    """Project 3D points already expressed in the camera coordinate frame."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    projected, _ = cv2.projectPoints(
        points, np.zeros(3), np.zeros(3), K, distortion
    )
    return np.rint(projected.reshape(-1, 2)).astype(int)


model_path = Path("models/hand_landmarker.task")
if not model_path.is_file():
    raise RuntimeError(f"MediaPipe model not found: {model_path}")

options = mp.tasks.vision.HandLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
    running_mode=mp.tasks.vision.RunningMode.VIDEO,
    num_hands=1,
)

pipeline = (
    "nvarguscamerasrc sensor-id=0 ! "
    "video/x-raw(memory:NVMM),width=1920,height=1080,"
    "format=NV12,framerate=60/1 ! "
    "nvvidconv ! "
    "video/x-raw,format=BGRx ! "
    "videoconvert ! "
    "video/x-raw,format=BGR ! "
    "appsink drop=true max-buffers=1 sync=false"
)

camera = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)
if not camera.isOpened():
    raise RuntimeError("Could not open IMX519 camera")

board_pose = None  # Locked when the user presses B.
last_timestamp = -1

try:
    with mp.tasks.vision.HandLandmarker.create_from_options(options) as landmarker:
        while True:
            success, frame = camera.read()
            if not success:
                break

            raw_frame = frame.copy()  # Keep an unannotated image for detection.
            height, width = frame.shape[:2]

            # Board pose stays fixed between captures; camera and board must not move.
            if board_pose is not None:
                cv2.drawFrameAxes(
                    frame, K, distortion,
                    board_pose["rvec"], board_pose["tvec"],
                    3 * square_m, 3,
                )
                outline_local = np.array([
                    [0, 0, 0], [board_width, 0, 0],
                    [board_width, board_height, 0], [0, board_height, 0],
                ], dtype=np.float64)
                outline, _ = cv2.projectPoints(
                    outline_local, board_pose["rvec"],
                    board_pose["tvec"], K, distortion
                )
                cv2.polylines(
                    frame, [np.rint(outline.reshape(-1, 2)).astype(np.int32)],
                    True, (0, 200, 255), 2,
                )

            rgb = cv2.cvtColor(raw_frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            timestamp = max(time.monotonic_ns() // 1_000_000, last_timestamp + 1)
            last_timestamp = timestamp
            result = landmarker.detect_for_video(mp_image, timestamp)

            status = "Press B to lock the checkerboard plane"
            if board_pose is not None:
                status = "Board locked; point at a square (B to refresh)"

            if result.hand_landmarks and result.hand_world_landmarks:
                image_points = np.array([
                    [p.x * width, p.y * height]
                    for p in result.hand_landmarks[0]
                ], dtype=np.float64)
                hand_points = np.array([
                    [p.x, p.y, p.z]
                    for p in result.hand_world_landmarks[0]
                ], dtype=np.float64)

                solved, rvec, tvec = cv2.solvePnP(
                    hand_points, image_points, K, distortion,
                    flags=cv2.SOLVEPNP_ITERATIVE,
                )

                if solved:
                    R_hand, _ = cv2.Rodrigues(rvec)
                    tip = R_hand @ hand_points[8] + tvec.ravel()
                    direction = R_hand @ (hand_points[8] - hand_points[6])
                    magnitude = np.linalg.norm(direction)

                    if magnitude > 1e-8 and tip[2] > 0.05:
                        direction /= magnitude
                        # Compare the fingertip and PIP joint depths
                        mp_dz = (
                            result.hand_landmarks[0][8].z
                            - result.hand_landmarks[0][6].z
                        )

                        cv2.putText(
                            frame,
                            f"MediaPipe relative dZ: {mp_dz:+.4f}",
                            (20, 305),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            (255, 255, 255),
                            2
                        )
                        
                        # PIP joint position in camera coordinates
                        pip_camera = R_hand @ hand_points[6] + tvec.ravel()

                        # Depth difference in MediaPipe's original coordinate system
                        world_dz = hand_points[8, 2] - hand_points[6, 2]

                        # Depth difference after transformation to camera coordinates
                        camera_dz = tip[2] - pip_camera[2]

                        cv2.putText(
                            frame,
                            f"World dZ: {world_dz:+.4f} m",
                            (20, 225),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7, (255, 255, 255), 2
                        )

                        cv2.putText(
                            frame,
                            f"Camera dZ: {camera_dz:+.4f} m | Dir Z: {direction[2]:+.2f}",
                            (20, 265),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7, (255, 255, 255), 2
)
                        tip_px = tuple(map(int, np.rint(image_points[8])))
                        cv2.circle(frame, tip_px, 7, (255, 0, 255), -1)

                        # Show an initial 15-cm ray, even before the board is locked.
                        short_end = tip + 0.15 * direction
                        if short_end[2] > 0.05:
                            uv = camera_points_to_pixels([tip, short_end])
                            cv2.arrowedLine(
                                frame, tuple(map(int, uv[0])), tuple(map(int, uv[1])),
                                (255, 0, 255), 3, tipLength=0.2,
                            )

                        if board_pose is not None:
                            q = board_pose["tvec"].ravel()
                            normal = board_pose["R"][:, 2]
                            denominator = float(np.dot(normal, direction))
                            cv2.putText(
                                frame,
                                f"Board Z: {q[2]:.2f} m | Tip Z: {tip[2]:.2f} m | Dir Z: {direction[2]:+.2f}",
                                (20, 130), cv2.FONT_HERSHEY_SIMPLEX,
                                0.65, (255, 255, 255), 2,
                            )

                            if abs(denominator) < 1e-3:
                                status = "Ray nearly parallel to checkerboard"
                            else:
                                ray_distance = float(
                                    np.dot(normal, q - tip) / denominator
                                )
                                if ray_distance <= 0:
                                    status = "Ray points away from checkerboard"
                                else:
                                    hit_camera = tip + ray_distance * direction
                                    local = board_pose["R"].T @ (hit_camera - q)
                                    x_mm = local[0] * 1000.0
                                    y_mm = local[1] * 1000.0
                                    inside = (
                                        0 <= local[0] <= board_width
                                        and 0 <= local[1] <= board_height
                                    )
                                    status = (
                                        f"Target: X={x_mm:.0f} mm, Y={y_mm:.0f} mm "
                                        + ("INSIDE grid" if inside else "OUTSIDE grid")
                                    )
                                    if hit_camera[2] > 0.05:
                                        pixel = camera_points_to_pixels([hit_camera])[0]

                                        # Only draw intersections visible in the camera image
                                        if 0 <= pixel[0] < width and 0 <= pixel[1] < height:
                                            hit_px = (int(pixel[0]), int(pixel[1]))

                                            color = (0, 255, 0) if inside else (0, 165, 255)

                                            cv2.line(frame, tip_px, hit_px, color, 2)
                                            cv2.circle(frame, hit_px, 10, color, -1)

                        cv2.putText(
                            frame, f"Estimated fingertip Z: {tip[2]:.2f} m",
                            (20, 86), cv2.FONT_HERSHEY_SIMPLEX,
                            0.75, (255, 255, 255), 2,
                        )

            cv2.putText(
                frame, status, (20, 44), cv2.FONT_HERSHEY_SIMPLEX,
                0.75, (0, 255, 255), 2,
            )
            cv2.putText(
                frame, "B = lock board | Q = quit", (20, height - 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2,
            )
            cv2.imshow("IMX519 Pointing Target Test", cv2.resize(frame, (1280, 720)))

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("b"):
                board_pose = find_board_pose(raw_frame)
                if board_pose is None:
                    print("Could not detect checkerboard. Keep all 9x6 corners visible.")
                else:
                    z_m = board_pose["tvec"].ravel()[2]
                    print(f"Checkerboard locked at Z = {z_m:.3f} m")
finally:
    camera.release()
    cv2.destroyAllWindows()
