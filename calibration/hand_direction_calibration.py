"""Collect labeled IMX519 hand-pointing directions for depth-sign diagnosis.

Run on the Jetson from the embedded-gesture-ai project root.
Keys: 1=away, 2=toward, 3=left, 4=right, 5=up, 6=down, q=quit.
"""

import csv
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

# These are approximate, user-supplied ground-truth directions in the
# OpenCV camera frame: +X right, +Y down, +Z away from the camera.
DIRECTIONS = {
    ord("1"): ("away", (0, 0, 1)),
    ord("2"): ("toward", (0, 0, -1)),
    ord("3"): ("left", (-1, 0, 0)),
    ord("4"): ("right", (1, 0, 0)),
    ord("5"): ("up", (0, -1, 0)),
    ord("6"): ("down", (0, 1, 0)),
}
SAMPLES_PER_DIRECTION = 25
FOCUS_POSITION = 250

root = Path.cwd()
calibration_path = root / "calibration/imx519_calibration.npz"
model_path = root / "models/hand_landmarker.task"
if not calibration_path.is_file() or not model_path.is_file():
    raise SystemExit("Run from project root; calibration .npz or MediaPipe .task is missing")

calibration = np.load(calibration_path)
K = calibration["camera_matrix"]
distortion = calibration["distortion_coefficients"]

output_dir = root / "calibration/validation"
output_dir.mkdir(parents=True, exist_ok=True)
output_path = output_dir / (
    "hand_direction_" + datetime.now().strftime("%Y%m%d_%H%M%S") + ".csv"
)
fields = [
    "direction_label", "timestamp_ms", "normalized_dz", "world_dz_m",
    "camera_dz_m", "camera_dx", "camera_dy", "camera_dir_z",
    "tip_z_m", "pnp_reprojection_px", "expected_alignment",
]

options = mp.tasks.vision.HandLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
    running_mode=mp.tasks.vision.RunningMode.VIDEO,
    num_hands=1,
)

# Keep exactly the 1920x1080, 60-fps capture configuration used previously.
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
    raise RuntimeError("Could not open IMX519; run from Jetson's graphical desktop")

# Focus control works on I2C bus 10 while the camera is streaming.
# A failure here does not prevent collecting data; set focus manually instead.
try:
    focus_repo = Path.home() / "projects/Jetson_IMX519_Focus_Example"
    sys.path.insert(0, str(focus_repo))
    from Focuser import Focuser

    focuser = Focuser(10)
    focuser.set(Focuser.OPT_FOCUS, FOCUS_POSITION)
    print(f"Lens focus set to {FOCUS_POSITION}")
except Exception as exc:
    print(f"Could not set focus automatically: {exc}")
    print(f"Set lens focus to {FOCUS_POSITION} manually if needed")

recording_label = None
captured = 0
last_timestamp = -1
samples = []

print("\nKeys: 1 AWAY | 2 TOWARD | 3 LEFT | 4 RIGHT | 5 UP | 6 DOWN | Q quit")
print("Hold a pointing gesture steady, then press its key to collect 25 frames.")
print(f"Results will be saved to {output_path}\n")

try:
    with output_path.open("w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fields)
        writer.writeheader()

        with mp.tasks.vision.HandLandmarker.create_from_options(options) as landmarker:
            while True:
                ok, frame = camera.read()
                if not ok:
                    print("Camera stopped returning frames")
                    break

                height, width = frame.shape[:2]
                image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
                )
                timestamp_ms = max(
                    time.monotonic_ns() // 1_000_000, last_timestamp + 1
                )
                last_timestamp = timestamp_ms
                result = landmarker.detect_for_video(image, timestamp_ms)
                status = "Show one hand with index finger extended"

                if result.hand_landmarks and result.hand_world_landmarks:
                    normalized_landmarks = result.hand_landmarks[0]
                    image_points = np.array(
                        [[p.x * width, p.y * height] for p in normalized_landmarks],
                        dtype=np.float64,
                    )
                    hand_points = np.array(
                        [[p.x, p.y, p.z] for p in result.hand_world_landmarks[0]],
                        dtype=np.float64,
                    )
                    # solvePnP maps the estimated hand geometry to camera coordinates.
                    solved, rvec, tvec = cv2.solvePnP(
                        hand_points, image_points, K, distortion,
                        flags=cv2.SOLVEPNP_ITERATIVE,
                    )
                    if solved:
                        R, _ = cv2.Rodrigues(rvec)
                        finger_world = hand_points[8] - hand_points[6]
                        finger_camera = R @ finger_world
                        length = np.linalg.norm(finger_camera)
                        tip_camera = R @ hand_points[8] + tvec.ravel()

                        if length > 1e-7 and tip_camera[2] > 0.05:
                            finger_direction = finger_camera / length
                            projected, _ = cv2.projectPoints(
                                hand_points, rvec, tvec, K, distortion
                            )
                            projected = projected.reshape(-1, 2)
                            reprojection_px = float(np.sqrt(np.mean(np.sum(
                                (projected - image_points) ** 2, axis=1
                            ))))
                            normalized_dz = float(
                                normalized_landmarks[8].z - normalized_landmarks[6].z
                            )
                            world_dz = float(finger_world[2])
                            camera_dz = float(finger_camera[2])

                            pip_px = tuple(np.rint(image_points[6]).astype(int))
                            tip_px = tuple(np.rint(image_points[8]).astype(int))
                            cv2.line(frame, pip_px, tip_px, (255, 0, 255), 4)
                            cv2.circle(frame, tip_px, 7, (0, 255, 255), -1)

                            lines = [
                                f"Normalized dZ: {normalized_dz:+.4f}",
                                f"World dZ: {world_dz:+.4f} m",
                                f"Camera dZ: {camera_dz:+.4f} m",
                                f"Camera direction: {finger_direction[0]:+.2f}, "
                                f"{finger_direction[1]:+.2f}, {finger_direction[2]:+.2f}",
                                f"PnP error: {reprojection_px:.1f} px",
                            ]
                            for i, line in enumerate(lines):
                                cv2.putText(
                                    frame, line, (25, 105 + i * 37),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                                    (255, 255, 255), 2,
                                )
                            status = "Hand detected; ready to record"

                            if recording_label is not None:
                                expected = next(
                                    np.array(direction, dtype=float)
                                    for label, direction in DIRECTIONS.values()
                                    if label == recording_label
                                )
                                row = {
                                    "direction_label": recording_label,
                                    "timestamp_ms": timestamp_ms,
                                    "normalized_dz": normalized_dz,
                                    "world_dz_m": world_dz,
                                    "camera_dz_m": camera_dz,
                                    "camera_dx": float(finger_direction[0]),
                                    "camera_dy": float(finger_direction[1]),
                                    "camera_dir_z": float(finger_direction[2]),
                                    "tip_z_m": float(tip_camera[2]),
                                    "pnp_reprojection_px": reprojection_px,
                                    "expected_alignment": float(np.dot(finger_direction, expected)),
                                }
                                writer.writerow(row)
                                csv_file.flush()
                                samples.append(row)
                                captured += 1
                                status = f"RECORDING {recording_label.upper()}: {captured}/{SAMPLES_PER_DIRECTION}"
                                if captured >= SAMPLES_PER_DIRECTION:
                                    print(f"Recorded {captured} samples: {recording_label}")
                                    recording_label = None
                                    captured = 0

                cv2.putText(
                    frame, status, (25, 43), cv2.FONT_HERSHEY_SIMPLEX,
                    0.9, (0, 255, 255), 2,
                )
                cv2.putText(
                    frame, "1 Away  2 Toward  3 Left  4 Right  5 Up  6 Down  Q Quit",
                    (25, height - 35), cv2.FONT_HERSHEY_SIMPLEX,
                    0.75, (255, 255, 255), 2,
                )
                cv2.imshow("IMX519 Hand Direction Calibration", cv2.resize(frame, (1280, 720)))
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key in DIRECTIONS:
                    recording_label = DIRECTIONS[key][0]
                    captured = 0
                    print(f"Recording: {recording_label} (hold steady)")
finally:
    camera.release()
    cv2.destroyAllWindows()

print("\n--- Results ---")
for label, _ in DIRECTIONS.values():
    group = [s for s in samples if s["direction_label"] == label]
    if not group:
        continue
    dz = np.array([s["camera_dir_z"] for s in group])
    alignment = np.array([s["expected_alignment"] for s in group])
    rms = np.array([s["pnp_reprojection_px"] for s in group])
    print(
        f"{label:>7}: {len(group):2d} frames, "
        f"median Dir Z={np.median(dz):+.3f}, "
        f"expected-axis agreement={np.mean(alignment > 0) * 100:.0f}%, "
        f"median PnP error={np.median(rms):.1f} px"
    )
print(f"CSV saved: {output_path}")
