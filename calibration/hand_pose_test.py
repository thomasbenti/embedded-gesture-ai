import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

# Load the camera calibration
calibration = np.load("calibration/imx519_calibration.npz")
K = calibration["camera_matrix"]
distortion = calibration["distortion_coefficients"]

# Load the MediaPipe hand landmark model
model_path = Path("models/hand_landmarker.task")

options = mp.tasks.vision.HandLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(
        model_asset_path=str(model_path)
    ),
    running_mode=mp.tasks.vision.RunningMode.VIDEO,
    num_hands=1,
)

# Working IMX519 camera pipeline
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
    raise RuntimeError("Could not open IMX519")

try:
    with mp.tasks.vision.HandLandmarker.create_from_options(
        options
    ) as landmarker:

        last_timestamp = -1

        while True:
            success, frame = camera.read()

            if not success:
                break

            # IMPORTANT:
            # Do not mirror the image.
            # Our camera calibration uses original pixel coordinates.

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb
            )

            timestamp = max(
                time.monotonic_ns() // 1_000_000,
                last_timestamp + 1
            )
            last_timestamp = timestamp

            result = landmarker.detect_for_video(
                image, timestamp
            )

            if result.hand_landmarks and result.hand_world_landmarks:

                landmarks_2d = result.hand_landmarks[0]
                landmarks_3d = result.hand_world_landmarks[0]

                height, width = frame.shape[:2]

                # Convert normalized image coordinates to pixels
                image_points = np.array([
                    [p.x * width, p.y * height]
                    for p in landmarks_2d
                ], dtype=np.float64)

                # MediaPipe world landmarks are estimated in meters
                object_points = np.array([
                    [p.x, p.y, p.z]
                    for p in landmarks_3d
                ], dtype=np.float64)

                # Estimate hand pose in the camera frame
                solved, rvec, tvec = cv2.solvePnP(
                    object_points,
                    image_points,
                    K,
                    distortion,
                    flags=cv2.SOLVEPNP_ITERATIVE
                )

                if solved:
                    R, _ = cv2.Rodrigues(rvec)

                    # Landmark 6 = index PIP joint
                    # Landmark 8 = index fingertip
                    pip = object_points[6]
                    tip = object_points[8]

                    direction = R @ (tip - pip)
                    norm = np.linalg.norm(direction)

                    if norm > 1e-8:
                        direction /= norm

                        # Fingertip position in camera coordinates
                        tip_camera = R @ tip + tvec.flatten()

                        # Evaluate how well the pose matches
                        # the detected 2D landmarks
                        projected, _ = cv2.projectPoints(
                            object_points,
                            rvec,
                            tvec,
                            K,
                            distortion
                        )

                        projected = projected.reshape(-1, 2)

                        error = np.sqrt(np.mean(np.sum(
                            (projected - image_points) ** 2,
                            axis=1
                        )))

                        # Project a 3D pointing ray onto the image
                        ray_length_m = 0.15

                        # Endpoint 15 cm along the pointing direction
                        ray_end_camera = (
                            tip_camera + ray_length_m * direction
                        )

                        # Both points must be in front of the camera
                        if (
                            tip_camera[2] > 0.10
                            and ray_end_camera[2] > 0.10
                        ):
                            ray_points = np.array(
                                [tip_camera, ray_end_camera],
                                dtype=np.float64
                            )

                            # Points are already in camera coordinates
                            pixels, _ = cv2.projectPoints(
                                ray_points,
                                np.zeros(3),
                                np.zeros(3),
                                K,
                                distortion
                            )

                            start, end = [
                                tuple(np.rint(p).astype(int))
                                for p in pixels.reshape(-1, 2)
                            ]

                            cv2.arrowedLine(
                                frame,
                                start,
                                end,
                                (255, 0, 255),
                                3,
                                tipLength=0.2
                            )

                        # Display results
                        lines = [
                            "Estimated fingertip position (m): "
                            f"({tip_camera[0]:+.2f}, "
                            f"{tip_camera[1]:+.2f}, "
                            f"{tip_camera[2]:+.2f})",

                            "Camera-frame direction: "
                            f"({direction[0]:+.2f}, "
                            f"{direction[1]:+.2f}, "
                            f"{direction[2]:+.2f})",

                            f"Hand pose reprojection RMS: {error:.2f} px"
                        ]

                        for i, line in enumerate(lines):
                            cv2.putText(
                                frame,
                                line,
                                (20, 45 + i * 40),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.7,
                                (0, 255, 255),
                                2
                            )

                        # Mark the fingertip
                        tip_pixel = tuple(
                            np.rint(image_points[8]).astype(int)
                        )

                        cv2.circle(
                            frame,
                            tip_pixel,
                            8,
                            (0, 0, 255),
                            -1
                        )

            # Resize the display only
            preview = cv2.resize(frame, (960, 540))
            cv2.imshow("IMX519 Camera-Relative Hand Pose", preview)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

finally:
    camera.release()
    cv2.destroyAllWindows()
