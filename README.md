# Embedded Gesture AI

A computer vision project using the NVIDIA Jetson Orin Nano and Arducam IMX519 camera to recognize hand gestures and estimate 3D pointing direction.

## Current Features

- Real-time hand tracking with MediaPipe and OpenCV
- Gesture recognition using finger joint angles
- 2D and 3D pointing-direction estimation
- IMX519 camera calibration and lens-distortion correction
- Experimental camera-relative hand pose and pointing-ray visualization

## Camera Calibration

The IMX519 was calibrated at 1920 × 1080 using 26 checkerboard images, achieving a reprojection RMS of **0.8739 pixels**. Calibration parameters are saved in `calibration/imx519_calibration.npz`.

## Running the Project

The Jetson setup uses Python 3.10, GStreamer-enabled OpenCV, and MediaPipe. The project's dependency configuration still needs updating for a clean installation.

Run gesture recognition:

` .venv/bin/python src/embedded_gesture_ai/camera_test.py `

Run experimental 3D hand tracking:

` .venv/bin/python calibration/hand_pose_test.py `

The MediaPipe `hand_landmarker.task` model must be downloaded separately into `models/`.

## Future Development

Improve 3D position accuracy, estimate pointing targets using ray-plane intersections, and integrate the system with robotic applications.

*This project is under active development.*