# Embedded Gesture AI

A computer vision project using the NVIDIA Jetson Orin Nano and
Arducam IMX519 camera to recognize hand gestures and estimate
3D pointing direction.

## Current Features

- Real-time hand tracking using MediaPipe and OpenCV
- Gesture recognition using finger joint angles
- 2D and 3D pointing direction estimation
- IMX519 camera calibration
- Experimental camera-relative hand pose estimation
- 3D pointing ray visualization

## Camera Calibration

The IMX519 was calibrated at 1920 x 1080 using 26 checkerboard
images, achieving a reprojection RMS of **0.8739 pixels**.

Calibration parameters are saved in
`calibration/imx519_calibration.npz`.

## Running

The Jetson environment uses Python 3.10, MediaPipe, and
GStreamer-enabled OpenCV.

Gesture recognition:

` .venv/bin/python src/embedded_gesture_ai/camera_test.py `

3D hand pose and pointing:

` .venv/bin/python calibration/hand_pose_test.py `

The MediaPipe hand landmark model must be downloaded separately
into `models/`.

## Future Development

- Improve 3D hand position accuracy
- Estimate physical pointing targets
- Integrate gesture recognition with robotic systems

This project is under active development.
