# Embedded Gesture AI

A real-time computer vision project using the **NVIDIA Jetson Orin Nano** and **Arducam IMX519 camera** to recognize hand gestures, track human arm and hand movement, and investigate 3D pointing direction estimation.

The project combines MediaPipe, OpenCV, and camera calibration techniques to develop a vision-based interface for future robotic systems.

## Hardware

- **NVIDIA Jetson Orin Nano** — Embedded AI processing platform
- **Arducam IMX519 (16 MP)** — MIPI CSI camera
- **Monocular RGB camera setup** — No dedicated depth sensor required for the current demonstration

## Current Features

- Real-time hand and arm tracking using MediaPipe and OpenCV
- Gesture recognition based on finger joint angles and extension
- Camera-calibrated 2D pointing direction estimation
- Live 3D hand skeleton visualization
- MediaPipe-based 3D finger-direction estimation
- Camera-relative fingertip viewing rays
- Temporal smoothing and stable arm tracking
- Interactive target selection and 2D angular error measurement
- CSV logging for experimental validation

## Real-Time 3D Pointing Demo

The current demonstration integrates hand tracking, camera calibration, and 3D visualization into a single real-time application.

The system tracks the user's arm and hand, determines whether the index finger is extended, and displays the pointing direction alongside a live 3D hand model.

**Demo capabilities:**

1. Detect and track an extended index finger.
2. Display a live 2D pointing arrow over the camera image.
3. Visualize the hand skeleton and index finger direction in 3D.
4. Calculate a calibrated camera viewing ray toward the fingertip.
5. Select an image target and measure pointing alignment.
6. Record tracking and pointing measurements for analysis.

Run the demonstration:

```bash
.venv/bin/python calibration/3D_pointing_demo.py
```

**Current limitation:** The 3D hand model is inferred from a single RGB camera using MediaPipe. Its hand-local finger direction is not yet a validated metric 3D pointing direction in camera coordinates. Target alignment measurements currently evaluate the projected 2D pointing direction.

## Camera Calibration

The Arducam IMX519 was calibrated at a resolution of **1920 × 1080** using 26 checkerboard images and OpenCV's camera calibration tools.

The calibration achieved a reprojection RMS error of **0.8739 pixels**.

The calibration process estimates:

- Camera intrinsic matrix
- Focal lengths and principal point
- Lens distortion coefficients

The resulting parameters are stored in:

```text
calibration/imx519_calibration.npz
```

These parameters allow detected image landmarks to be undistorted and converted into normalized camera viewing rays.

The checkerboard is not required during normal operation of the 3D pointing demonstration.

## Experimental Development

Several approaches have been investigated to improve pointing-direction estimation.

### Hand and Arm Tracking

MediaPipe Pose and Hand Landmarker models are used to identify arm joints and 21 hand landmarks.

Arm-to-hand matching associates the detected hand with the corresponding body landmarks, while temporal tracking reduces unnecessary arm switching.

### 3D Hand Pose Estimation

Experimental methods use MediaPipe's estimated 3D hand landmarks and OpenCV's Perspective-n-Point (PnP) algorithms to investigate camera-relative hand pose.

These methods remain under development because hand geometry estimates and depth measurements can vary with orientation.

### Pointing Direction and Foreshortening

Controlled experiments examined three pointing orientations:

- Toward the camera
- Sideways relative to the camera
- Away from the camera

The experiments demonstrated significant perspective foreshortening when the index finger points approximately along the camera's viewing direction.

These findings are being used to identify unreliable observations and improve future 3D pointing estimates.

## Running the Project

The Jetson development environment uses Python 3.10, MediaPipe, OpenCV with GStreamer support, and the NVIDIA Jetson camera pipeline.

From the project directory:

**Camera and gesture recognition test**

```bash
.venv/bin/python src/embedded_gesture_ai/camera_test.py
```

**Experimental hand pose estimation**

```bash
.venv/bin/python calibration/hand_pose_test.py
```

**Real-time 3D pointing demonstration**

```bash
.venv/bin/python calibration/3D_pointing_demo.py
```

The required MediaPipe model files must be downloaded separately into `models/`. Camera calibration files must also be available locally for scripts that require them.

## Future Development

- Improve monocular 3D hand pose and depth estimation
- Transform finger-direction estimates into the camera coordinate frame
- Validate 3D pointing accuracy against known physical targets
- Investigate stereo cameras and depth sensing
- Integrate pointing-based commands with ROS 2 and robotic systems
- Develop gesture-based control for robotic manipulators and mobile robots

## Project Status

**Active Development — Working Real-Time Demonstration**

Real-time hand tracking, gesture detection, calibrated 2D pointing, and 3D hand visualization have been demonstrated on the Jetson Orin Nano.

Current research focuses on improving the accuracy and reliability of physical 3D pointing-direction estimation.
