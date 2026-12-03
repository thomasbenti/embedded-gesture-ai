from pathlib import Path

import cv2
import numpy as np

# Load our IMX519 calibration
data = np.load("calibration/imx519_calibration.npz")

K = data["camera_matrix"]
distortion = data["distortion_coefficients"]
cols, rows = map(int, data["checkerboard_size"])
square_mm = float(data["square_mm"])

# Load a checkerboard photograph
image = cv2.imread("calibration/images/calibration_020.png")

if image is None:
    raise RuntimeError("Could not load checkerboard image")

# Locate the checkerboard's 2D image coordinates
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

found, corners = cv2.findChessboardCorners(
    gray,
    (cols, rows)
)

if found:
    corners = cv2.cornerSubPix(
        gray, corners, (11, 11), (-1, -1),
        (cv2.TERM_CRITERIA_EPS |
         cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    )
else:
    found, corners = cv2.findChessboardCornersSB(
        gray, (cols, rows)
    )

if not found:
    raise RuntimeError("Checkerboard not detected")

# Construct the physical 3D checkerboard coordinates
object_points = np.zeros(
    (cols * rows, 3), dtype=np.float32
)

object_points[:, :2] = np.mgrid[
    0:cols, 0:rows
].T.reshape(-1, 2)

object_points *= square_mm

# Estimate checkerboard position and orientation
success, rvec, tvec = cv2.solvePnP(
    object_points, corners, K, distortion
)

if not success:
    raise RuntimeError("Pose estimation failed")

# Translation of the checkerboard origin
x, y, z = tvec.flatten()
distance = np.linalg.norm(tvec)

print("\n--- Checkerboard Pose ---")
print(f"X: {x:.2f} mm")
print(f"Y: {y:.2f} mm")
print(f"Z: {z:.2f} mm")
print(f"Distance to origin: {distance:.2f} mm")
print("\nRotation vector:")
print(rvec.flatten())

# Draw the checkerboard coordinate axes
cv2.drawFrameAxes(
    image, K, distortion,
    rvec, tvec,
    square_mm * 3,
    3
)

output = Path("calibration/validation/pose_020.png")
output.parent.mkdir(parents=True, exist_ok=True)

cv2.imwrite(str(output), image)
print(f"\nSaved: {output}")
