import argparse
from pathlib import Path

import cv2
import numpy as np


def main():
    # ---------------------------------------
    # 1. Calibration configuration
    # ---------------------------------------
    parser = argparse.ArgumentParser()

    parser.add_argument("--cols", type=int, default=9)
    parser.add_argument("--rows", type=int, default=6)
    parser.add_argument("--square-mm", type=float, default=1.0)

    args = parser.parse_args()

    if args.cols < 2 or args.rows < 2 or args.square_mm <= 0:
        raise ValueError("Invalid checkerboard dimensions or square size")

    # Number of INTERNAL checkerboard corners
    checkerboard_size = (args.cols, args.rows)

    # Input and output directories
    image_dir = Path("calibration/images")
    output_dir = Path("calibration/detected")

    output_dir.mkdir(parents=True, exist_ok=True)

    images = sorted(
        path for path in image_dir.iterdir()
        if path.suffix.lower() in (".png", ".jpg", ".jpeg")
    )

    if not images:
        raise RuntimeError("No calibration images found")

    # ---------------------------------------
    # 2. Define checkerboard coordinates
    # ---------------------------------------
    # Every checkerboard corner has a known
    # 3D position on the flat calibration board.

    object_pattern = np.zeros(
        (args.cols * args.rows, 3),
        dtype=np.float32
    )

    object_pattern[:, :2] = np.mgrid[
        0:args.cols,
        0:args.rows
    ].T.reshape(-1, 2)

    # Scale coordinates using the square width
    object_pattern *= args.square_mm

    object_points = []
    image_points = []
    accepted_names = []

    image_size = None

    # ---------------------------------------
    # 3. Detect checkerboard corners
    # ---------------------------------------
    for path in images:
        frame = cv2.imread(str(path))

        if frame is None:
            print(f"SKIP {path.name}: unreadable image")
            continue

        height, width = frame.shape[:2]

        if image_size is None:
            image_size = (width, height)

        if (width, height) != image_size:
            print(f"SKIP {path.name}: incorrect image size")
            continue

        gray = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY
        )

        # Find corners using OpenCV
        found, corners = cv2.findChessboardCorners(
            gray,
            checkerboard_size,
            flags=(
                cv2.CALIB_CB_ADAPTIVE_THRESH
                | cv2.CALIB_CB_NORMALIZE_IMAGE
            )
        )

        if found:
            # Improve corner position accuracy
            corners = cv2.cornerSubPix(
                gray,
                corners,
                (11, 11),
                (-1, -1),
                (
                    cv2.TERM_CRITERIA_EPS
                    | cv2.TERM_CRITERIA_MAX_ITER,
                    30,
                    0.001
                )
            )
        else:
            # Alternative corner detector
            found, corners = cv2.findChessboardCornersSB(
                gray,
                checkerboard_size
            )

        if not found:
            print(f"SKIP {path.name}: checkerboard not detected")
            continue

        # Store the matching 3D and 2D points
        object_points.append(object_pattern.copy())
        image_points.append(corners)
        accepted_names.append(path.name)

        # Save visual verification image
        cv2.drawChessboardCorners(
            frame,
            checkerboard_size,
            corners,
            found
        )

        cv2.imwrite(
            str(output_dir / path.name),
            frame
        )

        print(f"OK   {path.name}")

    print(f"\nUsable images: {len(image_points)} / {len(images)}")

    if len(image_points) < 10:
        raise RuntimeError(
            "Not enough usable images. "
            "At least 10 are required."
        )

    # ---------------------------------------
    # 4. Calculate camera calibration
    # ---------------------------------------
    rms, camera_matrix, distortion, rvecs, tvecs = (
        cv2.calibrateCamera(
            object_points,
            image_points,
            image_size,
            None,
            None
        )
    )

    # ---------------------------------------
    # 5. Display calibration results
    # ---------------------------------------
    print("\n========== IMX519 CALIBRATION ==========")

    print(f"\nImages used: {len(image_points)}")
    print(f"Image resolution: {image_size}")

    print("\nCamera intrinsic matrix:")
    print(camera_matrix)

    print("\nDistortion coefficients:")
    print(distortion)

    print(f"\nReprojection RMS: {rms:.4f} pixels")

    # ---------------------------------------
    # 6. Calculate per-image reprojection error
    # ---------------------------------------
    print("\nPer-image reprojection errors:")

    for name, obj, corners, rvec, tvec in zip(
        accepted_names,
        object_points,
        image_points,
        rvecs,
        tvecs
    ):
        projected, _ = cv2.projectPoints(
            obj,
            rvec,
            tvec,
            camera_matrix,
            distortion
        )

        error = cv2.norm(
            corners,
            projected,
            cv2.NORM_L2
        ) / np.sqrt(len(corners))

        print(f"{name}: {error:.4f} pixels")

    # ---------------------------------------
    # 7. Save calibration parameters
    # ---------------------------------------
    output_file = Path(
        "calibration/imx519_calibration.npz"
    )

    np.savez(
        output_file,
        camera_matrix=camera_matrix,
        distortion_coefficients=distortion,
        image_size=np.array(image_size),
        checkerboard_size=np.array(checkerboard_size),
        square_mm=args.square_mm,
        reprojection_rms=rms
    )

    print(f"\nCalibration saved to: {output_file}")
    print("========================================")


if __name__ == "__main__":
    main()
