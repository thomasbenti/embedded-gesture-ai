"""IMX519 2D pointing + live 3D MediaPipe hand visualization (no checkerboard).

Install alongside arm_hand_tracking_v2.py inside calibration/.
Run: .venv/bin/python calibration/pointing_system_v2.py
Keys: R record; L lock/unlock current arm; C clear target; Q quit.
Mouse: left-click a visible target in the preview to set a 2D validation target.

Displays 3D hand-model-local index direction and calibrated camera viewing ray.
Neither is a validated metric 3D finger pointing direction in camera coordinates.
"""
import csv
import time
from datetime import datetime
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from arm_hand_tracking_v2 import (
    ARMS, INFERENCE_SIZE, PREVIEW_SIZE, VISIBILITY_THRESHOLD,
    pixel, draw_pose, draw_hands, set_focus,
)

WINDOW = "IMX519 Demo - 2D Target + 3D Hand Model"
MAX_WRIST_GAP_PREVIEW_PX = 100.0
SIDE_SWITCH_ADVANTAGE_PX = 22.0
SIDE_SWITCH_FRAMES = 5
SIDE_MISSING_FRAMES = 8
SMOOTHING_ALPHA = 0.28  # EMA on unit directions; display only
MIN_PIP_TIP_RAY_SEPARATION_DEG = 0.8
MIN_PIP_TIP_PREVIEW_PX = 12.0
MIN_INDEX_STRAIGHTNESS_DEG = 155.0
MIN_INDEX_EXTENSION_RATIO = 1.35
LINE_EXTENSION_PREVIEW_PX = 170

FIELDS = (
    "timestamp_ms", "arm_side", "tracking_locked", "arm_switched",
    "wrist_gap_preview_px", "index_straightness_deg", "index_extension_ratio",
    "index_extended_heuristic", "pip_tip_preview_px", "pip_tip_ray_separation_deg",
    "pointing_angle_image_deg", "direction_dx", "direction_dy",
    "display_direction_dx", "display_direction_dy", "quality", "quality_reasons",
    "undistorted_pip_u_px", "undistorted_pip_v_px",
    "undistorted_tip_u_px", "undistorted_tip_v_px",
    "target_x_preview_px", "target_y_preview_px",
    "target_angular_error_deg", "target_lateral_error_px", "target_ahead",
    "target_valid", "target_reason",
    "camera_tip_ray_x", "camera_tip_ray_y", "camera_tip_ray_z",
    "hand_local_finger_x", "hand_local_finger_y", "hand_local_finger_z",
    "hand_local_finger_yaw_deg", "hand_local_finger_elevation_deg",
    "hand_3d_available",
)


def angle_degrees(a, vertex, b):
    va = np.asarray(a, dtype=float) - np.asarray(vertex, dtype=float)
    vb = np.asarray(b, dtype=float) - np.asarray(vertex, dtype=float)
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
    if denom < 1e-8:
        return float("nan")
    return float(np.degrees(np.arccos(np.clip(np.dot(va, vb) / denom, -1, 1))))


def candidates_for_frame(pose_result, hand_result, pw, ph):
    """All visible compatible arm/hand matches, with their wrist gaps."""
    if not pose_result.pose_landmarks or not hand_result.hand_landmarks:
        return []
    body = pose_result.pose_landmarks[0]
    candidates = []
    for side, (indices, _) in ARMS.items():
        joints = [body[j] for j in indices]
        if min(float(getattr(j, "visibility", 1.0)) for j in joints) < VISIBILITY_THRESHOLD:
            continue
        pose_wrist = pixel(joints[2], pw, ph)
        if pose_wrist is None:
            continue
        for hand_i, hand in enumerate(hand_result.hand_landmarks):
            pts = {j: pixel(hand[j], pw, ph) for j in (0, 5, 6, 7, 8)}
            if any(p is None for p in pts.values()):
                continue
            gap = float(np.linalg.norm(np.asarray(pts[0], dtype=float) - pose_wrist))
            if gap <= MAX_WRIST_GAP_PREVIEW_PX:
                candidates.append((gap, side, hand_i, hand, pts))
    return sorted(candidates, key=lambda c: c[0])


class ArmTracker:
    """Keep the same arm unless another side consistently fits much better."""
    def __init__(self):
        self.side = None
        self.missing = 0
        self.challenger_side = None
        self.challenger_count = 0
        self.locked = False

    def reset_challenger(self):
        self.challenger_side = None
        self.challenger_count = 0

    def choose(self, candidates):
        best = candidates[0] if candidates else None
        if self.side is None:
            if best:
                self.side = best[1]
                self.missing = 0
            return best, False
        current = next((c for c in candidates if c[1] == self.side), None)
        if current is not None:
            self.missing = 0
            if (not self.locked and best and best[1] != self.side
                    and current[0] - best[0] >= SIDE_SWITCH_ADVANTAGE_PX):
                if best[1] == self.challenger_side:
                    self.challenger_count += 1
                else:
                    self.challenger_side, self.challenger_count = best[1], 1
                if self.challenger_count >= SIDE_SWITCH_FRAMES:
                    self.side = best[1]
                    self.reset_challenger()
                    return best, True
            else:
                self.reset_challenger()
            return current, False
        self.missing += 1
        self.reset_challenger()
        if not self.locked and self.missing >= SIDE_MISSING_FRAMES and best:
            switched = best[1] != self.side
            self.side = best[1]
            self.missing = 0
            return best, switched
        return None, False


def undistorted_pixels(landmarks, width, height, K, distortion):
    pts = np.asarray([[[p.x * width, p.y * height]] for p in landmarks], dtype=np.float64)
    return cv2.undistortPoints(pts, K, distortion, P=K).reshape(-1, 2)


def unit_ray_sep_deg(landmarks, width, height, K, distortion):
    pts = np.asarray([[[p.x * width, p.y * height]] for p in landmarks], dtype=np.float64)
    xy = cv2.undistortPoints(pts, K, distortion).reshape(-1, 2)
    rays = np.column_stack((xy, np.ones(len(xy))))
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    return float(np.degrees(np.arccos(np.clip(np.dot(rays[0], rays[1]), -1, 1))))


def analyze(match, width, height, pw, ph, K, distortion):
    gap, side, _, hand, preview_pts = match
    corrected = undistorted_pixels([hand[6], hand[8]], width, height, K, distortion)
    if not np.isfinite(corrected).all():
        return None
    corrected_preview = corrected * np.array([pw / width, ph / height])
    pip, tip = corrected_preview
    vec = tip - pip
    length = float(np.linalg.norm(vec))
    if length < 1e-6:
        return None
    direction = vec / length
    ray_sep = unit_ray_sep_deg([hand[6], hand[8]], width, height, K, distortion)
    if not np.isfinite(ray_sep):
        return None
    straightness = angle_degrees(preview_pts[5], preview_pts[6], preview_pts[8])
    wrist_to_tip = float(np.linalg.norm(np.asarray(preview_pts[8]) - preview_pts[0]))
    wrist_to_mcp = float(np.linalg.norm(np.asarray(preview_pts[5]) - preview_pts[0]))
    extension_ratio = wrist_to_tip / max(wrist_to_mcp, 1e-6)
    extended = bool(np.isfinite(straightness) and straightness >= MIN_INDEX_STRAIGHTNESS_DEG
                    and extension_ratio >= MIN_INDEX_EXTENSION_RATIO)
    reasons = []
    if not extended:
        reasons.append("index not clearly extended")
    if ray_sep < MIN_PIP_TIP_RAY_SEPARATION_DEG:
        reasons.append("small camera-ray separation")
    if length < MIN_PIP_TIP_PREVIEW_PX:
        reasons.append("short projected finger")
    quality = "USABLE_2D" if not reasons else "UNCERTAIN"
    angle = float(np.degrees(np.arctan2(-direction[1], direction[0])))
    data = {
        "arm_side": side, "wrist_gap_preview_px": gap,
        "index_straightness_deg": straightness, "index_extension_ratio": extension_ratio,
        "index_extended_heuristic": extended, "pip_tip_preview_px": length,
        "pip_tip_ray_separation_deg": ray_sep, "pointing_angle_image_deg": angle,
        "direction_dx": float(direction[0]), "direction_dy": float(direction[1]),
        "quality": quality, "quality_reasons": "; ".join(reasons) if reasons else "none",
        "undistorted_pip_u_px": float(corrected[0, 0]),
        "undistorted_pip_v_px": float(corrected[0, 1]),
        "undistorted_tip_u_px": float(corrected[1, 0]),
        "undistorted_tip_v_px": float(corrected[1, 1]),
    }
    return data, pip, tip, direction


def target_measurement(tip, direction, target):
    """Angular deviation and signed perpendicular distance to a clicked IMAGE target.

    Target is specified in undistorted-preview pixels to match the pointing line.
    Positive/negative lateral errors describe the target's side of the ray.
    """
    delta = target - tip
    distance = float(np.linalg.norm(delta))
    if distance < 1e-6:
        return float("nan"), float("nan"), False
    dot = float(np.dot(delta, direction))
    cross = float(direction[0] * delta[1] - direction[1] * delta[0])
    error = float(np.degrees(np.arctan2(abs(cross), dot)))  # 0..180, 180 is behind
    return error, cross, dot > 0


def overlay(frame, lines):
    for i, line in enumerate(lines):
        y = 28 + i * 28
        cv2.putText(frame, line, (15, y), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(frame, line, (15, y), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 1, cv2.LINE_AA)



# MediaPipe Hand Landmarker world coordinates form a local model frame.
# These are not automatically aligned with the camera axes.
HAND_EDGES = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
)


def camera_ray_from_corrected_tip(data, K):
    """Pinhole camera ray from undistorted full-resolution tip pixel."""
    uv1 = np.array([data["undistorted_tip_u_px"], data["undistorted_tip_v_px"], 1.0])
    ray = np.linalg.solve(K, uv1)
    length = float(np.linalg.norm(ray))
    return ray / length if length > 1e-10 and np.isfinite(ray).all() else None


def local_hand_info(hand_result, hand_i):
    """Read 3D model-local landmarks; report index PIP-to-tip direction."""
    worlds = getattr(hand_result, "hand_world_landmarks", None)
    if not worlds or hand_i >= len(worlds):
        return None
    pts = np.array([[float(j.x), float(j.y), float(j.z)] for j in worlds[hand_i]])
    if pts.shape != (21, 3) or not np.isfinite(pts).all():
        return None
    vec = pts[8] - pts[6]
    n = float(np.linalg.norm(vec))
    if n < 1e-6:
        return None
    unit = vec / n
    yaw = float(np.degrees(np.arctan2(unit[1], unit[0])))
    elevation = float(np.degrees(np.arctan2(unit[2], np.linalg.norm(unit[:2]))))
    return pts, unit, yaw, elevation


def draw_3d_inset(preview, hand_info, camera_ray):
    """Fast OpenCV-only 3D skeleton inset; no blocking detector or matplotlib."""
    h, w = preview.shape[:2]
    panel_w, panel_h = min(330, w - 8), min(260, h - 8)
    x0, y0 = w - panel_w - 4, h - panel_h - 4
    roi = preview[y0:y0+panel_h, x0:x0+panel_w]
    roi[:] = (0.28 * roi + 0.72 * np.array([32, 30, 25])).astype(np.uint8)
    cv2.rectangle(preview, (x0, y0), (x0 + panel_w, y0 + panel_h), (140, 140, 140), 1)
    cv2.putText(preview, "3D HAND MODEL (local frame)", (x0+8, y0+19),
                cv2.FONT_HERSHEY_SIMPLEX, 0.46, (240, 240, 240), 1, cv2.LINE_AA)
    center = np.array([x0 + panel_w * .50, y0 + panel_h * .55])
    # Fixed isometric view: transforms 3D LOCAL coordinates to a 2D drawing.
    # It is NOT the camera extrinsic rotation.
    a, b = np.deg2rad(25), np.deg2rad(-30)
    Ry = np.array([[np.cos(a), 0, np.sin(a)], [0,1,0], [-np.sin(a),0,np.cos(a)]])
    Rx = np.array([[1,0,0], [0,np.cos(b),-np.sin(b)], [0,np.sin(b),np.cos(b)]])
    rot = Rx @ Ry
    def project(point, scale=1.0):
        q = rot @ point
        return tuple(np.rint(center + scale * np.array([q[0], -q[1]])).astype(int))
    for axis, color in zip(np.eye(3), ((70,70,240),(70,210,70),(245,170,50))):
        cv2.arrowedLine(preview, project(np.zeros(3)), project(axis, 65), color, 2, tipLength=.18)
    if hand_info is None:
        cv2.putText(preview, "Waiting for 3D hand model", (x0+10, y0+panel_h-37),
                    cv2.FONT_HERSHEY_SIMPLEX, .45, (150,200,255), 1, cv2.LINE_AA)
    else:
        pts, unit, yaw, elev = hand_info
        pts = pts - pts[0]  # Center geometry on the hand-model wrist.
        extent = float(np.max(np.linalg.norm(pts, axis=1)))
        scale = min(750, 83 / max(extent, .01))
        for i, j in HAND_EDGES:
            color = (0, 220, 220) if (i,j) in ((5,6),(6,7),(7,8)) else (225,185,125)
            cv2.line(preview, project(pts[i], scale), project(pts[j], scale), color, 2, cv2.LINE_AA)
        start = pts[6]
        end = start + unit * min(.12, max(extent * .6, .045))
        cv2.arrowedLine(preview, project(start, scale), project(end, scale),
                        (0,255,0), 3, cv2.LINE_AA, tipLength=.22)
        cv2.putText(preview, f"Model finger yaw {yaw:+.1f}  elev {elev:+.1f}",
                    (x0+8,y0+panel_h-35), cv2.FONT_HERSHEY_SIMPLEX,.39,(230,230,230),1,cv2.LINE_AA)
    if camera_ray is not None:
        cv2.putText(preview, "Tip camera ray XYZ: " + " ".join(f"{v:+.2f}" for v in camera_ray),
                    (x0+8,y0+panel_h-15), cv2.FONT_HERSHEY_SIMPLEX,.37,(210,210,210),1,cv2.LINE_AA)


def main():
    root = Path(__file__).resolve().parents[1]
    pose_path = root / "models/pose_landmarker_lite.task"
    hand_path = root / "models/hand_landmarker.task"
    cal_path = root / "calibration/imx519_calibration.npz"
    for path in (pose_path, hand_path, cal_path):
        if not path.is_file():
            raise FileNotFoundError(f"Missing required file: {path}")
    with np.load(cal_path) as cal:
        K = np.asarray(cal["camera_matrix"], dtype=np.float64)
        distortion = np.asarray(cal["distortion_coefficients"], dtype=np.float64)
    if K.shape != (3, 3) or not np.isfinite(K).all() or not np.isfinite(distortion).all():
        raise ValueError("Invalid camera calibration")
    print("IMPORTANT: Verify K/distortion correspond to the full 1920x1080 capture.")
    vision = mp.tasks.vision
    pose_opts = vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(pose_path)),
        running_mode=vision.RunningMode.VIDEO, num_poses=1,
    )
    hand_opts = vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(hand_path)),
        running_mode=vision.RunningMode.VIDEO, num_hands=2,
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
        raise RuntimeError("Cannot open IMX519; close other camera applications")
    outdir = root / "calibration/validation"
    outdir.mkdir(parents=True, exist_ok=True)
    output = outdir / ("pointing_system_v2_" + datetime.now().strftime("%Y%m%d_%H%M%S") + ".csv")
    tracker = ArmTracker()
    target = None
    # Read mouse input from main loop. Mouse callback doesn't access camera/MediaPipe state.
    mouse = {"clicked": None}
    def on_mouse(event, x, y, flags, userdata):
        if event == cv2.EVENT_LBUTTONDOWN:
            mouse["clicked"] = np.array([float(x), float(y)], dtype=float)
    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(WINDOW, on_mouse)
    recording = False
    recorded = 0
    last_ts = -1
    smoothed = None
    previous_side = None
    try:
        ok, first = camera.read()
        if not ok:
            raise RuntimeError("Camera opened but returned no frames")
        if (first.shape[1], first.shape[0]) != (1920, 1080):
            raise RuntimeError(f"Unexpected capture size {first.shape[1]}x{first.shape[0]}")
        set_focus()
        with (vision.PoseLandmarker.create_from_options(pose_opts) as pose_model,
              vision.HandLandmarker.create_from_options(hand_opts) as hand_model,
              output.open("w", newline="") as file):
            writer = csv.DictWriter(file, fieldnames=FIELDS)
            writer.writeheader()
            print("R: record | L: toggle arm lock | Click: target | C: clear target | Q: quit")
            while True:
                ok, frame = camera.read()
                if not ok:
                    print("Camera stopped delivering frames")
                    break
                height, width = frame.shape[:2]
                small = cv2.resize(frame, INFERENCE_SIZE)
                rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
                ts = max(time.monotonic_ns() // 1_000_000, last_ts + 1)
                last_ts = ts
                pose_result = pose_model.detect_for_video(image, ts)
                hand_result = hand_model.detect_for_video(image, ts)
                preview = cv2.resize(frame, PREVIEW_SIZE)
                ph, pw = preview.shape[:2]
                draw_pose(preview, pose_result)
                draw_hands(preview, hand_result)

                if mouse["clicked"] is not None:
                    click = mouse["clicked"]
                    mouse["clicked"] = None
                    if 0 <= click[0] < pw and 0 <= click[1] < ph:
                        # Correct clicked raw-image pixel into the same undistorted
                        # camera coordinate system used by the finger pointing line.
                        original_pixel = click * np.array([width / pw, height / ph])
                        corrected_target = cv2.undistortPoints(
                            original_pixel.reshape(1, 1, 2), K, distortion, P=K
                        ).reshape(2)
                        target = corrected_target * np.array([pw / width, ph / height])
                        print(f"Target selected at raw preview pixel ({int(click[0])}, {int(click[1])})")
                if target is not None:
                    cv2.drawMarker(preview, tuple(np.rint(target).astype(int)), (255, 0, 255),
                                   cv2.MARKER_CROSS, 25, 2)

                candidates = candidates_for_frame(pose_result, hand_result, pw, ph)
                match, switched = tracker.choose(candidates)
                result = analyze(match, width, height, pw, ph, K, distortion) if match else None
                hand_info = None
                cam_ray = None
                if result is None:
                    smoothed = None  # Never bridge tracking gaps with stale arrows.
                    lines = ["No matched, visible arm and hand", "Pointing status: UNAVAILABLE"]
                else:
                    data, pip, tip, raw_dir = result
                    hand_info = local_hand_info(hand_result, match[2])
                    cam_ray = camera_ray_from_corrected_tip(data, K)
                    data.update({
                        "hand_3d_available": hand_info is not None,
                        "hand_local_finger_x": "" if hand_info is None else float(hand_info[1][0]),
                        "hand_local_finger_y": "" if hand_info is None else float(hand_info[1][1]),
                        "hand_local_finger_z": "" if hand_info is None else float(hand_info[1][2]),
                        "hand_local_finger_yaw_deg": "" if hand_info is None else float(hand_info[2]),
                        "hand_local_finger_elevation_deg": "" if hand_info is None else float(hand_info[3]),
                        "camera_tip_ray_x": "" if cam_ray is None else float(cam_ray[0]),
                        "camera_tip_ray_y": "" if cam_ray is None else float(cam_ray[1]),
                        "camera_tip_ray_z": "" if cam_ray is None else float(cam_ray[2]),
                    })
                    if previous_side != data["arm_side"] or smoothed is None:
                        smoothed = raw_dir.copy()
                    else:
                        mixed = (1 - SMOOTHING_ALPHA) * smoothed + SMOOTHING_ALPHA * raw_dir
                        smoothed = mixed / max(float(np.linalg.norm(mixed)), 1e-8)
                    previous_side = data["arm_side"]
                    data.update({
                        "tracking_locked": tracker.locked, "arm_switched": switched,
                        "display_direction_dx": float(smoothed[0]),
                        "display_direction_dy": float(smoothed[1]),
                        "target_x_preview_px": "" if target is None else float(target[0]),
                        "target_y_preview_px": "" if target is None else float(target[1]),
                        "target_angular_error_deg": "", "target_lateral_error_px": "",
                        "target_ahead": "", "target_valid": False,
                        "target_reason": "no target" if target is None else "quality uncertain",
                    })
                    color = (0, 200, 0) if data["quality"] == "USABLE_2D" else (0, 165, 255)
                    if data["index_extended_heuristic"]:
                        endpoint = tip + LINE_EXTENSION_PREVIEW_PX * smoothed
                        cv2.arrowedLine(preview, tuple(np.rint(pip).astype(int)),
                                        tuple(np.rint(endpoint).astype(int)), color, 3,
                                        cv2.LINE_AA, tipLength=0.15)
                    if target is not None and data["quality"] == "USABLE_2D":
                        err, lateral, ahead = target_measurement(tip, raw_dir, target)
                        if np.isfinite(err):
                            data.update({"target_angular_error_deg": err,
                                         "target_lateral_error_px": lateral,
                                         "target_ahead": ahead,
                                         "target_valid": bool(ahead),
                                         "target_reason": "OK" if ahead else "target behind pointing ray"})
                    lines = [
                        f"{data['arm_side']} arm | lock {'ON' if tracker.locked else 'OFF'} | wrist gap {data['wrist_gap_preview_px']:.0f}px",
                        f"Index extended: {data['index_extended_heuristic']} | Quality: {data['quality']}",
                        f"Raw angle: {data['pointing_angle_image_deg']:+.1f} deg | ray sep: {data['pip_tip_ray_separation_deg']:.2f} deg",
                        f"Reason: {data['quality_reasons']}",
                        (f"Image target angle error: {data['target_angular_error_deg']:.1f} deg | {'AHEAD' if data['target_ahead'] else 'BEHIND'}"
                         if data["target_angular_error_deg"] != "" else f"Target: {data['target_reason']}"),
                    ]
                    if recording:
                        writer.writerow({"timestamp_ms": ts, **data})
                        recorded += 1
                        if recorded % 20 == 0:
                            file.flush()
                lines += [
                    f"CSV recording: {'ON' if recording else 'OFF'} | {recorded} rows",
                    "Click target | C clear | L lock | R record | Q quit | 3D MODEL",
                ]
                overlay(preview, lines)
                draw_3d_inset(preview, hand_info, cam_ray)
                cv2.imshow(WINDOW, preview)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q")):
                    break
                if key in (ord("r"), ord("R")):
                    recording = not recording
                    print(f"Recording {'ON' if recording else 'OFF'}")
                    file.flush()
                if key in (ord("c"), ord("C")):
                    target = None
                    print("Target cleared")
                if key in (ord("l"), ord("L")):
                    tracker.locked = not tracker.locked
                    tracker.reset_challenger()
                    print(f"Arm lock {'ON' if tracker.locked else 'OFF'} (side={tracker.side})")
    finally:
        camera.release()
        cv2.destroyAllWindows()
    print(f"CSV saved: {output} ({recorded} matched frames)")
    print("Target error is IMAGE-PLANE only. 3D hand vector uses MODEL-LOCAL coordinates; camera ray is a VIEWING RAY, not finger pointing direction.")


if __name__ == "__main__":
    main()
