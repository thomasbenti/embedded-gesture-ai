
import cv2
from pathlib import Path

# Directory for calibration images
OUTPUT_DIR = Path(__file__).parent / "images"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Our working IMX519 GStreamer pipeline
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

# Find the next unused image number
image_number = 1
while (OUTPUT_DIR / f"calibration_{image_number:03d}.png").exists():
    image_number += 1

print("Press S to save an image")
print("Press Q to quit")

try:
    while True:
        success, frame = camera.read()

        if not success:
            print("Failed to capture frame")
            break

        # Resize only the preview, not the saved image
        preview = cv2.resize(frame, (960, 540))

        cv2.putText(
            preview,
            "S: Save image | Q: Quit",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2,
        )

        cv2.imshow("IMX519 Calibration", preview)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("s"):
            filename = OUTPUT_DIR / f"calibration_{image_number:03d}.png"

            if not cv2.imwrite(str(filename), frame):
                raise RuntimeError(f"Could not save {filename}")

            print(f"Saved {filename.name}")
            image_number += 1

        elif key == ord("q"):
            break

finally:
    camera.release()
    cv2.destroyAllWindows()
