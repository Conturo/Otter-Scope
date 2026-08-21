import time
import threading
from datetime import datetime
from pathlib import Path

import cv2
import yt_dlp
from huggingface_hub import hf_hub_download
from ultralytics import YOLO


# ============================================================
# Configuration
# ============================================================

MODEL_REPO = "OceanCV/Southern_Sea_Otter_Tracking"
MODEL_FILE = "sea_otters.pt"

YOUTUBE_URL = "https://www.youtube.com/watch?v=NqOmHpwMUxs"

# How often YOLO analyzes a frame
CHECK_INTERVAL = 10

# YOLO will consider detections above this threshold
DETECTION_THRESHOLD = 0.05

# Only draw boxes above this threshold
DISPLAY_THRESHOLD = 0.30

# YouTube 720p video-only HLS stream
STREAM_FORMAT = "232"

# Save screenshots here
OUTPUT_DIR = Path("detections")
OUTPUT_DIR.mkdir(exist_ok=True)


# ============================================================
# Load Model
# ============================================================

def load_model():
    """Download and load the OceanCV sea otter model."""

    model_path = hf_hub_download(
        repo_id=MODEL_REPO,
        filename=MODEL_FILE,
    )

    print(f"Loading model: {model_path}")

    model = YOLO(model_path)

    print(f"Model classes: {model.names}")

    return model


# ============================================================
# YouTube
# ============================================================

def get_stream_url(youtube_url):
    """Resolve YouTube URL into a direct video stream URL."""

    options = {
        "format": STREAM_FORMAT,
        "quiet": True,
    }

    with yt_dlp.YoutubeDL(options) as ydl:
        info = ydl.extract_info(
            youtube_url,
            download=False,
        )

    return info["url"]


# ============================================================
# Continuous Stream Reader
# ============================================================

class LiveStream:

    def __init__(self, stream_url):

        self.stream_url = stream_url

        self.capture = None

        self.latest_frame = None

        self.lock = threading.Lock()

        self.running = False

        self.thread = None

    def start(self):

        self.capture = cv2.VideoCapture(
            self.stream_url
        )

        # Try to minimize buffering.
        self.capture.set(
            cv2.CAP_PROP_BUFFERSIZE,
            1,
        )

        if not self.capture.isOpened():

            raise RuntimeError(
                "Could not open YouTube stream."
            )

        self.running = True

        self.thread = threading.Thread(
            target=self._read_frames,
            daemon=True,
        )

        self.thread.start()

        print("Background stream reader started.")

    def _read_frames(self):

        while self.running:

            success, frame = self.capture.read()

            if not success:

                print(
                    "Stream read failed. "
                    "Retrying..."
                )

                time.sleep(0.5)

                continue

            # Keep ONLY the newest frame.
            #
            # This is the important part.
            #
            # We never build up a queue of old frames.
            with self.lock:

                self.latest_frame = frame

    def get_latest_frame(self):

        with self.lock:

            if self.latest_frame is None:
                return None

            return self.latest_frame.copy()

    def stop(self):

        self.running = False

        if self.thread is not None:

            self.thread.join(
                timeout=2
            )

        if self.capture is not None:

            self.capture.release()


# ============================================================
# Otter Detection
# ============================================================

def analyze_frame(model, frame):
    """Run YOLO on a single frame."""

    results = model(
        frame,
        conf=DETECTION_THRESHOLD,
        verbose=False,
    )

    result = results[0]

    detections = []

    if result.boxes is not None:

        for box in result.boxes:

            confidence = float(
                box.conf[0]
            )

            class_id = int(
                box.cls[0]
            )

            class_name = result.names[
                class_id
            ]

            x1, y1, x2, y2 = map(
                int,
                box.xyxy[0],
            )

            detections.append(
                {
                    "class": class_name,
                    "confidence": confidence,
                    "box": (
                        x1,
                        y1,
                        x2,
                        y2,
                    ),
                }
            )

    return detections


# ============================================================
# Draw Bounding Boxes
# ============================================================

def draw_detections(
    frame,
    detections,
):
    """Draw qualifying detections."""

    annotated = frame.copy()

    for detection in detections:

        confidence = detection[
            "confidence"
        ]

        if confidence < DISPLAY_THRESHOLD:
            continue

        x1, y1, x2, y2 = detection[
            "box"
        ]

        class_name = detection[
            "class"
        ]

        label = (
            f"{class_name} "
            f"{confidence:.1%}"
        )

        cv2.rectangle(
            annotated,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2,
        )

        cv2.putText(
            annotated,
            label,
            (
                x1,
                max(y1 - 10, 20),
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
        )

    return annotated


# ============================================================
# Detection Statistics
# ============================================================

def get_detection_stats(
    detections,
):

    confirmed = [
        detection
        for detection in detections
        if detection["confidence"]
        >= DISPLAY_THRESHOLD
    ]

    if not confirmed:

        return {
            "detected": False,
            "count": 0,
            "best_confidence": 0.0,
            "average_confidence": 0.0,
        }

    confidences = [
        detection["confidence"]
        for detection in confirmed
    ]

    return {
        "detected": True,
        "count": len(confirmed),
        "best_confidence": max(
            confidences
        ),
        "average_confidence": (
            sum(confidences)
            / len(confidences)
        ),
    }


# ============================================================
# Main
# ============================================================

def main():

    print("=" * 60)
    print("OTTERWATCH")
    print("=" * 60)

    # --------------------------------------------------------
    # Load model
    # --------------------------------------------------------

    model = load_model()

    # --------------------------------------------------------
    # Connect to YouTube
    # --------------------------------------------------------

    print("\nConnecting to YouTube...")

    stream_url = get_stream_url(
        YOUTUBE_URL
    )

    print("Stream URL acquired.")

    # --------------------------------------------------------
    # Start background stream reader
    # --------------------------------------------------------

    stream = LiveStream(
        stream_url
    )

    stream.start()

    print(
        "\nLive stream reader running."
    )

    print(
        f"YOLO scans every "
        f"{CHECK_INTERVAL} seconds."
    )

    print(
        "Press Q to quit."
    )

    # --------------------------------------------------------
    # State
    # --------------------------------------------------------

    last_detections = []

    next_detection_time = (
        time.time()
    )

    sample_number = 0

    try:

        while True:

            # ------------------------------------------------
            # Get newest available frame
            # ------------------------------------------------

            frame = (
                stream.get_latest_frame()
            )

            if frame is None:

                print(
                    "Waiting for first frame..."
                )

                time.sleep(0.1)

                continue

            current_time = (
                time.time()
            )

            # ------------------------------------------------
            # Run YOLO every 10 seconds
            # ------------------------------------------------

            if (
                current_time
                >= next_detection_time
            ):

                sample_number += 1

                timestamp = (
                    datetime.now()
                    .strftime(
                        "%Y%m%d_%H%M%S"
                    )
                )

                print("\n" + "=" * 60)

                print(
                    f"Scan #{sample_number} "
                    f"| {timestamp}"
                )

                # Analyze the CURRENT frame
                last_detections = (
                    analyze_frame(
                        model,
                        frame,
                    )
                )

                # ------------------------------------------------
                # Calculate statistics
                # ------------------------------------------------

                stats = (
                    get_detection_stats(
                        last_detections
                    )
                )

                if stats["detected"]:

                    print(
                        "🦦 OTTER DETECTED"
                    )

                    print(
                        f"   Count: "
                        f"{stats['count']}"
                    )

                    print(
                        "   Best confidence: "
                        f"{stats['best_confidence']:.1%}"
                    )

                    print(
                        "   Average confidence: "
                        f"{stats['average_confidence']:.1%}"
                    )

                else:

                    print(
                        "No qualifying "
                        "otters detected."
                    )

                # ------------------------------------------------
                # Save screenshot
                # ------------------------------------------------

                annotated = (
                    draw_detections(
                        frame,
                        last_detections,
                    )
                )

                filename = (
                    OUTPUT_DIR
                    / (
                        f"sample_"
                        f"{sample_number:04d}_"
                        f"{timestamp}.jpg"
                    )
                )

                cv2.imwrite(
                    str(filename),
                    annotated,
                )

                print(
                    f"Saved: {filename}"
                )

                # Schedule next scan
                next_detection_time = (
                    current_time
                    + CHECK_INTERVAL
                )

            # ------------------------------------------------
            # Create live display
            # ------------------------------------------------

            display_frame = (
                draw_detections(
                    frame,
                    last_detections,
                )
            )

            # ------------------------------------------------
            # Status HUD
            # ------------------------------------------------

            if last_detections:

                stats = (
                    get_detection_stats(
                        last_detections
                    )
                )

                if stats["detected"]:

                    status = (
                        f"OTTER DETECTED | "
                        f"{stats['count']} | "
                        f"{stats['best_confidence']:.0%}"
                    )

                else:

                    status = (
                        "NO QUALIFYING OTTER"
                    )

            else:

                status = (
                    "INITIALIZING..."
                )

            # Status
            cv2.putText(
                display_frame,
                status,
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 255, 0),
                2,
            )

            # Countdown
            seconds_remaining = max(
                0,
                int(
                    next_detection_time
                    - time.time()
                ),
            )

            cv2.putText(
                display_frame,
                (
                    f"Next scan: "
                    f"{seconds_remaining}s"
                ),
                (20, 75),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
            )

            # ------------------------------------------------
            # Display
            # ------------------------------------------------

            cv2.imshow(
                "OtterWatch",
                display_frame,
            )

            # Q = quit
            if (
                cv2.waitKey(1)
                & 0xFF
                == ord("q")
            ):
                break

    finally:

        print(
            "\nStopping OtterWatch..."
        )

        stream.stop()

        cv2.destroyAllWindows()


# ============================================================
# Entry Point
# ============================================================

if __name__ == "__main__":
    main()