import threading
import time
import json
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import cv2
import yt_dlp
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from ultralytics import YOLO

# ============================================================
# Configuration
# ============================================================

CHECK_INTERVAL = 20

DETECTION_THRESHOLD = 0.25
DISPLAY_THRESHOLD = 0.35

# YouTube format 232 = 1280x720, video-only HLS
STREAM_FORMAT = "232"

OUTPUT_DIR = Path("detections")
OUTPUT_DIR.mkdir(exist_ok=True)

AUTO_SWITCH_MARGIN = 0.05

# ============================================================
# Feed
# ============================================================

@dataclass
class Feed:
    """
    Represents one OtterWatch video feed.

    Configuration:
        name
        youtube_url
        video_mode

    Runtime state:
        detected
        otter_count
        confidence values
        scan timestamps
        status
        screenshot
    """

    name: str
    youtube_url: str
    video_mode: str = "youtube_live"

    detected: bool = False
    otter_count: int = 0
    best_confidence: float = 0.0
    average_confidence: float = 0.0

    last_scan: str | None = None
    next_scan: float | None = None

    status: str = "STARTING"

    screenshot: str | None = None
    error: str | None = None

    def to_dict(self):
        """Convert the feed into JSON-friendly data."""

        return asdict(self)
    def score(self) -> float:
        """
        Calculate how attractive this feed is for auto-selection.

        A feed without a qualifying otter gets a score of 0.

        Multiple otters provide a modest bonus, but confidence
        remains the dominant factor.
        """
        if not self.detected:
            return 0.0

        # Confidence is the primary factor.
        score = self.best_confidence

        # Small bonus for additional otters.
        if self.otter_count > 1:
            score += min(
                0.15,
                (self.otter_count - 1) * 0.05
            )

        return min(score, 1.0)
        

# ============================================================
# Feeds
# ============================================================

FEEDS_CONFIG = Path("config/feeds.json")

def load_feeds():
    """Load Feed objects from config/feeds.json."""

    with open(
        FEEDS_CONFIG,
        "r",
        encoding="utf-8",
    ) as file:

        feed_data = json.load(file)

    return [
        Feed(
            name=feed["name"],
            youtube_url=feed["youtube_url"],
            video_mode=feed.get(
                "video_mode",
                "youtube_live",
            ),
        )
        for feed in feed_data
    ]

FEEDS = load_feeds()

auto_detection_enabled = True

current_feed_id = FEEDS[0].name

selection_lock = threading.Lock()

# ============================================================
# Feed Selection
# ============================================================

def get_feed(feed_name):
    """Return a Feed object by name."""

    for feed in FEEDS:

        if feed.name == feed_name:
            return feed

    return None

def set_current_feed(feed_name):
    """Manually select the current feed."""

    global current_feed_id

    feed = get_feed(feed_name)

    if feed is None:
        return False

    with selection_lock:
        current_feed_id = feed.name

    print(
        f"Current feed changed to: "
        f"{feed.name}"
    )

    return True

def get_current_feed():
    """Return the currently selected Feed."""

    with selection_lock:
        selected_name = current_feed_id

    return get_feed(selected_name)

def select_best_feed():
    """
    Select the best feed when automatic detection is enabled.

    A new feed must beat the current feed by at least
    AUTO_SWITCH_MARGIN before we switch.
    """

    global current_feed_id

    with selection_lock:

        if not auto_detection_enabled:
            return

        current_feed = get_feed(
            current_feed_id
        )

        if current_feed is None:
            return

    # --------------------------------------------------------
    # Find the best detected feed
    # --------------------------------------------------------

    with state_lock:

        candidates = [
            feed
            for feed in FEEDS
            if feed.detected
        ]

        if not candidates:
            return

        best_feed = max(
            candidates,
            key=lambda feed: feed.score()
        )

        best_score = best_feed.score()

        current_score = (
            current_feed.score()
            if current_feed
            else 0.0
        )

    # --------------------------------------------------------
    # Already watching the best feed
    # --------------------------------------------------------

    if current_feed is not None:
        if best_feed.name == current_feed.name:
            return

    # --------------------------------------------------------
    # First detected feed gets priority
    # --------------------------------------------------------

    if current_feed is None:
        set_current_feed(
            best_feed.name
        )
        return

    # --------------------------------------------------------
    # Current feed has no otter
    # --------------------------------------------------------

    if current_score == 0:

        print(
            f"AUTO SWITCH: "
            f"{current_feed.name} → "
            f"{best_feed.name} "
            f"({best_score:.1%})"
        )

        set_current_feed(
            best_feed.name
        )

        return

    # --------------------------------------------------------
    # Switch only if the new feed is significantly better
    # --------------------------------------------------------

    improvement = (
        best_score - current_score
    )

    if improvement >= AUTO_SWITCH_MARGIN:

        print(
            f"AUTO SWITCH: "
            f"{current_feed.name} "
            f"({current_score:.1%}) → "
            f"{best_feed.name} "
            f"({best_score:.1%})"
        )

        set_current_feed(
            best_feed.name
        )
        
def auto_selection_worker():
    """
    Periodically evaluate all feeds and switch to the
    strongest feed when Auto Detection is enabled.
    """

    while True:

        try:
            select_best_feed()

        except Exception as e:

            print(
                f"Auto-selection error: {e}"
            )

        time.sleep(
            CHECK_INTERVAL
        )

# ============================================================
# FastAPI
# ============================================================

app = FastAPI(
    title="OtterWatch"
)

templates = Jinja2Templates(
    directory="templates"
)

# ============================================================
# Thread synchronization
# ============================================================

state_lock = threading.Lock()

# ============================================================
# Model
# ============================================================

def load_model():
    """Load the local OceanCV sea otter model."""

    print("Loading sea otter model...")

    model_path = Path("models/sea_otters.pt")

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found: {model_path}"
        )

    print(f"Model: {model_path}")

    model = YOLO(str(model_path))

    print(
        f"Classes: {model.names}"
    )

    return model

model = None
model_lock = threading.Lock()

# ============================================================
# YouTube
# ============================================================

def get_stream_url(youtube_url):
    """
    Resolve a YouTube URL to a direct video stream URL.
    """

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

def get_latest_frame(cap):
    """
    Advance through the video stream and return the newest
    available frame.

    grab() advances the stream without copying the decoded
    image into Python. retrieve() is only called when we
    actually need a frame for detection.
    """

    if not cap.grab():
        return False, None

    success, frame = cap.retrieve()

    return success, frame

# ============================================================
# Detection
# ============================================================

def analyze_frame(model, frame):
    """
    Run the YOLO detector on one frame.

    Returns a list of detections.
    """

    results = model(
        frame,
        conf=DETECTION_THRESHOLD,
        verbose=False,
    )

    result = results[0]

    detections = []

    if result.boxes is None:
        return detections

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
# Drawing
# ============================================================

def draw_detections(
    frame,
    detections,
):
    """
    Draw only detections above DISPLAY_THRESHOLD.
    """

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

        label = (
            f"{detection['class']} "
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
# Update Feed State
# ============================================================

def update_feed_detection(
    feed,
    detections,
):
    """
    Update the Feed object using the latest YOLO results.
    """

    confirmed = [
        detection
        for detection in detections
        if detection["confidence"]
        >= DISPLAY_THRESHOLD
    ]

    if confirmed:

        confidences = [
            detection["confidence"]
            for detection in confirmed
        ]

        feed.detected = True

        feed.otter_count = len(
            confirmed
        )

        feed.best_confidence = max(
            confidences
        )

        feed.average_confidence = (
            sum(confidences)
            / len(confidences)
        )

        feed.status = (
            "OTTER DETECTED"
        )

    else:

        feed.detected = False

        feed.otter_count = 0

        feed.best_confidence = 0.0

        feed.average_confidence = 0.0

        feed.status = (
            "NO OTTER DETECTED"
        )

# ============================================================
# Screenshot
# ============================================================

def save_detection_image(
    feed,
    frame,
    detections,
):
    """
    Save an annotated detection screenshot.
    """

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    safe_name = (
        feed.name
        .lower()
        .replace(" ", "_")
    )

    annotated = draw_detections(
        frame,
        detections,
    )

    filename = (
        OUTPUT_DIR
        / (
            f"{safe_name}_"
            f"{timestamp}.jpg"
        )
    )

    cv2.imwrite(
        str(filename),
        annotated,
    )

    feed.screenshot = str(
        filename
    )

# ============================================================
# Live Feed Worker
# ============================================================

def run_live_detection(feed):
    """
    Continuously consume a live YouTube feed.

    The stream is kept current, but YOLO only runs once every
    CHECK_INTERVAL seconds.
    """

    print(
        f"\n[{feed.name}] "
        "Starting..."
    )

    cap = None

    try:

        # ----------------------------------------------------
        # Resolve YouTube stream
        # ----------------------------------------------------

        print(
            f"[{feed.name}] "
            "Resolving YouTube stream..."
        )

        stream_url = get_stream_url(
            feed.youtube_url
        )

        print(
            f"[{feed.name}] "
            "Stream URL acquired."
        )

        # ----------------------------------------------------
        # Open stream
        # ----------------------------------------------------

        cap = cv2.VideoCapture(
            stream_url
        )

        if not cap.isOpened():

            raise RuntimeError(
                "Could not open stream."
            )

        print(
            f"[{feed.name}] "
            "Connected."
        )

        # Try to minimize OpenCV's internal frame buffer.
        # Some backends ignore this setting, so it is not
        # required for the program to work.
        cap.set(
            cv2.CAP_PROP_BUFFERSIZE,
            1
        )

        # ----------------------------------------------------
        # Timing
        # ----------------------------------------------------

        next_scan_time = time.time()

        # ----------------------------------------------------
        # Main stream loop
        # ----------------------------------------------------

        while True:

            # ----------------------------------------------
            # Advance the stream
            # ----------------------------------------------

            success = cap.grab()

            if not success:

                print(
                    f"[{feed.name}] "
                    "Failed to advance stream."
                )

                with state_lock:

                    feed.status = (
                        "STREAM ERROR"
                    )

                    feed.error = (
                        "Failed to advance video stream."
                    )

                time.sleep(2)

                continue

            # ----------------------------------------------
            # Only retrieve a frame when we need one
            # ----------------------------------------------

            current_time = time.time()

            if current_time < next_scan_time:

                continue

            # ----------------------------------------------
            # Retrieve the newest frame
            # ----------------------------------------------

            success, frame = cap.retrieve()

            if not success or frame is None:

                print(
                    f"[{feed.name}] "
                    "Failed to retrieve frame."
                )

                next_scan_time = (
                    time.time() + 1
                )

                continue

            # ----------------------------------------------
            # Run detection
            # ----------------------------------------------

            scan_start = time.time()

            with model_lock:

                detections = analyze_frame(
                    model,
                    frame,
                )

            # ----------------------------------------------
            # Update Feed state
            # ----------------------------------------------

            with state_lock:

                update_feed_detection(
                    feed,
                    detections,
                )

                feed.last_scan = (
                    datetime.now().isoformat()
                )

                feed.error = None

            # ----------------------------------------------
            # Save screenshot
            # ----------------------------------------------

            # Uncomment if you want to save every
            # detection screenshot again.

            # with state_lock:
            #
            #     save_detection_image(
            #         feed,
            #         frame,
            #         detections,
            #     )

            # ----------------------------------------------
            # Calculate next scan
            # ----------------------------------------------

            elapsed = (
                time.time()
                - scan_start
            )

            next_scan_time = (
                time.time()
                + max(
                    0,
                    CHECK_INTERVAL
                    - elapsed,
                )
            )

            with state_lock:

                feed.next_scan = (
                    next_scan_time
                )

            # ----------------------------------------------
            # Logging
            # ----------------------------------------------

            with state_lock:

                print(
                    f"[{feed.name}] "
                    f"Otters={feed.otter_count} | "
                    f"Best="
                    f"{feed.best_confidence:.1%}"
                )

    except Exception as e:

        print(
            f"[{feed.name}] ERROR: {e}"
        )

        with state_lock:

            feed.status = "ERROR"

            feed.error = str(e)

    finally:

        if cap is not None:

            cap.release()

# ============================================================
# Start All Feeds
# ============================================================

def start_all_feeds():
    """
    Start one background worker for every Feed object.
    """

    for feed in FEEDS:

        thread = threading.Thread(
            target=run_live_detection,
            args=(feed,),
            daemon=True,
            name=feed.name,
        )

        thread.start()

        print(
            f"Started worker: "
            f"{feed.name}"
        )

# ============================================================
# FastAPI Startup
# ============================================================

@app.on_event("startup")
def startup_event():

    global model

    model = load_model()

    start_all_feeds()

    auto_thread = threading.Thread(
        target=auto_selection_worker,
        daemon=True,
        name="AutoSelector",
    )

    auto_thread.start()

    print(
        "Auto-selection worker started."
    )

# ============================================================
# Web Routes
# ============================================================

@app.get(
    "/",
    response_class=HTMLResponse,
)
async def home(
    request: Request
):

    return templates.TemplateResponse(
        request=request,
        name="index.html",
    )

@app.get("/api/status")
async def status():

    with state_lock:
        feed_data = [
            feed.to_dict()
            for feed in FEEDS
        ]

    current_feed = get_current_feed()

    return {
        "feeds": feed_data,
        "current_feed": (
            current_feed.name
            if current_feed
            else None
        ),
        "auto_detection": (
            auto_detection_enabled
        ),
    }
    
@app.post("/api/auto-detection")
async def set_auto_detection(request: Request):

    global auto_detection_enabled

    enabled = await request.json()

    auto_detection_enabled = bool(enabled)

    print(
        "Auto detection:",
        "ON" if auto_detection_enabled else "OFF",
    )

    return {
        "auto_detection": auto_detection_enabled
    }

@app.post("/api/select-feed")
async def select_feed(feed_name: str):

    success = set_current_feed(
        feed_name
    )

    if not success:

        return {
            "success": False,
            "error": (
                f"Feed not found: {feed_name}"
            ),
        }

    return {
        "success": True,
        "current_feed": feed_name,
    }

# ============================================================
# Run:
#
# py -3.11 -m uvicorn main:app --reload
# ============================================================
