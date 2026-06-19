import os
from pathlib import Path

# General camera settings
CAMERA_SOURCE: str = os.getenv("CAMERA_SOURCE", "browser")

# Model settings
MODEL_PATH: str = "models/best.pt"
FALLBACK_MODEL: str = "yolo11n.pt"
CONFIDENCE: float = 0.5
IOU_THRESHOLD: float = 0.45

# Screenshot and recording settings
SAVE_SCREENSHOTS: bool = True
ENABLE_RECORDING: bool = False
SCREENSHOT_DIR: Path = Path("screenshots")
RECORDING_DIR: Path = Path("recordings")
LOG_DIR: Path = Path("logs")
DETECTIONS_CSV: Path = LOG_DIR / "detections.csv"

# Camera reconnect and performance tuning
RECONNECT_DELAY: float = 2.0
CAPTURE_WAIT: float = 0.02
MAX_FRAME_AGE_SECONDS: float = 1.0

# Video writer settings
VIDEO_CODEC: str = "mp4v"
VIDEO_FPS: int = 20
VIDEO_FRAME_SIZE: tuple[int, int] = (1280, 720)

# Display settings
WINDOW_NAME: str = "YOLO11 Live Detection"
FONT: int = 1
FONT_SCALE: float = 0.6
FONT_THICKNESS: int = 2
LINE_COLOR: tuple[int, int, int] = (255, 255, 255)

# Misc
CSV_HEADERS: list[str] = ["timestamp", "class_name", "confidence", "x1", "y1", "x2", "y2"]

# Web UI settings
ENABLE_WEB_UI: bool = True
WEBSERVER_HOST: str = "0.0.0.0"
WEBSERVER_PORT: int = 9000
ENABLE_OPENCV_WINDOW: bool = True

# Floor position detection settings
FLOOR_POSITIONS: list[dict[str, object]] = [
    {"number": 0, "center": (240, 450), "radius": 40},
    # {"number": 2019, "center": (240, 350), "radius": 40},
    # {"number": 2020, "center": (360, 350), "radius": 40},
    # {"number": 2021, "center": (480, 350), "radius": 40},
]
FLOOR_POSITION_COLOR: tuple[int, int, int] = (200, 200, 200)
FLOOR_OCCUPIED_COLOR: tuple[int, int, int] = (34, 197, 94)
FLOOR_POSITION_TEXT_COLOR: tuple[int, int, int] = (255, 255, 255)
FLOOR_POSITION_LINE_THICKNESS: int = 2
FLOOR_TRACKER_MAX_DISTANCE: float = 120.0
FLOOR_TRACKER_TIMEOUT: float = 1.5
