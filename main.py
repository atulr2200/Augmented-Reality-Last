import base64
import csv
import html
import io
import logging
import random
import re
import threading
import time
import zlib
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from math import hypot
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional, Set, Tuple

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from starlette.requests import ClientDisconnect
from ultralytics import YOLO
import uvicorn
from fastapi.staticfiles import StaticFiles
import config

from fastapi.middleware.cors import CORSMiddleware


class CameraStatus:
    CONNECTED = "CONNECTED"
    DISCONNECTED = "DISCONNECTED"
    RECONNECTING = "RECONNECTING"


class VideoCaptureThread(threading.Thread):
    def __init__(self, source: str) -> None:
        super().__init__(daemon=True)
        self.source = source
        self.capture: Optional[cv2.VideoCapture] = None
        self.latest_frame: Optional[np.ndarray] = None
        self.latest_timestamp: float = 0.0
        self.status: str = CameraStatus.DISCONNECTED
        self.lock = threading.Lock()
        self.stop_event = threading.Event()

    def run(self) -> None:
        logging.info("Starting video capture thread for source: %s", self.source)
        while not self.stop_event.is_set():
            if self.capture is None or not self.capture.isOpened():
                self._reconnect()
                continue

            ret, frame = self.capture.read()
            if not ret or frame is None:
                logging.warning("Frame read failed, reconnecting camera")
                self._reconnect()
                continue

            with self.lock:
                self.latest_frame = frame
                self.latest_timestamp = time.time()
                self.status = CameraStatus.CONNECTED

            time.sleep(config.CAPTURE_WAIT)

        logging.info("Stopping video capture thread")
        self._release()

    def _reconnect(self) -> None:
        self.status = CameraStatus.RECONNECTING
        logging.info("Attempting reconnect to camera source: %s", self.source)
        self._release()
        time.sleep(config.RECONNECT_DELAY)

        self.capture = cv2.VideoCapture(self.source)
        if self.capture.isOpened():
            logging.info("Camera reconnected successfully")
            self.status = CameraStatus.CONNECTED
        else:
            logging.error("Failed to open camera source: %s", self.source)
            self.status = CameraStatus.DISCONNECTED
            self._release()

    def _release(self) -> None:
        if self.capture is not None:
            self.capture.release()
            self.capture = None

    def get_frame(self) -> Tuple[Optional[np.ndarray], float, str]:
        with self.lock:
            return self.latest_frame.copy() if self.latest_frame is not None else None, self.latest_timestamp, self.status

    def stop(self) -> None:
        self.stop_event.set()


class YoloProcessor(threading.Thread):
    def __init__(self, model_path: str, confidence: float, iou: float) -> None:
        super().__init__(daemon=True)
        self.model_path = model_path
        self.confidence = confidence
        self.iou = iou
        self.model = self._load_model()
        self.latest_frame: Optional[np.ndarray] = None
        self.latest_timestamp: float = 0.0
        self.annotated_frame: Optional[np.ndarray] = None
        self.results: Optional[List[Dict[str, Any]]] = None
        self.inference_time: float = 0.0
        self.lock = threading.Lock()
        self.stop_event = threading.Event()

    def _load_model(self) -> YOLO:
        target_path = Path(self.model_path)
        if target_path.exists():
            logging.info("Loading YOLO11 model from %s", target_path)
            return YOLO(str(target_path))

        logging.warning("Custom model %s not found, falling back to %s", self.model_path, config.FALLBACK_MODEL)
        try:
            return YOLO(config.FALLBACK_MODEL)
        except Exception as exc:
            logging.exception("Failed to load fallback model: %s", exc)
            raise RuntimeError("No YOLO model available") from exc

    def run(self) -> None:
        logging.info("Starting inference thread")
        while not self.stop_event.is_set():
            frame, timestamp, _ = self._read_source_frame()
            if frame is None:
                time.sleep(0.01)
                continue

            if timestamp <= self.latest_timestamp:
                time.sleep(0.005)
                continue

            self.latest_timestamp = timestamp
            self._process_frame(frame)

        logging.info("Stopping inference thread")

    def _read_source_frame(self) -> Tuple[Optional[np.ndarray], float, str]:
        return self.source_frame_fetcher()  # type: ignore[attr-defined]

    def _process_frame(self, frame: np.ndarray) -> None:
        start_time = time.perf_counter()
        try:
            results = self.model(frame, conf=self.confidence, iou=self.iou)[0]
        except Exception as exc:
            logging.exception("YOLO inference failed: %s", exc)
            return

        elapsed = time.perf_counter() - start_time
        annotated = frame.copy()
        detections = []

        if results.boxes is not None and len(results.boxes) > 0:
            for box, cls_id, score in zip(results.boxes.xyxy, results.boxes.cls, results.boxes.conf):
                x1, y1, x2, y2 = map(int, box.tolist())
                raw_class_name = self.model.names[int(cls_id)] if int(cls_id) in self.model.names else str(int(cls_id))
                class_name = self._display_class_name(raw_class_name)
                label = f"{class_name}: {float(score):.2f}"
                color = self._get_color(int(cls_id))
                cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
                cv2.putText(
                    annotated,
                    label,
                    (x1, max(y1 - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    color,
                    2,
                )
                detections.append(
                    {
                        "timestamp": datetime.utcnow().isoformat(),
                        "class_name": class_name,
                        "confidence": float(score),
                        "x1": x1,
                        "y1": y1,
                        "x2": x2,
                        "y2": y2,
                    }
                )

        with self.lock:
            self.annotated_frame = annotated
            self.results = detections
            self.inference_time = elapsed

    def _display_class_name(self, class_name: str) -> str:
        if class_name.strip().lower() in {"refrigerator", "fridge"}:
            return "EMS Panel"
        return class_name

    def _get_color(self, class_id: int) -> Tuple[int, int, int]:
        np.random.seed(class_id)
        return tuple(int(c) for c in np.random.randint(50, 255, size=3))

    def stop(self) -> None:
        self.stop_event.set()

    def set_source_fetcher(self, fetcher: Any) -> None:
        self.source_frame_fetcher = fetcher

    def get_results(self) -> Tuple[Optional[np.ndarray], Optional[List[Dict[str, Any]]], float, float]:
        with self.lock:
            annotated = self.annotated_frame.copy() if self.annotated_frame is not None else None
            results = list(self.results) if self.results else []
            return annotated, results, self.inference_time, self.latest_timestamp


@dataclass
class FloorPosition:
    number: int
    center: Tuple[int, int]
    radius: int

    def contains(self, point: Tuple[float, float]) -> bool:
        dx = point[0] - self.center[0]
        dy = point[1] - self.center[1]
        return dx * dx + dy * dy <= self.radius * self.radius


@dataclass
class TrackedPerson:
    track_id: int
    last_position: Tuple[float, float]
    last_seen: float


class PersonTracker:
    def __init__(self, max_distance: float, timeout: float) -> None:
        self.max_distance = max_distance
        self.timeout = timeout
        self.next_id = 1
        self.tracks: Dict[int, TrackedPerson] = {}

    def assign_ids(self, person_points: List[Tuple[float, float]], timestamp: float) -> List[int]:
        assigned_ids: List[int] = []
        used_tracks: Set[int] = set()

        for point in person_points:
            best_id: Optional[int] = None
            best_distance = self.max_distance

            for track_id, track in self.tracks.items():
                if track_id in used_tracks:
                    continue
                distance = hypot(point[0] - track.last_position[0], point[1] - track.last_position[1])
                if distance < best_distance:
                    best_distance = distance
                    best_id = track_id

            if best_id is None:
                best_id = self.next_id
                self.next_id += 1
                self.tracks[best_id] = TrackedPerson(track_id=best_id, last_position=point, last_seen=timestamp)
            else:
                self.tracks[best_id].last_position = point
                self.tracks[best_id].last_seen = timestamp

            used_tracks.add(best_id)
            assigned_ids.append(best_id)

        self._remove_stale_tracks(timestamp)
        return assigned_ids

    def _remove_stale_tracks(self, timestamp: float) -> None:
        stale_ids = [track_id for track_id, track in self.tracks.items() if timestamp - track.last_seen > self.timeout]
        for track_id in stale_ids:
            del self.tracks[track_id]


class FloorPositionDetector:
    def __init__(self) -> None:
        self.positions = [FloorPosition(**position) for position in config.FLOOR_POSITIONS]
        self.tracker = PersonTracker(max_distance=config.FLOOR_TRACKER_MAX_DISTANCE, timeout=config.FLOOR_TRACKER_TIMEOUT)
        self.occupied_positions: List[int] = []

    def update(self, detections: List[Dict[str, Any]], timestamp: float) -> List[int]:
        person_detections = [d for d in detections if d.get("class_name", "").lower() == "person"]
        person_points: List[Tuple[float, float]] = []

        for detection in person_detections:
            x1 = float(detection.get("x1", 0))
            y1 = float(detection.get("y1", 0))
            x2 = float(detection.get("x2", 0))
            y2 = float(detection.get("y2", 0))
            foot_x = (x1 + x2) / 2.0
            foot_y = y2
            person_points.append((foot_x, foot_y))

        ids = self.tracker.assign_ids(person_points, timestamp)
        occupied: Set[int] = set()

        for detection, track_id, point in zip(person_detections, ids, person_points):
            detection["track_id"] = track_id
            detection["foot_point"] = point

            for position in self.positions:
                if position.contains(point):
                    occupied.add(position.number)

        self.occupied_positions = sorted(occupied)
        return self.occupied_positions

    def draw_floor_positions(self, frame: np.ndarray) -> None:
        for position in self.positions:
            occupied = position.number in self.occupied_positions
            color = config.FLOOR_OCCUPIED_COLOR if occupied else config.FLOOR_POSITION_COLOR
            cv2.circle(frame, position.center, position.radius, color, config.FLOOR_POSITION_LINE_THICKNESS)
            label = f"{position.number}"
            text_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
            text_x = position.center[0] - text_size[0] // 2
            text_y = position.center[1] + text_size[1] // 2
            cv2.putText(
                frame,
                label,
                (text_x, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                config.FLOOR_POSITION_TEXT_COLOR,
                2,
                cv2.LINE_AA,
            )

    def draw_person_ids(self, frame: np.ndarray, detections: List[Dict[str, Any]]) -> None:
        for detection in detections:
            if detection.get("class_name", "").lower() != "person":
                continue
            track_id = detection.get("track_id")
            if track_id is None:
                continue

            x1 = int(detection.get("x1", 0))
            y2 = int(detection.get("y2", 0))
            label = f"ID:{track_id}"
            cv2.putText(
                frame,
                label,
                (x1, min(y2 + 24, frame.shape[0] - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                config.FLOOR_OCCUPIED_COLOR,
                2,
                cv2.LINE_AA,
            )


class DetectionApp:
    def __init__(self) -> None:
        self.config = config
        self._ensure_directories()
        self.internal_panel_image = Path("img/internal.png")
        self.panel_document_pdf = Path("docs/Panel Document.pdf")
        self.browser_mode = str(self.config.CAMERA_SOURCE).lower() == "browser"
        self.capture_thread = None if self.browser_mode else VideoCaptureThread(self.config.CAMERA_SOURCE)
        self.processor = YoloProcessor(
            model_path=self.config.MODEL_PATH,
            confidence=self.config.CONFIDENCE,
            iou=self.config.IOU_THRESHOLD,
        )
        self.processor.set_source_fetcher(self._get_source_frame)
        self.floor_position_detector = FloorPositionDetector()
        self.last_saved_frame: Optional[np.ndarray] = None
        self.video_writer: Optional[cv2.VideoWriter] = None
        self.frame_count: int = 0
        self.last_display_time: float = time.time()
        self.last_logged_timestamp: float = 0.0
        self.fps: float = 0.0
        self.latest_stream_frame: Optional[np.ndarray] = None
        self.latest_frame_lock = threading.Lock()
        self.latest_browser_frame: Optional[np.ndarray] = None
        self.latest_browser_frame_timestamp: float = 0.0
        self.browser_frame_lock = threading.Lock()
        self.web_app: Optional[FastAPI] = None
        self.web_server: Optional[uvicorn.Server] = None
        self.web_thread: Optional[threading.Thread] = None
        self.panel_view_lock = threading.Lock()
        self.panel_view_active = False
        self.ems_panel_metrics: Dict[str, float] = {"kwh": 0.0, "temperature": 0.0}
        self._prepare_csv_log()

    def _ensure_directories(self) -> None:
        for path in [self.config.SCREENSHOT_DIR, self.config.RECORDING_DIR, self.config.LOG_DIR, Path("models")]:
            path.mkdir(parents=True, exist_ok=True)

    def _build_pdf_preview_html(self) -> str:
        document_path = self.panel_document_pdf
        if not document_path.exists():
            raise HTTPException(status_code=404, detail="Panel document not found")

        try:
            import fitz  # type: ignore

            with fitz.open(document_path) as document:
                page_count = len(document)

            if page_count:
                page_images = "\n".join(
                    f'<img class="pdf-page-image" src="/panel-document-page/{page_number}" alt="Panel document page {page_number}" />'
                    for page_number in range(1, page_count + 1)
                )
                return f"""
                <!DOCTYPE html>
                <html lang="en">
                    <head>
                        <meta charset="UTF-8" />
                        <style>
                            * {{
                                box-sizing: border-box;
                            }}
                            body {{
                                margin: 0;
                                padding: 12px;
                                background: #334155;
                                overflow: auto;
                            }}
                            .pdf-toolbar {{
                                position: fixed;
                                top: 14px;
                                right: 14px;
                                z-index: 10;
                                display: inline-flex;
                                align-items: center;
                                flex-direction: column;
                                gap: 8px;
                                padding: 8px;
                                border-radius: 10px;
                                background: rgba(15, 23, 42, 0.92);
                                box-shadow: 0 12px 28px rgba(15, 23, 42, 0.28);
                            }}
                            .pdf-toolbar button {{
                                width: 34px;
                                height: 34px;
                                border: 1px solid rgba(148, 163, 184, 0.35);
                                border-radius: 8px;
                                background: #0f172a;
                                color: #f8fafc;
                                font-size: 18px;
                                font-weight: 800;
                                cursor: pointer;
                            }}
                            .pdf-toolbar span {{
                                min-width: 46px;
                                color: #f8fafc;
                                font: 700 13px Helvetica, Arial, sans-serif;
                                text-align: center;
                            }}
                            .pdf-document {{
                                display: grid;
                                justify-content: start;
                                gap: 24px;
                                min-width: max-content;
                                padding-right: 58px;
                                zoom: var(--pdf-zoom, 1);
                            }}
                            .pdf-page-image {{
                                display: block;
                                width: 612px;
                                height: auto;
                                background: #fff;
                                box-shadow: 0 18px 48px rgba(15, 23, 42, 0.34);
                            }}
                        </style>
                    </head>
                    <body>
                        <div class="pdf-toolbar" aria-label="PDF zoom controls">
                            <button id="pdf-zoom-out" type="button" aria-label="Zoom out">-</button>
                            <span id="pdf-zoom-value">100%</span>
                            <button id="pdf-zoom-in" type="button" aria-label="Zoom in">+</button>
                        </div>
                        <div class="pdf-document">
                            {page_images}
                        </div>
                        <script>
                            let pdfZoom = 1;
                            const pdfDocument = document.querySelector('.pdf-document');
                            const pdfZoomValue = document.getElementById('pdf-zoom-value');

                            function setPdfZoom(nextZoom) {{
                                pdfZoom = Math.min(2.5, Math.max(0.5, nextZoom));
                                pdfDocument.style.setProperty('--pdf-zoom', pdfZoom);
                                pdfZoomValue.textContent = `${{Math.round(pdfZoom * 100)}}%`;
                            }}

                            document.getElementById('pdf-zoom-out').addEventListener('click', () => setPdfZoom(pdfZoom - 0.1));
                            document.getElementById('pdf-zoom-in').addEventListener('click', () => setPdfZoom(pdfZoom + 0.1));
                            setPdfZoom(1);
                        </script>
                    </body>
                </html>
                """
        except Exception:
            pass

        pages: List[str] = []
        pdf_bytes = document_path.read_bytes()
        for match in re.finditer(rb"stream\r?\n(.*?)endstream", pdf_bytes, re.S):
            raw_stream = match.group(1).strip()
            if raw_stream.endswith(b"~>"):
                raw_stream = raw_stream[:-2]

            try:
                decoded_stream = zlib.decompress(base64.a85decode(raw_stream, adobe=False))
            except Exception:
                continue

            page_html = self._build_pdf_page_html(decoded_stream)
            if page_html:
                pages.append(page_html)

        rendered_pages = "\n".join(pages) or '<div class="pdf-page"><span class="pdf-text" style="left:72px;top:72px;">Panel document content could not be previewed.</span></div>'
        return f"""
        <!DOCTYPE html>
        <html lang="en">
            <head>
                <meta charset="UTF-8" />
                <style>
                    * {{
                        box-sizing: border-box;
                    }}
                    body {{
                        margin: 0;
                        padding: 12px;
                        background: #334155;
                        color: #0f172a;
                        font-family: Helvetica, Arial, sans-serif;
                        overflow: auto;
                    }}
                    .pdf-toolbar {{
                        position: fixed;
                        top: 14px;
                        right: 14px;
                        z-index: 10;
                        display: inline-flex;
                        align-items: center;
                        flex-direction: column;
                        gap: 8px;
                        padding: 8px;
                        border-radius: 10px;
                        background: rgba(15, 23, 42, 0.92);
                        box-shadow: 0 12px 28px rgba(15, 23, 42, 0.28);
                    }}
                    .pdf-toolbar button {{
                        width: 34px;
                        height: 34px;
                        border: 1px solid rgba(148, 163, 184, 0.35);
                        border-radius: 8px;
                        background: #0f172a;
                        color: #f8fafc;
                        font-size: 18px;
                        font-weight: 800;
                        cursor: pointer;
                    }}
                    .pdf-toolbar span {{
                        min-width: 46px;
                        color: #f8fafc;
                        font: 700 13px Helvetica, Arial, sans-serif;
                        text-align: center;
                    }}
                    .pdf-document {{
                        display: grid;
                        justify-content: start;
                        gap: 24px;
                        min-width: max-content;
                        padding-right: 58px;
                        zoom: var(--pdf-zoom, 1);
                    }}
                    .pdf-page {{
                        position: relative;
                        width: 612px;
                        height: 792px;
                        background: #ffffff;
                        overflow: hidden;
                        box-shadow: 0 18px 48px rgba(15, 23, 42, 0.34);
                        flex: 0 0 auto;
                    }}
                    .pdf-text {{
                        position: absolute;
                        white-space: pre;
                        color: #000;
                        font-family: Helvetica, Arial, sans-serif;
                        line-height: 1;
                    }}
                </style>
            </head>
            <body>
                <div class="pdf-toolbar" aria-label="PDF zoom controls">
                    <button id="pdf-zoom-out" type="button" aria-label="Zoom out">-</button>
                    <span id="pdf-zoom-value">100%</span>
                    <button id="pdf-zoom-in" type="button" aria-label="Zoom in">+</button>
                </div>
                <div class="pdf-document">
                    {rendered_pages}
                </div>
                <script>
                    let pdfZoom = 1;
                    const pdfDocument = document.querySelector('.pdf-document');
                    const pdfZoomValue = document.getElementById('pdf-zoom-value');

                    function setPdfZoom(nextZoom) {{
                        pdfZoom = Math.min(2.5, Math.max(0.5, nextZoom));
                        pdfDocument.style.setProperty('--pdf-zoom', pdfZoom);
                        pdfZoomValue.textContent = `${{Math.round(pdfZoom * 100)}}%`;
                    }}

                    document.getElementById('pdf-zoom-out').addEventListener('click', () => setPdfZoom(pdfZoom - 0.1));
                    document.getElementById('pdf-zoom-in').addEventListener('click', () => setPdfZoom(pdfZoom + 0.1));
                    setPdfZoom(1);
                </script>
            </body>
        </html>
        """

    def _build_pdf_page_html(self, decoded_stream: bytes) -> str:
        page_width = 612.0
        page_height = 792.0
        content = decoded_stream.decode("latin1", errors="ignore")
        text_items: List[str] = []
        occupied_rows: Set[int] = set()
        block_pattern = re.compile(
            r"1 0 0 1 (?P<cm_x>-?\d+(?:\.\d+)?) (?P<cm_y>-?\d+(?:\.\d+)?) cm(?P<body>.*?BT (?P<text>.*?) ET)",
            re.S,
        )

        for block in block_pattern.finditer(content):
            text_body = block.group("text")
            if " Tj" not in text_body:
                continue

            text_matrix = re.search(r"1 0 0 1 (?P<x>-?\d+(?:\.\d+)?) (?P<y>-?\d+(?:\.\d+)?) Tm", text_body)
            font_match = re.search(r"/F\d+ (?P<size>\d+(?:\.\d+)?) Tf", text_body)
            leading_match = re.search(r"(?P<leading>\d+(?:\.\d+)?) TL", text_body)
            if not text_matrix:
                continue

            cm_x = float(block.group("cm_x"))
            cm_y = float(block.group("cm_y"))
            tm_x = float(text_matrix.group("x"))
            tm_y = float(text_matrix.group("y"))
            font_size = float(font_match.group("size")) if font_match else 10.0
            leading = float(leading_match.group("leading")) if leading_match else font_size * 1.2
            line_index = 0

            for token in re.finditer(r"\(((?:\\.|[^\\()])*)\)\s*Tj|T\*", text_body, re.S):
                if token.group(1) is None:
                    line_index += 1
                    continue

                raw_text = token.group(1).encode("latin1", errors="ignore")
                text = self._decode_pdf_text(raw_text)
                if not text:
                    continue

                left = cm_x + tm_x
                baseline = cm_y + tm_y - (line_index * leading)
                top = page_height - baseline - font_size
                row_key = int(round(top))
                while row_key in occupied_rows:
                    top += leading
                    row_key = int(round(top))
                occupied_rows.add(row_key)
                safe_text = html.escape(text)
                text_items.append(
                    f'<span class="pdf-text" style="left:{left:.2f}px;top:{top:.2f}px;font-size:{font_size:.2f}px;">{safe_text}</span>'
                )

        if not text_items:
            return ""

        return f'<div class="pdf-page" style="width:{page_width:.0f}px;height:{page_height:.0f}px;">{"".join(text_items)}</div>'

    @staticmethod
    def _decode_pdf_text(value: bytes) -> str:
        output = bytearray()
        index = 0
        escapes = {
            ord("n"): ord("\n"),
            ord("r"): ord("\r"),
            ord("t"): ord("\t"),
            ord("b"): ord("\b"),
            ord("f"): ord("\f"),
            ord("("): ord("("),
            ord(")"): ord(")"),
            ord("\\"): ord("\\"),
        }

        while index < len(value):
            char = value[index]
            if char != ord("\\"):
                output.append(char)
                index += 1
                continue

            index += 1
            if index >= len(value):
                break

            escaped = value[index]
            if ord("0") <= escaped <= ord("7"):
                octal = bytes([escaped])
                index += 1
                for _ in range(2):
                    if index < len(value) and ord("0") <= value[index] <= ord("7"):
                        octal += bytes([value[index]])
                        index += 1
                    else:
                        break
                output.append(int(octal, 8))
                continue

            output.append(escapes.get(escaped, escaped))
            index += 1

        return output.decode("cp1252", errors="replace").strip()

    def _render_pdf_page_png(self, page_number: int) -> bytes:
        document_path = self.panel_document_pdf
        if not document_path.exists():
            raise HTTPException(status_code=404, detail="Panel document not found")

        try:
            import fitz  # type: ignore
        except Exception as exc:
            raise HTTPException(status_code=503, detail="PDF image rendering requires PyMuPDF") from exc

        with fitz.open(document_path) as document:
            if page_number < 1 or page_number > len(document):
                raise HTTPException(status_code=404, detail="Panel document page not found")

            page = document.load_page(page_number - 1)
            pixmap = page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False)
            return pixmap.tobytes("png")

    def _build_web_app(self) -> FastAPI:
        app = FastAPI(title="YOLO11 Live Detection")
        app.mount("/img", StaticFiles(directory="img"), name="img")
        app.add_middleware(
            CORSMiddleware,
            allow_origins=["*"],  # testing
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )

        @app.get("/internal-panel")
        async def internal_panel() -> FileResponse:
            panel_path = self.internal_panel_image
            if not panel_path.exists():
                raise HTTPException(status_code=404, detail="Internal panel image not found")
            return FileResponse(panel_path)

        @app.get("/panel-document", response_class=HTMLResponse)
        async def panel_document() -> HTMLResponse:
            return HTMLResponse(content=self._build_pdf_preview_html())

        @app.get("/panel-document-preview", response_class=HTMLResponse)
        async def panel_document_preview() -> HTMLResponse:
            return HTMLResponse(content=self._build_pdf_preview_html())

        @app.get("/panel-document-page/{page_number}")
        async def panel_document_page(page_number: int) -> Response:
            return Response(content=self._render_pdf_page_png(page_number), media_type="image/png")

        @app.post("/ems-panel/view")
        async def open_ems_panel() -> Dict[str, Any]:
            self._set_panel_view_active(True)
            return {"ok": True, "manual_view": True}

        @app.post("/ems-panel/back")
        async def close_ems_panel() -> Dict[str, Any]:
            self._set_panel_view_active(False)
            return {"ok": True, "manual_view": False}

        @app.get("/", response_class=HTMLResponse)
        async def index() -> HTMLResponse:
            browser_stream_html = ""
            browser_status_html = ""
            browser_script_html = ""
            live_stream_html = '<div class="live-stream"><img id="live-media" src="/stream" alt="Live YOLO stream" /></div><p class="hint">If the stream does not appear, confirm the camera source is reachable and the service is running.</p>'
            if self.browser_mode:
                browser_stream_html = """
                                <div class="live-stream browser-cam">
                                    <video id="browserVideo" data-live-media="true" autoplay playsinline muted></video>
                                    <canvas id="browserCanvas" class="hidden-canvas"></canvas>
                                </div>
                                <p class="hint" id="browserHint">Allow camera access on your phone. If the page is opened over plain HTTP, mobile browsers may block the camera. Use HTTPS if needed.</p>
                """
                browser_status_html = """
                                    <div class="status-card">
                                        <span class="status-label">Browser camera</span>
                                        <span class="status-value" id="browserCameraStatus">Starting...</span>
                                    </div>
                """
                browser_script_html = """
                        async function startBrowserCamera() {
                            const browserStatus = document.getElementById('browserCameraStatus');
                            const hint = document.getElementById('browserHint');
                            const video = document.getElementById('browserVideo');
                            const canvas = document.getElementById('browserCanvas');
                            const context = canvas.getContext('2d');

                            try {
                                const stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'environment' }, audio: false });
                                video.srcObject = stream;
                                browserStatus.textContent = 'Active';
                                hint.textContent = 'Camera connected. Frames are being sent to the backend for detection.';

                                const uploadFrame = async () => {
                                    if (video.videoWidth === 0 || video.videoHeight === 0) {
                                        return;
                                    }

                                    canvas.width = video.videoWidth;
                                    canvas.height = video.videoHeight;
                                    context.drawImage(video, 0, 0, canvas.width, canvas.height);

                                    canvas.toBlob(async (blob) => {
                                        if (!blob) {
                                            return;
                                        }

                                        try {
                                            await fetch('/browser-frame', {
                                                method: 'POST',
                                                headers: { 'Content-Type': 'image/jpeg' },
                                                body: blob,
                                            });
                                        } catch (error) {
                                            browserStatus.textContent = 'Upload error';
                                        }
                                    }, 'image/jpeg', 0.75);
                                };

                                setInterval(uploadFrame, 180);
                            } catch (error) {
                                browserStatus.textContent = 'Unavailable';
                                hint.textContent = 'Camera access failed. Open the page on HTTPS or allow camera permission in the browser.';
                            }
                        }
                """
                live_stream_html = browser_stream_html
            html = f"""
            <!DOCTYPE html>
            <html lang="en">
                <head>
                    <meta charset="UTF-8" />
                    <meta name="viewport" content="width=device-width, initial-scale=1.0" />
                    <title>Augmented Reality</title>
                    <style>
                        :root {{
                            color-scheme: dark;
                            font-family: Inter, system-ui, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
                            background: #05070c;
                            color: #f8fafc;
                            --ar-cyan: #22d3ee;
                            --ar-green: #34d399;
                            --ar-pink: #f472b6;
                            --ar-amber: #fbbf24;
                            --ar-panel: rgba(7, 13, 24, 0.72);
                            --ar-border: rgba(125, 211, 252, 0.28);
                        }}
                        * {{ box-sizing: border-box; }}
                        body {{ margin: 0; padding: 0; min-height: 100vh; background: linear-gradient(135deg, #030712 0%, #07111f 38%, #0b1020 68%, #111827 100%); color: #f8fafc; overflow-x: hidden; }}
                        body::before {{ content: ""; position: fixed; inset: 0; pointer-events: none; background-image: linear-gradient(rgba(34,211,238,0.07) 1px, transparent 1px), linear-gradient(90deg, rgba(52,211,153,0.055) 1px, transparent 1px), linear-gradient(135deg, transparent 0 48%, rgba(244,114,182,0.08) 49%, transparent 52%); background-size: 42px 42px, 42px 42px, 240px 240px; mask-image: linear-gradient(to bottom, rgba(0,0,0,0.8), rgba(0,0,0,0.18)); }}
                        body::after {{ content: ""; position: fixed; inset: 0; pointer-events: none; background: repeating-linear-gradient(to bottom, rgba(255,255,255,0.035) 0, rgba(255,255,255,0.035) 1px, transparent 1px, transparent 5px); opacity: 0.18; mix-blend-mode: screen; }}
                        header {{ position: relative; padding: 24px 32px; border-bottom: 1px solid rgba(125,211,252,0.22); background: linear-gradient(90deg, rgba(7,13,24,0.92), rgba(15,23,42,0.74), rgba(6,78,59,0.36)); box-shadow: 0 18px 60px rgba(0,0,0,0.32); backdrop-filter: blur(18px); }}
                        header::after {{ content: ""; position: absolute; left: 32px; right: 32px; bottom: -1px; height: 1px; background: linear-gradient(90deg, transparent, var(--ar-cyan), var(--ar-green), var(--ar-pink), transparent); opacity: 0.86; }}
                        .brand {{ display: flex; align-items: center; gap: 10px; margin-bottom: 8px; }}
                        .logo {{width: 100px; height: auto; filter: drop-shadow(0 0 16px rgba(34,211,238,0.34));}}
                        .brand h1 {{ margin: 0; font-size: 1.8rem; letter-spacing: 0; color: #f8fafc; text-shadow: 0 0 24px rgba(34,211,238,0.42); }}
                        .brand span {{ font-size: 0.95rem; color: #a7f3d0; letter-spacing: 0; }}
                        .container {{ position: relative; width: min(1200px, calc(100% - 32px)); margin: 28px auto; }}
                        .panel-grid {{ display: block; grid-template-columns: 1.5fr 0.85fr; gap: 24px; align-items: start; }}
                        .card {{ position: relative; background: linear-gradient(145deg, rgba(8,13,26,0.86), rgba(10,24,35,0.72)); border: 1px solid var(--ar-border); border-radius: 24px; padding: 22px; box-shadow: 0 28px 90px rgba(0,0,0,0.42), inset 0 1px 0 rgba(255,255,255,0.08); backdrop-filter: blur(18px); }}
                        .card::before {{ content: ""; position: absolute; inset: 0; border-radius: inherit; pointer-events: none; background: linear-gradient(135deg, rgba(34,211,238,0.18), transparent 28%, transparent 68%, rgba(52,211,153,0.16)); opacity: 0.88; }}
                        .card h2 {{ position: relative; margin-top: 0; margin-bottom: 16px; font-size: 1.2rem; color: #ecfeff; letter-spacing: 0; text-shadow: 0 0 20px rgba(34,211,238,0.32); }}
                        .status-grid {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 16px; margin-top: 16px; }}
                        .status-card {{ padding: 18px; border-radius: 20px; background: rgba(3, 7, 18, 0.62); border: 1px solid rgba(52,211,153,0.18); box-shadow: inset 0 1px 0 rgba(255,255,255,0.06); }}
                        .status-label {{ display: block; margin-bottom: 8px; font-size: 0.85rem; color: #99f6e4; text-transform: uppercase; letter-spacing: 0; }}
                        .status-value {{ font-size: 1.60rem; font-weight: 700; color: #fff; text-shadow: 0 0 18px rgba(52,211,153,0.28); }}
                        .status-value span {{ font-size: 1rem; color: #94a3b8; margin-left: 6px; }}
                        .info-list {{ list-style: none; padding: 0; margin: 0; display: grid; gap: 10px; }}
                        .info-list li {{ display: flex; justify-content: space-between; gap: 16px; padding: 12px 14px; border-radius: 16px; background: rgba(15, 23, 42, 0.5); border: 1px solid rgba(125,211,252,0.12); }}
                        .info-label {{ color: #cbd5e1; }}
                        .info-value {{ color: #fff; font-weight: 600; }}
                        .live-stream {{ width: 100%; border-radius: 22px; overflow: hidden; background: #020617; border: 1px solid rgba(34,211,238,0.28); box-shadow: 0 0 0 1px rgba(52,211,153,0.08), 0 22px 80px rgba(8,47,73,0.26); }}
                        .live-stream img {{ width: 100%; height: auto; display: block; }}
                        .stream-shell {{ position: relative; }}
                        .stream-shell::before {{ content: ""; position: absolute; inset: -10px; pointer-events: none; border-radius: 28px; border: 1px solid rgba(34,211,238,0.16); box-shadow: 0 0 36px rgba(34,211,238,0.12), inset 0 0 28px rgba(52,211,153,0.08); }}
                        .stream-view {{ position: relative; }}
                        .stream-view.hidden {{ display: none !important; }}
                        .stream-frame {{ position: relative; border-radius: 22px; overflow: hidden; background: #020617; border: 1px solid rgba(34,211,238,0.28); box-shadow: 0 22px 80px rgba(8,47,73,0.26), inset 0 0 34px rgba(34,211,238,0.06); }}
                        .stream-frame img {{ width: 100%; display: block; }}
                        .panel-overlay {{position: absolute; top: 0; left: 0; width: 100%; height: 100%;  z-index: 10;}}
                        .panel-marker {{ position: absolute; transform: translate(-50%, -50%); display: flex; flex-direction: column; align-items: center; gap: 4px; }}
                        .panel-dot {{ width: 14px; height: 14px; border-radius: 999px; background: var(--ar-green); box-shadow: 0 0 0 8px rgba(52,211,153,0.18), 0 0 22px rgba(52,211,153,0.72); }}
                        .panel-tag {{ padding: 6px 10px; border-radius: 999px; background: rgba(7,13,24,0.92); border: 1px solid rgba(125,211,252,0.28); color: #e2e8f0; font-size: 0.8rem; font-weight: 700; white-space: nowrap; box-shadow: 0 0 22px rgba(34,211,238,0.12); }}
                        .panel-metric {{ color: #7dd3fc; font-weight: 800; margin-left: 6px; }}
                        .panel-point-button {{ display: inline-flex; align-items: center; gap: 8px; padding: 10px 14px; border: 1px solid rgba(125,211,252,0.5); border-radius: 999px; background: linear-gradient(135deg, rgba(8,15,28,0.96), rgba(8,47,73,0.82)); color: #e0f2fe; font-size: 0.8rem; font-weight: 800; cursor: pointer; box-shadow: 0 16px 36px rgba(2,6,23,0.38), 0 0 24px rgba(34,211,238,0.2); backdrop-filter: blur(12px); }}
                        .panel-point-button:hover {{ background: linear-gradient(135deg, rgba(14,23,41,0.98), rgba(6,78,59,0.78)); }}
                        .panel-point-button svg {{ width: 15px; height: 15px; fill: currentColor; flex: 0 0 auto; }}
                        .panel-point-details {{ display: none; align-items: center; gap: 6px; padding: 8px 12px; border-radius: 999px; background: rgba(7,13,24,0.96); border: 1px solid rgba(125,211,252,0.32); color: #f8fafc; font-size: 0.82rem; font-weight: 700; white-space: nowrap; box-shadow: 0 16px 36px rgba(2,6,23,0.38); }}
                        .panel-marker.expanded .panel-point-details {{ display: inline-flex; }}
                        .panel-action {{ position: absolute; z-index: 30; display: inline-flex; align-items: center; justify-content: center; gap: 10px; padding: 5px 5px; border: 1px solid rgba(125,211,252,0.5); border-radius: 999px; background: linear-gradient(135deg, rgba(8,15,28,0.94), rgba(8,47,73,0.78)); color: #e0f2fe; font-weight: 800; cursor: pointer; box-shadow: 0 18px 42px rgba(2,6,23,0.4), 0 0 26px rgba(34,211,238,0.28); will-change: left, top, transform; backdrop-filter: blur(12px); }}
                        .panel-action:hover {{ background: linear-gradient(135deg, rgba(14,23,41,0.98), rgba(6,78,59,0.82)); box-shadow: 0 18px 42px rgba(2,6,23,0.4), 0 0 32px rgba(52,211,153,0.34); }}
                        .panel-action svg {{ width: 10px; height: 10px; fill: currentColor; flex: 0 0 auto; }}
                        .panel-center-action {{ width: 20px; height: 20px; padding: 0; border-radius: 999px; background: linear-gradient(135deg, rgba(34,211,238,0.96), rgba(52,211,153,0.88)); border-color: rgba(236,254,255,0.62); color: #03121d; }}
                        .panel-live-reading {{ position: absolute; z-index: 31; min-width: 132px; padding: 9px 12px; border-radius: 12px; background: linear-gradient(135deg, rgba(8,15,28,0.96), rgba(15,23,42,0.9)); border: 1px solid rgba(125,211,252,0.48); color: #f8fafc; box-shadow: 0 18px 42px rgba(2,6,23,0.4), 0 0 28px rgba(34,211,238,0.18); transform: translate(-50%, calc(-100% - 14px)); pointer-events: none; backdrop-filter: blur(14px); }}
                        .panel-live-reading strong {{ display: block; font-size: 0.76rem; color: #7dd3fc; margin-bottom: 5px; }}
                        .panel-live-reading span {{ display: block; font-size: 0.82rem; font-weight: 800; white-space: nowrap; }}
                        .panel-back {{ position: absolute; top: 16px; left: 16px; z-index: 3; display: inline-flex; align-items: center; gap: 10px; padding: 12px 16px; border: 1px solid rgba(125,211,252,0.32); border-radius: 999px; background: rgba(8,15,28,0.92); color: #f8fafc; font-weight: 800; cursor: pointer; box-shadow: 0 18px 42px rgba(2,6,23,0.4), 0 0 22px rgba(34,211,238,0.16); z-index: 20; backdrop-filter: blur(12px); }}
                        .panel-back:hover {{ background: rgba(14, 23, 41, 0.96); box-shadow: 0 18px 42px rgba(2,6,23,0.4), 0 0 28px rgba(52,211,153,0.22); }}
                        .panel-back svg {{ width: 18px; height: 18px; fill: currentColor; flex: 0 0 auto; }}
                        .panel-info {{ position: absolute; top: 16px; right: 16px; z-index: 20; display: inline-flex; align-items: center; justify-content: center; width: 42px; height: 42px; border: 1px solid rgba(125,211,252,0.5); border-radius: 999px; background: linear-gradient(135deg, rgba(8,15,28,0.92), rgba(8,47,73,0.72)); color: #e0f2fe; cursor: pointer; box-shadow: 0 18px 42px rgba(2,6,23,0.4), 0 0 26px rgba(34,211,238,0.22); backdrop-filter: blur(12px); }}
                        .panel-info:hover {{ background: linear-gradient(135deg, rgba(14,23,41,0.96), rgba(6,78,59,0.78)); }}
                        .panel-info svg {{ width: 20px; height: 20px; fill: currentColor; }}
                        .panel-document {{ width: 100%; height: min(78vh, 820px); min-height: 520px; display: block; border: 0; background: #f8fafc; }}
                        .hidden {{ display: none !important; }}
                        .browser-cam {{ min-height: 320px; display: flex; align-items: center; justify-content: center; background: #000; }}
                        .browser-cam video {{ width: 100%; height: auto; display: block; object-fit: cover; }}
                        .hidden-canvas {{ display: none; }}
                        .footer {{ margin-top: 26px; padding-top: 10px; border-top: 1px solid rgba(255,255,255,0.08); color: #94a3b8; font-size: 0.92rem; }}
                        .hint {{ margin-top: 14px; font-size: 0.95rem; color: #a7f3d0; }}
                    </style>
                </head>
                <body>
                   <header>
                        <div class="brand">
                            <img src="/img/logo.png" alt="Orbittal Logo" class="logo">
                            <div>
                                <h1>Orbittal</h1>
                                <span>SEAMLESS BRILLIANCE</span>
                            </div>
                        </div>
                    </header>
                    <main class="container">
                        <div class="panel-grid">
                            <section class="card">
                                <h2>Live Stream</h2>
                                <div class="stream-shell">
                                    <button class="panel-action hidden" id="ems-open-button" type="button" aria-label="Open EMS Panel">
                                        <svg viewBox="0 0 24 24" aria-hidden="true">
                                            <path d="M3 17.25V21h3.75L17.81 9.94l-3.75-3.75L3 17.25zm17.71-10.04a1.003 1.003 0 0 0 0-1.42L18.21 3.29a1.003 1.003 0 0 0-1.42 0L14.96 5.12l3.75 3.75 2-1.66z"/>
                                        </svg>
                                    </button>
                                    <button class="panel-action panel-center-action hidden" id="ems-center-button" type="button" aria-label="EMS Panel center">
                                        <svg viewBox="0 0 24 24" aria-hidden="true">
                                            <path d="M5 3h14a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2Zm0 2v14h14V5H5Zm3 3h8v2H8V8Zm0 4h5v2H8v-2Zm0 4h8v2H8v-2Zm8-4h2v2h-2v-2Z"/>
                                        </svg>
                                    </button>
                                    <div class="panel-live-reading hidden" id="ems-live-reading" aria-live="polite">
                                        <strong>EMS Live</strong>
                                        <span id="ems-live-kwh">KWH: 0</span>
                                        <span id="ems-live-temperature">Temp: 0°C</span>
                                    </div>
                                    <div class="stream-view" id="live-view">
                                        {live_stream_html}
                                    </div>
                                    <div class="stream-view hidden" id="internal-view">
                                        <button class="panel-back" id="ems-back-button" type="button" aria-label="Back to live stream">
                                            <svg viewBox="0 0 24 24" aria-hidden="true">
                                                <path d="M15.5 4.5 8 12l7.5 7.5-1.4 1.4L5.2 12l8.9-8.9 1.4 1.4Z"/>
                                            </svg>
                                         
                                        </button>
                                        <div class="stream-frame" id="internal-image-frame">
                                            <button class="panel-info" id="panel-info-button" type="button" aria-label="Open panel document">
                                                <svg viewBox="0 0 24 24" aria-hidden="true">
                                                    <path d="M11 17h2v-6h-2v6Zm0-8h2V7h-2v2Zm1 13a10 10 0 1 1 0-20 10 10 0 0 1 0 20Zm0-2a8 8 0 1 0 0-16 8 8 0 0 0 0 16Z"/>
                                                </svg>
                                            </button>
                                            <img src="/internal-panel" alt="EMS Panel internal layout" />
                                            <div class="panel-overlay">
                                                <div class="panel-marker" id="kwh-marker" style="left: 27%; top: 35%;">
                                                    <button class="panel-point-button" id="kwh-button" type="button" aria-label="Show KWH value">
                                                        <svg viewBox="0 0 24 24" aria-hidden="true">
                                                            <path d="M12 2C7.58 2 4 5.58 4 10c0 5.25 5.16 10.24 7.23 12.07a1.16 1.16 0 0 0 1.54 0C14.84 20.24 20 15.25 20 10c0-4.42-3.58-8-8-8Zm0 11.5A3.5 3.5 0 1 1 12 6a3.5 3.5 0 0 1 0 7.5Z"/>
                                                        </svg>
                                                    </button>
                                                    <div class="panel-point-details" id="kwh-details">
                                                        <span>KWH</span>
                                                        <span class="panel-metric" id="kwh-value">0</span>
                                                    </div>
                                                </div>
                                                <div class="panel-marker" id="temperature-marker" style="left: 73%; top: 45%;">
                                                    <button class="panel-point-button" id="temperature-button" type="button" aria-label="Show temperature value">
                                                        <svg viewBox="0 0 24 24" aria-hidden="true">
                                                            <path d="M12 2a3 3 0 0 0-3 3v8.17A5 5 0 1 0 15 13.17V5a3 3 0 0 0-3-3Zm1 11.59V5a1 1 0 0 0-2 0v8.59a3 3 0 1 0 2 0Z"/>
                                                        </svg>
                                                    </button>
                                                    <div class="panel-point-details" id="temperature-details">
                                                        <span>Temperature</span>
                                                        <span class="panel-metric" id="temperature-value">0</span>
                                                    </div>
                                                </div>
                                            </div>
                                        </div>
                                        <div class="stream-frame hidden" id="panel-document-frame">
                                            <iframe class="panel-document" id="panel-document-viewer" data-src="/panel-document-preview" title="Panel Document"></iframe>
                                        </div>
                                    </div>
                                </div>
                            </section>
                            <aside class="card" hidden>
                                <h2>Live Metrics</h2>
                                <div class="status-grid">
                                    <div class="status-card">
                                        <span class="status-label">Camera status</span>
                                        <span class="status-value" id="status">Connecting...</span>
                                    </div>
                                    <div class="status-card">
                                        <span class="status-label">FPS</span>
                                        <span class="status-value" id="fps">0</span>
                                    </div>
                                    <div class="status-card">
                                        <span class="status-label">Detections</span>
                                        <span class="status-value" id="detections">0</span>
                                    </div>
                                    <div class="status-card">
                                        <span class="status-label">Inference time</span>
                                        <span class="status-value" id="inference">0 ms</span>
                                    </div>
                                    {browser_status_html}
                                    <div class="status-card" style="grid-column: span 2;">
                                        <span class="status-label">Occupied positions</span>
                                        <span class="status-value" id="occupied">[]</span>
                                    </div>
                                    <div class="status-card" style="grid-column: span 2;">
                                        <span class="status-label">EMS Panel detected</span>
                                        <span class="status-value" id="ems-panel">false</span>
                                    </div>
                                </div>
                                <h2 style="margin-top: 24px;">Model Info</h2>
                                <ul class="info-list">
                                    <li><span class="info-label">Model path</span><strong class="info-value">{self.processor.model_path}</strong></li>
                                    <li><span class="info-label">Camera URL</span><strong class="info-value">{self.config.CAMERA_SOURCE}</strong></li>
                                </ul>
                            </aside>
                        </div>
                     
                    </main>
                    <script>
                        const panelState = {{ detected: false, lastDetectedAt: 0, manualView: false, bbox: null, coordinates: null, liveReadingOpen: false, documentOpen: false, metrics: {{ kwh: 0, temperature: 0 }} }};
                        const EMS_BUTTON_HOLD_MS = 5000;

                        function getLiveMediaElement() {{
                            return document.getElementById('live-media') || document.querySelector('[data-live-media="true"]');
                        }}

                        function getMediaNaturalSize(media) {{
                            if (!media) {{
                                return {{ width: 0, height: 0 }};
                            }}
                            if (media.tagName === 'VIDEO') {{
                                return {{ width: media.videoWidth, height: media.videoHeight }};
                            }}
                            return {{ width: media.naturalWidth, height: media.naturalHeight }};
                        }}

                        function hideEmsButtons() {{
                            document.getElementById('ems-open-button').classList.add('hidden');
                            document.getElementById('ems-center-button').classList.add('hidden');
                            document.getElementById('ems-live-reading').classList.add('hidden');
                        }}

                        function shouldShowEmsButtons() {{
                            return panelState.detected || (panelState.lastDetectedAt > 0 && Date.now() - panelState.lastDetectedAt <= EMS_BUTTON_HOLD_MS);
                        }}

                        function updateEmsLiveReading() {{
                            document.getElementById('ems-live-kwh').textContent = `KWH: ${{panelState.metrics.kwh.toFixed(1)}}`;
                            document.getElementById('ems-live-temperature').textContent = `Temp: ${{panelState.metrics.temperature.toFixed(1)}}°C`;
                        }}

                        function getPanelCoordinates() {{
                            if (panelState.coordinates) {{
                                const {{ x1, y1, x2, y2 }} = panelState.coordinates;
                                return [x1, y1, x2, y2].every(Number.isFinite) ? {{ x1, y1, x2, y2 }} : null;
                            }}

                            if (!Array.isArray(panelState.bbox) || panelState.bbox.length !== 4) {{
                                return null;
                            }}

                            const [x1, y1, x2, y2] = panelState.bbox.map(Number);
                            return [x1, y1, x2, y2].every(Number.isFinite) ? {{ x1, y1, x2, y2 }} : null;
                        }}

                        function positionEmsButtons() {{
                            const media = getLiveMediaElement();
                            const openButton = document.getElementById('ems-open-button');
                            const centerButton = document.getElementById('ems-center-button');
                            const liveReading = document.getElementById('ems-live-reading');
                            const streamShell = document.querySelector('.stream-shell');
                            const coordinates = getPanelCoordinates();

                            if (!shouldShowEmsButtons() || panelState.manualView || !coordinates || !media || !streamShell) {{
                                hideEmsButtons();
                                return;
                            }}

                            const size = getMediaNaturalSize(media);
                            const mediaRect = media.getBoundingClientRect();
                            if (!size.width || !size.height || !mediaRect.width || !mediaRect.height) {{
                                hideEmsButtons();
                                return;
                            }}

                            const shellRect = streamShell.getBoundingClientRect();
                            const offsetX = mediaRect.left - shellRect.left;
                            const offsetY = mediaRect.top - shellRect.top;
                            const scaleX = mediaRect.width / size.width;
                            const scaleY = mediaRect.height / size.height;
                            const renderedX1 = offsetX + coordinates.x1 * scaleX;
                            const renderedY1 = offsetY + coordinates.y1 * scaleY;
                            const renderedX2 = offsetX + coordinates.x2 * scaleX;
                            const renderedY2 = offsetY + coordinates.y2 * scaleY;
                            const centerX = (renderedX1 + renderedX2) / 2;
                            const centerY = (renderedY1 + renderedY2) / 2;
                            const panelWidth = renderedX2 - renderedX1;
                            const panelHeight = renderedY2 - renderedY1;
                            const centerButtonX = centerX - panelWidth * 0.20;
                            const centerButtonY = centerY - panelHeight * 0.25;

                            openButton.style.left = `${{renderedX2}}px`;
                            openButton.style.top = `${{renderedY1}}px`;
                            openButton.style.transform = 'translate(-100%, 0)';
                            centerButton.style.left = `${{centerButtonX}}px`;
                            centerButton.style.top = `${{centerButtonY}}px`;
                            centerButton.style.transform = 'translate(-50%, -50%)';
                            liveReading.style.left = `${{centerButtonX}}px`;
                            liveReading.style.top = `${{centerButtonY}}px`;

                            openButton.classList.remove('hidden');
                            centerButton.classList.remove('hidden');
                            liveReading.classList.toggle('hidden', !panelState.liveReadingOpen);
                        }}

                        function applyPanelViewState() {{
                            const liveView = document.getElementById('live-view');
                            const internalView = document.getElementById('internal-view');

                            if (panelState.manualView) {{
                                liveView.classList.add('hidden');
                                internalView.classList.remove('hidden');
                                hideEmsButtons();
                                applyInternalPanelState();
                                return;
                            }}

                            panelState.documentOpen = false;
                            liveView.classList.remove('hidden');
                            internalView.classList.add('hidden');
                            positionEmsButtons();
                        }}

                        function applyInternalPanelState() {{
                            document.getElementById('internal-image-frame').classList.toggle('hidden', panelState.documentOpen);
                            document.getElementById('panel-document-frame').classList.toggle('hidden', !panelState.documentOpen);
                        }}

                        function openPanelDocument() {{
                            panelState.documentOpen = true;
                            const viewer = document.getElementById('panel-document-viewer');
                            if (!viewer.getAttribute('src')) {{
                                viewer.setAttribute('src', viewer.dataset.src);
                            }}
                            setPanelMarkerExpanded('kwh-marker', false);
                            setPanelMarkerExpanded('temperature-marker', false);
                            applyInternalPanelState();
                        }}

                        function showEmsLiveReading() {{
                            if (!shouldShowEmsButtons() || panelState.manualView) {{
                                hideEmsButtons();
                                return;
                            }}

                            panelState.liveReadingOpen = true;
                            updateEmsLiveReading();
                            positionEmsButtons();
                        }}

                        function setPanelMarkerExpanded(markerId, expanded) {{
                            const marker = document.getElementById(markerId);
                            if (!marker) {{
                                return;
                            }}
                            marker.classList.toggle('expanded', expanded);
                        }}

                        async function openEmsPanel() {{
                            try {{
                                await fetch('/ems-panel/view', {{ method: 'POST' }});
                            }} catch (error) {{
                            }}
                            panelState.manualView = true;
                            panelState.documentOpen = false;
                            applyPanelViewState();
                        }}

                        async function closeEmsPanel() {{
                            if (panelState.documentOpen) {{
                                panelState.documentOpen = false;
                                applyInternalPanelState();
                                return;
                            }}

                            try {{
                                await fetch('/ems-panel/back', {{ method: 'POST' }});
                            }} catch (error) {{
                            }}
                            panelState.manualView = false;
                            panelState.documentOpen = false;
                            applyPanelViewState();
                        }}

                        async function updateStatus() {{
                            try {{
                                const response = await fetch('/status');
                                const data = await response.json();
                                panelState.detected = Boolean(data.ems_panel_detected);
                                if (panelState.detected) {{
                                    panelState.lastDetectedAt = Date.now();
                                }}
                                panelState.manualView = Boolean(data.ems_panel_manual_view);
                                if (Array.isArray(data.ems_panel_bbox)) {{
                                    panelState.bbox = data.ems_panel_bbox;
                                }}
                                if (data.ems_panel_coordinates) {{
                                    panelState.coordinates = data.ems_panel_coordinates;
                                }}
                                panelState.metrics = data.panel_metrics || panelState.metrics;
                                document.getElementById('status').textContent = data.camera_status;
                                document.getElementById('detections').textContent = data.detections;
                                document.getElementById('fps').textContent = data.fps;
                                document.getElementById('inference').textContent = data.inference_time_ms + ' ms';
                                document.getElementById('occupied').textContent = JSON.stringify(data.occupied_positions);
                                document.getElementById('ems-panel').textContent = String(data.ems_panel_detected);
                                document.getElementById('kwh-value').textContent = data.panel_metrics.kwh.toFixed(1);
                                document.getElementById('temperature-value').textContent = data.panel_metrics.temperature.toFixed(1) + '°C';
                                updateEmsLiveReading();
                                applyPanelViewState();
                                if (!panelState.manualView) {{
                                    setPanelMarkerExpanded('kwh-marker', false);
                                    setPanelMarkerExpanded('temperature-marker', false);
                                    positionEmsButtons();
                                }}
                            }} catch (error) {{
                                document.getElementById('status').textContent = 'Disconnected';
                                document.getElementById('occupied').textContent = '[]';
                                document.getElementById('ems-panel').textContent = 'false';
                                panelState.detected = false;
                                positionEmsButtons();
                            }}
                        }}
                        setInterval(updateStatus, 250);
                        updateStatus();
                        document.getElementById('ems-open-button').addEventListener('click', openEmsPanel);
                        document.getElementById('ems-back-button').addEventListener('click', closeEmsPanel);
                        document.getElementById('panel-info-button').addEventListener('click', openPanelDocument);
                        document.getElementById('ems-center-button').addEventListener('click', showEmsLiveReading);
                        window.addEventListener('resize', positionEmsButtons);
                        document.getElementById('kwh-button').addEventListener('click', () => setPanelMarkerExpanded('kwh-marker', !document.getElementById('kwh-marker').classList.contains('expanded')));
                        document.getElementById('temperature-button').addEventListener('click', () => setPanelMarkerExpanded('temperature-marker', !document.getElementById('temperature-marker').classList.contains('expanded')));
                        {browser_script_html}
                        if ({str(self.browser_mode).lower()}) {{
                            startBrowserCamera();
                        }}
                    </script>
                </body>
            </html>
            """
            return HTMLResponse(content=html)

        @app.post("/browser-frame")
        async def browser_frame(request: Request) -> Dict[str, Any]:
            if not self.browser_mode:
                raise HTTPException(status_code=400, detail="Browser camera mode is disabled")

            try:
                body = await request.body()
            except ClientDisconnect:
                return {"ok": False, "disconnected": True}

            if not body:
                raise HTTPException(status_code=400, detail="Empty frame")

            image_array = np.frombuffer(body, dtype=np.uint8)
            frame = cv2.imdecode(image_array, cv2.IMREAD_COLOR)
            if frame is None:
                raise HTTPException(status_code=400, detail="Invalid image data")

            with self.browser_frame_lock:
                self.latest_browser_frame = frame
                self.latest_browser_frame_timestamp = time.time()

            return {"ok": True}

        @app.get("/stream")
        async def stream() -> StreamingResponse:
            return StreamingResponse(self._frame_generator(), media_type="multipart/x-mixed-replace; boundary=frame")

        @app.get("/status")
        async def status() -> Dict[str, Any]:
            _, _, camera_status = self._get_source_frame()
            _, detections, inference_time, _ = self.processor.get_results()
            ems_panel_detection = max(
                (item for item in detections if item.get("class_name") == "EMS Panel"),
                key=lambda item: float(item.get("confidence", 0.0)),
                default=None,
            )
            ems_panel_detected = ems_panel_detection is not None
            ems_panel_bbox = [
                ems_panel_detection["x1"],
                ems_panel_detection["y1"],
                ems_panel_detection["x2"],
                ems_panel_detection["y2"],
            ] if ems_panel_detection else None
            ems_panel_coordinates = {
                "x1": ems_panel_bbox[0],
                "y1": ems_panel_bbox[1],
                "x2": ems_panel_bbox[2],
                "y2": ems_panel_bbox[3],
            } if ems_panel_bbox else None
            if ems_panel_detected and not self._is_panel_view_active():
                self.ems_panel_metrics = {
                    "kwh": round(random.uniform(10.0, 99.9), 1),
                    "temperature": round(random.uniform(18.0, 45.0), 1),
                }
            return {
                "camera_status": camera_status,
                "detections": len(detections),
                "fps": round(self.fps, 1),
                "inference_time_ms": round(inference_time * 1000, 1),
                "occupied_positions": self.floor_position_detector.occupied_positions,
                "ems_panel_detected": ems_panel_detected,
                "ems_panel_bbox": ems_panel_bbox,
                "ems_panel_coordinates": ems_panel_coordinates,
                "ems_panel_manual_view": self._is_panel_view_active(),
                "panel_metrics": self.ems_panel_metrics,
                "model": self.processor.model_path,
            }

        return app

    def _frame_generator(self) -> Generator[bytes, None, None]:
        boundary = b"--frame"
        while self.capture_thread is None or not self.capture_thread.stop_event.is_set():
            frame = self._get_latest_stream_frame()
            if frame is None:
                frame, _, _ = self._get_source_frame()

            if frame is None:
                time.sleep(0.05)
                continue

            success, jpeg = cv2.imencode('.jpg', frame)
            if not success:
                continue

            frame_bytes = jpeg.tobytes()
            yield (
                boundary
                + b"\r\nContent-Type: image/jpeg\r\nContent-Length: "
                + str(len(frame_bytes)).encode('utf-8')
                + b"\r\n\r\n"
                + frame_bytes
                + b"\r\n"
            )
            time.sleep(0.02)

    def _start_web_server(self) -> None:
        if not self.config.ENABLE_WEB_UI:
            return
        self.web_app = self._build_web_app()
        server_config = uvicorn.Config(
            self.web_app,
            host=self.config.WEBSERVER_HOST,
            port=self.config.WEBSERVER_PORT,
            log_level="info",
            loop="asyncio",
        )
        self.web_server = uvicorn.Server(server_config)
        self.web_thread = threading.Thread(target=self.web_server.run, daemon=True)
        self.web_thread.start()
        logging.info("Started FastAPI web server on http://%s:%d", self.config.WEBSERVER_HOST, self.config.WEBSERVER_PORT)

    def _stop_web_server(self) -> None:
        if self.web_server is not None:
            self.web_server.should_exit = True
        if self.web_thread is not None:
            self.web_thread.join(timeout=2.0)

    def _get_latest_stream_frame(self) -> Optional[np.ndarray]:
        with self.latest_frame_lock:
            return self.latest_stream_frame.copy() if self.latest_stream_frame is not None else None

    def _get_source_frame(self) -> Tuple[Optional[np.ndarray], float, str]:
        if self.browser_mode:
            with self.browser_frame_lock:
                frame = self.latest_browser_frame.copy() if self.latest_browser_frame is not None else None
                timestamp = self.latest_browser_frame_timestamp

            if frame is None:
                return None, 0.0, CameraStatus.DISCONNECTED

            if time.time() - timestamp > self.config.MAX_FRAME_AGE_SECONDS:
                return None, timestamp, CameraStatus.DISCONNECTED

            return frame, timestamp, CameraStatus.CONNECTED

        if self.capture_thread is None:
            return None, 0.0, CameraStatus.DISCONNECTED

        return self.capture_thread.get_frame()

    def _set_panel_view_active(self, active: bool) -> None:
        with self.panel_view_lock:
            self.panel_view_active = active

    def _is_panel_view_active(self) -> bool:
        with self.panel_view_lock:
            return self.panel_view_active

    def _prepare_csv_log(self) -> None:
        if not self.config.DETECTIONS_CSV.exists():
            with open(self.config.DETECTIONS_CSV, mode="w", newline="", encoding="utf-8") as csv_file:
                writer = csv.DictWriter(csv_file, fieldnames=self.config.CSV_HEADERS)
                writer.writeheader()
                logging.info("Created detection log file: %s", self.config.DETECTIONS_CSV)

    def _append_detections(self, detections: List[Dict[str, Any]]) -> None:
        if not detections:
            return
        with open(self.config.DETECTIONS_CSV, mode="a", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=self.config.CSV_HEADERS)
            for detection in detections:
                filtered_detection = {key: detection.get(key) for key in self.config.CSV_HEADERS}
                writer.writerow(filtered_detection)

    def _init_video_writer(self, frame_shape: Tuple[int, int, int]) -> None:
        if self.video_writer is not None:
            return
        height, width = frame_shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*self.config.VIDEO_CODEC)
        output_path = self.config.RECORDING_DIR / f"recording_{datetime.now().strftime('%Y%m%d_%H%M%S')}.mp4"
        self.video_writer = cv2.VideoWriter(str(output_path), fourcc, self.config.VIDEO_FPS, (width, height))
        if self.video_writer.isOpened():
            logging.info("Recording enabled, writing to %s", output_path)
        else:
            logging.error("Failed to initialize video writer")
            self.video_writer = None

    def _draw_overlay(
        self,
        frame: np.ndarray,
        status: str,
        detection_count: int,
        class_counts: Counter,
        model_name: str,
        inference_time: float,
        occupied_positions: List[int],
    ) -> np.ndarray:
        overlay = frame.copy()
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        texts = [
            f"Model: {model_name}",
            f"Status: {status}",
            f"FPS: {self.fps:.1f}",
            f"Inference: {inference_time * 1000:.0f} ms",
            f"Detections: {detection_count}",
            f"Occupied positions: {occupied_positions}",
            f"Time: {timestamp}",
        ]

        for idx, text in enumerate(texts):
            cv2.putText(
                overlay,
                text,
                (10, 30 + idx * 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                self.config.LINE_COLOR,
                2,
                cv2.LINE_AA,
            )

        if class_counts:
            class_summary = ", ".join([f"{name}:{count}" for name, count in class_counts.items()])
            cv2.putText(
                overlay,
                class_summary,
                (10, 30 + len(texts) * 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                self.config.LINE_COLOR,
                2,
                cv2.LINE_AA,
            )

        return overlay

    def _save_screenshot(self, frame: np.ndarray, annotated: Optional[np.ndarray]) -> None:
        if not self.config.SAVE_SCREENSHOTS:
            return

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        original_path = self.config.SCREENSHOT_DIR / f"screenshot_{timestamp}.png"
        annotated_path = self.config.SCREENSHOT_DIR / f"screenshot_{timestamp}_annotated.png"
        cv2.imwrite(str(original_path), frame)
        logging.info("Saved screenshot: %s", original_path)
        if annotated is not None:
            cv2.imwrite(str(annotated_path), annotated)
            logging.info("Saved annotated screenshot: %s", annotated_path)

    def _shutdown(self) -> None:
        logging.info("Shutting down application")
        if self.capture_thread is not None:
            self.capture_thread.stop()
        self.processor.stop()
        if self.capture_thread is not None:
            self.capture_thread.join(timeout=2.0)
        self.processor.join(timeout=2.0)
        if self.video_writer is not None:
            self.video_writer.release()
        cv2.destroyAllWindows()

    def run(self) -> None:
        logging.info("Starting detection application")
        if self.capture_thread is not None:
            self.capture_thread.start()
        self.processor.start()
        self._start_web_server()

        if self.config.ENABLE_OPENCV_WINDOW:
            cv2.namedWindow(self.config.WINDOW_NAME, cv2.WINDOW_NORMAL)

        last_frame_timestamp = 0.0

        try:
            while True:
                frame, frame_timestamp, status = self._get_source_frame()
                if frame is None:
                    time.sleep(0.02)
                    continue

                annotated_frame, detections, inference_time, result_timestamp = self.processor.get_results()
                display_frame = annotated_frame if annotated_frame is not None else frame
                occupied_positions = self.floor_position_detector.update(detections, time.time())
                self.floor_position_detector.draw_floor_positions(display_frame)
                self.floor_position_detector.draw_person_ids(display_frame, detections)
                class_counts = Counter([item["class_name"] for item in detections])
                detection_count = len(detections)
                self.fps = self._calculate_fps()
                display_frame = self._draw_overlay(
                    display_frame,
                    status,
                    detection_count,
                    class_counts,
                    self.processor.model_path,
                    inference_time,
                    occupied_positions,
                )

                with self.latest_frame_lock:
                    self.latest_stream_frame = display_frame.copy()

                if self.config.ENABLE_OPENCV_WINDOW:
                    cv2.imshow(self.config.WINDOW_NAME, display_frame)

                if self.video_writer is None and self.config.ENABLE_RECORDING:
                    self._init_video_writer(display_frame.shape)

                if self.video_writer is not None:
                    self.video_writer.write(display_frame)

                if annotated_frame is not None and result_timestamp != self.last_logged_timestamp:
                    self._append_detections(detections)
                    self.last_logged_timestamp = result_timestamp

                key = -1
                if self.config.ENABLE_OPENCV_WINDOW:
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord("q"):
                        logging.info("Quit command received")
                        break
                    if key == ord("s"):
                        self._save_screenshot(frame, annotated_frame)
                    if key == ord("r") and self.capture_thread is not None:
                        logging.info("Reconnect command received")
                        self.capture_thread._reconnect()
                else:
                    time.sleep(0.01)

                if frame_timestamp == last_frame_timestamp:
                    continue
                last_frame_timestamp = frame_timestamp

        except KeyboardInterrupt:
            logging.info("Keyboard interrupt received")
        finally:
            self._shutdown()

    def _calculate_fps(self) -> float:
        self.frame_count += 1
        now = time.time()
        elapsed = now - self.last_display_time
        if elapsed >= 1.0:
            self.fps = self.frame_count / elapsed
            self.frame_count = 0
            self.last_display_time = now
        return self.fps


def configure_logging() -> None:
    log_path = config.LOG_DIR / "app.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.FileHandler(str(log_path), mode="a", encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )


def main() -> None:
    configure_logging()
    logging.info("Application initializing")
    app = DetectionApp()
    app.run()


if __name__ == "__main__":
    main()
