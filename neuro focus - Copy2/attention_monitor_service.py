"""
Lightweight API bridge to stream attention scores from the webcam to the NeuroTrack frontend.

Usage:
  1) Ensure dependencies are installed in your venv:
       pip install fastapi uvicorn opencv-python numpy
  2) Run the service from this folder:
       uvicorn attention_monitor_service:app --host 0.0.0.0 --port 8001
  3) The frontend expects:
       POST http://localhost:8001/monitor/start
       POST http://localhost:8001/monitor/stop
       WS   ws://localhost:8001/monitor/stream

This file does NOT modify the original attention_monitor.py; it reuses similar
logic in a headless loop and emits JSON over WebSocket for the dashboard.
"""

from __future__ import annotations

import asyncio
import threading
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel


class ConnectionManager:
    def __init__(self):
        self.active: List[WebSocket] = []
        self._lock = threading.Lock()

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        with self._lock:
            self.active.append(websocket)

    def disconnect(self, websocket: WebSocket):
        with self._lock:
            if websocket in self.active:
                self.active.remove(websocket)

    async def broadcast(self, message: Dict):
        stale = []
        with self._lock:
            targets = list(self.active)
        for ws in targets:
            try:
                await ws.send_json(message)
            except WebSocketDisconnect:
                stale.append(ws)
            except Exception:
                stale.append(ws)
        if stale:
            with self._lock:
                for ws in stale:
                    if ws in self.active:
                        self.active.remove(ws)


def status_from_score(score: float) -> str:
    if score >= 0.85:
        return "Highly Focused"
    if score >= 0.7:
        return "Focused"
    if score >= 0.55:
        return "Moderately Focused"
    if score >= 0.35:
        return "Distracted"
    return "Not Focused"


class HeadlessAttentionMonitor:
    def __init__(self, manager: ConnectionManager, loop: asyncio.AbstractEventLoop):
        self.manager = manager
        self.loop = loop
        self.running = False
        self.thread: threading.Thread | None = None
        self.history: List[Dict] = []
        self._history_lock = threading.Lock()
        self.cap: cv2.VideoCapture | None = None
        self.last_frame: bytes | None = None
        # Reuse OpenCV cascades like the desktop script
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        self.eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye.xml")
        self.eye_glasses_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye_tree_eyeglasses.xml")

    def start(self):
        if self.running:
            return
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def stop(self):
        self.running = False
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=2)
        if self.cap:
            self.cap.release()
        self.cap = None
        summary = self._summary()
        # Reset history after we hand it back
        with self._history_lock:
            self.history = []
        return summary

    def _append_point(self, point: Dict):
        with self._history_lock:
            self.history.append(point)
            self.history = self.history[-600:]  # keep recent ~5-10 minutes depending on fps

    def _summary(self) -> Dict:
        with self._history_lock:
            hist = list(self.history)
        if not hist:
            return {
                "avgAttention": 0,
                "maxAttention": 0,
                "minAttention": 0,
                "durationSeconds": 0,
                "statusLabel": "Offline",
                "history": [],
            }
        scores = [p["attention_score"] for p in hist]
        avg_score = float(np.mean(scores))
        max_score = float(np.max(scores))
        min_score = float(np.min(scores))
        duration = len(hist)  # one per iteration
        status_label = status_from_score(avg_score)
        return {
            "avgAttention": round(avg_score, 2),
            "maxAttention": round(max_score, 2),
            "minAttention": round(min_score, 2),
            "durationSeconds": duration,
            "statusLabel": status_label,
            "history": hist,
        }

    def _loop(self):
        self.cap = cv2.VideoCapture(0)
        # Downscale for smoother encoding/streaming
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 480)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 360)

        while self.running:
            success, frame = self.cap.read() if self.cap else (False, None)
            if not success or frame is None:
                time.sleep(0.2)
                continue

            frame = cv2.flip(frame, 1)
            score, face_box, eyes = self._compute_attention(frame)
            point = {
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime()),
                "attention_score": round(float(score), 2),
                "status": status_from_score(score),
            }
            self._append_point(point)
            if self.loop.is_running():
                asyncio.run_coroutine_threadsafe(self.manager.broadcast(point), self.loop)

            # cache frame for MJPEG preview
            try:
                if face_box:
                    fx, fy, fw, fh = face_box
                    cv2.rectangle(frame, (fx, fy), (fx + fw, fy + fh), (0, 255, 255), 2)
                    for (ex, ey, ew, eh) in eyes:
                        cv2.rectangle(frame, (fx + ex, fy + ey), (fx + ex + ew, fy + ey + eh), (0, 255, 0), 2)
                ok, buf = cv2.imencode(".jpg", frame)
                if ok:
                    self.last_frame = buf.tobytes()
            except Exception:
                self.last_frame = None

            # throttle for CPU friendliness (faster for smoother preview)
            time.sleep(0.2)

        if self.cap:
            self.cap.release()
            self.cap = None

    def _compute_attention(self, frame) -> Tuple[float, Optional[Tuple[int, int, int, int]], List[Tuple[int, int, int, int]]]:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        gray = cv2.GaussianBlur(gray, (3, 3), 0)

        faces = self.face_cascade.detectMultiScale(gray, scaleFactor=1.05, minNeighbors=6, minSize=(40, 40))
        if len(faces) == 0:
            return 0.05, None, []

        # pick largest face
        x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
        roi_gray = gray[y : y + h, x : x + w]

        eyes1 = self.eye_cascade.detectMultiScale(roi_gray, 1.1, 4, minSize=(15, 15))
        eyes2 = self.eye_glasses_cascade.detectMultiScale(roi_gray, 1.1, 4, minSize=(15, 15))
        eyes = self._filter_eyes(list(eyes1) + list(eyes2))

        # scoring similar to the desktop script weighting
        score = 0.0

        # eye detection factor (40%)
        if len(eyes) >= 2:
            score += 0.4
        elif len(eyes) == 1:
            score += 0.2

        # face position factor (25%)
        frame_cx, frame_cy = frame.shape[1] // 2, frame.shape[0] // 2
        face_cx, face_cy = x + w // 2, y + h // 2
        dist = np.sqrt((face_cx - frame_cx) ** 2 + (face_cy - frame_cy) ** 2)
        max_dist = np.sqrt(frame_cx**2 + frame_cy**2)
        position_score = 1.0 - (dist / max_dist)
        score += max(0.0, position_score) * 0.25

        # face size factor (20%)
        size_ratio = (w * h) / (frame.shape[0] * frame.shape[1])
        if 0.08 <= size_ratio <= 0.25:
            score += 0.2
        elif size_ratio < 0.08:
            score += 0.1
        else:
            score += 0.15

        # eye alignment factor (15%)
        if len(eyes) >= 2:
            eye1, eye2 = eyes[0], eyes[1]
            y_diff = abs(eye1[1] - eye2[1])
            if y_diff < 15:
                score += 0.15
            elif y_diff < 25:
                score += 0.1

        return float(min(1.0, score)), (x, y, w, h), eyes

    def _filter_eyes(self, eyes):
        if not eyes:
            return []
        filtered = []
        for eye in eyes:
            duplicate = any(self._eye_overlap(eye, existing) > 0.3 for existing in filtered)
            if not duplicate:
                filtered.append(eye)
        filtered.sort(key=lambda e: e[2] * e[3], reverse=True)
        return filtered[:2]

    @staticmethod
    def _eye_overlap(e1, e2) -> float:
        x1, y1, w1, h1 = e1
        x2, y2, w2, h2 = e2
        x_left, y_top = max(x1, x2), max(y1, y2)
        x_right, y_bottom = min(x1 + w1, x2 + w2), min(y1 + h1, y2 + h2)
        if x_right < x_left or y_bottom < y_top:
            return 0.0
        intersection = (x_right - x_left) * (y_bottom - y_top)
        union = w1 * h1 + w2 * h2 - intersection
        return intersection / union if union > 0 else 0.0


class SummaryResponse(BaseModel):
    avgAttention: float
    maxAttention: float
    minAttention: float
    durationSeconds: int
    statusLabel: str
    history: List[Dict]


app = FastAPI(title="Neuro Focus Attention Monitor API", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

manager = ConnectionManager()
event_loop: asyncio.AbstractEventLoop | None = None
monitor: HeadlessAttentionMonitor | None = None


@app.on_event("startup")
async def _startup():
    global event_loop, monitor
    event_loop = asyncio.get_event_loop()
    monitor = HeadlessAttentionMonitor(manager, event_loop)


@app.get("/")
async def root():
    return {"status": "ok", "message": "Neuro Focus attention monitor API"}


@app.post("/monitor/start")
async def start_monitor():
    assert monitor is not None
    monitor.start()
    return {"status": "started"}


@app.post("/monitor/stop", response_model=SummaryResponse)
async def stop_monitor():
    assert monitor is not None
    summary = monitor.stop()
    return summary


@app.websocket("/monitor/stream")
async def monitor_stream(websocket: WebSocket):
    await manager.connect(websocket)
    try:
        while True:
            # Keep connection alive; data is pushed from the background thread
            await asyncio.sleep(10)
    except WebSocketDisconnect:
        manager.disconnect(websocket)
    except Exception:
        manager.disconnect(websocket)


@app.get("/monitor/frame")
async def monitor_frame():
    """
    MJPEG frame endpoint for a lightweight live preview in the frontend.
    Falls back to a blank frame if no capture is running.
    """
    assert monitor is not None
    boundary = "frame"

    async def frame_generator():
        while True:
            frame_bytes = monitor.last_frame
            if frame_bytes is None:
                # 640x480 blank image
                blank = np.zeros((480, 640, 3), dtype=np.uint8)
                ok, buf = cv2.imencode(".jpg", blank)
                frame_bytes = buf.tobytes() if ok else b""
            yield (
                b"--" + boundary.encode() + b"\r\n"
                b"Content-Type: image/jpeg\r\n"
                b"Content-Length: " + str(len(frame_bytes)).encode() + b"\r\n\r\n" +
                frame_bytes + b"\r\n"
            )
            await asyncio.sleep(0.2)

    return StreamingResponse(frame_generator(), media_type=f"multipart/x-mixed-replace; boundary={boundary}")


@app.get("/monitor/frame.jpg")
async def monitor_frame_single():
    """
    Single JPEG snapshot of the latest frame for clients that prefer polling.
    """
    assert monitor is not None
    frame_bytes = monitor.last_frame
    if frame_bytes is None:
        blank = np.zeros((480, 640, 3), dtype=np.uint8)
        ok, buf = cv2.imencode(".jpg", blank)
        frame_bytes = buf.tobytes() if ok else b""
    return Response(content=frame_bytes, media_type="image/jpeg")
