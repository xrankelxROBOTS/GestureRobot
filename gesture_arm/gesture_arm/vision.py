"""Kamera (lub plik wideo) + MediaPipe Hand Landmarker (Tasks API)."""
from __future__ import annotations

import os
import sys
import threading
import time

import cv2
import numpy as np

from . import config as C
from .features import HandObservation

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/latest/hand_landmarker.task")

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
]


class FrameSource:
    """Źródło klatek: numer kamery (wątek czyta w tle, zawsze dostajemy
    NAJŚWIEŻSZĄ klatkę — bez kolejki, która dodaje opóźnienie) albo plik
    wideo (klatka po klatce, czas z numeru klatki -> powtarzalne testy)."""

    def __init__(self, source: str | int = C.CAMERA_INDEX):
        self.is_camera = isinstance(source, int) or str(source).isdigit()
        self.grabbed = 0
        if self.is_camera:
            backend = cv2.CAP_DSHOW if sys.platform.startswith("win") else cv2.CAP_V4L2
            self.cap = cv2.VideoCapture(int(source), backend)
            if C.USE_MJPG:
                self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, C.FRAME_WIDTH)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, C.FRAME_HEIGHT)
            self.cap.set(cv2.CAP_PROP_FPS, C.CAMERA_FPS)
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            if not self.cap.isOpened():
                raise RuntimeError(f"Nie mogę otworzyć kamery {source}")
            self._cond = threading.Condition()
            self._frame, self._t, self._new, self._running = None, 0.0, False, True
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()
        else:
            self.cap = cv2.VideoCapture(str(source))
            if not self.cap.isOpened():
                raise RuntimeError(f"Nie mogę otworzyć pliku {source}")
            self.file_fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
            self._idx = 0

    def describe(self) -> str:
        w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        return f"{'kamera' if self.is_camera else 'wideo'} {w}x{h} @ {fps:.0f} fps"

    def _loop(self):
        while self._running:
            ok, frame = self.cap.read()
            t = time.monotonic()
            if not ok:
                time.sleep(0.01)
                continue
            with self._cond:
                self._frame, self._t, self._new = frame, t, True
                self.grabbed += 1
                self._cond.notify_all()

    def read(self) -> tuple[np.ndarray | None, float]:
        if self.is_camera:
            with self._cond:
                self._cond.wait_for(lambda: self._new, timeout=1.0)
                if not self._new:
                    return None, 0.0          # kamera przestała dawać obraz
                self._new = False
                return self._frame, self._t
        ok, frame = self.cap.read()
        if not ok:
            return None, 0.0
        self._idx += 1
        self.grabbed += 1
        return frame, self._idx / self.file_fps

    def close(self):
        if self.is_camera:
            self._running = False
            self._thread.join(timeout=1.0)
        self.cap.release()


class HandTracker:
    def __init__(self, model_path: str = C.MODEL_PATH):
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Brak modelu {model_path}. Pobierz go:\n  {MODEL_URL}\n"
                f"i zapisz jako {model_path}")
        import mediapipe as mp          # import tutaj: testy nie potrzebują mediapipe
        self._mp = mp
        vision = mp.tasks.vision
        opts = vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=model_path),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=C.NUM_HANDS,
            min_hand_detection_confidence=C.MIN_DETECTION_CONF,
            min_hand_presence_confidence=C.MIN_PRESENCE_CONF,
            min_tracking_confidence=C.MIN_TRACKING_CONF,
        )
        self.landmarker = vision.HandLandmarker.create_from_options(opts)
        self._last_ts = -1

    def detect(self, bgr: np.ndarray, t: float) -> list[HandObservation]:
        rgb = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        ts = max(int(t * 1000), self._last_ts + 1)   # MUSI rosnąć ściśle
        self._last_ts = ts
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        res = self.landmarker.detect_for_video(image, ts)
        hands = []
        for i, lms in enumerate(res.hand_landmarks):
            norm = np.array([[p.x, p.y, p.z] for p in lms], dtype=float)
            world = np.array([[p.x, p.y, p.z] for p in res.hand_world_landmarks[i]], dtype=float)
            cat = res.handedness[i][0]
            hands.append(HandObservation(norm, world, cat.category_name, float(cat.score)))
        return hands

    def close(self):
        self.landmarker.close()


def draw_hand(img: np.ndarray, hand: HandObservation, color=(0, 255, 0)) -> None:
    h, w = img.shape[:2]
    pts = [(int(p[0] * w), int(p[1] * h)) for p in hand.norm]
    for a, b in HAND_CONNECTIONS:
        cv2.line(img, pts[a], pts[b], color, 2)
    for p in pts:
        cv2.circle(img, p, 3, (255, 255, 255), -1)
