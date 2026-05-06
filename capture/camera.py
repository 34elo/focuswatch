"""Захват с веб-камеры + MediaPipe FaceLandmarker в отдельном daemon-потоке."""
from __future__ import annotations

import logging
import threading
import time
import urllib.request
from pathlib import Path
from typing import Callable

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

logger = logging.getLogger(__name__)

LandmarkCallback = Callable[[np.ndarray | None, float], None]

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent / "data" / "face_landmarker.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)


def ensure_face_landmarker_model(model_path: Path = DEFAULT_MODEL_PATH) -> Path | None:
    """Скачать модель FaceLandmarker при первом запуске; вернуть путь или None при ошибке."""
    if model_path.exists() and model_path.stat().st_size > 0:
        return model_path
    try:
        model_path.parent.mkdir(parents=True, exist_ok=True)
        logger.info("Скачивание модели FaceLandmarker → %s", model_path)
        urllib.request.urlretrieve(MODEL_URL, model_path)
        logger.info("Модель скачана (%.1f МБ)", model_path.stat().st_size / 1e6)
        return model_path
    except Exception as exc:
        logger.exception("Ошибка скачивания модели FaceLandmarker: %s", exc)
        return None


class CameraCapture:
    """Фоновый читатель веб-камеры, передающий 478 ориентиров лица в callback на каждый кадр."""

    def __init__(
        self,
        on_landmarks: LandmarkCallback,
        camera_index: int = 0,
        target_fps: int = 15,
        model_path: Path = DEFAULT_MODEL_PATH,
    ) -> None:
        self.on_landmarks  = on_landmarks
        self.camera_index  = camera_index
        self.target_fps    = max(1, target_fps)
        self.model_path    = model_path
        self._thread: threading.Thread | None = None
        self._stop_event   = threading.Event()
        self._error: str | None = None
        self._lock         = threading.Lock()
        self._running      = False
        self._snap_lock    = threading.Lock()
        self._snap_frame: np.ndarray | None = None
        self._snap_lm:    np.ndarray | None = None

    def start(self) -> bool:
        """Запустить поток захвата; вернуть False если уже работает."""
        with self._lock:
            if self._running:
                return False
            self._stop_event.clear()
            self._error  = None
            self._thread = threading.Thread(target=self._run, name="CameraCapture", daemon=True)
            self._running = True
            self._thread.start()
            logger.info("Поток захвата запущен (индекс=%d, fps=%d)", self.camera_index, self.target_fps)
            return True

    def stop(self, timeout: float = 2.0) -> None:
        """Сигнализировать потоку остановиться и дождаться завершения."""
        with self._lock:
            if not self._running:
                return
            self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
        with self._lock:
            self._running = False
            self._thread  = None
        logger.info("Поток захвата остановлен")

    def is_running(self) -> bool:
        with self._lock:
            return self._running

    def last_error(self) -> str | None:
        with self._lock:
            return self._error

    def snapshot(self) -> tuple[np.ndarray, np.ndarray | None] | None:
        """Вернуть (bgr_frame, landmarks_array) последнего обработанного кадра или None."""
        with self._snap_lock:
            if self._snap_frame is None:
                return None
            lm_copy = self._snap_lm.copy() if self._snap_lm is not None else None
            return self._snap_frame.copy(), lm_copy

    def _set_error(self, message: str) -> None:
        with self._lock:
            self._error = message
        logger.error(message)

    def _build_landmarker(self) -> mp_vision.FaceLandmarker | None:
        resolved = ensure_face_landmarker_model(self.model_path)
        if resolved is None:
            self._set_error("Модель не найдена и загрузка не удалась — проверьте сеть")
            return None
        try:
            base_options = mp_python.BaseOptions(model_asset_path=str(resolved))
            options = mp_vision.FaceLandmarkerOptions(
                base_options=base_options,
                running_mode=mp_vision.RunningMode.VIDEO,
                num_faces=1,
                min_face_detection_confidence=0.5,
                min_face_presence_confidence=0.5,
                min_tracking_confidence=0.5,
            )
            landmarker = mp_vision.FaceLandmarker.create_from_options(options)
            logger.info("FaceLandmarker инициализирован")
            return landmarker
        except Exception as exc:
            self._set_error(f"Ошибка инициализации FaceLandmarker: {exc}")
            return None

    def _run(self) -> None:
        cap = cv2.VideoCapture(self.camera_index)
        if not cap.isOpened():
            self._set_error(f"Не удалось открыть камеру #{self.camera_index}")
            with self._lock:
                self._running = False
            return

        landmarker = self._build_landmarker()
        if landmarker is None:
            cap.release()
            with self._lock:
                self._running = False
            return

        frame_interval   = 1.0 / self.target_fps
        last_ts_ms       = -1
        frames_processed = 0
        fps_log_ts       = time.monotonic()

        logger.info("Цикл захвата начат")
        try:
            while not self._stop_event.is_set():
                loop_start = time.monotonic()
                ok, frame  = cap.read()
                if not ok or frame is None:
                    time.sleep(frame_interval)
                    continue

                rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                ts    = time.monotonic()
                ts_ms = int(ts * 1000)
                # MediaPipe требует строго возрастающие временные метки
                if ts_ms <= last_ts_ms:
                    ts_ms = last_ts_ms + 1
                last_ts_ms = ts_ms

                landmarks_array: np.ndarray | None = None
                try:
                    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                    result   = landmarker.detect_for_video(mp_image, ts_ms)
                    if result.face_landmarks:
                        h, w            = frame.shape[:2]
                        lm              = result.face_landmarks[0]
                        landmarks_array = np.array(
                            [(p.x * w, p.y * h, p.z * w) for p in lm], dtype=np.float32
                        )
                        logger.debug("Ориентиры лица: %d точек", len(landmarks_array))
                except Exception:
                    logger.exception("Ошибка детекции ориентиров")

                with self._snap_lock:
                    self._snap_frame = frame
                    self._snap_lm    = landmarks_array

                try:
                    self.on_landmarks(landmarks_array, ts)
                except Exception:
                    logger.exception("Ошибка в callback ориентиров")

                frames_processed += 1
                elapsed = time.monotonic() - fps_log_ts
                if elapsed >= 30.0:
                    logger.info("FPS камеры: %.1f", frames_processed / elapsed)
                    frames_processed = 0
                    fps_log_ts       = time.monotonic()

                sleep_time = frame_interval - (time.monotonic() - loop_start)
                if sleep_time > 0:
                    time.sleep(sleep_time)

        except Exception as exc:
            self._set_error(f"Ошибка в цикле захвата: {exc}")
            logger.exception("Цикл захвата аварийно завершён")
        finally:
            try:
                landmarker.close()
            except Exception:
                logger.exception("Ошибка закрытия FaceLandmarker")
            try:
                cap.release()
            except Exception:
                logger.exception("Ошибка освобождения камеры")
            with self._lock:
                self._running = False
            logger.info("Ресурсы камеры освобождены")
