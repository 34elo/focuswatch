"""Извлечение признаков: EAR, детектор мигания, частота мигания, наклон и дисперсия головы."""
from __future__ import annotations

import logging
import time
from collections import deque
from dataclasses import dataclass
from typing import Deque

import numpy as np

logger = logging.getLogger(__name__)

LEFT_EYE_IDX  = [362, 385, 387, 263, 373, 380]
RIGHT_EYE_IDX = [33,  160, 158, 133, 153, 144]

NOSE_TIP_IDX = 1
CHIN_IDX     = 152

DEFAULT_EAR_THRESHOLD = 0.21
MIN_BLINK_FRAMES      = 2


def _euclid(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b))


def _eye_ear(landmarks: np.ndarray, idx: list[int]) -> float:
    """EAR для одного глаза по 6 ориентирам (Soukupová & Čech 2016)."""
    p1, p2, p3, p4, p5, p6 = (landmarks[i] for i in idx)
    horizontal = _euclid(p1, p4)
    if horizontal < 1e-6:
        return 0.0
    return (_euclid(p2, p6) + _euclid(p3, p5)) / (2.0 * horizontal)


def compute_ear(landmarks: np.ndarray | None) -> float | None:
    """Среднее EAR по обоим глазам; None если ориентиры недоступны."""
    if landmarks is None:
        return None
    try:
        left  = _eye_ear(landmarks, LEFT_EYE_IDX)
        right = _eye_ear(landmarks, RIGHT_EYE_IDX)
        ear   = (left + right) / 2.0
        logger.debug("EAR: левый=%.3f правый=%.3f среднее=%.3f", left, right, ear)
        return ear
    except (IndexError, ValueError) as exc:
        logger.debug("Ошибка вычисления EAR: %s", exc)
        return None


def compute_head_pitch(landmarks: np.ndarray | None) -> float | None:
    """Угол наклона головы по вектору нос–подбородок."""
    if landmarks is None:
        return None
    try:
        nose  = landmarks[NOSE_TIP_IDX]
        chin  = landmarks[CHIN_IDX]
        dy    = chin[1] - nose[1]
        dx    = chin[0] - nose[0]
        if abs(dy) < 1e-6:
            return 0.0
        pitch = float(np.degrees(np.arctan2(dx, dy)))
        logger.debug("Наклон головы: %.2f°", pitch)
        return pitch
    except (IndexError, ValueError) as exc:
        logger.debug("Ошибка вычисления наклона головы: %s", exc)
        return None


@dataclass
class BlinkEvent:
    """Одно завершённое мигание: метка времени начала и длительность смыкания в мс."""
    start_ts:    float
    duration_ms: float


class BlinkDetector:
    """Конечный автомат на кадр, генерирующий BlinkEvent при завершении мигания."""

    def __init__(
        self,
        ear_threshold: float = DEFAULT_EAR_THRESHOLD,
        min_frames:    int   = MIN_BLINK_FRAMES,
    ) -> None:
        self.ear_threshold      = ear_threshold
        self.min_frames         = min_frames
        self._closed_frames     = 0
        self._closure_start_ts: float | None = None
        self.last_blink:        BlinkEvent | None = None

    def update(self, ear: float | None, timestamp: float | None = None) -> BlinkEvent | None:
        """Принять EAR текущего кадра; вернуть BlinkEvent в момент завершения мигания."""
        if ear is None:
            return None
        ts = timestamp if timestamp is not None else time.monotonic()

        if ear < self.ear_threshold:
            if self._closed_frames == 0:
                self._closure_start_ts = ts
            self._closed_frames += 1
            return None

        if self._closed_frames >= self.min_frames and self._closure_start_ts is not None:
            duration_ms = (ts - self._closure_start_ts) * 1000.0
            event = BlinkEvent(start_ts=self._closure_start_ts, duration_ms=duration_ms)
            self.last_blink        = event
            self._closed_frames    = 0
            self._closure_start_ts = None
            logger.debug("Мигание: %.1f мс", duration_ms)
            return event

        self._closed_frames    = 0
        self._closure_start_ts = None
        return None


class BlinkRateTracker:
    """Скользящее окно для подсчёта частоты мигания (мигания/мин)."""

    def __init__(self, window_sec: float = 60.0) -> None:
        self.window_sec  = window_sec
        self._events: Deque[float] = deque()
        self._total: int = 0

    def record(self, timestamp: float | None = None) -> None:
        ts = timestamp if timestamp is not None else time.monotonic()
        self._events.append(ts)
        self._total += 1

    def rate_per_min(self, now: float | None = None) -> float:
        ts     = now if now is not None else time.monotonic()
        cutoff = ts - self.window_sec
        while self._events and self._events[0] < cutoff:
            self._events.popleft()
        rate = len(self._events) * (60.0 / self.window_sec)
        logger.debug("Частота мигания: %.1f /мин (%d событий)", rate, len(self._events))
        return rate

    def total_count(self) -> int:
        return self._total

    def reset_total(self) -> None:
        self._total = 0


class HeadMovementVarianceTracker:
    """Стандартное отклонение Y-позиции головы по скользящему окну."""

    def __init__(self, window_frames: int = 30) -> None:
        self._samples: Deque[float] = deque(maxlen=window_frames)

    def update(self, y_value: float | None) -> float:
        if y_value is None:
            return self.value()
        self._samples.append(float(y_value))
        return self.value()

    def value(self) -> float:
        if len(self._samples) < 2:
            return 0.0
        return float(np.std(self._samples))


class HeadPitchSmoother:
    """Скользящее среднее для сигнала наклона головы."""

    def __init__(self, window_frames: int = 10) -> None:
        self._samples: Deque[float] = deque(maxlen=window_frames)

    def update(self, pitch: float | None) -> float | None:
        if pitch is None:
            return self.value()
        self._samples.append(float(pitch))
        return self.value()

    def value(self) -> float | None:
        if not self._samples:
            return None
        return float(np.mean(self._samples))
