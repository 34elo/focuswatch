"""Отслеживание трендов по двум скользящим окнам и датакласс FeatureVector."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import config


@dataclass
class FeatureVector:
    """Нормализованный вектор признаков с дрейфом, который получают скореры."""
    dev_ear:        float
    dev_blink:      float
    dev_pitch:      float
    dev_closure:    float
    drift_ear:      float
    drift_blink:    float
    drift_pitch:    float
    session_minutes: float
    is_calibrated:  bool
    timestamp:      float


class TrendTracker:
    """Отношение среднего короткого окна к длинному для одного нормализованного признака.

    Возвращает mean_short / mean_long; 1.0 — стабильно, < 1.0 — признак снижается.
    Возвращает 1.0 пока окна не заполнены достаточным числом сэмплов.
    """

    def __init__(self, reactivity: float = 1.0) -> None:
        self._window_short: deque = deque()
        self._window_long:  deque = deque()
        self._set_sizes(reactivity)

    def _set_sizes(self, reactivity: float) -> None:
        short  = max(10, int(config.TREND_SHORT_WINDOW_SEC / reactivity))
        long_  = max(30, int(config.TREND_LONG_WINDOW_SEC  / reactivity))
        old_s  = list(self._window_short)[-short:]
        old_l  = list(self._window_long)[-long_:]
        self._window_short = deque(old_s, maxlen=short)
        self._window_long  = deque(old_l, maxlen=long_)

    def set_reactivity(self, reactivity: float) -> None:
        self._set_sizes(reactivity)

    def update(self, value: float) -> float:
        self._window_short.append(value)
        self._window_long.append(value)
        return self.drift()

    def drift(self) -> float:
        if len(self._window_short) < 10 or len(self._window_long) < 30:
            return 1.0
        mean_s = sum(self._window_short) / len(self._window_short)
        mean_l = sum(self._window_long)  / len(self._window_long)
        return mean_s / max(mean_l, config.EPSILON)

    def reset(self) -> None:
        self._window_short.clear()
        self._window_long.clear()
