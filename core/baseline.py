"""Калибровка базовых значений: сбор эталонных значений пользователя и связь с хранилищем."""
from __future__ import annotations

import logging
import time

from storage.storage import Baseline, Profile, ProfileStorage

logger = logging.getLogger(__name__)

_FEATURE_KEYS = ("ear", "blink_rate", "eye_closure_ms", "head_pitch", "head_variance")


class BaselineCalibrator:
    """Собирает сэмплы признаков за фиксированное время и вычисляет их среднее."""

    def __init__(self, duration_sec: int = 30) -> None:
        self.duration_sec = duration_sec
        self._samples: dict[str, list] = {k: [] for k in _FEATURE_KEYS}
        self._start_ts: float | None = None
        self._active = False

    def set_duration(self, sec: int) -> None:
        if not self._active:
            self.duration_sec = max(10, int(sec))

    def start(self) -> None:
        self._samples  = {k: [] for k in _FEATURE_KEYS}
        self._start_ts = time.monotonic()
        self._active   = True
        logger.info("Калибровка начата (%d с)", self.duration_sec)

    def add_sample(self, features: dict[str, float]) -> None:
        if not self._active:
            return
        for key in _FEATURE_KEYS:
            value = features.get(key)
            if value is not None:
                self._samples[key].append(float(value))

    def progress(self) -> float:
        if not self._active or self._start_ts is None:
            return 0.0
        return max(0.0, min(1.0, (time.monotonic() - self._start_ts) / self.duration_sec))

    def is_active(self) -> bool:
        return self._active

    def is_complete(self) -> bool:
        return self._active and self.progress() >= 1.0

    def finish(self) -> Baseline | None:
        """Завершить калибровку и вернуть вычисленный Baseline или None при отсутствии данных."""
        self._active = False
        means = {k: (sum(v) / len(v) if v else 0.0) for k, v in self._samples.items()}
        if all(v == 0.0 for v in means.values()):
            logger.warning("Калибровка завершилась без данных")
            return None
        baseline = Baseline(
            ear_mean=means["ear"],
            blink_rate_per_min=means["blink_rate"],
            eye_closure_duration_ms=means["eye_closure_ms"],
            head_pitch_mean=means["head_pitch"],
            head_movement_variance=means["head_variance"],
        )
        logger.info("Калибровка завершена: %s", baseline)
        return baseline


class BaselineManager:
    """Управляет активным базлайном и связывает его с постоянным хранилищем."""

    def __init__(self, storage: ProfileStorage) -> None:
        self.storage = storage
        self.profile: Profile = storage.load() or Profile()

    @property
    def baseline(self) -> Baseline | None:
        return self.profile.baseline if self.is_calibrated else None

    @property
    def is_calibrated(self) -> bool:
        b = self.profile.baseline
        return any(
            v != 0.0
            for v in (
                b.ear_mean, b.blink_rate_per_min, b.eye_closure_duration_ms,
                b.head_pitch_mean, b.head_movement_variance,
            )
        )

    def update_baseline(self, baseline: Baseline) -> None:
        self.profile.baseline = baseline
        self.storage.save(self.profile)

    def set_active_model(self, name: str) -> None:
        self.profile.active_model = name
        self.storage.save(self.profile)
