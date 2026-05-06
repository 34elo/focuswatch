"""ScoringPipeline — пятислойный пайплайн скоринга усталости."""
from __future__ import annotations

import logging
import time
from collections import deque
from dataclasses import dataclass, field

import config
from core.scorer import Contribution, RuleBasedScorer, ScoreResult, Scorer
from core.smoothing import EMAFilter, scale_alpha
from core.trend import FeatureVector, TrendTracker
from storage.storage import Baseline

logger = logging.getLogger(__name__)


@dataclass
class RawFeatures:
    """Сырые значения признаков одного тика из потока захвата."""
    ear:            float
    blink_rate:     float
    eye_closure_ms: float
    head_pitch:     float
    head_variance:  float


@dataclass
class DisplayState:
    """Всё необходимое UI для одного тика."""
    displayed_score:   float | None
    trend_direction:   str
    top_contributions: list[Contribution]
    method:            str
    is_calibrated:     bool
    is_warming_up:     bool
    session_minutes:   float
    normalized:        dict[str, float] | None
    elapsed_sec:       float = 0.0
    drift_ear:         float = 1.0
    drift_blink:       float = 1.0
    drift_pitch:       float = 1.0
    raw_score:         float | None = None


class ScoringPipeline:
    """Объединяет все пять слоёв скоринга в один вызов update().

    Слой 1 — EMA-сглаживание признаков
    Слой 2 — Нормализация по базлайну
    Слой 3 — Отслеживание дрейфа (тренд)
    Слой 4 — Модель скоринга (rule-based или ML)
    Слой 5 — Сглаживание скора + формирование DisplayState
    """

    def __init__(self, reactivity: float = 1.0) -> None:
        self._reactivity = reactivity
        self._baseline: Baseline | None = None
        self._scorer: Scorer = RuleBasedScorer()
        self._scorer.set_reactivity(reactivity)

        self._ear_ema     = EMAFilter(scale_alpha(config.EAR_EMA_ALPHA,     reactivity))
        self._pitch_ema   = EMAFilter(scale_alpha(config.PITCH_EMA_ALPHA,   reactivity))
        self._closure_ema = EMAFilter(scale_alpha(config.CLOSURE_EMA_ALPHA, reactivity))

        self._ear_trend   = TrendTracker(reactivity)
        self._blink_trend = TrendTracker(reactivity)
        self._pitch_trend = TrendTracker(reactivity)

        self._fast_ema = EMAFilter(scale_alpha(config.FAST_SCORE_ALPHA, reactivity))
        self._slow_ema = EMAFilter(scale_alpha(config.SLOW_SCORE_ALPHA, reactivity))

        # История скора для определения направления тренда (~5 мин при 1 Гц)
        self._score_history: deque = deque(maxlen=300)
        self._session_start: float | None = None
        self._elapsed_sec: float = 0.0

    @property
    def baseline(self) -> Baseline | None:
        return self._baseline

    def set_baseline(self, baseline: Baseline) -> None:
        self._baseline = baseline
        self._reset_state()

    def set_scorer(self, scorer: Scorer) -> None:
        self._scorer = scorer
        self._scorer.set_reactivity(self._reactivity)

    def set_reactivity(self, reactivity: float) -> None:
        self._reactivity = reactivity
        self._scorer.set_reactivity(reactivity)
        self._ear_ema.set_alpha(scale_alpha(config.EAR_EMA_ALPHA,     reactivity))
        self._pitch_ema.set_alpha(scale_alpha(config.PITCH_EMA_ALPHA,   reactivity))
        self._closure_ema.set_alpha(scale_alpha(config.CLOSURE_EMA_ALPHA, reactivity))
        self._ear_trend.set_reactivity(reactivity)
        self._blink_trend.set_reactivity(reactivity)
        self._pitch_trend.set_reactivity(reactivity)
        self._fast_ema.set_alpha(scale_alpha(config.FAST_SCORE_ALPHA, reactivity))
        self._slow_ema.set_alpha(scale_alpha(config.SLOW_SCORE_ALPHA, reactivity))

    def start_session(self) -> None:
        self._session_start = time.monotonic()
        self._elapsed_sec   = 0.0
        self._score_history.clear()
        self._reset_state()

    def update(self, raw: RawFeatures) -> DisplayState:
        """Обработать один тик; продвинуть все слои и вернуть DisplayState."""
        now = time.monotonic()
        if self._session_start is not None:
            self._elapsed_sec = now - self._session_start
        session_minutes = self._elapsed_sec / 60.0
        method = self._scorer.name

        if self._baseline is None:
            return DisplayState(
                displayed_score=None, trend_direction="→", top_contributions=[],
                method=method, is_calibrated=False, is_warming_up=True,
                session_minutes=session_minutes, normalized=None,
                elapsed_sec=self._elapsed_sec,
            )

        # Слой 1 — EMA-сглаживание
        ear_s     = self._ear_ema.update(raw.ear)
        pitch_s   = self._pitch_ema.update(raw.head_pitch)
        closure_s = self._closure_ema.update(raw.eye_closure_ms)

        # Слой 2 — Нормализация: текущее / эталон, 1.0 = норма
        b   = self._baseline
        eps = config.EPSILON
        dev_ear     = ear_s          / max(b.ear_mean,                eps)
        dev_blink   = raw.blink_rate / max(b.blink_rate_per_min,      eps)
        dev_pitch   = pitch_s        / max(b.head_pitch_mean,         eps)
        dev_closure = closure_s      / max(b.eye_closure_duration_ms, eps)
        dev_var     = raw.head_variance / max(b.head_movement_variance, eps)

        normalized = {
            "ear":            dev_ear,
            "blink_rate":     dev_blink,
            "eye_closure_ms": dev_closure,
            "head_pitch":     dev_pitch,
            "head_variance":  dev_var,
        }

        # Слой 3 — Дрейф: short_mean / long_mean, < 1.0 значит признак снижается
        drift_ear   = self._ear_trend.update(dev_ear)
        drift_blink = self._blink_trend.update(dev_blink)
        drift_pitch = self._pitch_trend.update(dev_pitch)

        fv = FeatureVector(
            dev_ear=dev_ear, dev_blink=dev_blink,
            dev_pitch=dev_pitch, dev_closure=dev_closure,
            drift_ear=drift_ear, drift_blink=drift_blink, drift_pitch=drift_pitch,
            session_minutes=session_minutes, is_calibrated=True, timestamp=now,
        )

        # Слой 4 — Модель скоринга
        result: ScoreResult = self._scorer.score(fv)

        # Слой 5 — Сглаживание скора: быстрое EMA + медленное EMA с весами 0.3/0.7
        fast_score = self._fast_ema.update(result.raw_score)
        slow_score = self._slow_ema.update(result.raw_score)
        displayed  = config.FAST_SCORE_WEIGHT * fast_score + config.SLOW_SCORE_WEIGHT * slow_score
        self._score_history.append(displayed)

        min_sec      = max(10, int(config.MIN_DISPLAY_SECONDS / self._reactivity))
        is_warming_up = self._elapsed_sec < min_sec

        return DisplayState(
            displayed_score=None if is_warming_up else displayed,
            trend_direction=self._trend_direction(),
            top_contributions=result.contributions[:3],
            method=result.method,
            is_calibrated=True,
            is_warming_up=is_warming_up,
            session_minutes=session_minutes,
            normalized=normalized,
            elapsed_sec=self._elapsed_sec,
            drift_ear=drift_ear,
            drift_blink=drift_blink,
            drift_pitch=drift_pitch,
            raw_score=result.raw_score,
        )

    def _reset_state(self) -> None:
        for ema in (self._ear_ema, self._pitch_ema, self._closure_ema,
                    self._fast_ema, self._slow_ema):
            ema.reset()
        for tracker in (self._ear_trend, self._blink_trend, self._pitch_trend):
            tracker.reset()
        self._score_history.clear()

    def _trend_direction(self) -> str:
        history = self._score_history
        if len(history) < 30:
            return "→"
        recent  = list(history)[-30:]
        earlier = list(history)[-120:-90]
        if not earlier:
            return "→"
        delta = sum(recent) / len(recent) - sum(earlier) / len(earlier)
        if delta > 0.05:
            return "↑"
        if delta < -0.05:
            return "↓"
        return "→"
