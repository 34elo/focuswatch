"""Модели скоринга усталости: Scorer ABC, RuleBasedScorer, MLScorer."""
from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path

import config
from core.trend import FeatureVector

logger = logging.getLogger(__name__)


@dataclass
class Contribution:
    feature_name: str
    value:        float
    contribution: float
    description:  str


@dataclass
class ScoreResult:
    raw_score:     float
    contributions: list[Contribution] = field(default_factory=list)
    method:        str = "rule_based"


def _scale_threshold(base: float, condition: str, reactivity: float) -> float:
    """Сдвинуть порог к 1.0 пропорционально реактивности — при высокой R срабатывает раньше."""
    dist = abs(base - 1.0) / reactivity
    return (1.0 - dist) if condition == "lt" else (1.0 + dist)


class Scorer(ABC):
    name: str = "scorer"
    _reactivity: float = 1.0

    def set_reactivity(self, reactivity: float) -> None:
        self._reactivity = reactivity

    @abstractmethod
    def score(self, features: FeatureVector) -> ScoreResult: ...


class RuleBasedScorer(Scorer):
    """Взвешенная эвристика по нормализованным признакам с мультипликаторами дрейфа."""

    name = "rule_based"

    _BASE_RULES = [
        ("dev_ear",         config.RULE_EAR_THRESHOLD,        "lt", 0.30, "Глаза закрываются сильнее нормы"),
        ("dev_blink",       config.RULE_BLINK_THRESHOLD,      "lt", 0.20, "Моргаете реже обычного"),
        ("dev_closure",     config.RULE_CLOSURE_THRESHOLD,    "gt", 0.25, "Моргания стали длиннее"),
        ("dev_pitch",       config.RULE_PITCH_THRESHOLD,      "gt", 0.15, "Голова наклонена вперёд"),
        ("session_minutes", config.RULE_SESSION_THRESHOLD_MIN,"gt", 0.10, "Работаете без перерыва долго"),
    ]
    _DRIFT_RULES = [
        ("drift_ear",   config.DRIFT_EAR_THRESHOLD,   config.DRIFT_EAR_MULTIPLIER),
        ("drift_blink", config.DRIFT_BLINK_THRESHOLD, config.DRIFT_BLINK_MULTIPLIER),
        ("drift_pitch", config.DRIFT_PITCH_THRESHOLD, config.DRIFT_PITCH_MULTIPLIER),
    ]

    def score(self, features: FeatureVector) -> ScoreResult:
        r = self._reactivity
        contributions: list[Contribution] = []
        raw = 0.0

        for attr, base_thr, cond, weight, desc in self._BASE_RULES:
            value = getattr(features, attr)
            thr   = base_thr if attr == "session_minutes" else _scale_threshold(base_thr, cond, r)
            if (cond == "lt" and value < thr) or (cond == "gt" and value > thr):
                raw += weight
                contributions.append(Contribution(attr, value, weight, desc))

        multiplier = 1.0
        for drift_attr, thr, factor in self._DRIFT_RULES:
            if getattr(features, drift_attr) < thr:
                multiplier *= factor

        final = min(raw * multiplier, 1.0)
        if contributions:
            logger.debug("Правила сработали: %s → %.2f (×%.2f)",
                         [c.feature_name for c in contributions], final, multiplier)

        contributions.sort(key=lambda c: c.contribution, reverse=True)
        return ScoreResult(raw_score=final, contributions=contributions, method="rule_based")


class MLScorer(Scorer):
    """RandomForest-скорер усталости; при отсутствии модели падает на rule-based."""

    name = "ml"

    _MODEL_PATH    = Path(__file__).resolve().parent.parent / "data" / "fatigue_rf_model.joblib"
    _FEATURE_NAMES = [
        "dev_ear", "dev_blink", "dev_pitch", "dev_closure",
        "drift_ear", "drift_blink", "drift_pitch", "session_minutes",
    ]
    _DESCRIPTIONS = {
        "dev_ear":         "Глаза закрываются сильнее нормы",
        "dev_blink":       "Моргаете реже обычного",
        "dev_pitch":       "Голова наклонена вперёд",
        "dev_closure":     "Моргания стали длиннее",
        "drift_ear":       "EAR снижается в последние минуты",
        "drift_blink":     "Частота морганий падает",
        "drift_pitch":     "Наклон головы нарастает",
        "session_minutes": "Работаете без перерыва долго",
    }
    _NEUTRAL = {
        "dev_ear": 1.0, "dev_blink": 1.0, "dev_pitch": 1.0, "dev_closure": 1.0,
        "drift_ear": 1.0, "drift_blink": 1.0, "drift_pitch": 1.0, "session_minutes": 0.0,
    }
    # Нормировочные знаменатели для приведения вкладов к сопоставимому масштабу
    _SCALE = {
        "dev_ear": 0.7, "dev_blink": 0.85, "dev_pitch": 1.0, "dev_closure": 1.0,
        "drift_ear": 0.15, "drift_blink": 0.15, "drift_pitch": 0.15, "session_minutes": 60.0,
    }

    def __init__(self) -> None:
        self._fallback = RuleBasedScorer()
        self._model    = None
        self._importances: list[float] = []
        self._load_model()

    def _load_model(self) -> None:
        try:
            import joblib
            self._model       = joblib.load(self._MODEL_PATH)
            self._importances = list(self._model.named_steps["rf"].feature_importances_)
            logger.info("MLScorer: модель загружена из %s", self._MODEL_PATH)
        except FileNotFoundError:
            logger.info("MLScorer: модель не найдена в %s — используется rule-based", self._MODEL_PATH)
        except Exception as exc:
            logger.warning("MLScorer: ошибка загрузки модели (%s) — используется rule-based", exc)

    def set_reactivity(self, reactivity: float) -> None:
        super().set_reactivity(reactivity)
        self._fallback.set_reactivity(reactivity)

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def score(self, features: FeatureVector) -> ScoreResult:
        if self._model is None:
            result = self._fallback.score(features)
            return ScoreResult(raw_score=result.raw_score, contributions=result.contributions,
                               method="ml (fallback)")

        values = [
            features.dev_ear, features.dev_blink, features.dev_pitch, features.dev_closure,
            features.drift_ear, features.drift_blink, features.drift_pitch,
            features.session_minutes,
        ]
        raw = float(max(0.0, min(1.0, self._model.predict([values])[0])))
        return ScoreResult(raw_score=raw, contributions=self._build_contributions(values, raw),
                           method="ml")

    def _build_contributions(self, values: list[float], raw_score: float) -> list[Contribution]:
        """Приблизительный вклад каждого признака: importance × нормированное отклонение от нейтрали."""
        weights      = []
        total_weight = 0.0
        for name, val, imp in zip(self._FEATURE_NAMES, values, self._importances):
            deviation = abs(val - self._NEUTRAL[name]) / max(self._SCALE[name], 1e-9)
            w = imp * min(deviation, 1.0)
            weights.append(w)
            total_weight += w

        norm    = total_weight if total_weight > 1e-9 else 1.0
        contribs: list[Contribution] = []
        for name, val, w in zip(self._FEATURE_NAMES, values, weights):
            contrib_value = raw_score * w / norm
            if contrib_value > 0.01:
                contribs.append(Contribution(
                    feature_name=name, value=val,
                    contribution=round(contrib_value, 4),
                    description=self._DESCRIPTIONS[name],
                ))

        contribs.sort(key=lambda c: c.contribution, reverse=True)
        return contribs
