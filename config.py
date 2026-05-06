"""FocusWatch — глобальные константы конфигурации."""
from __future__ import annotations

# Масштабирует все EMA-альфы и окна трендов; диапазон 0.1 (инертно) — 5.0 (чувствительно)
REACTIVITY: float = 1.0

EAR_EMA_ALPHA:     float = 0.15
PITCH_EMA_ALPHA:   float = 0.08
CLOSURE_EMA_ALPHA: float = 0.20
FAST_SCORE_ALPHA:  float = 0.15
SLOW_SCORE_ALPHA:  float = 0.03

FAST_SCORE_WEIGHT: float = 0.3
SLOW_SCORE_WEIGHT: float = 0.7

TREND_SHORT_WINDOW_SEC: int = 60
TREND_LONG_WINDOW_SEC:  int = 300

RULE_EAR_THRESHOLD:         float = 0.85
RULE_BLINK_THRESHOLD:       float = 0.65
RULE_CLOSURE_THRESHOLD:     float = 1.35
RULE_PITCH_THRESHOLD:       float = 1.20
RULE_SESSION_THRESHOLD_MIN: float = 45.0

DRIFT_EAR_THRESHOLD:    float = 0.97
DRIFT_EAR_MULTIPLIER:   float = 1.30
DRIFT_BLINK_THRESHOLD:  float = 0.95
DRIFT_BLINK_MULTIPLIER: float = 1.20
DRIFT_PITCH_THRESHOLD:  float = 1.05
DRIFT_PITCH_MULTIPLIER: float = 1.15

MIN_DISPLAY_SECONDS:      int   = 30
CALIBRATION_DURATION_SEC: int   = 30
EPSILON: float = 1e-6

TARGET_FPS:   int = 20
CAMERA_INDEX: int = 0
