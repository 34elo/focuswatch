"""Хранилище: профиль пользователя (JSON) и история сессий (CSV)."""
from __future__ import annotations

import csv
import json
import logging
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass
class Baseline:
    """Эталонные значения признаков, собранные в ходе калибровки."""
    ear_mean:                float = 0.0
    blink_rate_per_min:      float = 0.0
    eye_closure_duration_ms: float = 0.0
    head_pitch_mean:         float = 0.0
    head_movement_variance:  float = 0.0


@dataclass
class Profile:
    """Профиль пользователя: базлайн, предпочитаемая модель и реактивность."""
    user_id:                  str      = "default"
    created_at:               str      = ""
    updated_at:               str      = ""
    baseline:                 Baseline = field(default_factory=Baseline)
    calibration_duration_sec: int      = 30
    active_model:             str      = "rule_based"
    reactivity:               float    = 1.0


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class ProfileStorage:
    """Загружает и сохраняет профиль пользователя в формате JSON."""

    def __init__(self, profile_path: Path) -> None:
        self.profile_path = Path(profile_path)
        self.profile_path.parent.mkdir(parents=True, exist_ok=True)

    def load(self) -> Profile | None:
        """Загрузить профиль с диска; вернуть None если файл отсутствует или повреждён."""
        if not self.profile_path.exists():
            return None
        try:
            with self.profile_path.open("r", encoding="utf-8") as f:
                data = json.load(f)
            baseline = Baseline(**data.get("baseline", {}))
            profile  = Profile(
                user_id=data.get("user_id", "default"),
                created_at=data.get("created_at", ""),
                updated_at=data.get("updated_at", ""),
                baseline=baseline,
                calibration_duration_sec=data.get("calibration_duration_sec", 30),
                active_model=data.get("active_model", "rule_based"),
                reactivity=float(data.get("reactivity", 1.0)),
            )
            logger.info("Профиль загружен из %s", self.profile_path)
            return profile
        except (json.JSONDecodeError, TypeError, ValueError) as exc:
            logger.exception("Ошибка загрузки профиля: %s", exc)
            return None

    def save(self, profile: Profile) -> None:
        """Сохранить профиль на диск; автоматически проставляет updated_at."""
        if not profile.created_at:
            profile.created_at = _now_iso()
        profile.updated_at = _now_iso()
        try:
            with self.profile_path.open("w", encoding="utf-8") as f:
                json.dump(asdict(profile), f, indent=2)
            logger.info("Профиль сохранён в %s", self.profile_path)
        except OSError as exc:
            logger.exception("Ошибка сохранения профиля: %s", exc)


SESSION_HEADERS = [
    "timestamp_utc", "ear", "blink_rate", "head_pitch",
    "head_variance", "eye_closure_ms", "score", "score_percent", "method",
]


class SessionStorage:
    """Дописывает события скоринга в CSV-лог сессии (~1 Гц, формат удобен для ML)."""

    def __init__(self, session_path: Path) -> None:
        self.session_path = Path(session_path)
        self.session_path.parent.mkdir(parents=True, exist_ok=True)

        if self.session_path.exists() and self.session_path.stat().st_size > 0:
            try:
                with self.session_path.open("r", encoding="utf-8") as f:
                    first = f.readline().strip("\n\r")
                first_cell = first.split(",", 1)[0].strip() if first else ""
                if first_cell != SESSION_HEADERS[0]:
                    # Старая схема — переименовываем, не удаляем данные
                    legacy = self.session_path.with_name(
                        f"{self.session_path.stem}_legacy_"
                        f"{datetime.now(timezone.utc):%Y%m%d_%H%M%S}.csv"
                    )
                    self.session_path.rename(legacy)
                    logger.info("Устаревшая схема CSV перемещена в %s", legacy)
            except OSError as exc:
                logger.exception("Не удалось проверить схему CSV: %s", exc)

        if not self.session_path.exists() or self.session_path.stat().st_size == 0:
            self._write_header()

    def _write_header(self) -> None:
        try:
            with self.session_path.open("w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(SESSION_HEADERS)
        except OSError as exc:
            logger.exception("Ошибка инициализации CSV: %s", exc)

    def append_row(self, *, timestamp: str, features: dict, score: float, method: str) -> None:
        """Добавить одну строку скоринга в лог сессии."""
        try:
            with self.session_path.open("a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow([
                    timestamp,
                    f"{features.get('ear', 0.0):.4f}",
                    f"{features.get('blink_rate', 0.0):.2f}",
                    f"{features.get('head_pitch', 0.0):.3f}",
                    f"{features.get('head_variance', 0.0):.5f}",
                    f"{features.get('eye_closure_ms', 0.0):.1f}",
                    f"{score:.4f}",
                    f"{int(score * 100)}",
                    method,
                ])
        except OSError as exc:
            logger.exception("Ошибка записи строки сессии: %s", exc)
