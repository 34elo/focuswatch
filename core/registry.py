"""Реестр моделей: хранит доступные скореры и активный выбор."""
from __future__ import annotations

import logging

from core.scorer import MLScorer, RuleBasedScorer, Scorer

logger = logging.getLogger(__name__)


class ModelRegistry:
    """Словарь имя → скорер с указателем на активный скорер."""

    def __init__(self) -> None:
        self._scorers: dict[str, Scorer] = {}
        self._active: str = ""
        self.register(RuleBasedScorer())
        self.register(MLScorer())
        self.set_active("rule_based")

    def register(self, scorer: Scorer) -> None:
        self._scorers[scorer.name] = scorer
        logger.info("Зарегистрирован скорер: %s", scorer.name)

    def available(self) -> list[str]:
        return list(self._scorers.keys())

    def active_name(self) -> str:
        return self._active

    def set_active(self, name: str) -> bool:
        if name not in self._scorers:
            logger.warning("Неизвестный скорер: %s", name)
            return False
        self._active = name
        logger.info("Активный скорер: %s", name)
        return True

    def get_active_scorer(self) -> Scorer:
        return self._scorers[self._active]
