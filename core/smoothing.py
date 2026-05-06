"""EMA-фильтр и масштабирование альфы через коэффициент реактивности."""
from __future__ import annotations


def scale_alpha(base_alpha: float, reactivity: float) -> float:
    return min(base_alpha * reactivity, 0.95)


class EMAFilter:
    """Экспоненциальное скользящее среднее с настраиваемой альфой."""

    def __init__(self, alpha: float) -> None:
        self.alpha = alpha
        self._value: float | None = None

    def update(self, new_value: float) -> float:
        if self._value is None:
            self._value = new_value
        else:
            self._value = self.alpha * new_value + (1.0 - self.alpha) * self._value
        return self._value

    def set_alpha(self, new_alpha: float) -> None:
        self.alpha = new_alpha

    def reset(self) -> None:
        self._value = None

    @property
    def value(self) -> float | None:
        return self._value
