"""Вкладка «Настройки»: модель, чувствительность, калибровка, запись."""
from __future__ import annotations

from typing import Callable, List, Optional

import customtkinter as ctk

from ui.theme import ACCENT, BG, BG_SOFT, BORDER, BORDER_SOFT, TEXT, TEXT_DIM, TEXT_MUTE


class _Section(ctk.CTkFrame):
    def __init__(self, master, title: str) -> None:
        super().__init__(master, fg_color="transparent")
        ctk.CTkLabel(
            self, text=title.upper(),
            font=("Helvetica", 9, "bold"), text_color=TEXT_MUTE,
            anchor="w",
        ).pack(anchor="w", pady=(0, 4))

        self.body = ctk.CTkFrame(
            self, fg_color=BG, border_width=1,
            border_color=BORDER_SOFT, corner_radius=9,
        )
        self.body.pack(fill="x")


_MODEL_LABELS: dict[str, str] = {
    "rule_based": "Правила",
    "ml":         "ML (RF)",
}


class SettingsPanel(ctk.CTkFrame):
    """Вкладка настроек: модель, реактивность, калибровка, запись."""

    def __init__(
        self,
        master,
        on_reactivity_change: Callable[[float], None],
        on_model_change: Optional[Callable[[str], None]] = None,
        on_calib_time_change: Optional[Callable[[int], None]] = None,
        on_calibrate: Optional[Callable[[], None]] = None,
        on_recording_change: Optional[Callable[[bool], None]] = None,
        available_models: Optional[List[str]] = None,
        initial_reactivity: float = 1.0,
        initial_model: str = "rule_based",
        initial_calib_sec: int = 30,
        initial_recording: bool = True,
    ) -> None:
        super().__init__(master, fg_color=BG_SOFT, corner_radius=0)
        self._on_reactivity   = on_reactivity_change
        self._on_model_change = on_model_change
        self._on_calib_time   = on_calib_time_change
        self._on_calibrate    = on_calibrate
        self._on_recording    = on_recording_change

        scroll = ctk.CTkScrollableFrame(self, fg_color=BG_SOFT, corner_radius=0)
        scroll.pack(fill="both", expand=True, padx=0, pady=0)
        scroll.grid_columnconfigure(0, weight=1)

        if available_models:
            self._build_model_selector(scroll, available_models, initial_model)
        self._build_reactivity(scroll, initial_reactivity)
        self._build_calibration(scroll, initial_calib_sec)
        self._build_recording(scroll, initial_recording)

    def _build_model_selector(
        self, parent, available_models: List[str], initial_model: str
    ) -> None:
        sec = _Section(parent, "Модель оценки")
        sec.pack(fill="x", padx=14, pady=(14, 8))

        labels = [_MODEL_LABELS.get(m, m) for m in available_models]
        self._model_names = available_models

        self._model_seg = ctk.CTkSegmentedButton(
            sec.body,
            values=labels,
            command=self._on_model_seg,
            font=("Helvetica", 11),
            selected_color=ACCENT,
            selected_hover_color="#4a6899",
            unselected_color=BG,
            unselected_hover_color=BORDER_SOFT,
            text_color=TEXT,
            text_color_disabled=TEXT_MUTE,
            fg_color=BORDER_SOFT,
        )
        self._model_seg.pack(fill="x", padx=12, pady=12)

        initial_label = _MODEL_LABELS.get(initial_model, initial_model)
        if initial_label in labels:
            self._model_seg.set(initial_label)

    def _on_model_seg(self, label: str) -> None:
        # Reverse-map label → internal name
        name = next(
            (n for n, lbl in _MODEL_LABELS.items() if lbl == label),
            label,
        )
        if self._on_model_change:
            self._on_model_change(name)

    def set_model(self, name: str) -> None:
        """Обновить выбор модели программно."""
        if not hasattr(self, "_model_seg"):
            return
        label = _MODEL_LABELS.get(name, name)
        self._model_seg.set(label)

    def _build_reactivity(self, parent, initial: float) -> None:
        sec = _Section(parent, "Чувствительность")
        sec.pack(fill="x", padx=14, pady=(0, 8))

        row = ctk.CTkFrame(sec.body, fg_color="transparent")
        row.pack(fill="x", padx=12, pady=(12, 12))
        row.grid_columnconfigure(0, weight=1)

        self._react_slider = ctk.CTkSlider(
            row, from_=0.1, to=5.0, number_of_steps=49,
            command=self._on_slider,
            button_color=ACCENT, button_hover_color="#4a6899",
            progress_color=ACCENT, fg_color=BORDER,
        )
        self._react_slider.set(initial)
        self._react_slider.grid(row=0, column=0, sticky="ew", padx=(0, 8))

        self._react_val = ctk.CTkLabel(
            row, text=f"{initial:.1f}",
            font=("Courier", 13, "bold"), text_color=TEXT, width=30,
        )
        self._react_val.grid(row=0, column=1)

    def _on_slider(self, v: float) -> None:
        self._react_val.configure(text=f"{v:.1f}")
        self._on_reactivity(round(v, 1))

    def _build_calibration(self, parent, initial_sec: int) -> None:
        sec = _Section(parent, "Калибровка")
        sec.pack(fill="x", padx=14, pady=(0, 8))

        dur_row = ctk.CTkFrame(sec.body, fg_color="transparent")
        dur_row.pack(fill="x", padx=12, pady=(12, 8))

        ctk.CTkLabel(dur_row, text="Длительность:",
                     font=("Helvetica", 11), text_color=TEXT_DIM).pack(side="left")

        calib_entry_frame = ctk.CTkFrame(
            dur_row, fg_color=BG, border_width=1,
            border_color=BORDER, corner_radius=7,
        )
        calib_entry_frame.pack(side="left", padx=8)

        self._calib_entry = ctk.CTkEntry(
            calib_entry_frame, width=46, border_width=0,
            fg_color=BG, text_color=TEXT,
            font=("Courier", 12, "bold"),
        )
        self._calib_entry.insert(0, str(initial_sec))
        self._calib_entry.pack(side="left", padx=4)

        ctk.CTkLabel(calib_entry_frame, text="с",
                     font=("Helvetica", 11), text_color=TEXT_MUTE).pack(side="left", padx=(0, 4))

        self._calib_apply_btn = ctk.CTkButton(
            dur_row, text="✓", width=30,
            fg_color=ACCENT, hover_color="#4a6899",
            font=("Helvetica", 12),
            command=self._apply_calib,
        )
        self._calib_apply_btn.pack(side="left")

        self._calib_error = ctk.CTkLabel(
            sec.body, text="", font=("Helvetica", 10), text_color="#c96a3f",
        )
        self._calib_error.pack(fill="x", padx=12)

        if self._on_calibrate:
            ctk.CTkButton(
                sec.body, text="Начать калибровку",
                fg_color=ACCENT, hover_color="#4a6899",
                font=("Helvetica", 12),
                command=self._on_calibrate,
            ).pack(fill="x", padx=12, pady=(4, 12))
        else:
            ctk.CTkFrame(sec.body, fg_color="transparent", height=8).pack()

    def _apply_calib(self) -> None:
        raw = self._calib_entry.get().strip()
        try:
            val = int(raw)
        except ValueError:
            self._calib_error.configure(text="Введите целое число")
            return
        if not (10 <= val <= 300):
            self._calib_error.configure(text="Диапазон: 10–300 с")
            return
        self._calib_error.configure(text="")
        if self._on_calib_time:
            self._on_calib_time(val)

    def _build_recording(self, parent, initial: bool) -> None:
        sec = _Section(parent, "Запись сессии")
        sec.pack(fill="x", padx=14, pady=(0, 16))

        row = ctk.CTkFrame(sec.body, fg_color="transparent")
        row.pack(fill="x", padx=12, pady=12)

        info = ctk.CTkFrame(row, fg_color="transparent")
        info.pack(side="left", fill="x", expand=True)

        ctk.CTkLabel(info, text="Сохранять историю",
                     font=("Helvetica", 12), text_color=TEXT).pack(anchor="w")
        ctk.CTkLabel(info, text="~/FocusWatch/sessions.csv",
                     font=("Courier", 9), text_color=TEXT_MUTE).pack(anchor="w", pady=(2, 0))

        self._rec_switch = ctk.CTkSwitch(
            row, text="",
            command=self._on_rec_toggle,
            button_color=ACCENT, button_hover_color="#4a6899",
            progress_color=ACCENT, fg_color=BORDER,
        )
        if initial:
            self._rec_switch.select()
        else:
            self._rec_switch.deselect()
        self._rec_switch.pack(side="right")

    def _on_rec_toggle(self) -> None:
        if self._on_recording:
            self._on_recording(bool(self._rec_switch.get()))

    def set_reactivity(self, value: float) -> None:
        self._react_slider.set(value)
        self._react_val.configure(text=f"{value:.1f}")

    def set_calib_sec(self, value: int) -> None:
        self._calib_entry.delete(0, "end")
        self._calib_entry.insert(0, str(value))
