"""Вкладка «Камера»: превью с landmarks и статус обнаружения лица."""
from __future__ import annotations

import logging
from typing import Callable, Optional

import cv2
import customtkinter as ctk
import numpy as np
from PIL import Image, ImageTk

from features.extractor import (
    CHIN_IDX,
    LEFT_EYE_IDX,
    NOSE_TIP_IDX,
    RIGHT_EYE_IDX,
)
from ui.theme import (
    ACCENT, BG, BG_SOFT, BORDER_SOFT,
    GREEN, GREEN_SOFT, ORANGE, ORANGE_SOFT,
    TEXT, TEXT_DIM, TEXT_MUTE,
)

logger = logging.getLogger(__name__)

_FRAME_MS = 67  # ~15 FPS

_EYE_COLOR_BGR   = (91, 168, 220)  # BGR синий
_GREEN_COLOR_BGR = (91, 211, 91)   # BGR зелёный


class CameraView(ctk.CTkFrame):
    """Превью с камеры, статус лица; легенда разметки — на отдельной вложенной вкладке."""

    def __init__(self, master, get_snapshot: Callable) -> None:
        super().__init__(master, fg_color=BG, corner_radius=0)
        self._get_snapshot = get_snapshot

        self.grid_rowconfigure(0, weight=1)
        self.grid_columnconfigure(0, weight=1)

        self._inner_tabs = ctk.CTkTabview(
            self, corner_radius=8,
            fg_color=BG,
            segmented_button_fg_color=BG_SOFT,
            segmented_button_selected_color=ACCENT,
            segmented_button_selected_hover_color="#4a6899",
            segmented_button_unselected_color=BORDER_SOFT,
            segmented_button_unselected_hover_color=BORDER_SOFT,
            text_color=TEXT,
        )
        self._inner_tabs.grid(row=0, column=0, sticky="nsew", padx=10, pady=(10, 10))

        preview_tab = self._inner_tabs.add("Просмотр")
        preview_tab.grid_rowconfigure(0, weight=1)
        preview_tab.grid_columnconfigure(0, weight=1)

        self._img_label = ctk.CTkLabel(preview_tab, text="")
        self._img_label.grid(row=0, column=0, sticky="nsew", padx=4, pady=(4, 0))

        status_row = ctk.CTkFrame(preview_tab, fg_color="transparent")
        status_row.grid(row=1, column=0, sticky="ew", padx=4, pady=(8, 10))

        self._face_badge = ctk.CTkFrame(
            status_row, fg_color=BG_SOFT, corner_radius=8,
        )
        self._face_badge.pack(side="left")
        self._face_lbl = ctk.CTkLabel(
            self._face_badge, text="○  Камера не запущена",
            font=("Helvetica", 12), text_color=TEXT_MUTE,
        )
        self._face_lbl.pack(padx=12, pady=8)

        hint_tab = self._inner_tabs.add("Подсказка")
        legend = ctk.CTkFrame(
            hint_tab, fg_color=BG_SOFT, border_width=1,
            border_color=BORDER_SOFT, corner_radius=8,
        )
        legend.pack(fill="both", expand=True, padx=4, pady=10)

        for dot_col, text in [
            ("#5BA8FF", "Синие — контур глаз"),
            ("#5BD391", "Зелёные — ориентиры наклона головы"),
        ]:
            r = ctk.CTkFrame(legend, fg_color="transparent")
            r.pack(fill="x", padx=12, pady=8)
            ctk.CTkLabel(r, text="●", font=("Helvetica", 11),
                         text_color=dot_col).pack(side="left", anchor="n")
            ctk.CTkLabel(r, text=text, font=("Helvetica", 12),
                         text_color=TEXT_DIM, justify="left", anchor="w").pack(
                side="left", padx=10, fill="x", expand=True,
            )

        self._photo = None
        self._after_id: Optional[str] = None
        self._schedule()

    def update_info(self, *, running: bool, face_detected: bool) -> None:
        if not running:
            self._face_badge.configure(fg_color=BG_SOFT)
            self._face_lbl.configure(
                text="○  Камера не запущена", text_color=TEXT_MUTE,
            )
        elif not face_detected:
            self._face_badge.configure(fg_color=ORANGE_SOFT)
            self._face_lbl.configure(
                text="○  Лицо не в кадре", text_color=ORANGE,
            )
        else:
            self._face_badge.configure(fg_color=GREEN_SOFT)
            self._face_lbl.configure(
                text="●  Лицо в кадре", text_color=GREEN,
            )

    def _schedule(self) -> None:
        self._after_id = self.after(_FRAME_MS, self._tick)

    def _tick(self) -> None:
        try:
            if self.winfo_ismapped():
                self._render()
        except Exception:
            logger.debug("Ошибка рендера кадра", exc_info=True)
        finally:
            self._schedule()

    def _render(self) -> None:
        w = self._img_label.winfo_width()
        h = self._img_label.winfo_height()
        if w < 10 or h < 10:
            return

        snap = self._get_snapshot()
        if snap is None:
            frame = _placeholder(w, h)
        else:
            frame, landmarks = snap
            frame = _draw_landmarks(frame, landmarks)

        frame = _scale_to_fit(frame, w, h)
        rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        photo = ImageTk.PhotoImage(Image.fromarray(rgb))
        self._img_label.configure(image=photo, text="")
        self._photo = photo


def _draw_landmarks(
    frame: np.ndarray, landmarks: Optional[np.ndarray]
) -> np.ndarray:
    out = frame.copy()

    if landmarks is None:
        h, w = out.shape[:2]
        cv2.putText(out, "Лицо не обнаружено",
                    (w // 5, h // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (120, 120, 120), 1, cv2.LINE_AA)
        return out

    for idx_list in (LEFT_EYE_IDX, RIGHT_EYE_IDX):
        pts = np.array(
            [(int(landmarks[i][0]), int(landmarks[i][1])) for i in idx_list],
            dtype=np.int32,
        )
        cv2.polylines(out, [pts], True, _EYE_COLOR_BGR, 1, cv2.LINE_AA)
        for x, y in pts:
            cv2.circle(out, (x, y), 2, _EYE_COLOR_BGR, -1, cv2.LINE_AA)

    for idx in (NOSE_TIP_IDX, CHIN_IDX):
        x = int(landmarks[idx][0])
        y = int(landmarks[idx][1])
        cv2.circle(out, (x, y), 4, _GREEN_COLOR_BGR, -1, cv2.LINE_AA)

    nx = int(landmarks[NOSE_TIP_IDX][0])
    ny = int(landmarks[NOSE_TIP_IDX][1])
    cx = int(landmarks[CHIN_IDX][0])
    cy = int(landmarks[CHIN_IDX][1])
    cv2.line(out, (nx, ny), (cx, cy), _GREEN_COLOR_BGR, 1, cv2.LINE_AA)

    return out


def _scale_to_fit(frame: np.ndarray, max_w: int, max_h: int) -> np.ndarray:
    h, w = frame.shape[:2]
    scale = min(max_w / w, max_h / h)
    if scale >= 1.0:
        return frame
    nw, nh = int(w * scale), int(h * scale)
    return cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)


def _placeholder(w: int, h: int) -> np.ndarray:
    img = np.full((max(h, 1), max(w, 1), 3), 242, dtype=np.uint8)  # светло-серый
    text = "Камера не запущена"
    fs = max(w / 640, 0.4)
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
    cv2.putText(img, text, (max((w - tw) // 2, 0), max((h + th) // 2, th)),
                cv2.FONT_HERSHEY_SIMPLEX, fs, (160, 160, 160), 1, cv2.LINE_AA)
    return img
