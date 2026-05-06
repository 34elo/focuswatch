"""Вкладка «Главная»: ScoreStrip, ScorePanel и вспомогательные виджеты."""
from __future__ import annotations

from collections import deque
from tkinter import Canvas
from typing import Callable, Deque, Dict, List, Optional

import customtkinter as ctk

from core.scorer import Contribution
from ui.theme import (
    ACCENT, ACCENT_SOFT, AMBER, AMBER_SOFT, BG, BG_SOFT,
    BORDER, BORDER_SOFT, GREEN, GREEN_SOFT, ORANGE, ORANGE_SOFT,
    TEXT, TEXT_DIM, TEXT_MUTE,
)


class ScoreStrip(ctk.CTkFrame):
    """Минимальный индикатор: только значение 0–100 (или «—»)."""

    def __init__(self, master) -> None:
        super().__init__(master, fg_color=BG, corner_radius=0)
        self._num = ctk.CTkLabel(
            self,
            text="—",
            font=("Helvetica", 44, "bold"),
            text_color=TEXT_MUTE,
        )
        self._num.pack(pady=(18, 16))
        ctk.CTkFrame(
            self, fg_color=BORDER_SOFT, height=1, corner_radius=0,
        ).pack(fill="x", padx=28, pady=(0, 0))

    def update(self, score: Optional[float]) -> None:
        if score is None:
            self._num.configure(text="—", text_color=TEXT_MUTE)
            return
        bd = _band(score)
        self._num.configure(
            text=str(int(round(score * 100))),
            text_color=bd["fg"],
        )


def _band(s: float) -> dict:
    if s < 0.40:
        return {"fg": GREEN,  "soft": GREEN_SOFT,  "label": "В норме"}
    if s < 0.70:
        return {"fg": AMBER,  "soft": AMBER_SOFT,  "label": "Лёгкая усталость"}
    return      {"fg": ORANGE, "soft": ORANGE_SOFT, "label": "Рекомендуем перерыв"}


class _Sparkline(ctk.CTkFrame):
    W, H = 58, 22

    def __init__(self, master, color: str = ACCENT) -> None:
        super().__init__(master, fg_color=BG_SOFT,
                         width=self.W, height=self.H, corner_radius=3)
        self.pack_propagate(False)
        self._c = Canvas(self, width=self.W, height=self.H,
                         bg=BG_SOFT, highlightthickness=0)
        self._c.pack()
        self._color = color
        self._data: Deque[float] = deque(maxlen=14)

    def push(self, v: float) -> None:
        self._data.append(v)
        self._redraw()

    def _redraw(self) -> None:
        self._c.delete("all")
        data = list(self._data)
        if len(data) < 2:
            return
        mn, mx = min(data), max(data)
        span = (mx - mn) or 1.0
        W, H = self.W, self.H
        pts: List[float] = []
        for i, v in enumerate(data):
            x = (i / (len(data) - 1)) * (W - 2) + 1
            y = H - 2 - ((v - mn) / span) * (H - 4)
            pts.extend([x, y])
        self._c.create_line(pts, fill=self._color, width=1.4, smooth=True)


class _MetricCard(ctk.CTkFrame):
    def __init__(self, master, icon: str, label: str) -> None:
        super().__init__(master, fg_color=BG, border_width=1,
                         border_color=BORDER_SOFT, corner_radius=8)
        self._spark = _Sparkline(self)

        hdr = ctk.CTkFrame(self, fg_color="transparent")
        hdr.pack(fill="x", padx=9, pady=(7, 1))
        ctk.CTkLabel(hdr, text=icon + "  " + label,
                     font=("Helvetica", 10), text_color=TEXT_MUTE,
                     anchor="w").pack(side="left")

        val_row = ctk.CTkFrame(self, fg_color="transparent")
        val_row.pack(fill="x", padx=9, pady=(0, 7))

        self._val = ctk.CTkLabel(val_row, text="—",
                                  font=("Courier", 16, "bold"),
                                  text_color=TEXT, anchor="w")
        self._val.pack(side="left", fill="x", expand=True)
        self._spark.pack(side="right")

    def update(self, text: str, raw: Optional[float] = None) -> None:
        self._val.configure(text=text)
        if raw is not None:
            self._spark.push(raw)


class _ScoreGraph(ctk.CTkFrame):
    BINS = 60

    def __init__(self, master) -> None:
        super().__init__(master, fg_color=BG_SOFT, border_width=1,
                         border_color=BORDER_SOFT, corner_radius=8)
        self._history: Deque[float] = deque(maxlen=self.BINS)
        self._c = Canvas(self, bg=BG_SOFT, highlightthickness=0, height=86)
        self._c.pack(fill="x", padx=0, pady=0)
        self._c.bind("<Configure>", lambda _e: self._redraw())

    def push(self, score: float) -> None:
        self._history.append(score)
        self._redraw()

    def _redraw(self) -> None:
        c = self._c
        c.delete("all")
        data = list(self._history)
        W = c.winfo_width()
        H = 86
        if W < 20 or len(data) < 2:
            return

        l, r, t, b = 22, 8, 8, 14
        iW, iH = W - l - r, H - t - b

        def xf(i: int) -> float:
            return l + (i / (len(data) - 1)) * iW

        def yf(v: float) -> float:
            return t + (1.0 - v) * iH

        for v, dsh in [(0.0, ()), (0.5, (2, 4)), (1.0, ())]:
            y = yf(v)
            c.create_line(l, y, W - r, y, fill=BORDER_SOFT, width=1, dash=dsh)
            c.create_text(l - 4, y + 3, text=str(int(v * 100)),
                          anchor="e", font=("Helvetica", 7), fill=TEXT_MUTE)

        c.create_text(l, H - 3, text="5 мин назад",
                      anchor="w", font=("Helvetica", 7), fill=TEXT_MUTE)
        c.create_text(W - r, H - 3, text="сейчас",
                      anchor="e", font=("Helvetica", 7), fill=TEXT_MUTE)

        # Линия разбита на сегменты — цвет каждого соответствует диапазону усталости
        band_of = lambda v: GREEN if v < 0.40 else AMBER if v < 0.70 else ORANGE
        segs: list = []
        cur: list = []
        cur_b: Optional[str] = None

        for i, v in enumerate(data):
            b = band_of(v)
            if cur_b is not None and b != cur_b:
                cur.append((i, v))
                segs.append((cur_b, cur[:]))
                cur = [(i - 1, data[i - 1])]
            cur.append((i, v))
            cur_b = b
        if cur:
            segs.append((cur_b, cur))

        for seg_col, pts in segs:
            coords: List[float] = []
            for idx, v in pts:
                coords.extend([xf(idx), yf(v)])
            if len(coords) >= 4:
                c.create_line(coords, fill=seg_col, width=1.6)

        lv = data[-1]
        lx, ly = xf(len(data) - 1), yf(lv)
        lc = band_of(lv)
        c.create_oval(lx - 5.5, ly - 5.5, lx + 5.5, ly + 5.5,
                      outline=lc, fill="", width=1)
        c.create_oval(lx - 2.8, ly - 2.8, lx + 2.8, ly + 2.8,
                      fill=lc, outline="")


class _Reasons(ctk.CTkFrame):
    N = 3

    def __init__(self, master) -> None:
        super().__init__(master, fg_color="transparent")
        ctk.CTkLabel(self, text="Что повлияло на оценку",
                     font=("Helvetica", 10), text_color=TEXT_MUTE,
                     anchor="w").pack(anchor="w", pady=(0, 3))

        self._rows: List[tuple] = []
        for _ in range(self.N):
            row = ctk.CTkFrame(self, fg_color="transparent")
            row.pack(fill="x", pady=1)

            dot = ctk.CTkLabel(row, text="●", font=("Helvetica", 8),
                               text_color=TEXT_MUTE, width=10)
            dot.pack(side="left")

            txt = ctk.CTkLabel(row, text="", font=("Helvetica", 11),
                               text_color=TEXT_DIM, anchor="w")
            txt.pack(side="left", fill="x", expand=True)

            pct = ctk.CTkLabel(row, text="", font=("Helvetica", 11, "bold"),
                               text_color=TEXT_MUTE, anchor="e")
            pct.pack(side="right")

            self._rows.append((row, dot, txt, pct))

    def update(self, contributions: List[Contribution], color: str) -> None:
        for i, (row, dot, txt, pct) in enumerate(self._rows):
            if i < len(contributions):
                c = contributions[i]
                dot.configure(text_color=color)
                txt.configure(text=c.description, text_color=TEXT_DIM)
                pct.configure(text=f"+{c.contribution:.0%}", text_color=color)
                row.pack(fill="x", pady=1)
            else:
                row.pack_forget()


class _CalibView(ctk.CTkFrame):
    def __init__(self, master) -> None:
        super().__init__(master, fg_color="transparent")

        self._arc_c = Canvas(self, width=160, height=160,
                             bg=BG, highlightthickness=0)
        self._arc_c.pack(pady=(24, 8))

        self._title = ctk.CTkLabel(
            self, text="Сидите спокойно...",
            font=("Helvetica", 14, "bold"), text_color=TEXT,
        )
        self._title.pack()

        ctk.CTkLabel(
            self,
            text="Смотрите в камеру как обычно.\nМы измеряем вашу базовую линию.",
            font=("Helvetica", 11), text_color=TEXT_DIM, justify="center",
        ).pack(pady=(5, 12))

        badge = ctk.CTkFrame(self, fg_color=ACCENT_SOFT, corner_radius=999)
        badge.pack()
        ctk.CTkLabel(badge, text="● Калибровка активна",
                     font=("Helvetica", 10, "bold"), text_color=ACCENT,
                     ).pack(padx=12, pady=5)

    def draw(self, progress: float, calib_sec: int) -> None:
        c = self._arc_c
        c.delete("all")
        cx, cy, r = 80, 80, 70

        c.create_oval(cx - r, cy - r, cx + r, cy + r,
                      outline=BORDER_SOFT, width=1, fill=BG)

        extent = progress * 360
        if extent > 0.5:
            c.create_arc(cx - r, cy - r, cx + r, cy + r,
                         start=90, extent=-extent,
                         outline=ACCENT, width=4, style="arc")

        elapsed = int(round(progress * calib_sec))
        c.create_text(cx, cy - 8, text=str(elapsed),
                      font=("Helvetica", 40, "bold"), fill=TEXT)
        c.create_text(cx, cy + 20, text=f"/ {calib_sec} секунд",
                      font=("Helvetica", 11), fill=TEXT_MUTE)


class ScorePanel(ctk.CTkFrame):
    """Контент вкладки «Главная»: метрики, график, причины, управление."""

    def __init__(
        self,
        master,
        on_start_stop: Callable[[], None],
        on_calibrate: Callable[[], None],
    ) -> None:
        super().__init__(master, fg_color=BG, corner_radius=0)
        self._on_start_stop = on_start_stop
        self._on_calibrate  = on_calibrate
        self._calib_sec     = 30

        self.grid_rowconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=0)
        self.grid_columnconfigure(0, weight=1)

        self._build_normal()
        self._build_calib()
        self._build_ctrl()

        self._normal.grid(row=0, column=0, sticky="nsew")
        self._calib.grid(row=0, column=0, sticky="nsew")
        self._calib.grid_remove()
        self._ctrl.grid(row=1, column=0, sticky="ew")

    def _build_normal(self) -> None:
        self._normal = ctk.CTkFrame(self, fg_color="transparent")

        g = ctk.CTkFrame(self._normal, fg_color="transparent")
        g.pack(fill="x", padx=14, pady=(12, 0))
        g.grid_columnconfigure((0, 1), weight=1)

        self._c_ear     = _MetricCard(g, "◎", "EAR")
        self._c_ear.grid(row=0, column=0, padx=(0, 3), pady=(0, 3), sticky="nsew")

        self._c_blinks  = _MetricCard(g, "≋", "Морганий/мин")
        self._c_blinks.grid(row=0, column=1, padx=(3, 0), pady=(0, 3), sticky="nsew")

        self._c_tilt    = _MetricCard(g, "↕", "Наклон головы")
        self._c_tilt.grid(row=1, column=0, padx=(0, 3), pady=0, sticky="nsew")

        self._c_session = _MetricCard(g, "⏱", "Сессия")
        self._c_session.grid(row=1, column=1, padx=(3, 0), pady=0, sticky="nsew")

        gw = ctk.CTkFrame(self._normal, fg_color="transparent")
        gw.pack(fill="x", padx=12, pady=(8, 0))
        self._graph = _ScoreGraph(gw)
        self._graph.pack(fill="x")

        self._reasons = _Reasons(self._normal)
        self._reasons.pack(fill="x", padx=12, pady=(8, 4))

    def _build_calib(self) -> None:
        self._calib   = ctk.CTkFrame(self, fg_color=BG, corner_radius=0)
        self._calib_v = _CalibView(self._calib)
        self._calib_v.pack(fill="both", expand=True)

    def _build_ctrl(self) -> None:
        self._ctrl = ctk.CTkFrame(
            self, fg_color=BG_SOFT, corner_radius=0,
            border_width=1, border_color=BORDER_SOFT,
        )

        self._start_btn = ctk.CTkButton(
            self._ctrl, text="Запустить", width=108,
            fg_color=ACCENT, hover_color="#4a6899",
            font=("Helvetica", 12, "bold"),
            command=self._on_start_stop,
        )
        self._start_btn.pack(side="left", padx=(10, 5), pady=8)

        self._calib_btn = ctk.CTkButton(
            self._ctrl, text="Калибровка", width=96,
            fg_color=BG, hover_color=BORDER_SOFT,
            border_width=1, border_color=BORDER,
            text_color=TEXT_DIM, font=("Helvetica", 11),
            command=self._on_calibrate,
        )
        self._calib_btn.pack(side="left", pady=8)

        sr = ctk.CTkFrame(self._ctrl, fg_color="transparent")
        sr.pack(side="right", padx=10)

        self._status_dot = ctk.CTkLabel(
            sr, text="●", font=("Helvetica", 9), text_color=TEXT_MUTE,
        )
        self._status_dot.pack(side="left")

        self._status_lbl = ctk.CTkLabel(
            sr, text="Ожидание",
            font=("Helvetica", 10), text_color=TEXT_MUTE,
        )
        self._status_lbl.pack(side="left", padx=(3, 0))

    def set_running(self, running: bool) -> None:
        if running:
            self._start_btn.configure(
                text="Остановить",
                fg_color="#c0392b", hover_color="#a93226",
            )
        else:
            self._start_btn.configure(
                text="Запустить",
                fg_color=ACCENT, hover_color="#4a6899",
            )

    def set_calibrating(
        self,
        active: bool,
        progress: float = 0.0,
        calib_sec: int = 30,
    ) -> None:
        if active:
            self._calib_sec = calib_sec
            self._calib_v.draw(progress, calib_sec)
            self._calib.grid()
            self._normal.grid_remove()
            self._calib_btn.configure(state="disabled")
        else:
            self._normal.grid()
            self._calib.grid_remove()
            self._calib_btn.configure(state="normal")

    def update_score(
        self,
        score: Optional[float],
        status: str,
        method: str,
        features: Optional[Dict[str, float]] = None,
        normalized: Optional[Dict[str, float]] = None,
        trend: str = "→",
        contributions: Optional[List[Contribution]] = None,
        total_blinks: int = 0,
        session_minutes: float = 0.0,
        is_warming_up: bool = False,
    ) -> None:
        short = status[:40] if status else "Ожидание"
        self._status_lbl.configure(text=short)

        if score is None:
            self._status_dot.configure(text_color=TEXT_MUTE)
        else:
            bd = _band(score)
            self._status_dot.configure(text_color=bd["fg"])
            self._graph.push(score)

            if contributions:
                self._reasons.update(contributions, bd["fg"])

        if features:
            self._c_ear.update(
                f"{features.get('ear', 0):.3f}",
                raw=features.get("ear"),
            )
            self._c_blinks.update(
                f"{features.get('blink_rate', 0):.1f}",
                raw=features.get("blink_rate"),
            )
            self._c_tilt.update(
                f"{features.get('head_pitch', 0):.1f}°",
                raw=features.get("head_pitch"),
            )

        if session_minutes > 0:
            mins = int(session_minutes)
            secs = int((session_minutes - mins) * 60)
            self._c_session.update(f"{mins:02d}:{secs:02d}")
