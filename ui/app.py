"""Main application window: wires all layers together and drives the UI loop."""
from __future__ import annotations

import logging
import threading
import time
from datetime import datetime, timezone
from typing import Dict

import customtkinter as ctk
import numpy as np

from capture.camera import CameraCapture
from core.baseline import BaselineCalibrator, BaselineManager
from core.pipeline import DisplayState, RawFeatures, ScoringPipeline
from core.registry import ModelRegistry
from features.extractor import (
    BlinkDetector,
    BlinkRateTracker,
    HeadMovementVarianceTracker,
    HeadPitchSmoother,
    NOSE_TIP_IDX,
    compute_ear,
    compute_head_pitch,
)
from storage.storage import ProfileStorage, SessionStorage
from ui.camera_view import CameraView
from ui.score_panel import ScorePanel, ScoreStrip
from ui.settings_panel import SettingsPanel

logger = logging.getLogger(__name__)

UI_TICK_MS = 1000


def _initial_shared_state() -> Dict:
    return {
        "landmarks":        None,
        "ear":              0.0,
        "blink_rate":       0.0,
        "head_pitch":       0.0,
        "head_variance":    0.0,
        "eye_closure_ms":   0.0,
        "fatigue_score":    0.0,
        "is_running":       False,
        "is_calibrating":   False,
        "is_calibrated":    False,
        "face_detected":    False,
        "last_landmark_ts": 0.0,
        "error":            None,
    }


class FocusWatchApp(ctk.CTk):
    """Main 420×580 window with Home / Camera / Settings tabs."""

    def __init__(
        self,
        profile_storage: ProfileStorage,
        session_storage: SessionStorage,
    ) -> None:
        super().__init__()
        ctk.set_appearance_mode("light")
        ctk.set_default_color_theme("blue")

        self.title("FocusWatch")
        self.geometry("420x580")
        self.resizable(False, False)

        self.profile_storage  = profile_storage
        self.session_storage  = session_storage
        self.baseline_manager = BaselineManager(profile_storage)

        self.calibrator = BaselineCalibrator(
            duration_sec=self.baseline_manager.profile.calibration_duration_sec
        )

        self.registry = ModelRegistry()
        active_model  = self.baseline_manager.profile.active_model
        if not self.registry.set_active(active_model):
            self.registry.set_active("rule_based")

        reactivity    = self.baseline_manager.profile.reactivity
        self.pipeline = ScoringPipeline(reactivity=reactivity)
        self.pipeline.set_scorer(self.registry.get_active_scorer())
        if self.baseline_manager.is_calibrated:
            self.pipeline.set_baseline(self.baseline_manager.baseline)

        self.shared_state: Dict = _initial_shared_state()
        self.shared_state["is_calibrated"] = self.baseline_manager.is_calibrated
        self.state_lock = threading.Lock()

        self.blink_detector   = BlinkDetector()
        self.blink_tracker    = BlinkRateTracker(window_sec=60.0)
        self.pitch_smoother   = HeadPitchSmoother(window_frames=10)
        self.variance_tracker = HeadMovementVarianceTracker(window_frames=30)

        self.camera = CameraCapture(on_landmarks=self._on_landmarks)
        self._last_log_ts             = 0.0
        self._recording_enabled: bool = True
        self._prev_face_detected: bool | None = None
        self._prev_score_band: str | None     = None

        self._build_widgets()
        self._refresh_status_views()

        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.after(UI_TICK_MS, self._ui_tick)

        if self.baseline_manager.is_calibrated:
            logger.info("Baseline loaded from profile")
        else:
            logger.info("No baseline found — calibration required")

    def _build_widgets(self) -> None:
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(0, weight=0)
        self.grid_rowconfigure(1, weight=1)

        self.score_strip = ScoreStrip(self)
        self.score_strip.grid(row=0, column=0, sticky="ew", padx=0, pady=0)

        self.tabview = ctk.CTkTabview(
            self, corner_radius=0,
            fg_color="#FFFFFF",
            segmented_button_fg_color="#F7F8FA",
            segmented_button_selected_color="#5B7DB1",
            segmented_button_selected_hover_color="#4a6899",
            segmented_button_unselected_color="#EEF0F3",
            segmented_button_unselected_hover_color="#E4E7EC",
            text_color="#1B2230",
        )
        self.tabview.grid(row=1, column=0, sticky="nsew", padx=0, pady=0)

        self._build_tab_home()
        self._build_tab_camera()
        self._build_tab_settings()

    def _build_tab_home(self) -> None:
        tab = self.tabview.add("Главная")
        tab.grid_rowconfigure(0, weight=1)
        tab.grid_columnconfigure(0, weight=1)

        self.score_panel = ScorePanel(
            tab,
            on_start_stop=self._toggle_monitoring,
            on_calibrate=self._start_calibration,
        )
        self.score_panel.grid(row=0, column=0, sticky="nsew", padx=0, pady=0)

    def _build_tab_camera(self) -> None:
        tab = self.tabview.add("Камера")
        tab.grid_rowconfigure(0, weight=1)
        tab.grid_columnconfigure(0, weight=1)

        self.camera_view = CameraView(tab, get_snapshot=self.camera.snapshot)
        self.camera_view.grid(row=0, column=0, sticky="nsew", padx=0, pady=0)

    def _build_tab_settings(self) -> None:
        tab = self.tabview.add("Настройки")
        tab.grid_rowconfigure(0, weight=1)
        tab.grid_columnconfigure(0, weight=1)

        profile = self.baseline_manager.profile
        self.settings_panel = SettingsPanel(
            tab,
            on_reactivity_change=self._on_reactivity_change,
            on_model_change=self._on_model_change,
            on_calib_time_change=self._on_calib_time_change,
            on_calibrate=self._start_calibration,
            on_recording_change=self._on_recording_change,
            available_models=self.registry.available(),
            initial_reactivity=profile.reactivity,
            initial_model=self.registry.active_name(),
            initial_calib_sec=profile.calibration_duration_sec,
        )
        self.settings_panel.grid(row=0, column=0, sticky="nsew", padx=0, pady=0)

    def _toggle_monitoring(self) -> None:
        if self.camera.is_running():
            self.camera.stop()
            with self.state_lock:
                self.shared_state["is_running"]    = False
                self.shared_state["face_detected"] = False
            self.score_panel.set_running(False)
            self._prev_face_detected = None
            self._prev_score_band    = None
            logger.info("Monitoring stopped by user")
            return

        if not self.camera.start():
            return
        with self.state_lock:
            self.shared_state["is_running"] = True
            self.shared_state["error"]      = None
        self.score_panel.set_running(True)
        self.blink_tracker.reset_total()
        self.pipeline.start_session()
        logger.info("Monitoring started")

    def _on_reactivity_change(self, reactivity: float) -> None:
        self.pipeline.set_reactivity(reactivity)
        self.baseline_manager.profile.reactivity = reactivity
        self.baseline_manager.storage.save(self.baseline_manager.profile)
        logger.info("Reactivity set to %.1f", reactivity)

    def _on_calib_time_change(self, sec: int) -> None:
        self.calibrator.set_duration(sec)
        self.baseline_manager.profile.calibration_duration_sec = sec
        self.baseline_manager.storage.save(self.baseline_manager.profile)
        logger.info("Calibration duration set to %ds", sec)

    def _on_model_change(self, name: str) -> None:
        if not self.registry.set_active(name):
            logger.warning("Unknown model: %s", name)
            return
        self.pipeline.set_scorer(self.registry.get_active_scorer())
        self.baseline_manager.set_active_model(name)
        logger.info("Model switched to: %s", name)

    def _on_recording_change(self, enabled: bool) -> None:
        self._recording_enabled = enabled
        logger.info("Session recording: %s", "on" if enabled else "off")

    def _start_calibration(self) -> None:
        if not self.camera.is_running():
            self._toggle_monitoring()
        with self.state_lock:
            self.calibrator.start()
            self.shared_state["is_calibrating"] = True
        logger.info("Calibration started")

    def _on_landmarks(self, landmarks: np.ndarray | None, ts: float) -> None:
        try:
            self._process_landmarks(landmarks, ts)
        except Exception:
            logger.exception("Feature extraction error")

    def _process_landmarks(self, landmarks: np.ndarray | None, ts: float) -> None:
        ear           = compute_ear(landmarks)
        pitch_raw     = compute_head_pitch(landmarks)
        smoothed_pitch = self.pitch_smoother.update(pitch_raw)

        nose_y: float | None = None
        if landmarks is not None:
            try:
                nose_y = float(landmarks[NOSE_TIP_IDX][1])
            except (IndexError, ValueError):
                pass
        variance = self.variance_tracker.update(nose_y)

        blink_event = self.blink_detector.update(ear, timestamp=ts)
        if blink_event is not None:
            self.blink_tracker.record(blink_event.start_ts)
        rate = self.blink_tracker.rate_per_min(now=ts)

        last_closure_ms = (
            self.blink_detector.last_blink.duration_ms
            if self.blink_detector.last_blink is not None
            else 0.0
        )

        face_detected = landmarks is not None
        feature_dict = {
            "ear":            float(ear)             if ear             is not None else 0.0,
            "blink_rate":     float(rate),
            "eye_closure_ms": float(last_closure_ms),
            "head_pitch":     float(smoothed_pitch)  if smoothed_pitch  is not None else 0.0,
            "head_variance":  float(variance),
        }

        with self.state_lock:
            prev_face = self.shared_state["face_detected"]
            self.shared_state["landmarks"]        = landmarks
            self.shared_state["face_detected"]    = face_detected
            self.shared_state["last_landmark_ts"] = ts
            if face_detected:
                self.shared_state["ear"]            = feature_dict["ear"]
                self.shared_state["blink_rate"]     = feature_dict["blink_rate"]
                self.shared_state["eye_closure_ms"] = feature_dict["eye_closure_ms"]
                self.shared_state["head_pitch"]     = feature_dict["head_pitch"]
                self.shared_state["head_variance"]  = feature_dict["head_variance"]
                if self.calibrator.is_active():
                    self.calibrator.add_sample(feature_dict)

        if prev_face != face_detected:
            if face_detected:
                logger.info("Face detected (EAR=%.3f)", feature_dict["ear"])
            else:
                logger.info("Face lost")

    def _ui_tick(self) -> None:
        try:
            self._tick_body()
        except Exception:
            logger.exception("UI tick error")
        finally:
            self.after(UI_TICK_MS, self._ui_tick)

    def _tick_body(self) -> None:
        cam_error = self.camera.last_error()
        with self.state_lock:
            running       = self.shared_state["is_running"]
            face_detected = self.shared_state["face_detected"]
            raw_ear       = self.shared_state["ear"]
            raw_blink     = self.shared_state["blink_rate"]
            raw_closure   = self.shared_state["eye_closure_ms"]
            raw_pitch     = self.shared_state["head_pitch"]
            raw_variance  = self.shared_state["head_variance"]
            calibrating   = self.shared_state["is_calibrating"]
            calib_complete = calibrating and self.calibrator.is_complete()
            calib_progress = self.calibrator.progress() if calibrating else 0.0

        if cam_error:
            with self.state_lock:
                self.shared_state["is_running"] = False
            self.score_panel.set_running(False)
            logger.error("Camera error: %s", cam_error)

        if calib_complete:
            self._finalize_calibration()
            with self.state_lock:
                calibrating = False

        is_calibrated = self.pipeline.baseline is not None
        total_blinks  = self.blink_tracker.total_count()

        self.camera_view.update_info(
            running=running,
            face_detected=face_detected,
        )

        display_state: DisplayState | None = None
        score: float | None = None
        method      = self.registry.active_name()
        status_text = "Ожидание"

        if not running:
            status_text = "Нажмите «Запустить» для начала мониторинга"
        elif not face_detected:
            status_text = "Лицо не обнаружено — сядьте перед камерой"
        elif calibrating:
            status_text = f"Калибровка: {int(calib_progress * 100)}%"
        elif not is_calibrated:
            status_text = "Требуется калибровка — нажмите кнопку"
        else:
            raw = RawFeatures(
                ear=raw_ear, blink_rate=raw_blink, eye_closure_ms=raw_closure,
                head_pitch=raw_pitch, head_variance=raw_variance,
            )
            display_state = self.pipeline.update(raw)
            score  = display_state.displayed_score
            method = display_state.method

            if display_state.is_warming_up:
                status_text = "Прогрев системы..."
            elif score is None:
                status_text = "Анализ..."
            elif score < 0.40:
                status_text = "Состояние нормальное"
            elif score < 0.70:
                status_text = "Лёгкая усталость"
            else:
                status_text = "Рекомендуем перерыв"

            with self.state_lock:
                self.shared_state["fatigue_score"] = score if score is not None else 0.0
                self.shared_state["is_calibrated"] = True

            if score is not None:
                features_for_log = {
                    "ear": raw_ear, "blink_rate": raw_blink,
                    "eye_closure_ms": raw_closure, "head_pitch": raw_pitch,
                    "head_variance": raw_variance,
                }
                self._maybe_log_session(features_for_log, score, method)

                band = (
                    "green"  if score < 0.40 else
                    "yellow" if score < 0.70 else
                    "orange"
                )
                if band != self._prev_score_band:
                    logger.info("Score band: %s (%.2f)", band, score)
                    self._prev_score_band = band

        trend_sym = display_state.trend_direction if display_state else "→"

        self.score_strip.update(score)

        self.score_panel.update_score(
            score=score,
            status=status_text,
            method=method,
            features={
                "ear": raw_ear, "blink_rate": raw_blink,
                "eye_closure_ms": raw_closure, "head_pitch": raw_pitch,
                "head_variance": raw_variance,
            } if (running and face_detected) else None,
            normalized=display_state.normalized if display_state else None,
            trend=trend_sym,
            contributions=display_state.top_contributions if display_state else [],
            total_blinks=total_blinks,
            session_minutes=display_state.session_minutes if display_state else 0.0,
            is_warming_up=display_state.is_warming_up if display_state else False,
        )

        if calibrating:
            self.score_panel.set_calibrating(
                True, calib_progress,
                self.baseline_manager.profile.calibration_duration_sec,
            )
        else:
            self.score_panel.set_calibrating(False)

        logger.debug(
            "Tick: running=%s face=%s score=%s EAR=%.3f blinks=%.1f closure=%.0f pitch=%.2f var=%.4f",
            running, face_detected,
            f"{score:.2f}" if score is not None else "None",
            raw_ear, raw_blink, raw_closure, raw_pitch, raw_variance,
        )

    def _finalize_calibration(self) -> None:
        baseline = self.calibrator.finish()
        with self.state_lock:
            self.shared_state["is_calibrating"] = False
        if baseline is None:
            logger.warning("Calibration finished with no face data")
            return
        self.baseline_manager.update_baseline(baseline)
        self.pipeline.set_baseline(baseline)
        with self.state_lock:
            self.shared_state["is_calibrated"] = True
        logger.info(
            "Baseline saved: EAR=%.3f blinks=%.1f/min closure=%.0fms pitch=%.2f° var=%.4f",
            baseline.ear_mean, baseline.blink_rate_per_min,
            baseline.eye_closure_duration_ms, baseline.head_pitch_mean,
            baseline.head_movement_variance,
        )

    def _refresh_status_views(self) -> None:
        method = self.registry.active_name()
        msg = "Нажмите «Запустить» для начала мониторинга"
        self.score_strip.update(None)
        self.score_panel.update_score(None, msg, method)

    def _maybe_log_session(self, features: dict, score: float, method: str) -> None:
        if not self._recording_enabled:
            return
        now = time.monotonic()
        if now - self._last_log_ts < 1.0:
            return
        self._last_log_ts = now
        self.session_storage.append_row(
            timestamp=datetime.now(timezone.utc).isoformat(),
            features=features,
            score=score,
            method=method,
        )

    def _on_close(self) -> None:
        logger.info("Shutting down application")
        try:
            self.camera.stop()
        except Exception:
            logger.exception("Camera stop error on close")
        self.destroy()
