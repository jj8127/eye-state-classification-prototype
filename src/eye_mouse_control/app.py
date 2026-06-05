from __future__ import annotations

import tkinter as tk
from tkinter import messagebox

from eye_mouse_control.calibration import (
    FeatureVector,
    Smoother,
    grid_point_targets,
    rank_stable_feature_vectors,
    summarize_gaze_error,
)
from eye_mouse_control.cursor import CursorController, PyAutoGuiBackend
from eye_mouse_control.eyetrax_backend import EyeTraxFeature, EyeTraxGazeEngine
from eye_mouse_control.gaze import BlinkEffect, BlinkRecoveryGate, GazeTrace, screen_to_canvas
from eye_mouse_control.input_gate import ActivationGate, KeyEvent, PynputActivationListener
from eye_mouse_control.preview import bgr_frame_to_ppm_data
from eye_mouse_control.settings import load_settings
from eye_mouse_control.vision import WebcamReader


class EyeMouseApp:
    def __init__(self) -> None:
        self.settings = load_settings("settings.json")
        self.root = tk.Tk()
        self.root.title("Eye Mouse Control")
        self.root.geometry("520x360")
        self.screen_size = (self.root.winfo_screenwidth(), self.root.winfo_screenheight())

        self.status_var = tk.StringVar(value="Idle")
        self.tracking_var = tk.StringVar(value="tracking: no")
        self.calibrated_var = tk.StringVar(value="calibrated: no")
        self.active_var = tk.StringVar(value="active: not used")
        self.model_var = tk.StringVar(value="model: EyeTrax 0.4.0 ridge gaze estimator")
        self.gaze_var = tk.StringVar(value="gaze: waiting calibration")
        self.hotkey_var = tk.StringVar(value="hotkey: not listening (mouse deferred)")
        self.cursor_var = tk.StringVar(value="mouse: paused")
        self.error_var = tk.StringVar(value="")

        self.canvas = tk.Canvas(self.root, bg="#111111", width=500, height=220)
        self.canvas.pack(fill="both", expand=True, padx=10, pady=10)

        controls = tk.Frame(self.root)
        controls.pack(fill="x", padx=10)
        tk.Button(controls, text="Start", command=self.start).pack(side="left")
        tk.Button(controls, text="Calibrate 25 Points", command=self.start_calibration).pack(side="left", padx=6)
        tk.Button(controls, text="Capture Point", command=self.capture_calibration_point).pack(side="left")
        tk.Button(controls, text="Mouse Test", command=self.test_mouse_output).pack(side="left", padx=6)
        tk.Button(controls, text="Gaze Snapshot", command=self.test_gaze_output).pack(side="left")
        tk.Button(controls, text="Stop", command=self.stop).pack(side="right")

        for var in (
            self.status_var,
            self.model_var,
            self.tracking_var,
            self.calibrated_var,
            self.gaze_var,
            self.active_var,
            self.hotkey_var,
            self.cursor_var,
            self.error_var,
        ):
            tk.Label(self.root, textvariable=var, anchor="w").pack(fill="x", padx=10)

        self.root.bind("<Escape>", lambda _event: self.request_stop())
        self.root.protocol("WM_DELETE_WINDOW", self.close)

        self.gate = ActivationGate()
        self.listener = PynputActivationListener(self.gate)
        self.tracker: WebcamReader | None = None
        self.gaze_engine: EyeTraxGazeEngine | None = None
        self.backend: PyAutoGuiBackend | None = None
        self.controller: CursorController | None = None
        self.smoother = Smoother(
            alpha=self.settings.smoothing_alpha,
            dead_zone_px=self.settings.dead_zone_px,
        )
        self.blink_gate = BlinkRecoveryGate(recovery_frames=self.settings.blink_recovery_frames)
        self.blink_effect = BlinkEffect(duration_frames=self.settings.blink_effect_frames)
        self.latest_features: EyeTraxFeature | None = None
        self._preview_image: tk.PhotoImage | None = None
        self._latest_frame = None
        self._latest_gaze_target: tuple[float, float] | None = None
        self.gaze_trace = GazeTrace()
        self.move_attempts = 0
        self.running = False
        self.calibration_points: list[tuple[int, int]] = []
        self.calibration_index = 0
        self.calibration_capture_target: tuple[int, int] | None = None
        self.calibration_capture_remaining = 0
        self.calibration_capture_collected = 0
        self.calibration_wait_remaining = 0
        self.calibration_capture_candidates: list[FeatureVector] = []
        self.calibration_validation_samples: list[tuple[FeatureVector, tuple[int, int]]] = []
        self.calibration_rejected_frames = 0

    def start(self) -> None:
        if self.running:
            return
        try:
            self.tracker = WebcamReader(
                camera_index=self.settings.camera_index,
                width=self.settings.camera_width,
                height=self.settings.camera_height,
            )
            self.gaze_engine = EyeTraxGazeEngine(min_samples=3)
        except Exception as exc:
            self.error_var.set(f"error: {exc}")
            self.stop()
            return

        self.running = True
        self.status_var.set("Camera preview running. Click Calibrate 25 Points first.")
        self.gaze_var.set("gaze: waiting calibration")
        self.cursor_var.set("mouse: paused")
        self.root.after(15, self.tick)

    def start_calibration(self) -> None:
        if self.gaze_engine is None:
            messagebox.showinfo("Start required", "Start tracking before calibration.")
            return
        self.calibration_points = grid_point_targets(
            *self.screen_size,
            points_per_axis=self.settings.calibration_points_per_axis,
        )
        self.gaze_engine.clear_calibration()
        self.calibration_index = 0
        self.calibration_capture_target = None
        self.calibration_capture_remaining = 0
        self.calibration_capture_collected = 0
        self.calibration_wait_remaining = self.settings.calibration_auto_start_frames
        self.calibration_capture_candidates = []
        self.calibration_validation_samples = []
        self.calibration_rejected_frames = 0
        self.calibrated_var.set("calibrated: no")
        self.status_var.set(
            f"Auto calibration: look at target 1/{len(self.calibration_points)}."
        )
        self.gaze_var.set("gaze: auto calibration waits for stable eyes")
        self.cursor_var.set("mouse: paused")
        self._latest_gaze_target = None
        self.gaze_trace.clear()
        self.blink_gate.reset()
        self.blink_effect.clear()
        self.draw_calibration_target()

    def capture_calibration_point(self) -> None:
        if not self.calibration_points:
            return
        if self.latest_features is not None and not self.latest_features.is_tracking():
            self.error_var.set("error: face/eye tracking confidence is too low")
            return
        if self.gaze_engine is None:
            self.error_var.set("error: EyeTrax engine is not ready")
            return
        if self.calibration_capture_remaining > 0:
            return

        self._begin_calibration_capture()

    def draw_calibration_target(self) -> None:
        if not self.calibration_points:
            return

        self.canvas.delete("calibration")
        screen_w, screen_h = self.screen_size
        target_x, target_y = self.calibration_points[self.calibration_index]
        canvas_w = max(self.canvas.winfo_width(), 1)
        canvas_h = max(self.canvas.winfo_height(), 1)
        x = int(target_x / screen_w * canvas_w)
        y = int(target_y / screen_h * canvas_h)
        self.canvas.create_oval(
            x - 11,
            y - 11,
            x + 11,
            y + 11,
            fill="#ff3b30",
            outline="#ffffff",
            width=2,
            tags=("calibration",),
        )
        self.canvas.create_text(
            10,
            10,
            anchor="nw",
            fill="#ffffff",
            text=f"Calibration {self.calibration_index + 1}/{len(self.calibration_points)}",
            tags=("calibration",),
        )

    def tick(self) -> None:
        if not self.running:
            return

        if self.gate.stop_requested:
            self.stop()
            return

        try:
            assert self.tracker is not None
            assert self.gaze_engine is not None
            frame = self.tracker.read()
            self._latest_frame = frame
            features = self.gaze_engine.extract(frame)
            self.latest_features = features
            if features is not None and features.blink:
                self.blink_effect.trigger()
        except Exception as exc:
            self.error_var.set(f"error: {exc}")
            self.stop()
            return

        tracking = self.latest_features is not None and self.latest_features.is_tracking()
        self._render_preview()
        self.tracking_var.set(f"tracking: {'yes' if tracking else 'no'}")
        self.active_var.set("active: not used")
        self.hotkey_var.set("hotkey: not listening (mouse deferred)")

        if self._calibration_active():
            self._advance_auto_calibration()
            self.root.after(15, self.tick)
            return

        stable_features = self._stable_features()
        if stable_features is not None and self.gaze_engine is not None and self.gaze_engine.is_trained:
            target = self.gaze_engine.predict(stable_features.vector)
            target = self.smoother.update(target)
            self._latest_gaze_target = target
            self._update_gaze_trace()
            self.gaze_var.set(
                f"gaze: screen {int(target[0])}, {int(target[1])} "
                f"blink no"
            )
            self.cursor_var.set("mouse: paused")
        elif self.gaze_engine is None or not self.gaze_engine.is_trained:
            self._latest_gaze_target = None
            if self.calibration_capture_remaining <= 0:
                self.gaze_trace.clear()
                self.gaze_var.set("gaze: waiting EyeTrax calibration")
            self.cursor_var.set("mouse: paused")
        elif self.latest_features is None:
            self.gaze_var.set("gaze: no face")
            self.cursor_var.set("mouse: paused")
        elif self.latest_features.blink:
            self.gaze_var.set("gaze: blink detected - holding last point")
            self.cursor_var.set("mouse: paused")

        self.root.after(15, self.tick)

    def _render_preview(self) -> None:
        if self._latest_frame is None:
            return

        canvas_width = max(self.canvas.winfo_width(), 1)
        canvas_height = max(self.canvas.winfo_height(), 1)
        ppm_data = bgr_frame_to_ppm_data(self._latest_frame, (canvas_width, canvas_height))
        self._preview_image = tk.PhotoImage(data=ppm_data, format="PPM")
        self.canvas.delete("preview")
        self.canvas.create_image(
            canvas_width // 2,
            canvas_height // 2,
            image=self._preview_image,
            anchor="center",
            tags=("preview",),
        )
        self.canvas.tag_lower("preview")
        if self.calibration_points and self.calibration_index < len(self.calibration_points):
            self.draw_calibration_target()
        self.draw_gaze_overlay()

    def _advance_auto_calibration(self) -> None:
        if self.calibration_capture_remaining > 0:
            self._collect_calibration_frame()
            return

        stable_features = self._stable_features()
        if stable_features is None:
            self.gaze_var.set("gaze: hold still with eyes open for auto calibration")
            return

        if self.calibration_wait_remaining > 0:
            self.calibration_wait_remaining -= 1
            self.gaze_var.set(
                f"gaze: target {self.calibration_index + 1}/{len(self.calibration_points)} "
                f"starts in {self._wait_seconds_remaining():.1f}s"
            )
            return

        self._begin_calibration_capture()

    def _begin_calibration_capture(self) -> None:
        if not self.calibration_points or self.calibration_index >= len(self.calibration_points):
            return

        target = self.calibration_points[self.calibration_index]
        self.calibration_capture_target = target
        self.calibration_capture_remaining = self.settings.calibration_candidate_frames_per_point
        self.calibration_capture_collected = 0
        self.calibration_capture_candidates = []
        self.status_var.set(
            f"Hold gaze on target {self.calibration_index + 1}/{len(self.calibration_points)} "
            f"while collecting stable frames."
        )

    def _collect_calibration_frame(self) -> None:
        stable_features = self._stable_features()
        if (
            self.gaze_engine is None
            or stable_features is None
            or self.calibration_capture_target is None
        ):
            if self.latest_features is not None and self.latest_features.blink:
                self.gaze_var.set("gaze: blink ignored during calibration")
            else:
                self.gaze_var.set("gaze: keep eyes open for calibration")
            return

        self.calibration_capture_candidates.append(stable_features.vector)
        self.calibration_capture_remaining -= 1
        self.calibration_capture_collected += 1
        total = self.settings.calibration_candidate_frames_per_point
        self.gaze_var.set(
            f"gaze: capturing point {self.calibration_index + 1}/{len(self.calibration_points)} "
            f"{self.calibration_capture_collected}/{total}"
        )
        if self.calibration_capture_remaining <= 0:
            self._finish_calibration_point()

    def _finish_calibration_point(self) -> None:
        if self.gaze_engine is None:
            return

        if self.calibration_capture_target is None:
            return

        try:
            ranked_features = rank_stable_feature_vectors(self.calibration_capture_candidates)
        except ValueError as exc:
            self.error_var.set(f"error: calibration point quality failed: {exc}")
            self.calibration_wait_remaining = self.settings.calibration_auto_start_frames
            self.calibration_capture_target = None
            self.calibration_capture_candidates = []
            return

        train_count = min(self.settings.calibration_selected_frames_per_point, len(ranked_features))
        validation_count = min(
            self.settings.calibration_validation_frames_per_point,
            max(len(ranked_features) - train_count, 0),
        )
        train_features = ranked_features[:train_count]
        validation_features = ranked_features[train_count : train_count + validation_count]
        target = self.calibration_capture_target
        for feature in train_features:
            self.gaze_engine.add_calibration_sample(feature, target)
        for feature in validation_features:
            self.calibration_validation_samples.append((feature, target))
        self.calibration_rejected_frames += max(len(ranked_features) - train_count - validation_count, 0)

        self.calibration_index += 1
        self.calibration_capture_target = None
        self.calibration_capture_collected = 0
        self.calibration_capture_candidates = []
        self.calibration_wait_remaining = self.settings.calibration_auto_start_frames

        if self.calibration_index >= len(self.calibration_points):
            try:
                self.gaze_engine.train()
            except Exception as exc:
                self.error_var.set(f"error: EyeTrax calibration failed: {exc}")
                return
            self.calibrated_var.set("calibrated: yes")
            summary_text = self._validation_summary_text()
            self.status_var.set(f"EyeTrax calibration complete. {summary_text}")
            self.gaze_var.set(
                f"gaze: EyeTrax trained with {self.gaze_engine.sample_count} samples; "
                f"rejected {self.calibration_rejected_frames}"
            )
            self.cursor_var.set("mouse: paused")
            self.canvas.delete("all")
            return

        self.status_var.set(
            f"Auto calibration: look at target {self.calibration_index + 1}/"
            f"{len(self.calibration_points)}."
        )
        self.blink_gate.reset()
        self.draw_calibration_target()

    def _calibration_active(self) -> bool:
        return bool(self.calibration_points) and self.calibration_index < len(self.calibration_points)

    def _wait_seconds_remaining(self) -> float:
        return self.calibration_wait_remaining * 0.015

    def _validation_summary_text(self) -> str:
        if self.gaze_engine is None or not self.calibration_validation_samples:
            return "No validation frames were available."

        predictions = [
            self.gaze_engine.predict(feature)
            for feature, _target in self.calibration_validation_samples
        ]
        targets = [target for _feature, target in self.calibration_validation_samples]
        summary = summarize_gaze_error(predictions, targets)
        return (
            f"Validation mean {summary.mean_px:.0f}px, "
            f"max {summary.max_px:.0f}px over {summary.count} frames."
        )

    def _stable_features(self) -> EyeTraxFeature | None:
        if self.latest_features is None:
            return None
        if not self.blink_gate.accept(blink=self.latest_features.blink):
            return None
        return self.latest_features

    def _update_gaze_trace(self) -> None:
        if self._latest_gaze_target is None:
            return

        canvas_width = max(self.canvas.winfo_width(), 1)
        canvas_height = max(self.canvas.winfo_height(), 1)
        canvas_point = screen_to_canvas(
            self._latest_gaze_target,
            screen_size=self.screen_size,
            canvas_size=(canvas_width, canvas_height),
        )
        self.gaze_trace.add(canvas_point)

    def draw_gaze_overlay(self) -> None:
        self.canvas.delete("gaze")
        points = self.gaze_trace.points
        if not points:
            self.draw_blink_effect(None)
            return

        if len(points) >= 2:
            flat_points = [coord for point in points for coord in point]
            self.canvas.create_line(
                *flat_points,
                fill="#00d084",
                width=2,
                smooth=True,
                tags=("gaze",),
            )

        x, y = points[-1]
        self.canvas.create_oval(
            x - 9,
            y - 9,
            x + 9,
            y + 9,
            fill="#00d084",
            outline="#ffffff",
            width=2,
            tags=("gaze",),
        )
        self.canvas.create_oval(
            x - 3,
            y - 3,
            x + 3,
            y + 3,
            fill="#ffffff",
            outline="",
            tags=("gaze",),
        )
        self.draw_blink_effect((x, y))

    def draw_blink_effect(self, center: tuple[int, int] | None) -> None:
        self.canvas.delete("blink")
        if not self.blink_effect.active:
            return

        if center is None:
            canvas_width = max(self.canvas.winfo_width(), 1)
            canvas_height = max(self.canvas.winfo_height(), 1)
            center = (canvas_width // 2, canvas_height // 2)

        x, y = center
        progress = self.blink_effect.progress
        radius = int(20 + (1.0 - progress) * 42)
        width = max(2, int(5 * progress))
        self.canvas.create_oval(
            x - radius,
            y - radius,
            x + radius,
            y + radius,
            outline="#40c4ff",
            width=width,
            tags=("blink",),
        )
        self.canvas.create_text(
            x,
            max(y - radius - 14, 12),
            text="BLINK",
            fill="#40c4ff",
            tags=("blink",),
        )
        self.blink_effect.tick()

    def test_mouse_output(self) -> None:
        if self.backend is None:
            self.backend = PyAutoGuiBackend()
        if self.controller is None:
            self.controller = CursorController(
                self.backend,
                self.backend.screen_size,
                min_confidence=self.settings.move_confidence_min,
            )

        width, height = self.backend.screen_size
        x, y = self.controller.clamp_point((width / 2, height * 0.65))
        try:
            self.backend.move_to(x, y)
        except Exception as exc:
            self.error_var.set(f"error: mouse test failed: {exc}")
            return

        self.move_attempts += 1
        self.cursor_var.set(f"mouse: test sent {self.move_attempts} at {x}, {y}")

    def test_gaze_output(self) -> None:
        if self.gaze_engine is None:
            messagebox.showinfo("Start required", "Start tracking before gaze snapshot.")
            return
        stable_features = self._stable_features()
        if stable_features is None:
            self.error_var.set("error: gaze snapshot needs visible face/eyes")
            return
        if self.gaze_engine is None or not self.gaze_engine.is_trained:
            self.error_var.set("error: gaze snapshot needs EyeTrax calibration first")
            return

        target = self.gaze_engine.predict(stable_features.vector)
        self._latest_gaze_target = self.smoother.update(target)
        self._update_gaze_trace()
        self.draw_gaze_overlay()
        self.gaze_var.set(
            f"gaze: snapshot {int(self._latest_gaze_target[0])}, "
            f"{int(self._latest_gaze_target[1])}"
        )
        self.cursor_var.set("mouse: paused")

    def request_stop(self) -> None:
        self.gate.press(KeyEvent("esc"))
        self.stop()

    def stop(self) -> None:
        self.running = False
        self.active_var.set("active: not used")
        self.cursor_var.set("mouse: paused")
        self.status_var.set("Stopped")
        self.listener.stop()
        if self.tracker is not None:
            self.tracker.release()
            self.tracker = None
        if self.gaze_engine is not None:
            self.gaze_engine.close()
            self.gaze_engine = None

    def close(self) -> None:
        self.stop()
        self.root.destroy()

    def run(self) -> None:
        self.root.mainloop()


def main() -> None:
    EyeMouseApp().run()
