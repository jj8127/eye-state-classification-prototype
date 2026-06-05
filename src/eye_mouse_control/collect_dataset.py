from __future__ import annotations

import argparse
from pathlib import Path
from time import monotonic, sleep

from eye_mouse_control.collection_targets import CollectionTarget, assignment_target_for_label
from eye_mouse_control.dataset import EyeStateSample, append_samples
from eye_mouse_control.eyetrax_backend import EyeTraxFeature, EyeTraxGazeEngine
from eye_mouse_control.settings import load_settings
from eye_mouse_control.vision import WebcamReader


def sample_from_feature(
    label: str,
    feature: EyeTraxFeature,
    *,
    target: CollectionTarget | None = None,
    screen_size: tuple[int, int] | None = None,
) -> EyeStateSample:
    target_x = None
    target_y = None
    if target is not None and screen_size is not None:
        target_x, target_y = target.screen_point(*screen_size)

    return EyeStateSample(
        label=label,
        features=feature.vector,
        blink=feature.blink,
        timestamp_ms=feature.timestamp_ms,
        target_id="" if target is None else target.target_id,
        target_x=target_x,
        target_y=target_y,
        target_x_ratio=None if target is None else target.x_ratio,
        target_y_ratio=None if target is None else target.y_ratio,
    )


def should_capture_feature(
    feature: EyeTraxFeature,
    *,
    require_blink: bool = False,
    reject_blink: bool = False,
) -> bool:
    if require_blink and not feature.blink:
        return False
    if reject_blink and feature.blink:
        return False
    return True


def collect_label_samples(
    *,
    label: str,
    output_path: str | Path,
    count: int,
    camera_index: int | None = None,
    prepare_seconds: float = 3.0,
    interval_ms: int = 120,
    require_blink: bool = False,
    reject_blink: bool = True,
    use_assignment_target: bool = True,
    show_target_window: bool = True,
) -> int:
    if count <= 0:
        raise ValueError("count must be positive.")
    if interval_ms < 0:
        raise ValueError("interval_ms must be non-negative.")

    settings = load_settings("settings.json")
    resolved_camera_index = settings.camera_index if camera_index is None else camera_index
    target = assignment_target_for_label(label) if use_assignment_target else None
    if target is not None:
        require_blink = target.require_blink or require_blink
        reject_blink = target.reject_blink and reject_blink

    tracker = WebcamReader(
        camera_index=resolved_camera_index,
        width=settings.camera_width,
        height=settings.camera_height,
    )
    engine = EyeTraxGazeEngine(min_samples=1)
    guide = TargetGuideWindow(target) if target is not None and show_target_window else None
    screen_size = guide.screen_size if guide is not None else _detect_screen_size()
    samples: list[EyeStateSample] = []
    try:
        print(f"Label: {label}")
        if target is not None:
            print(
                f"Target: {target.target_id} "
                f"(screen ratio x={target.x_ratio:.2f}, y={target.y_ratio:.2f})"
            )
            if screen_size is not None:
                target_x, target_y = target.screen_point(*screen_size)
                print(f"Target screen point: x={target_x}, y={target_y}")
            print(target.instruction)
        print(f"Prepare for {prepare_seconds:.1f}s, then keep the target state steady.")
        _sleep_with_guide(max(prepare_seconds, 0.0), guide)
        last_capture_ms = 0
        while len(samples) < count:
            if guide is not None:
                guide.update()
            frame = tracker.read()
            feature = engine.extract(frame)
            now_ms = int(monotonic() * 1000)
            if feature is None:
                print("tracking: no face/eyes")
                sleep(0.03)
                continue
            if not should_capture_feature(
                feature,
                require_blink=require_blink,
                reject_blink=reject_blink,
            ):
                print("tracking: filtered blink state")
                sleep(0.03)
                continue
            if now_ms - last_capture_ms < interval_ms:
                sleep(0.01)
                continue
            samples.append(
                sample_from_feature(
                    label,
                    feature,
                    target=target,
                    screen_size=screen_size,
                )
            )
            last_capture_ms = now_ms
            print(f"captured {len(samples)}/{count}")
    finally:
        if guide is not None:
            guide.close()
        tracker.release()
        engine.close()

    return append_samples(output_path, samples)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Collect labeled EyeTrax feature samples for the assignment dataset."
    )
    parser.add_argument("--label", required=True, help="State label, e.g. center, left, blink.")
    parser.add_argument("--count", type=int, default=10, help="Number of samples to append.")
    parser.add_argument(
        "--output",
        default="data/eye_state_samples.csv",
        help="CSV path to append samples to.",
    )
    parser.add_argument("--camera-index", type=int, default=None)
    parser.add_argument("--prepare-seconds", type=float, default=3.0)
    parser.add_argument("--interval-ms", type=int, default=120)
    parser.add_argument(
        "--free-label",
        action="store_true",
        help="Do not map the label to a fixed assignment target. Not recommended for reports.",
    )
    parser.add_argument(
        "--no-target-window",
        action="store_true",
        help="Do not show the full-screen target guide window.",
    )
    parser.add_argument(
        "--require-blink",
        action="store_true",
        help="Capture only frames where EyeTrax detects blink.",
    )
    parser.add_argument(
        "--allow-blink",
        action="store_true",
        help="Allow blink frames for non-blink labels. By default they are rejected.",
    )
    args = parser.parse_args(argv)

    written = collect_label_samples(
        label=args.label,
        output_path=args.output,
        count=args.count,
        camera_index=args.camera_index,
        prepare_seconds=args.prepare_seconds,
        interval_ms=args.interval_ms,
        require_blink=args.require_blink,
        reject_blink=not args.allow_blink and not args.require_blink,
        use_assignment_target=not args.free_label,
        show_target_window=not args.no_target_window,
    )
    print(f"wrote {written} samples to {args.output}")


class TargetGuideWindow:
    def __init__(self, target: CollectionTarget) -> None:
        import tkinter as tk

        self._tk = tk
        self.root = tk.Tk()
        self.root.title(f"Eye state target: {target.label}")
        self.root.attributes("-fullscreen", True)
        self.root.attributes("-topmost", True)
        self.root.configure(bg="#101820")
        self.screen_size = (self.root.winfo_screenwidth(), self.root.winfo_screenheight())
        self.canvas = tk.Canvas(self.root, bg="#101820", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.show_target(target)

    def show_target(self, target: CollectionTarget) -> None:
        self.root.title(f"Eye state target: {target.label}")
        self._draw(target)
        self.update()

    def _draw(self, target: CollectionTarget) -> None:
        screen_w, screen_h = self.screen_size
        x, y = target.screen_point(screen_w, screen_h)
        self.canvas.delete("all")
        self.canvas.create_text(
            screen_w // 2,
            80,
            text=target.instruction,
            fill="#ffffff",
            font=("Arial", 28, "bold"),
        )
        self.canvas.create_text(
            screen_w // 2,
            122,
            text=f"{target.label}: x={target.x_ratio:.2f}, y={target.y_ratio:.2f}",
            fill="#cbd5e1",
            font=("Arial", 16),
        )
        self.canvas.create_oval(
            x - 24,
            y - 24,
            x + 24,
            y + 24,
            fill="#ff3b30",
            outline="#ffffff",
            width=4,
        )
        self.canvas.create_oval(
            x - 6,
            y - 6,
            x + 6,
            y + 6,
            fill="#ffffff",
            outline="",
        )

    def update(self) -> None:
        self.root.update_idletasks()
        self.root.update()

    def close(self) -> None:
        self.root.destroy()


def _detect_screen_size() -> tuple[int, int] | None:
    try:
        import tkinter as tk

        root = tk.Tk()
        root.withdraw()
        screen_size = (root.winfo_screenwidth(), root.winfo_screenheight())
        root.destroy()
        return screen_size
    except Exception:
        return None


def _sleep_with_guide(seconds: float, guide: TargetGuideWindow | None) -> None:
    deadline = monotonic() + seconds
    while monotonic() < deadline:
        if guide is not None:
            guide.update()
        sleep(0.03)


if __name__ == "__main__":
    main()
