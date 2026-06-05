from __future__ import annotations

import argparse
from pathlib import Path
from time import monotonic, sleep

from eye_mouse_control.collect_dataset import (
    TargetGuideWindow,
    _detect_screen_size,
    _sleep_with_guide,
    sample_from_feature,
    should_capture_feature,
)
from eye_mouse_control.collection_targets import (
    CollectionTarget,
    randomized_assignment_plan,
)
from eye_mouse_control.dataset import EyeStateSample, append_samples
from eye_mouse_control.eyetrax_backend import EyeTraxGazeEngine
from eye_mouse_control.settings import load_settings
from eye_mouse_control.vision import WebcamReader


DEFAULT_RANDOM_LABELS = ["center", "left", "right", "up", "down", "blink"]


def parse_label_list(value: str) -> list[str]:
    labels = [label.strip().lower() for label in value.split(",") if label.strip()]
    if not labels:
        raise ValueError("Use at least one label.")
    return labels


def collect_randomized_dataset(
    *,
    output_path: str | Path,
    labels: list[str] | None = None,
    trials_per_label: int = 10,
    samples_per_trial: int = 1,
    random_state: int | None = 42,
    camera_index: int | None = None,
    initial_prepare_seconds: float = 3.0,
    trial_prepare_seconds: float = 1.0,
    interval_ms: int = 120,
    show_target_window: bool = True,
) -> int:
    if samples_per_trial <= 0:
        raise ValueError("samples_per_trial must be positive.")
    if interval_ms < 0:
        raise ValueError("interval_ms must be non-negative.")

    plan = randomized_assignment_plan(
        labels=labels or DEFAULT_RANDOM_LABELS,
        trials_per_label=trials_per_label,
        random_state=random_state,
    )
    settings = load_settings("settings.json")
    resolved_camera_index = settings.camera_index if camera_index is None else camera_index
    tracker = WebcamReader(
        camera_index=resolved_camera_index,
        width=settings.camera_width,
        height=settings.camera_height,
    )
    engine = EyeTraxGazeEngine(min_samples=1)
    guide = TargetGuideWindow(plan[0]) if show_target_window and plan else None
    screen_size = guide.screen_size if guide is not None else _detect_screen_size()
    total_written = 0
    try:
        print(f"Randomized collection plan: {len(plan)} trials")
        print("Order: " + " -> ".join(target.label for target in plan))
        print(f"Initial prepare: {initial_prepare_seconds:.1f}s")
        _sleep_with_guide(max(initial_prepare_seconds, 0.0), guide)

        for trial_index, target in enumerate(plan, start=1):
            if guide is not None:
                guide.show_target(target)
            _print_trial(trial_index, len(plan), target, screen_size)
            _sleep_with_guide(max(trial_prepare_seconds, 0.0), guide)
            samples = _capture_trial_samples(
                tracker=tracker,
                engine=engine,
                target=target,
                screen_size=screen_size,
                samples_per_trial=samples_per_trial,
                interval_ms=interval_ms,
                guide=guide,
            )
            total_written += append_samples(output_path, samples)
            print(f"saved trial {trial_index}/{len(plan)} ({total_written} total samples)")
    finally:
        if guide is not None:
            guide.close()
        tracker.release()
        engine.close()

    return total_written


def _capture_trial_samples(
    *,
    tracker: WebcamReader,
    engine: EyeTraxGazeEngine,
    target: CollectionTarget,
    screen_size: tuple[int, int] | None,
    samples_per_trial: int,
    interval_ms: int,
    guide: TargetGuideWindow | None,
) -> list[EyeStateSample]:
    samples: list[EyeStateSample] = []
    last_capture_ms = 0
    while len(samples) < samples_per_trial:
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
            require_blink=target.require_blink,
            reject_blink=target.reject_blink,
        ):
            print("tracking: filtered blink state")
            sleep(0.03)
            continue
        if now_ms - last_capture_ms < interval_ms:
            sleep(0.01)
            continue
        samples.append(
            sample_from_feature(
                target.label,
                feature,
                target=target,
                screen_size=screen_size,
            )
        )
        last_capture_ms = now_ms
        print(f"captured {len(samples)}/{samples_per_trial} for {target.label}")
    return samples


def _print_trial(
    trial_index: int,
    total_trials: int,
    target: CollectionTarget,
    screen_size: tuple[int, int] | None,
) -> None:
    message = (
        f"Trial {trial_index}/{total_trials}: {target.target_id} "
        f"(ratio x={target.x_ratio:.2f}, y={target.y_ratio:.2f})"
    )
    if screen_size is not None:
        x, y = target.screen_point(*screen_size)
        message += f", screen x={x}, y={y}"
    print(message)
    print(target.instruction)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Collect assignment EyeTrax samples in randomized target order."
    )
    parser.add_argument(
        "--output",
        default="data/eye_state_samples.csv",
        help="CSV path to append samples to.",
    )
    parser.add_argument(
        "--labels",
        default=",".join(DEFAULT_RANDOM_LABELS),
        help="Comma-separated labels to randomize.",
    )
    parser.add_argument("--trials-per-label", type=int, default=10)
    parser.add_argument("--samples-per-trial", type=int, default=1)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--camera-index", type=int, default=None)
    parser.add_argument("--initial-prepare-seconds", type=float, default=3.0)
    parser.add_argument("--trial-prepare-seconds", type=float, default=1.0)
    parser.add_argument("--interval-ms", type=int, default=120)
    parser.add_argument(
        "--no-target-window",
        action="store_true",
        help="Do not show the full-screen target guide window.",
    )
    args = parser.parse_args(argv)

    written = collect_randomized_dataset(
        output_path=args.output,
        labels=parse_label_list(args.labels),
        trials_per_label=args.trials_per_label,
        samples_per_trial=args.samples_per_trial,
        random_state=args.random_state,
        camera_index=args.camera_index,
        initial_prepare_seconds=args.initial_prepare_seconds,
        trial_prepare_seconds=args.trial_prepare_seconds,
        interval_ms=args.interval_ms,
        show_target_window=not args.no_target_window,
    )
    print(f"wrote {written} randomized samples to {args.output}")


if __name__ == "__main__":
    main()
