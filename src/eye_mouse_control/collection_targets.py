from __future__ import annotations

from dataclasses import dataclass
import random


@dataclass(frozen=True)
class CollectionTarget:
    label: str
    x_ratio: float
    y_ratio: float
    instruction: str
    require_blink: bool = False
    reject_blink: bool = True

    @property
    def target_id(self) -> str:
        return f"{self.label}@{self.x_ratio:.2f},{self.y_ratio:.2f}"

    def screen_point(self, screen_width: int, screen_height: int) -> tuple[int, int]:
        return (
            int(round(screen_width * self.x_ratio)),
            int(round(screen_height * self.y_ratio)),
        )


def assignment_targets() -> list[CollectionTarget]:
    return [
        CollectionTarget("center", 0.50, 0.50, "Look at the center target."),
        CollectionTarget("left", 0.15, 0.50, "Look at the left target."),
        CollectionTarget("right", 0.85, 0.50, "Look at the right target."),
        CollectionTarget("up", 0.50, 0.15, "Look at the upper target."),
        CollectionTarget("down", 0.50, 0.85, "Look at the lower target."),
        CollectionTarget(
            "blink",
            0.50,
            0.50,
            "Look at the center target and blink.",
            require_blink=True,
            reject_blink=False,
        ),
    ]


def assignment_target_for_label(label: str) -> CollectionTarget:
    normalized = label.strip().lower()
    for target in assignment_targets():
        if target.label == normalized:
            return target
    valid = ", ".join(target.label for target in assignment_targets())
    raise ValueError(f"Unknown assignment label '{label}'. Use one of: {valid}.")


def randomized_assignment_plan(
    *,
    labels: list[str] | None = None,
    trials_per_label: int = 10,
    random_state: int | None = 42,
) -> list[CollectionTarget]:
    if trials_per_label <= 0:
        raise ValueError("trials_per_label must be positive.")

    selected_labels = [target.label for target in assignment_targets()] if labels is None else labels
    if not selected_labels:
        raise ValueError("Use at least one label.")

    plan = [
        assignment_target_for_label(label)
        for label in selected_labels
        for _ in range(trials_per_label)
    ]
    randomizer = random.Random(random_state)
    randomizer.shuffle(plan)
    return plan
