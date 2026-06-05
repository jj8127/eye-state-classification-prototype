import pytest

from eye_mouse_control.collection_targets import (
    assignment_target_for_label,
    assignment_targets,
    randomized_assignment_plan,
)


def test_assignment_targets_define_exact_screen_ratios():
    targets = {target.label: target for target in assignment_targets()}

    assert targets["left"].x_ratio == 0.15
    assert targets["left"].y_ratio == 0.50
    assert targets["right"].x_ratio == 0.85
    assert targets["up"].y_ratio == 0.15
    assert targets["down"].y_ratio == 0.85
    assert targets["center"].screen_point(1920, 1080) == (960, 540)


def test_assignment_target_for_label_rejects_vague_unknown_labels():
    with pytest.raises(ValueError, match="Unknown assignment label"):
        assignment_target_for_label("somewhere-left")


def test_randomized_assignment_plan_balances_labels_and_shuffles_order():
    plan = randomized_assignment_plan(
        labels=["center", "left", "right"],
        trials_per_label=4,
        random_state=7,
    )

    labels = [target.label for target in plan]

    assert len(labels) == 12
    assert labels.count("center") == 4
    assert labels.count("left") == 4
    assert labels.count("right") == 4
    assert labels != ["center"] * 4 + ["left"] * 4 + ["right"] * 4
    assert labels == [
        "left",
        "right",
        "center",
        "right",
        "right",
        "left",
        "right",
        "center",
        "center",
        "left",
        "center",
        "left",
    ]


def test_randomized_assignment_plan_rejects_empty_labels():
    with pytest.raises(ValueError, match="at least one label"):
        randomized_assignment_plan(labels=[], trials_per_label=1)


def test_randomized_assignment_plan_rejects_non_positive_trials():
    with pytest.raises(ValueError, match="trials_per_label"):
        randomized_assignment_plan(labels=["center"], trials_per_label=0)
