from eye_mouse_control.dataset import (
    EyeStateSample,
    append_samples,
    load_eye_state_dataset,
    validate_assignment_dataset,
)


def test_append_samples_round_trips_eye_state_rows(tmp_path):
    path = tmp_path / "samples.csv"
    samples = [
        EyeStateSample(
            label="center",
            features=(0.1, 0.2, 0.3),
            blink=False,
            timestamp_ms=1000,
            target_id="center@0.50,0.50",
            target_x=960,
            target_y=540,
            target_x_ratio=0.50,
            target_y_ratio=0.50,
        ),
        EyeStateSample(
            label="blink",
            features=(0.4, 0.5, 0.6),
            blink=True,
            timestamp_ms=1010,
            target_id="blink@0.50,0.50",
            target_x=960,
            target_y=540,
            target_x_ratio=0.50,
            target_y_ratio=0.50,
        ),
    ]

    append_samples(path, samples)
    dataset = load_eye_state_dataset(path)

    assert dataset.labels == ["center", "blink"]
    assert dataset.features.tolist() == [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]
    assert dataset.blinks == [False, True]
    assert dataset.feature_names == ["feature_0", "feature_1", "feature_2"]
    assert dataset.target_ids == ["center@0.50,0.50", "blink@0.50,0.50"]
    assert dataset.target_points == [(960, 540), (960, 540)]
    assert dataset.target_ratios == [(0.5, 0.5), (0.5, 0.5)]


def test_append_samples_migrates_legacy_dataset_header(tmp_path):
    path = tmp_path / "samples.csv"
    path.write_text(
        "timestamp_ms,label,blink,feature_0,feature_1\n"
        "100,center,0,0.1,0.2\n",
        encoding="utf-8",
    )

    append_samples(
        path,
        [
            EyeStateSample(
                label="left",
                features=(0.3, 0.4),
                blink=False,
                timestamp_ms=200,
                target_id="left@0.15,0.50",
                target_x=288,
                target_y=540,
                target_x_ratio=0.15,
                target_y_ratio=0.50,
            )
        ],
    )
    dataset = load_eye_state_dataset(path)

    assert dataset.labels == ["center", "left"]
    assert dataset.target_ids == ["", "left@0.15,0.50"]
    assert dataset.target_points == [(None, None), (288, 540)]
    assert dataset.target_ratios == [(None, None), (0.15, 0.5)]


def test_validate_assignment_dataset_requires_50_samples_and_two_classes(tmp_path):
    path = tmp_path / "samples.csv"
    append_samples(
        path,
        [
            EyeStateSample(
                label="center",
                features=(float(index), 0.0),
                blink=False,
                timestamp_ms=index,
            )
            for index in range(50)
        ],
    )
    dataset = load_eye_state_dataset(path)

    result = validate_assignment_dataset(dataset, min_samples=50)

    assert not result.ok
    assert "at least 2 labels" in result.message


def test_validate_assignment_dataset_accepts_balanced_assignment_data(tmp_path):
    path = tmp_path / "samples.csv"
    append_samples(
        path,
        [
            EyeStateSample(
                label="center" if index < 25 else "left",
                features=(float(index), float(index % 5)),
                blink=False,
                timestamp_ms=index,
            )
            for index in range(50)
        ],
    )
    dataset = load_eye_state_dataset(path)

    result = validate_assignment_dataset(dataset, min_samples=50)

    assert result.ok
    assert "50 samples" in result.message
