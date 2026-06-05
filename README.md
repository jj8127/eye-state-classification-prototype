# Eye Mouse Control Prototype

Windows-first prototype for webcam-based gaze tracking with EyeTrax 0.4.0.

The active runtime uses `eyetrax.GazeEstimator` with the `ridge` model through
the Tk desktop app.

## Safety defaults

- Normal mouse injection is deferred; tracking mode reports `mouse: paused`.
- `Mouse Test` is the only explicit cursor diagnostic.
- `Esc` requests emergency stop.
- PyAutoGUI fail-safe remains enabled.
- Calibration is required before cursor movement.
- Low-confidence tracking suppresses movement and clicks.
- First camera start downloads `models/face_landmarker.task` inside this project folder.

## Development

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install --no-deps -e .
python -m pytest
python -m eye_mouse_control
```

## Run

```powershell
cd E:\hanhwa\eye-mouse-control
.\.venv\Scripts\python.exe -m eye_mouse_control
```

Click `Start`, then `Calibrate 25 Points`. Look at each red target and keep
your eyes open. The app automatically waits for stable tracking, collects 75
candidate EyeTrax feature frames per target, keeps the 35 most stable frames
for ridge training, and reserves up to 8 frames per target for validation error
reporting.

`Capture Point` is still available as a manual override when you want to start
capturing the current target immediately.

## Assignment experiment

For the course report, use the project as a supervised eye-state classification
experiment. The recommended labels are:

- `center`: screen ratio `(0.50, 0.50)`
- `left`: screen ratio `(0.15, 0.50)`
- `right`: screen ratio `(0.85, 0.50)`
- `up`: screen ratio `(0.50, 0.15)`
- `down`: screen ratio `(0.50, 0.85)`
- `blink`: screen ratio `(0.50, 0.50)` with blink required

These are fixed target points, not vague directions. By default the collection
command opens a full-screen target guide window. Look at the red dot, not just
"somewhere left" or "somewhere up". The CSV stores the label plus the target id,
screen point, and normalized target ratios so the report can explain exactly
what each class means.

Collect at least 50 total samples. The recommended command collects a balanced
randomized sequence: 6 labels x 10 trials = 60 samples. The target changes on
each trial, so the dataset is not just 10 near-duplicate frames from one pose.

If you already collected block-style data such as 10 center samples in a row,
start a fresh randomized dataset and keep the old file as a backup:

```powershell
if (Test-Path data\eye_state_samples.csv) { Move-Item data\eye_state_samples.csv data\eye_state_samples_legacy.csv -Force }
```

```powershell
cd E:\hanhwa\eye-mouse-control
.\.venv\Scripts\python.exe -m eye_mouse_control.collect_random_dataset --trials-per-label 10 --samples-per-trial 1 --output data\eye_state_samples.csv
```

For non-blink labels, blink frames are rejected by default. For the `blink`
target, only frames where EyeTrax detects blink are saved. If you only want
console collection without the target window, add `--no-target-window`, but that
is not recommended for the assignment dataset.

The old per-label command is still available for debugging one class:

```powershell
.\.venv\Scripts\python.exe -m eye_mouse_control.collect_dataset --label center --count 10 --output data\eye_state_samples.csv
```

Train and evaluate two machine-learning models:

```powershell
.\.venv\Scripts\python.exe -m eye_mouse_control.train_experiment --data data\eye_state_samples.csv --output-dir reports\eye_state_experiment
```

The training command writes:

- `reports\eye_state_experiment\metrics.json`
- `reports\eye_state_experiment\confusion_matrix_logistic_regression.csv`
- `reports\eye_state_experiment\confusion_matrix_random_forest.csv`
- `reports\eye_state_experiment\models\logistic_regression.joblib`
- `reports\eye_state_experiment\models\random_forest.joblib`
- `reports\eye_state_experiment\report.md`

`report.md` includes Accuracy, Confusion Matrix, detailed performance meaning,
whether states were actually separable, and data-collection limitations.

The latest public-safe result summary is in
[`docs/assignment-results.md`](docs/assignment-results.md). Raw CSV data,
generated reports, and `.joblib` model files are intentionally ignored by Git
because they contain biometric-derived local experiment artifacts.
