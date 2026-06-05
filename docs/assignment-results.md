# Eye State Classification Results

## Project Summary

This project uses a normal webcam and EyeTrax 0.4.0 feature extraction to
collect eye-state samples, train machine-learning models, and evaluate whether
six states can be distinguished:

- `blink`
- `center`
- `left`
- `right`
- `up`
- `down`

The original mouse-control idea is intentionally deferred. The current project
focuses on a course-report-friendly AI pipeline:

1. Define an experiment question.
2. Collect labeled biometric signal features from a webcam.
3. Train at least two machine-learning models.
4. Report Accuracy, Confusion Matrix, and detailed interpretation.
5. Explain whether the states were actually separable and what limited the
   data collection.

## Research Question

Can EyeTrax feature vectors extracted from a normal webcam classify a user's
eye state into blink, center gaze, left gaze, right gaze, upper gaze, and lower
gaze?

## Data Collection Design

The labels are defined by exact screen targets instead of vague directions.
During collection, a target window shows a red dot at a fixed normalized screen
position.

| Label | Target ratio `(x, y)` | Meaning |
| --- | --- | --- |
| `center` | `(0.50, 0.50)` | Look at the center target |
| `left` | `(0.15, 0.50)` | Look at the left target |
| `right` | `(0.85, 0.50)` | Look at the right target |
| `up` | `(0.50, 0.15)` | Look at the upper target |
| `down` | `(0.50, 0.85)` | Look at the lower target |
| `blink` | `(0.50, 0.50)` | Blink while looking at the center target |

The recommended collection command randomizes trials, so the dataset is not
collected as one long block of center frames followed by one long block of left
frames. This matters because consecutive frames from the same pose are very
similar and can make the dataset look larger than it really is.

```powershell
cd E:\hanhwa\eye-mouse-control
.\.venv\Scripts\python.exe -m eye_mouse_control.collect_random_dataset --trials-per-label 20 --samples-per-trial 1 --output data\eye_state_samples.csv
```

The completed run used:

- 120 total samples
- 6 labels
- 20 randomized trials per label
- 1 saved feature sample per trial
- Blink filtering:
  - non-blink labels reject blink frames
  - `blink` label requires a detected blink frame

The local CSV stores target id, target ratio, screen point, timestamp, blink
flag, and EyeTrax feature values. The CSV is not included in the public
repository because it contains biometric-derived user data.

## Feature Source

The current runtime uses:

- EyeTrax 0.4.0
- `GazeEstimator`
- `ridge` model path for the desktop gaze tracker
- EyeTrax feature vector plus blink metadata for the assignment classifier

## Models

Two models are trained and compared:

- Logistic Regression
- Random Forest

A `DummyClassifier` most-frequent baseline is also computed. The baseline is
important because it shows how well a trivial model can perform without using
meaningful eye features.

## Evaluation Method

The training command is:

```powershell
.\.venv\Scripts\python.exe -m eye_mouse_control.train_experiment --data data\eye_state_samples.csv --output-dir reports\eye_state_experiment_run2
```

The evaluation pipeline writes:

- `metrics.json`
- confusion-matrix CSV files
- saved `.joblib` model files
- `report.md`

Public repository note: generated reports and model files are ignored by Git.
The meaningful run results are summarized in this document instead.

The evaluation uses:

- stratified holdout Accuracy
- `StratifiedKFold` cross-validation
- per-class precision, recall, and F1-score
- Confusion Matrix
- DummyClassifier baseline

Official references:

- [scikit-learn train_test_split](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.train_test_split.html)
- [scikit-learn cross_val_score](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.cross_val_score.html)
- [scikit-learn confusion_matrix](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.confusion_matrix.html)
- [scikit-learn DummyClassifier](https://scikit-learn.org/dev/modules/generated/sklearn.dummy.DummyClassifier.html)
- [scikit-learn common pitfalls](https://scikit-learn.org/stable/common_pitfalls.html)

## Accuracy Results

| Model | Holdout Accuracy | Cross-validation mean | Cross-validation std |
| --- | ---: | ---: | ---: |
| Dummy baseline | 0.1667 | - | - |
| Logistic Regression | 0.3333 | 0.3167 | 0.0425 |
| Random Forest | 0.4000 | 0.3750 | 0.0589 |

Best model:

- `random_forest`
- Accuracy: `0.4000`
- Absolute improvement over baseline: `0.2333`

This is better than the trivial baseline, but it is not accurate enough for
stable mouse control.

## Confusion Matrix

Rows are actual labels. Columns are predicted labels.

### Logistic Regression

| actual \ predicted | blink | center | down | left | right | up |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| blink | 5 | 0 | 0 | 0 | 0 | 0 |
| center | 0 | 1 | 0 | 3 | 0 | 1 |
| down | 0 | 0 | 1 | 3 | 1 | 0 |
| left | 0 | 1 | 1 | 0 | 1 | 2 |
| right | 0 | 0 | 0 | 0 | 2 | 3 |
| up | 0 | 1 | 0 | 1 | 2 | 1 |

### Random Forest

| actual \ predicted | blink | center | down | left | right | up |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| blink | 5 | 0 | 0 | 0 | 0 | 0 |
| center | 0 | 1 | 1 | 0 | 3 | 0 |
| down | 0 | 0 | 2 | 1 | 2 | 0 |
| left | 0 | 1 | 2 | 1 | 1 | 0 |
| right | 0 | 1 | 1 | 0 | 3 | 0 |
| up | 0 | 1 | 0 | 0 | 4 | 0 |

## Interpretation

Blink was classified clearly in this run. Both models classified all five
blink holdout samples correctly.

Directional gaze was much weaker. In the Random Forest result, `up` was never
correctly predicted and was often classified as `right`. `center`, `left`, and
`down` also had low recall. This means the current webcam feature distribution
does not separate directional states reliably enough.

The result still has value for the assignment because it answers the research
question with evidence:

- Blink detection is feasible with the current signal.
- Coarse directional gaze classification is partially better than baseline.
- The current dataset and hardware are not sufficient for reliable state
  classification.

## Data Collection Limitations

- A normal webcam has lower eye-detail resolution than a dedicated eye tracker.
- Glasses reflection, ceiling lights, camera height, and head movement change
  the feature distribution.
- One person and one environment are not enough to claim general performance.
- 120 samples satisfy the minimum requirement, but they are still small for six
  classes.
- Random splitting can still overestimate performance if train and test samples
  come from the same short recording session.
- Blink is easier than gaze direction because eye closure creates a stronger
  visual change than small iris movement.

## Next Improvement Plan

For a stronger final report, the next dataset should use:

- at least 300 to 600 samples
- multiple collection sessions
- the same fixed target positions
- randomized trial order
- one stable sample per target presentation
- a short rest between trials to reduce near-duplicate frames
- session-based evaluation, where one session is held out as the test set
- lighting and camera-position notes recorded with each run

For model comparison, keep Logistic Regression and Random Forest, then add one
more model only after the data quality improves, such as SVM or Gradient
Boosting. More complex models will not fix weak labels or unstable collection.

## Conclusion

The experiment successfully built the required AI workflow: data collection,
feature extraction, two-model training, Accuracy, Confusion Matrix, and result
interpretation.

The best observed model was Random Forest with `0.4000` holdout Accuracy on
120 randomized samples. This is above the `0.1667` baseline, but not reliable
enough for mouse-control use. The most defensible conclusion is that blink can
be detected well, while webcam-only directional gaze classification needs more
data and better controlled collection conditions.
