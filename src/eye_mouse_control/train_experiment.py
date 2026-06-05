from __future__ import annotations

import argparse

from eye_mouse_control.experiment import run_assignment_experiment


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Train and evaluate assignment eye-state classifiers."
    )
    parser.add_argument(
        "--data",
        default="data/eye_state_samples.csv",
        help="Input CSV produced by eye_mouse_control.collect_dataset.",
    )
    parser.add_argument(
        "--output-dir",
        default="reports/eye_state_experiment",
        help="Directory for metrics, confusion matrices, models, and report.md.",
    )
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args(argv)

    result = run_assignment_experiment(
        args.data,
        args.output_dir,
        random_state=args.random_state,
    )
    best = result.model_results[result.best_model_name]
    print(f"samples: {result.sample_count}")
    print(f"labels: {', '.join(result.class_names)}")
    print(f"best_model: {result.best_model_name}")
    print(f"best_accuracy: {best.accuracy:.4f}")
    print(f"report: {args.output_dir}/report.md")


if __name__ == "__main__":
    main()
