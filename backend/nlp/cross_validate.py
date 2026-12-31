"""Grouped stratified cross-validation for intent baselines, isolated from production.

Only the historical 80% training partition is used for grouped model selection.
The historical 20% holdout can still be emitted as a legacy report-only score;
it has already been examined and is not fresh confirmatory evidence. No model
artifact is saved.

Run with the project Python environment:
    python backend/nlp/cross_validate.py
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = PROJECT_ROOT / "backend"
BUNDLED_LIB = BACKEND_DIR / "lib"
sys.path.insert(0, str(BACKEND_DIR))
if BUNDLED_LIB.is_dir():
    sys.path.insert(0, str(BUNDLED_LIB))

from sklearn.metrics import classification_report, confusion_matrix  # noqa: E402
from sklearn.model_selection import StratifiedGroupKFold  # noqa: E402

from nlp.evaluate import (  # noqa: E402
    DATASET_PATH,
    RESULTS_ROOT,
    SPLIT_SEED,
    TEST_SIZE,
    load_dataset,
    make_pipeline,
    build_duplicate_groups,
    measure_inference_ms_per_message,
    stratified_split,
    write_json,
)


MODEL_NAMES = ("Logistic Regression", "Linear SVM", "Multinomial Naive Bayes")


def _metric_summary(values: list[float]) -> dict[str, float]:
    return {
        "mean": statistics.mean(values),
        "std_sample": statistics.stdev(values) if len(values) > 1 else 0.0,
        "min": min(values),
        "max": max(values),
    }


def grouped_fold_splits(
    train_texts: list[str], train_labels: list[str], *, n_splits: int = 5, seed: int = SPLIT_SEED
) -> tuple[list[tuple[list[int], list[int]]], dict[str, Any]]:
    """Create deterministic stratified folds that keep duplicate clusters intact."""
    if len(train_texts) != len(train_labels):
        raise ValueError("texts and labels must have the same length")
    group_ids, group_audit = build_duplicate_groups(train_texts)
    class_group_counts = {
        label: len({group_ids[index] for index, value in enumerate(train_labels) if value == label})
        for label in set(train_labels)
    }
    if not class_group_counts or min(class_group_counts.values()) < n_splits:
        raise ValueError("Each class must have at least n_splits duplicate groups")

    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    splits: list[tuple[list[int], list[int]]] = []
    validation_seen: set[int] = set()
    validation_group_counts: list[int] = []
    for fit_indices, validation_indices in splitter.split(train_texts, train_labels, groups=group_ids):
        fit_group_ids = {group_ids[index] for index in fit_indices}
        validation_group_ids = {group_ids[index] for index in validation_indices}
        if fit_group_ids & validation_group_ids:
            raise AssertionError("A duplicate group crossed a CV fold boundary")
        if validation_seen & set(validation_indices.tolist()):
            raise AssertionError("A row appeared in more than one validation fold")
        validation_seen.update(validation_indices.tolist())
        validation_group_counts.append(len(validation_group_ids))
        splits.append((fit_indices.tolist(), validation_indices.tolist()))

    if validation_seen != set(range(len(train_texts))):
        raise AssertionError("Validation folds do not cover every training row exactly once")
    group_audit.update({
        "fold_strategy": "StratifiedGroupKFold(shuffle=True)",
        "fold_count": n_splits,
        "fold_seed": seed,
        "class_duplicate_group_counts": dict(sorted(class_group_counts.items())),
        "validation_group_counts_per_fold": validation_group_counts,
        "no_duplicate_groups_cross_fold": True,
        "each_row_validated_once": True,
    })
    return splits, group_audit


def run_cross_validation(
    train_texts: list[str],
    train_labels: list[str],
    *,
    n_splits: int = 5,
    seed: int = SPLIT_SEED,
) -> dict[str, Any]:
    """Evaluate baselines on grouped training folds and return per-fold metrics."""
    class_counts = {label: train_labels.count(label) for label in set(train_labels)}
    splits, duplicate_group_audit = grouped_fold_splits(
        train_texts, train_labels, n_splits=n_splits, seed=seed
    )
    labels = sorted(class_counts)
    fold_rows: list[dict[str, Any]] = []
    fold_indices: list[dict[str, list[int]]] = []
    for fold_number, (fit_indices, validation_indices) in enumerate(splits, start=1):
        fit_indices = np.asarray(fit_indices, dtype=int)
        validation_indices = np.asarray(validation_indices, dtype=int)
        x_fit = [train_texts[index] for index in fit_indices]
        y_fit = [train_labels[index] for index in fit_indices]
        x_validation = [train_texts[index] for index in validation_indices]
        y_validation = [train_labels[index] for index in validation_indices]
        fold_indices.append({"fit": fit_indices.tolist(), "validation": validation_indices.tolist()})

        for model_name in MODEL_NAMES:
            pipeline = make_pipeline(model_name, seed)
            started = time.perf_counter()
            pipeline.fit(x_fit, y_fit)
            fit_seconds = time.perf_counter() - started
            inference_ms_per_message = measure_inference_ms_per_message(pipeline, x_validation, repeats=5)
            predictions = list(pipeline.predict(x_validation))
            report = classification_report(
                y_validation,
                predictions,
                labels=labels,
                output_dict=True,
                zero_division=0,
            )
            matrix = confusion_matrix(y_validation, predictions, labels=labels)
            if int(matrix.sum()) != len(y_validation):
                raise AssertionError("Fold confusion matrix does not account for all validation rows")
            fold_rows.append({
                "fold": fold_number,
                "model": model_name,
                "accuracy": float(report["accuracy"]),
                "macro_precision": float(report["macro avg"]["precision"]),
                "macro_recall": float(report["macro avg"]["recall"]),
                "macro_f1": float(report["macro avg"]["f1-score"]),
                "weighted_f1": float(report["weighted avg"]["f1-score"]),
                "fit_seconds": fit_seconds,
                "inference_ms_per_message": inference_ms_per_message,
                "per_class": {
                    label: {
                        "precision": float(report[label]["precision"]),
                        "recall": float(report[label]["recall"]),
                        "f1": float(report[label]["f1-score"]),
                        "support": int(report[label]["support"]),
                    }
                    for label in labels
                },
            })

    summary: dict[str, Any] = {}
    summary_metrics = ("accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1",
                       "fit_seconds", "inference_ms_per_message")
    for model_name in MODEL_NAMES:
        model_folds = [row for row in fold_rows if row["model"] == model_name]
        model_summary: dict[str, Any] = {
            metric: _metric_summary([row[metric] for row in model_folds])
            for metric in summary_metrics
        }
        model_summary["per_class"] = {
            label: {
                metric: _metric_summary([row["per_class"][label][metric] for row in model_folds])
                for metric in ("precision", "recall", "f1")
            }
            | {"support_per_fold": [row["per_class"][label]["support"] for row in model_folds]}
            for label in labels
        }
        summary[model_name] = model_summary

    selected_model = max(
        MODEL_NAMES,
        key=lambda name: (
            summary[name]["macro_f1"]["mean"],
            summary[name]["accuracy"]["mean"],
        ),
    )
    return {
        "method": "StratifiedGroupKFold(shuffle=True)",
        "n_splits": n_splits,
        "random_state": seed,
        "training_rows_only": True,
        "labels": labels,
        "folds": fold_rows,
        "summary": summary,
        "selection_rule": "Highest mean validation macro-F1; ties broken by mean accuracy; based only on CV folds.",
        "selected_model_by_cv": selected_model,
        "duplicate_group_audit": duplicate_group_audit,
        "fold_index_audit": fold_indices,
    }


def _write_long_csv(path: Path, cv: dict[str, Any]) -> None:
    fields = ["fold", "model", "metric", "class", "value", "support"]
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for fold in cv["folds"]:
            for metric in ("accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1",
                           "fit_seconds", "inference_ms_per_message"):
                writer.writerow({"fold": fold["fold"], "model": fold["model"], "metric": metric,
                                 "class": "", "value": fold[metric], "support": ""})
            for label, scores in fold["per_class"].items():
                for metric in ("precision", "recall", "f1"):
                    writer.writerow({"fold": fold["fold"], "model": fold["model"], "metric": metric,
                                     "class": label, "value": scores[metric], "support": scores["support"]})


def _write_summary_csv(path: Path, cv: dict[str, Any]) -> None:
    fields = ["model", "metric", "class", "mean", "std_sample", "min", "max", "support_per_fold"]
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for model_name, metrics in cv["summary"].items():
            for metric, values in metrics.items():
                if metric == "per_class":
                    for label, class_metrics in values.items():
                        for class_metric in ("precision", "recall", "f1"):
                            writer.writerow({"model": model_name, "metric": class_metric, "class": label,
                                             **class_metrics[class_metric],
                                             "support_per_fold": json.dumps(class_metrics["support_per_fold"])})
                else:
                    writer.writerow({"model": model_name, "metric": metric, "class": "", **values,
                                     "support_per_fold": ""})


def run_experiment(
    dataset_path: Path = DATASET_PATH,
    results_dir: Path | None = None,
    *,
    split_seed: int = SPLIT_SEED,
    test_size: float = TEST_SIZE,
    n_splits: int = 5,
) -> dict[str, Any]:
    """Cross-validate on the training partition and report selected model on holdout."""
    texts, targets, dataset_hash = load_dataset(Path(dataset_path))
    train_texts, holdout_texts, train_labels, holdout_labels = stratified_split(
        texts, targets, test_size=test_size, seed=split_seed
    )
    cv = run_cross_validation(train_texts, train_labels, n_splits=n_splits, seed=split_seed)

    created_at = datetime.now(timezone.utc)
    experiment_id = f"tourai_cv_{created_at.strftime('%Y%m%dT%H%M%SZ')}_{dataset_hash[:8]}"
    output_dir = Path(results_dir).resolve() if results_dir else RESULTS_ROOT / experiment_id
    output_dir.mkdir(parents=True, exist_ok=False)

    # This evaluation is reporting-only. It is not read by the CV model selector.
    selected_model = cv["selected_model_by_cv"]
    final_pipeline = make_pipeline(selected_model, split_seed).fit(train_texts, train_labels)
    holdout_predictions = list(final_pipeline.predict(holdout_texts))
    holdout_report = classification_report(
        holdout_labels,
        holdout_predictions,
        labels=cv["labels"],
        output_dict=True,
        zero_division=0,
    )
    holdout_matrix = confusion_matrix(holdout_labels, holdout_predictions, labels=cv["labels"])

    cv.pop("fold_index_audit")
    result = {
        "experiment_id": experiment_id,
        "date_utc": created_at.isoformat(),
        "dataset_path": str(Path(dataset_path).resolve()),
        "dataset_sha256": dataset_hash,
        "outer_split": {
            "method": "train_test_split",
            "test_size": test_size,
            "random_state": split_seed,
            "stratified": True,
            "training_rows_for_cv": len(train_texts),
            "fixed_holdout_rows": len(holdout_texts),
            "holdout_used_for_model_selection": False,
        },
        "cross_validation": cv,
        "final_holdout_report_only": {
            "model_selected_using_cv": selected_model,
            "status": "legacy fixed holdout; previously examined and not fresh confirmatory evidence",
            "accuracy": float(holdout_report["accuracy"]),
            "macro_f1": float(holdout_report["macro avg"]["f1-score"]),
            "weighted_f1": float(holdout_report["weighted avg"]["f1-score"]),
            "classification_report": holdout_report,
            "confusion_matrix_labels": cv["labels"],
            "confusion_matrix": holdout_matrix.tolist(),
            "use_note": "Report-only evaluation of the CV-selected pipeline; these metrics did not influence selection.",
        },
        "production_model_changed": False,
    }
    write_json(output_dir / "cross_validation.json", result)
    _write_long_csv(output_dir / "fold_metrics.csv", cv)
    _write_summary_csv(output_dir / "cv_metric_summary.csv", cv)
    write_json(output_dir / "selected_model_holdout_report.json", holdout_report)
    with (output_dir / "selected_model_holdout_confusion_matrix.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["actual \\ predicted", *cv["labels"]])
        for label, row in zip(cv["labels"], holdout_matrix.tolist()):
            writer.writerow([label, *row])

    print(f"Experiment: {experiment_id}")
    print(f"CV scope: {len(train_texts)} training rows; {n_splits} stratified folds; holdout excluded from selection")
    print("CV results (mean +/- sample SD):")
    for model_name, metrics in cv["summary"].items():
        macro = metrics["macro_f1"]
        accuracy = metrics["accuracy"]
        print(f"  {model_name}: macro-F1={macro['mean']:.4f} +/- {macro['std_sample']:.4f}; "
              f"accuracy={accuracy['mean']:.4f} +/- {accuracy['std_sample']:.4f}")
    print(f"Selected by CV only: {selected_model}")
    print(f"Legacy report-only holdout (not fresh): accuracy={holdout_report['accuracy']:.4f}; "
          f"macro-F1={holdout_report['macro avg']['f1-score']:.4f}")
    print(f"Production model changed: no. Results: {output_dir}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET_PATH)
    parser.add_argument("--results-dir", type=Path, default=None)
    parser.add_argument("--split-seed", type=int, default=SPLIT_SEED)
    parser.add_argument("--test-size", type=float, default=TEST_SIZE)
    parser.add_argument("--folds", type=int, default=5)
    args = parser.parse_args()
    run_experiment(args.dataset, args.results_dir, split_seed=args.split_seed,
                   test_size=args.test_size, n_splits=args.folds)


if __name__ == "__main__":
    main()
