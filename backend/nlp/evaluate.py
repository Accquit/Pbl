"""Reproducible, leakage-safe TourAI intent-classifier evaluation.

Run from any working directory with the project Python environment:
    python backend/nlp/evaluate.py

The classifier pipeline is fitted only on the training partition. A separate
versioned application artifact is saved from that same training partition;
the held-out test rows are never used for fitting.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import pickle
import platform
import re
import statistics
import sys
import time
import warnings
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from difflib import SequenceMatcher
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = PROJECT_ROOT / "backend"
BUNDLED_LIB = BACKEND_DIR / "lib"
if BUNDLED_LIB.is_dir():
    sys.path.insert(0, str(BUNDLED_LIB))

import joblib
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC


DATASET_PATH = BACKEND_DIR / "dataset" / "combined" / "full_dataset.json"
RESULTS_ROOT = Path(__file__).resolve().parent / "experiment_results"
TEST_SIZE = 0.2
SPLIT_SEED = 42
NEAR_DUPLICATE_THRESHOLD = 0.90


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.casefold()).strip()


def build_duplicate_groups(
    texts: list[str], threshold: float = NEAR_DUPLICATE_THRESHOLD
) -> tuple[list[int], dict[str, Any]]:
    """Group exact and high-overlap texts so related rows stay in one fold.

    A near-duplicate edge requires both token-set Jaccard and SequenceMatcher
    ratios to meet ``threshold``. Connected components make the grouping
    transitive: if A resembles B and B resembles C, all three remain together.
    """
    if not 0 < threshold <= 1:
        raise ValueError("threshold must be in (0, 1]")

    parents = list(range(len(texts)))

    def find(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    def union(left: int, right: int) -> None:
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            parents[max(left_root, right_root)] = min(left_root, right_root)

    first_by_normalized: dict[str, int] = {}
    unique_indices: list[int] = []
    exact_duplicate_rows = 0
    for index, text in enumerate(texts):
        normalized = normalize_text(text)
        previous = first_by_normalized.get(normalized)
        if previous is None:
            first_by_normalized[normalized] = index
            unique_indices.append(index)
        else:
            union(previous, index)
            exact_duplicate_rows += 1

    token_sets = {index: set(normalize_text(texts[index]).split()) for index in unique_indices}
    near_duplicate_pairs = 0
    for left_position, left_index in enumerate(unique_indices):
        left = normalize_text(texts[left_index])
        left_tokens = token_sets[left_index]
        for right_position in range(left_position + 1, len(unique_indices)):
            right_index = unique_indices[right_position]
            right_tokens = token_sets[right_index]
            union_tokens = left_tokens | right_tokens
            if not union_tokens:
                continue
            token_jaccard = len(left_tokens & right_tokens) / len(union_tokens)
            if token_jaccard < threshold:
                continue
            right = normalize_text(texts[right_index])
            if SequenceMatcher(None, left, right).ratio() >= threshold:
                union(left_index, right_index)
                near_duplicate_pairs += 1

    root_to_group: dict[int, int] = {}
    group_ids: list[int] = []
    group_sizes: Counter[int] = Counter()
    for index in range(len(texts)):
        root = find(index)
        group_id = root_to_group.setdefault(root, len(root_to_group))
        group_ids.append(group_id)
        group_sizes[group_id] += 1

    return group_ids, {
        "row_count": len(texts),
        "group_count": len(group_sizes),
        "exact_duplicate_extra_rows": exact_duplicate_rows,
        "near_duplicate_pair_count": near_duplicate_pairs,
        "largest_group_size": max(group_sizes.values(), default=0),
        "near_duplicate_threshold": threshold,
        "normalization": "casefold and collapse whitespace",
        "near_duplicate_rule": "token-set Jaccard >= threshold AND SequenceMatcher ratio >= threshold",
        "grouping_rule": "connected components over exact and near-duplicate edges",
    }


def load_dataset(path: Path) -> tuple[list[str], list[str], str]:
    raw_bytes = path.read_bytes()
    data = json.loads(raw_bytes.decode("utf-8"))
    if not isinstance(data, list) or not data:
        raise ValueError(f"Dataset must be a non-empty JSON list: {path}")

    texts: list[str] = []
    labels: list[str] = []
    for index, row in enumerate(data):
        if not isinstance(row, dict):
            raise ValueError(f"Dataset row {index} must be an object")
        text = row.get("text")
        intent = row.get("intent")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"Dataset row {index} has missing or blank text")
        if not isinstance(intent, str) or not intent.strip():
            raise ValueError(f"Dataset row {index} has a missing or blank intent")
        texts.append(text.strip())
        labels.append(intent.strip())

    if len(set(labels)) < 2:
        raise ValueError("Dataset must contain at least two intent classes")
    return texts, labels, hashlib.sha256(raw_bytes).hexdigest()


def audit_dataset(texts: list[str], labels: list[str]) -> dict[str, Any]:
    normalized_rows: dict[str, list[int]] = defaultdict(list)
    for index, text in enumerate(texts):
        normalized_rows[normalize_text(text)].append(index)

    duplicate_groups = [indices for indices in normalized_rows.values() if len(indices) > 1]
    conflicts = []
    for normalized, indices in normalized_rows.items():
        intents = sorted({labels[index] for index in indices})
        if len(intents) > 1:
            conflicts.append({"normalized_text": normalized, "intents": intents, "rows": indices})

    unique_texts = list(normalized_rows)
    token_sets = [set(text.split()) for text in unique_texts]
    near_duplicates: list[dict[str, Any]] = []
    # This corpus is intentionally small (1,500 rows). A deterministic pairwise
    # scan avoids fitting an extra vectorizer on held-out text for this audit.
    for left_index, left in enumerate(unique_texts):
        left_tokens = token_sets[left_index]
        for right_index in range(left_index + 1, len(unique_texts)):
            right = unique_texts[right_index]
            right_tokens = token_sets[right_index]
            union = left_tokens | right_tokens
            if not union:
                continue
            token_score = len(left_tokens & right_tokens) / len(union)
            if token_score < NEAR_DUPLICATE_THRESHOLD:
                continue
            text_score = SequenceMatcher(None, left, right).ratio()
            if text_score >= NEAR_DUPLICATE_THRESHOLD:
                near_duplicates.append({
                    "text_a": left,
                    "intent_a": sorted({labels[i] for i in normalized_rows[left]}),
                    "text_b": right,
                    "intent_b": sorted({labels[i] for i in normalized_rows[right]}),
                    "token_jaccard": round(token_score, 4),
                    "sequence_ratio": round(text_score, 4),
                })

    class_counts = Counter(labels)
    smallest_class = min(class_counts.values())
    largest_class = max(class_counts.values())
    return {
        "row_count": len(texts),
        "class_count": len(class_counts),
        "class_counts": dict(sorted(class_counts.items())),
        "minimum_class_count": smallest_class,
        "maximum_class_count": largest_class,
        "max_to_min_class_ratio": round(largest_class / smallest_class, 4),
        "blank_text_count": sum(not text.strip() for text in texts),
        "normalized_duplicate_rows": sum(len(indices) - 1 for indices in duplicate_groups),
        "normalized_duplicate_groups": len(duplicate_groups),
        "cross_label_duplicate_groups": len(conflicts),
        "cross_label_duplicate_examples": conflicts[:25],
        "near_duplicate_threshold": NEAR_DUPLICATE_THRESHOLD,
        "near_duplicate_pair_count": len(near_duplicates),
        "near_duplicate_examples": near_duplicates[:50],
        "near_duplicate_method": (
            "Pairwise normalized-token Jaccard and SequenceMatcher ratios; "
            "both must be >= 0.90. This is a review aid, not an annotation decision."
        ),
    }


def audit_split_integrity(
    train_texts: list[str],
    train_labels: list[str],
    test_texts: list[str],
    test_labels: list[str],
) -> dict[str, Any]:
    train_by_text: dict[str, set[str]] = defaultdict(set)
    test_by_text: dict[str, set[str]] = defaultdict(set)
    for text, label in zip(train_texts, train_labels):
        train_by_text[normalize_text(text)].add(label)
    for text, label in zip(test_texts, test_labels):
        test_by_text[normalize_text(text)].add(label)
    shared = sorted(set(train_by_text) & set(test_by_text))
    return {
        "same_normalized_text_in_train_and_test_groups": len(shared),
        "cross_label_text_groups": sum(train_by_text[text] != test_by_text[text] for text in shared),
        "examples": [
            {
                "normalized_text": text,
                "train_intents": sorted(train_by_text[text]),
                "test_intents": sorted(test_by_text[text]),
            }
            for text in shared[:25]
        ],
    }


def audit_saved_split(dataset_path: Path) -> dict[str, Any]:
    split_dir = dataset_path.parent
    train_path = split_dir / "train.json"
    test_path = split_dir / "test.json"
    if not train_path.is_file() or not test_path.is_file():
        return {"available": False}

    full_rows = json.loads(dataset_path.read_text(encoding="utf-8"))
    train_rows = json.loads(train_path.read_text(encoding="utf-8"))
    test_rows = json.loads(test_path.read_text(encoding="utf-8"))
    key = lambda row: (normalize_text(row["text"]), row["intent"])
    full_counter = Counter(key(row) for row in full_rows)
    saved_counter = Counter(key(row) for row in train_rows) + Counter(key(row) for row in test_rows)
    overlap = set(normalize_text(row["text"]) for row in train_rows) & set(
        normalize_text(row["text"]) for row in test_rows
    )
    return {
        "available": True,
        "train_rows": len(train_rows),
        "test_rows": len(test_rows),
        "is_complete_partition_of_full_dataset": saved_counter == full_counter,
        "same_normalized_text_groups_crossing_partitions": len(overlap),
        "train_class_counts": dict(sorted(Counter(row["intent"] for row in train_rows).items())),
        "test_class_counts": dict(sorted(Counter(row["intent"] for row in test_rows).items())),
        "generation_note": "The checked-in split_dataset.py uses random.shuffle without a fixed seed; this snapshot is not the split used for this evaluation.",
    }


def make_pipeline(model_name: str, seed: int = SPLIT_SEED) -> Pipeline:
    if model_name == "Logistic Regression":
        classifier = LogisticRegression(random_state=seed, max_iter=1000)
    elif model_name == "Linear SVM":
        classifier = LinearSVC(random_state=seed)
    elif model_name == "Multinomial Naive Bayes":
        classifier = MultinomialNB(alpha=1.0)
    else:
        raise ValueError(f"Unknown model: {model_name}")

    return Pipeline([
        ("tfidf", TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2),
        )),
        ("classifier", classifier),
    ])


def stratified_split(texts: list[str], labels: list[str], test_size: float = TEST_SIZE, seed: int = SPLIT_SEED):
    """Return the single deterministic stratified split used by this experiment."""
    return train_test_split(
        texts,
        labels,
        test_size=test_size,
        random_state=seed,
        stratify=labels,
    )


def evaluate_predictions(y_true: list[str], y_pred: list[str], labels: list[str]):
    """Compute metrics and enforce agreement between accuracy and the matrix."""
    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    accuracy = float(accuracy_score(y_true, y_pred))
    matrix_accuracy = int(matrix.trace()) / int(matrix.sum())
    if abs(accuracy - matrix_accuracy) > 1e-12:
        raise AssertionError("Classification accuracy does not match the confusion-matrix diagonal")
    return accuracy, report, matrix


def write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_confusion_matrix_csv(path: Path, labels: list[str], matrix: Any) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["actual \\ predicted", *labels])
        for label, row in zip(labels, matrix.tolist()):
            writer.writerow([label, *row])


def write_confusion_matrix_svg(path: Path, labels: list[str], matrix: Any, title: str) -> None:
    cell = 48
    left = 205
    top = 115
    bottom = 55
    width = left + cell * len(labels) + 25
    height = top + cell * len(labels) + bottom
    maximum = max(1, int(matrix.max()))
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{width / 2:.1f}" y="30" text-anchor="middle" font-family="Arial,sans-serif" font-size="20" font-weight="700">{html.escape(title)}</text>',
        f'<text x="{left + cell * len(labels) / 2:.1f}" y="{height - 12}" text-anchor="middle" font-family="Arial,sans-serif" font-size="13">Predicted intent</text>',
        f'<text transform="translate(18 {top + cell * len(labels) / 2:.1f}) rotate(-90)" text-anchor="middle" font-family="Arial,sans-serif" font-size="13">Actual intent</text>',
    ]
    for column, label in enumerate(labels):
        x = left + column * cell + cell / 2
        parts.append(f'<text transform="translate({x:.1f} {top - 8}) rotate(-55)" text-anchor="start" font-family="Arial,sans-serif" font-size="10">{html.escape(label)}</text>')
    for row, label in enumerate(labels):
        y = top + row * cell + cell / 2 + 4
        parts.append(f'<text x="{left - 8}" y="{y:.1f}" text-anchor="end" font-family="Arial,sans-serif" font-size="10">{html.escape(label)}</text>')
        for column, value in enumerate(matrix[row]):
            intensity = int(value) / maximum
            red = 255 - round(48 * intensity)
            green = 255 - round(130 * intensity)
            blue = 255 - round(180 * intensity)
            fill = f"#{red:02x}{green:02x}{blue:02x}"
            x = left + column * cell
            y0 = top + row * cell
            parts.append(f'<rect x="{x}" y="{y0}" width="{cell}" height="{cell}" fill="{fill}" stroke="#d1d5db"/>')
            parts.append(f'<text x="{x + cell / 2}" y="{y0 + cell / 2 + 4}" text-anchor="middle" font-family="Arial,sans-serif" font-size="12">{int(value)}</text>')
    parts.append("</svg>")
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def measure_inference_ms_per_message(model: Pipeline, texts: list[str], repeats: int = 10) -> float:
    batch_times: list[float] = []
    for _ in range(repeats):
        started = time.perf_counter()
        model.predict(texts)
        batch_times.append((time.perf_counter() - started) * 1000 / len(texts))
    return round(statistics.median(batch_times), 6)


def compare_existing_artifact(path: Path, trained_pipeline: Pipeline, test_texts: list[str], test_labels: list[str], labels: list[str]) -> dict[str, Any]:
    if not path.is_file():
        return {"available": False, "path": str(path), "reason": "artifact_not_found"}

    captured_warnings: list[str] = []
    try:
        with warnings.catch_warnings(record=True) as emitted:
            warnings.simplefilter("always")
            existing = joblib.load(path)
        captured_warnings = [str(item.message) for item in emitted]
        if not isinstance(existing, Pipeline) or "tfidf" not in existing.named_steps:
            return {"available": True, "compatible_pipeline": False, "warnings": captured_warnings}

        old_vectorizer = existing.named_steps["tfidf"]
        new_vectorizer = trained_pipeline.named_steps["tfidf"]
        old_classifier = existing.named_steps.get("clf", existing.named_steps.get("classifier"))
        new_classifier = trained_pipeline.named_steps["classifier"]
        old_predictions = existing.predict(test_texts)
        new_predictions = trained_pipeline.predict(test_texts)
        old_matrix = confusion_matrix(test_labels, old_predictions, labels=labels)
        return {
            "available": True,
            "compatible_pipeline": True,
            "path": str(path),
            "stored_step_names": list(existing.named_steps),
            "tfidf_parameters_match": all(
                old_vectorizer.get_params().get(key) == new_vectorizer.get_params().get(key)
                for key in ("lowercase", "stop_words", "ngram_range")
            ),
            "vocabulary_matches": old_vectorizer.vocabulary_ == new_vectorizer.vocabulary_,
            "classes_match": list(existing.classes_) == list(trained_pipeline.classes_),
            "coefficients_match_exactly": (
                hasattr(old_classifier, "coef_")
                and hasattr(new_classifier, "coef_")
                and bool((old_classifier.coef_ == new_classifier.coef_).all())
            ),
            "predictions_match_exactly": bool((old_predictions == new_predictions).all()),
            "accuracy": float(accuracy_score(test_labels, old_predictions)),
            "correct_predictions": int(old_matrix.trace()),
            "test_rows": len(test_labels),
            "warnings": captured_warnings,
        }
    except Exception as error:  # Keep the audit report useful if an older artifact cannot load.
        return {
            "available": True,
            "compatible_pipeline": False,
            "path": str(path),
            "load_error_type": type(error).__name__,
            "warnings": captured_warnings,
        }


def run_experiment(
    dataset_path: Path = DATASET_PATH,
    results_dir: Path | None = None,
    split_seed: int = SPLIT_SEED,
    test_size: float = TEST_SIZE,
    save_model: bool = True,
    compare_existing: bool = False,
) -> dict[str, Any]:
    dataset_path = Path(dataset_path).resolve()
    texts, targets, dataset_hash = load_dataset(dataset_path)
    audit = audit_dataset(texts, targets)
    labels = sorted(set(targets))
    train_texts, test_texts, train_labels, test_labels = stratified_split(
        texts,
        targets,
        test_size=test_size,
        seed=split_seed,
    )

    created_at = datetime.now(timezone.utc)
    experiment_id = f"tourai_{created_at.strftime('%Y%m%dT%H%M%SZ')}_{dataset_hash[:8]}"
    if results_dir is None:
        results_dir = RESULTS_ROOT / experiment_id
    else:
        results_dir = Path(results_dir).resolve()
    results_dir.mkdir(parents=True, exist_ok=False)

    audit["stratified_split_integrity"] = audit_split_integrity(
        train_texts, train_labels, test_texts, test_labels
    )
    audit["saved_split_snapshot"] = audit_saved_split(dataset_path)
    write_json(results_dir / "dataset_audit.json", audit)
    all_metrics: list[dict[str, Any]] = []
    trained_models: dict[str, Pipeline] = {}
    predictions_by_model: dict[str, list[str]] = {}

    for model_name in ("Logistic Regression", "Linear SVM", "Multinomial Naive Bayes"):
        model = make_pipeline(model_name, split_seed)
        fit_started = time.perf_counter()
        model.fit(train_texts, train_labels)
        training_seconds = time.perf_counter() - fit_started
        predictions = model.predict(test_texts)
        accuracy, report, matrix = evaluate_predictions(test_labels, list(predictions), labels)
        model_slug = re.sub(r"[^a-z0-9]+", "_", model_name.casefold()).strip("_")
        misclassified = [
            {"model": model_name, "text": text, "true_intent": actual, "predicted_intent": predicted}
            for text, actual, predicted in zip(test_texts, test_labels, predictions)
            if actual != predicted
        ]

        with (results_dir / f"{model_slug}_misclassifications.csv").open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["text", "true_intent", "predicted_intent"])
            writer.writeheader()
            writer.writerows({key: row[key] for key in ("text", "true_intent", "predicted_intent")} for row in misclassified)

        write_json(results_dir / f"{model_slug}_classification_report.json", report)
        write_confusion_matrix_csv(results_dir / f"{model_slug}_confusion_matrix.csv", labels, matrix)
        write_confusion_matrix_svg(results_dir / f"{model_slug}_confusion_matrix.svg", labels, matrix, f"{model_name} — confusion matrix")

        metrics = {
            "model": model_name,
            "accuracy": accuracy,
            "macro_precision": float(report["macro avg"]["precision"]),
            "macro_recall": float(report["macro avg"]["recall"]),
            "macro_f1": float(report["macro avg"]["f1-score"]),
            "weighted_f1": float(report["weighted avg"]["f1-score"]),
            "training_seconds": round(training_seconds, 6),
            "median_inference_ms_per_message": measure_inference_ms_per_message(model, test_texts),
            "serialized_pickle_bytes": len(pickle.dumps(model, protocol=pickle.HIGHEST_PROTOCOL)),
            "correct_predictions": int(matrix.trace()),
            "test_rows": len(test_labels),
            "misclassified_rows": len(misclassified),
            "per_class_f1": {label: float(report[label]["f1-score"]) for label in labels},
            "classification_report_file": f"{model_slug}_classification_report.json",
            "confusion_matrix_csv": f"{model_slug}_confusion_matrix.csv",
            "confusion_matrix_svg": f"{model_slug}_confusion_matrix.svg",
            "misclassifications_csv": f"{model_slug}_misclassifications.csv",
        }
        all_metrics.append(metrics)
        trained_models[model_name] = model
        predictions_by_model[model_name] = list(predictions)

    with (results_dir / "model_comparison.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        fields = ["model", "accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1", "training_seconds", "median_inference_ms_per_message", "serialized_pickle_bytes", "correct_predictions", "test_rows", "misclassified_rows"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: row[key] for key in fields} for row in all_metrics)

    production_model_path = None
    if save_model:
        production_model_path = BACKEND_DIR / "models" / f"intent_model_reproducible_{experiment_id}.joblib"
        production_model_path.parent.mkdir(parents=True, exist_ok=True)
        if production_model_path.exists():
            raise FileExistsError(f"Refusing to overwrite existing model: {production_model_path}")
        joblib.dump(trained_models["Logistic Regression"], production_model_path, compress=3)

    artifact_comparison = None
    if compare_existing:
        artifact_comparison = compare_existing_artifact(
            BACKEND_DIR / "models" / "intent_model.joblib",
            trained_models["Logistic Regression"],
            test_texts,
            test_labels,
            labels,
        )
        write_json(results_dir / "existing_artifact_comparison.json", artifact_comparison)

    best_model = max(all_metrics, key=lambda row: (row["macro_f1"], row["accuracy"]))
    logistic = all_metrics[0]
    logistic_report = json.loads((results_dir / logistic["classification_report_file"]).read_text(encoding="utf-8"))
    diagonal_correct = logistic["correct_predictions"]
    experiment = {
        "experiment_id": experiment_id,
        "date_utc": created_at.isoformat(),
        "dataset_path": str(dataset_path),
        "dataset_sha256": dataset_hash,
        "dataset_version": dataset_hash[:12],
        "dataset_audit_file": "dataset_audit.json",
        "split": {
            "method": "sklearn.model_selection.train_test_split",
            "test_size": test_size,
            "random_state": split_seed,
            "stratify": True,
            "train_rows": len(train_texts),
            "test_rows": len(test_texts),
            "class_order": labels,
            "saved_train_test_json_files_used": False,
        },
        "baseline_model": {
            "name": "Logistic Regression",
            "tfidf": {"lowercase": True, "stop_words": "english", "ngram_range": [1, 2]},
            "classifier": {"random_state": split_seed, "max_iter": 1000},
            "accuracy_from_confusion_matrix": diagonal_correct / logistic["test_rows"],
            "correct_from_confusion_matrix_diagonal": diagonal_correct,
            "confusion_matrix_total": logistic["test_rows"],
            "macro_precision": logistic["macro_precision"],
            "macro_recall": logistic["macro_recall"],
            "macro_f1": logistic["macro_f1"],
            "weighted_f1": logistic["weighted_f1"],
            "classification_report": logistic_report,
        },
        "model_comparisons": all_metrics,
        "best_by_macro_f1_then_accuracy": best_model["model"],
        "production_model": {
            "path": str(production_model_path) if production_model_path else None,
            "fit_scope": "train_partition_only",
            "fit_rows": len(train_texts),
            "held_out_rows_used_for_fit": 0,
        },
        "existing_artifact_comparison": artifact_comparison,
        "runtime": {
            "python": sys.version.split()[0],
            "scikit_learn": sklearn.__version__,
            "joblib": joblib.__version__,
            "platform": platform.platform(),
            "timing_procedure": (
                "Training time covers Pipeline.fit on the 80% train partition. Inference is "
                "Pipeline.predict over the full held-out partition, repeated 10 times; report "
                "is the median elapsed milliseconds divided by held-out message count."
            ),
            "model_size_procedure": "Python pickle protocol 5 byte count of the fitted evaluation pipeline.",
        },
        "observed_errors": {
            "logistic_regression_misclassified_rows": logistic["misclassified_rows"],
            "logistic_regression_misclassifications_file": logistic["misclassifications_csv"],
        },
        "interpretation": (
            f"The reproducible Logistic Regression baseline made {diagonal_correct} correct "
            f"predictions out of {logistic['test_rows']} held-out rows."
        ),
        "next_action": "Review the saved error pairs and annotation boundaries before making any dataset changes.",
    }
    write_json(results_dir / "experiment.json", experiment)
    with (results_dir / "experiment_log.jsonl").open("w", encoding="utf-8") as handle:
        handle.write(json.dumps(experiment, ensure_ascii=False) + "\n")

    print(f"Experiment: {experiment_id}")
    print(f"Dataset: {len(texts)} rows, {len(labels)} classes, SHA-256 {dataset_hash}")
    print(f"Split: {len(train_texts)} train / {len(test_texts)} test, stratified, seed {split_seed}")
    print("\nModel comparison:")
    for row in all_metrics:
        print(
            f"  {row['model']}: accuracy={row['accuracy']:.4f}, "
            f"macro-F1={row['macro_f1']:.4f}, weighted-F1={row['weighted_f1']:.4f}, "
            f"fit={row['training_seconds']:.4f}s, "
            f"predict={row['median_inference_ms_per_message']:.6f}ms/message"
        )
    print(f"\nLogistic Regression confusion-matrix accuracy: {diagonal_correct}/{logistic['test_rows']} = {diagonal_correct / logistic['test_rows']:.2%}")
    print(f"Results: {results_dir}")
    if production_model_path:
        print(f"Train-only application model: {production_model_path}")
    return experiment


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET_PATH)
    parser.add_argument("--results-dir", type=Path, default=None)
    parser.add_argument("--split-seed", type=int, default=SPLIT_SEED)
    parser.add_argument("--test-size", type=float, default=TEST_SIZE)
    parser.add_argument("--no-save-model", action="store_true", help="Evaluate models without writing an application artifact")
    parser.add_argument("--compare-existing-model", action="store_true", help="Load and compare backend/models/intent_model.joblib")
    args = parser.parse_args()
    run_experiment(
        dataset_path=args.dataset,
        results_dir=args.results_dir,
        split_seed=args.split_seed,
        test_size=args.test_size,
        save_model=not args.no_save_model,
        compare_existing=args.compare_existing_model,
    )


if __name__ == "__main__":
    main()
