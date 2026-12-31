"""Build a human-review queue for the modify_itinerary class.

All model predictions are out-of-fold predictions from the 80% training
partition. The fixed holdout is never read, and this tool never changes labels.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = PROJECT_ROOT / "backend"
BUNDLED_LIB = BACKEND_DIR / "lib"
sys.path.insert(0, str(BACKEND_DIR))
if BUNDLED_LIB.is_dir():
    sys.path.insert(0, str(BUNDLED_LIB))

from sklearn.model_selection import StratifiedKFold, train_test_split  # noqa: E402

from nlp.cross_validate import MODEL_NAMES, run_cross_validation  # noqa: E402
from nlp.evaluate import DATASET_PATH, RESULTS_ROOT, SPLIT_SEED, TEST_SIZE, load_dataset, make_pipeline, write_json  # noqa: E402


TARGET_INTENT = "modify_itinerary"
REVIEW_FIELDS = [
    "dataset_row_id", "training_row_id", "review_reason", "text", "current_label",
    "oof_predicted_label", "oof_decision_score", "runner_up_label", "runner_up_decision_score",
    "review_question", "annotator_decision", "annotator_notes", "review_status",
]


def collect_oof_predictions(
    texts: list[str],
    labels: list[str],
    row_ids: list[int],
    model_name: str,
    *,
    n_splits: int = 5,
    seed: int = SPLIT_SEED,
) -> list[dict[str, Any]]:
    """Return one fold-held-out prediction for every supplied training row."""
    if not (len(texts) == len(labels) == len(row_ids)):
        raise ValueError("texts, labels, and row_ids must have the same length")
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    results: list[dict[str, Any]] = []
    for fold, (fit_idx, validation_idx) in enumerate(splitter.split(texts, labels), start=1):
        model = make_pipeline(model_name, seed)
        model.fit([texts[index] for index in fit_idx], [labels[index] for index in fit_idx])
        validation_texts = [texts[index] for index in validation_idx]
        predicted = list(model.predict(validation_texts))
        raw_scores = model.decision_function(validation_texts)
        classes = list(model.classes_)
        for offset, index in enumerate(validation_idx):
            scores = raw_scores[offset].tolist()
            ranked = sorted(range(len(classes)), key=lambda item: scores[item], reverse=True)
            results.append({
                "dataset_row_id": int(row_ids[index]),
                "training_row_id": int(index),
                "fold": fold,
                "text": texts[index],
                "current_label": labels[index],
                "oof_predicted_label": predicted[offset],
                "oof_decision_score": float(scores[ranked[0]]),
                "runner_up_label": classes[ranked[1]],
                "runner_up_decision_score": float(scores[ranked[1]]),
            })
    if len({row["training_row_id"] for row in results}) != len(texts):
        raise AssertionError("Each training row must receive exactly one out-of-fold prediction")
    return sorted(results, key=lambda row: row["training_row_id"])


def build_review_queue(
    predictions: list[dict[str, Any]],
    *,
    target_intent: str = TARGET_INTENT,
    control_count: int = 8,
    seed: int = SPLIT_SEED,
) -> list[dict[str, Any]]:
    """Keep all model errors touching target plus deterministic TP controls."""
    false_negatives = [row for row in predictions if row["current_label"] == target_intent and row["oof_predicted_label"] != target_intent]
    false_positives = [row for row in predictions if row["current_label"] != target_intent and row["oof_predicted_label"] == target_intent]
    true_positives = [row for row in predictions if row["current_label"] == target_intent and row["oof_predicted_label"] == target_intent]
    controls = random.Random(seed).sample(true_positives, min(control_count, len(true_positives)))

    queue: list[dict[str, Any]] = []
    for reason, cases in (("false_negative_candidate", false_negatives), ("false_positive_candidate", false_positives), ("positive_control", controls)):
        for row in cases:
            queue.append({
                **row,
                "review_reason": reason,
                "review_question": (
                    "Does the request change a detail of an existing/proposed itinerary, or ask to create, "
                    "recommend, or learn about a trip? Resolve from the text and annotation policy."
                ),
                "annotator_decision": "",
                "annotator_notes": "",
                "review_status": "needs_human_review",
            })
    return sorted(queue, key=lambda row: (row["review_reason"], row["dataset_row_id"]))


def run_analysis(
    dataset_path: Path = DATASET_PATH,
    output_dir: Path | None = None,
    *,
    split_seed: int = SPLIT_SEED,
    test_size: float = TEST_SIZE,
    n_splits: int = 5,
    control_count: int = 8,
) -> dict[str, Any]:
    texts, labels, dataset_hash = load_dataset(Path(dataset_path))
    train_texts, _, train_labels, _ = train_test_split(
        texts, labels, test_size=test_size, random_state=split_seed, stratify=labels
    )
    train_row_ids, _ = train_test_split(
        list(range(len(texts))), test_size=test_size, random_state=split_seed, stratify=labels
    )
    if TARGET_INTENT not in train_labels:
        raise ValueError(f"Target class not present: {TARGET_INTENT}")

    cv = run_cross_validation(train_texts, train_labels, n_splits=n_splits, seed=split_seed)
    selected_model = cv["selected_model_by_cv"]
    oof = collect_oof_predictions(
        train_texts, train_labels, train_row_ids, selected_model, n_splits=n_splits, seed=split_seed
    )
    queue = build_review_queue(oof, control_count=control_count, seed=split_seed)

    created_at = datetime.now(timezone.utc)
    analysis_id = f"tourai_modify_review_{created_at.strftime('%Y%m%dT%H%M%SZ')}_{dataset_hash[:8]}"
    destination = Path(output_dir).resolve() if output_dir else RESULTS_ROOT / analysis_id
    destination.mkdir(parents=True, exist_ok=False)

    with (destination / "oof_predictions.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        fields = ["dataset_row_id", "training_row_id", "fold", "text", "current_label",
                  "oof_predicted_label", "oof_decision_score", "runner_up_label", "runner_up_decision_score"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: row[key] for key in fields} for row in oof)
    with (destination / "modify_itinerary_review_queue.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=REVIEW_FIELDS)
        writer.writeheader()
        writer.writerows({key: row.get(key, "") for key in REVIEW_FIELDS} for row in queue)

    errors = [row for row in oof if row["current_label"] != row["oof_predicted_label"]]
    pair_counts = Counter(
        (row["current_label"], row["oof_predicted_label"])
        for row in errors
        if TARGET_INTENT in (row["current_label"], row["oof_predicted_label"])
    )
    with (destination / "modify_itinerary_error_pairs.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["current_label", "oof_predicted_label", "count"])
        writer.writeheader()
        for (actual, predicted), count in sorted(pair_counts.items(), key=lambda item: (-item[1], item[0])):
            writer.writerow({"current_label": actual, "oof_predicted_label": predicted, "count": count})

    target_counts = Counter(row["current_label"] for row in oof if row["current_label"] == TARGET_INTENT)
    target_true_positive = sum(row["current_label"] == TARGET_INTENT and row["oof_predicted_label"] == TARGET_INTENT for row in oof)
    target_false_negative = sum(row["current_label"] == TARGET_INTENT and row["oof_predicted_label"] != TARGET_INTENT for row in oof)
    target_false_positive = sum(row["current_label"] != TARGET_INTENT and row["oof_predicted_label"] == TARGET_INTENT for row in oof)
    report = {
        "analysis_id": analysis_id,
        "dataset_sha256": dataset_hash,
        "data_scope": "Fixed outer training partition only; each row predicted by a fold model that did not fit on it.",
        "selected_model": selected_model,
        "selection_method": "Highest mean 5-fold validation macro-F1; tie broken by mean accuracy.",
        "decision_score_note": "Linear SVM decision scores in the CSV are uncalibrated ranking margins, not probabilities or confidence estimates.",
        "target_intent": TARGET_INTENT,
        "training_rows": len(train_texts),
        "target_support": int(target_counts[TARGET_INTENT]),
        "oof_true_positives": target_true_positive,
        "oof_false_negative_candidates": target_false_negative,
        "oof_false_positive_candidates": target_false_positive,
        "review_queue_rows": len(queue),
        "review_queue_reason_counts": dict(Counter(row["review_reason"] for row in queue)),
        "error_pairs": [
            {"current_label": actual, "oof_predicted_label": predicted, "count": count}
            for (actual, predicted), count in sorted(pair_counts.items(), key=lambda item: (-item[1], item[0]))
        ],
        "label_changes_made": 0,
        "holdout_used": False,
        "review_guidance": [
            "Keep modify_itinerary for a request to change, replace, reorder, extend, shorten, or otherwise revise a detail in an existing or proposed itinerary.",
            "Use plan_trip for creating a trip when no existing plan is being changed.",
            "Use information or recommendation intents for questions that do not request a change to an existing plan.",
            "When prior-plan context is genuinely ambiguous, retain the current label pending adjudication and consider an explicit clarification example; do not infer a relabel from the model prediction.",
        ],
        "dataset_recommendations": [
            "Have an annotator review every false-negative and false-positive candidate against the rubric; record a short rationale and adjudicate disagreements before changing any label.",
            "After adjudication, add balanced minimal pairs that hold destination and trip details constant while contrasting a new plan with an explicit edit to an existing/proposed plan (dates, lodging, transport, activity order, pace, and budget allocation).",
            "Add hard negatives for hotel, transport, and budget questions that mention edit-like verbs but do not request a change to an itinerary, plus hard positives for edits that use varied wording rather than only swap/change.",
            "For follow-ups whose meaning depends on prior turns, preserve the relevant conversation context in the training example or exclude the example from a single-turn classifier; do not invent context during annotation.",
            "Keep the fixed holdout out of this review and any dataset edits; evaluate resulting changes on a new reserved set after adjudication.",
        ],
        "artifacts": ["oof_predictions.csv", "modify_itinerary_review_queue.csv", "modify_itinerary_error_pairs.csv"],
    }
    write_json(destination / "modify_itinerary_error_analysis.json", report)
    print(json.dumps({"analysis_id": analysis_id, "selected_model": selected_model,
                      "target_support": report["target_support"],
                      "false_negative_candidates": target_false_negative,
                      "false_positive_candidates": target_false_positive,
                      "review_queue_rows": len(queue), "error_pairs": report["error_pairs"],
                      "labels_changed": 0, "results": str(destination)}, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET_PATH)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--split-seed", type=int, default=SPLIT_SEED)
    parser.add_argument("--test-size", type=float, default=TEST_SIZE)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--controls", type=int, default=8)
    args = parser.parse_args()
    run_analysis(args.dataset, args.output_dir, split_seed=args.split_seed,
                 test_size=args.test_size, n_splits=args.folds, control_count=args.controls)


if __name__ == "__main__":
    main()
