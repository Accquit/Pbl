import sys
import unittest
from pathlib import Path


BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))
sys.path.insert(0, str(BACKEND_DIR / "lib"))

from nlp.evaluate import (  # noqa: E402
    audit_dataset,
    audit_split_integrity,
    build_duplicate_groups,
    evaluate_predictions,
    make_pipeline,
    stratified_split,
)
from nlp.cross_validate import grouped_fold_splits, run_cross_validation  # noqa: E402
from nlp.analyze_modify_itinerary import build_review_queue  # noqa: E402
from nlp.experimental_lstm import NumpyLSTMClassifier, build_vocabulary, encode_texts  # noqa: E402
from nlp.evaluate_entities import field_metrics  # noqa: E402


class EvaluationWorkflowTests(unittest.TestCase):
    def test_experimental_numpy_lstm_trains_deterministically_without_production_wiring(self):
        texts = ["hotel room booking", "hotel stay room", "restaurant dinner food", "restaurant food dinner"] * 4
        targets = [0, 0, 1, 1] * 4
        vocabulary = build_vocabulary(texts)
        encoded = encode_texts(texts, vocabulary, max_length=8)

        model_a = NumpyLSTMClassifier(len(vocabulary), 2, embedding_dim=6, hidden_size=7, seed=9)
        model_b = NumpyLSTMClassifier(len(vocabulary), 2, embedding_dim=6, hidden_size=7, seed=9)
        losses_a = model_a.fit(encoded, __import__("numpy").asarray(targets), epochs=2, batch_size=4, seed=11)
        losses_b = model_b.fit(encoded, __import__("numpy").asarray(targets), epochs=2, batch_size=4, seed=11)

        self.assertEqual(losses_a, losses_b)
        self.assertEqual(model_a.predict(encoded).tolist(), model_b.predict(encoded).tolist())
        self.assertEqual(model_a.predict(encoded).shape, (len(texts),))
        self.assertTrue(all(value >= 0 for value in losses_a))

    def test_modify_itinerary_queue_contains_only_boundary_errors_and_controls(self):
        rows = [
            {"dataset_row_id": 1, "current_label": "modify_itinerary", "oof_predicted_label": "plan_trip", "text": "Change dates"},
            {"dataset_row_id": 2, "current_label": "plan_trip", "oof_predicted_label": "modify_itinerary", "text": "Plan a new trip"},
            {"dataset_row_id": 3, "current_label": "modify_itinerary", "oof_predicted_label": "modify_itinerary", "text": "Move the museum visit"},
            {"dataset_row_id": 4, "current_label": "hotel_query", "oof_predicted_label": "hotel_query", "text": "Find a hotel"},
        ]

        queue = build_review_queue(rows, control_count=1, seed=42)

        self.assertEqual({row["dataset_row_id"] for row in queue}, {1, 2, 3})
        self.assertEqual({row["review_status"] for row in queue}, {"needs_human_review"})
        self.assertEqual({row["annotator_decision"] for row in queue}, {""})
        self.assertEqual({row["review_reason"] for row in queue}, {
            "false_negative_candidate", "false_positive_candidate", "positive_control"
        })

    def test_cross_validation_is_stratified_reproducible_and_reports_each_class(self):
        classes = ("hotel_query", "restaurant_query", "weather_query")
        labels = [label for label in classes for _ in range(6)]
        texts = [
            f"{label.replace('_', ' ')} request marker{index}"
            for label in classes
            for index in range(6)
        ]

        first = run_cross_validation(texts, labels, n_splits=3, seed=42)
        second = run_cross_validation(texts, labels, n_splits=3, seed=42)

        self.assertEqual(first["selected_model_by_cv"], second["selected_model_by_cv"])
        self.assertEqual(
            [[row["accuracy"], row["macro_f1"]] for row in first["folds"]],
            [[row["accuracy"], row["macro_f1"]] for row in second["folds"]],
        )
        for model_name, model_summary in first["summary"].items():
            self.assertIn("std_sample", model_summary["macro_f1"])
            self.assertEqual(set(model_summary["per_class"]), set(classes))
            self.assertIn("precision", model_summary["per_class"]["hotel_query"])

        validation_indices = [index for fold in first["fold_index_audit"] for index in fold["validation"]]
        self.assertEqual(sorted(validation_indices), list(range(len(texts))))
        self.assertEqual(len(validation_indices), len(set(validation_indices)))

    def test_duplicate_and_near_duplicate_examples_stay_in_one_cv_fold(self):
        texts = []
        labels = []
        for label in ("hotel_query", "restaurant_query", "weather_query"):
            for group_number in range(6):
                tokens = [f"{label}_{group_number}_token_{index}" for index in range(20)]
                base = " ".join(tokens)
                texts.append(base)
                labels.append(label)
                if group_number == 0:
                    near_tokens = tokens.copy()
                    near_tokens[-1] = f"{label}_{group_number}_different"
                    texts.append(" ".join(near_tokens))
                    labels.append(label)
                elif group_number == 1:
                    texts.append("  " + base.upper() + "  ")
                    labels.append(label)

        group_ids, group_audit = build_duplicate_groups(texts)
        self.assertEqual(group_audit["near_duplicate_pair_count"], 3)
        self.assertEqual(group_audit["exact_duplicate_extra_rows"], 3)
        self.assertEqual(group_ids[0], group_ids[1])

        splits, audit = grouped_fold_splits(texts, labels, n_splits=3, seed=42)
        self.assertTrue(audit["no_duplicate_groups_cross_fold"])
        self.assertTrue(audit["each_row_validated_once"])
        for fit_indices, validation_indices in splits:
            fit_groups = {group_ids[index] for index in fit_indices}
            validation_groups = {group_ids[index] for index in validation_indices}
            self.assertTrue(fit_groups.isdisjoint(validation_groups))

    def test_stratified_split_is_reproducible_and_preserves_classes(self):
        labels = [intent for intent in ("hotel_query", "restaurant_query", "weather_query") for _ in range(5)]
        texts = [f"sample {intent} {index}" for intent in ("hotel", "restaurant", "weather") for index in range(5)]

        first = stratified_split(texts, labels, test_size=0.2, seed=42)
        second = stratified_split(texts, labels, test_size=0.2, seed=42)

        self.assertEqual(first, second)
        test_labels = first[3]
        self.assertEqual({label: test_labels.count(label) for label in set(labels)}, {
            "hotel_query": 1,
            "restaurant_query": 1,
            "weather_query": 1,
        })

    def test_pipeline_vectorizer_learns_only_from_fit_rows(self):
        labels = ["hotel_query"] * 5 + ["restaurant_query"] * 5
        texts = [f"hotel room marker{index}" for index in range(5)] + [
            f"restaurant food marker{index + 5}" for index in range(5)
        ]
        train_texts, test_texts, train_labels, _ = stratified_split(texts, labels, seed=42)
        model = make_pipeline("Logistic Regression").fit(train_texts, train_labels)
        train_markers = {word for text in train_texts for word in text.split() if word.startswith("marker")}
        test_only_markers = {word for text in test_texts for word in text.split() if word.startswith("marker")} - train_markers

        self.assertTrue(test_only_markers)
        self.assertTrue(test_only_markers.isdisjoint(model.named_steps["tfidf"].vocabulary_))

    def test_accuracy_matches_confusion_matrix_diagonal(self):
        accuracy, report, matrix = evaluate_predictions(
            ["hotel_query", "hotel_query", "restaurant_query"],
            ["hotel_query", "restaurant_query", "restaurant_query"],
            ["hotel_query", "restaurant_query"],
        )

        self.assertAlmostEqual(accuracy, 2 / 3)
        self.assertEqual(int(matrix.trace()), 2)
        self.assertEqual(int(matrix.sum()), 3)
        self.assertAlmostEqual(report["hotel_query"]["f1-score"], 2 / 3)
        self.assertAlmostEqual(report["restaurant_query"]["f1-score"], 2 / 3)
        self.assertAlmostEqual(report["macro avg"]["f1-score"], 2 / 3)

    def test_audit_counts_duplicate_and_conflicting_labels(self):
        duplicate_audit = audit_dataset(["Plan a trip", " plan a  trip "], ["plan_trip", "plan_trip"])
        conflict_audit = audit_dataset(["Plan a trip", "plan a trip"], ["plan_trip", "modify_itinerary"])

        self.assertEqual(duplicate_audit["normalized_duplicate_rows"], 1)
        self.assertEqual(duplicate_audit["cross_label_duplicate_groups"], 0)
        self.assertEqual(conflict_audit["cross_label_duplicate_groups"], 1)

    def test_split_audit_detects_duplicate_text_leakage(self):
        audit = audit_split_integrity(
            ["Plan a trip to Paris"],
            ["plan_trip"],
            [" plan a trip to paris "],
            ["plan_trip"],
        )

        self.assertEqual(audit["same_normalized_text_in_train_and_test_groups"], 1)
        self.assertEqual(audit["cross_label_text_groups"], 0)

    def test_entity_field_metrics_handle_correct_missing_and_incorrect_values(self):
        metrics = field_metrics(["Paris", None, "Jaipur"], ["Paris", None, "Delhi"])

        self.assertEqual(metrics["true_positive"], 1)
        self.assertEqual(metrics["false_positive"], 1)
        self.assertEqual(metrics["false_negative"], 1)
        self.assertAlmostEqual(metrics["precision"], 0.5)
        self.assertAlmostEqual(metrics["recall"], 0.5)
        self.assertAlmostEqual(metrics["f1"], 0.5)


if __name__ == "__main__":
    unittest.main()
