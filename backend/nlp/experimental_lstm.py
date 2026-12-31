"""Experimental NumPy LSTM benchmark; never used by the production classifier.
This compact implementation keeps the experiment runnable with the repository's
existing NumPy dependency. It is intended for offline comparison, not serving.
The fixed holdout is not loaded; five-fold scoring uses the training partition.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
import sys
import time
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

import numpy as np  # noqa: E402
from sklearn.metrics import classification_report  # noqa: E402

from nlp.cross_validate import MODEL_NAMES, grouped_fold_splits, run_cross_validation  # noqa: E402
from nlp.evaluate import DATASET_PATH, RESULTS_ROOT, SPLIT_SEED, TEST_SIZE, load_dataset, stratified_split, write_json  # noqa: E402


TOKEN_PATTERN = re.compile(r"[\w']+", re.UNICODE)


def tokenize(text: str) -> list[str]:
    return TOKEN_PATTERN.findall(text.casefold())


def build_vocabulary(training_texts: list[str], max_tokens: int = 8000) -> dict[str, int]:
    counts = Counter(token for text in training_texts for token in tokenize(text))
    ordered = sorted(counts, key=lambda token: (-counts[token], token))[:max_tokens]
    return {token: index + 1 for index, token in enumerate(ordered)}


def encode_texts(texts: list[str], vocabulary: dict[str, int], max_length: int = 40) -> np.ndarray:
    encoded = np.zeros((len(texts), max_length), dtype=np.int32)
    for row_index, text in enumerate(texts):
        sequence = [vocabulary[token] for token in tokenize(text) if token in vocabulary][:max_length]
        if sequence:
            encoded[row_index, :len(sequence)] = sequence
    return encoded


class NumpyLSTMClassifier:
    """Single-layer unidirectional LSTM trained with mini-batch Adam/BPTT."""

    def __init__(
        self,
        vocab_size: int,
        class_count: int,
        *,
        embedding_dim: int = 24,
        hidden_size: int = 32,
        seed: int = 42,
    ) -> None:
        rng = np.random.default_rng(seed)
        self.hidden_size = hidden_size
        self.class_count = class_count
        self.parameters: dict[str, np.ndarray] = {
            "embedding": rng.uniform(-0.05, 0.05, (vocab_size + 1, embedding_dim)).astype(np.float64),
            "lstm_w": rng.normal(0.0, 1.0 / np.sqrt(embedding_dim + hidden_size),
                                 (embedding_dim + hidden_size, hidden_size * 4)),
            "lstm_b": np.zeros(hidden_size * 4, dtype=np.float64),
            "classifier_w": rng.normal(0.0, 1.0 / np.sqrt(hidden_size), (hidden_size, class_count)),
            "classifier_b": np.zeros(class_count, dtype=np.float64),
        }
        self.parameters["lstm_b"][hidden_size:2 * hidden_size] = 1.0
        self.parameters["embedding"][0] = 0.0
        self._first_moment = {key: np.zeros_like(value) for key, value in self.parameters.items()}
        self._second_moment = {key: np.zeros_like(value) for key, value in self.parameters.items()}
        self._optimizer_step = 0

    @staticmethod
    def _sigmoid(values: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(values, -30.0, 30.0)))

    def _forward(self, token_ids: np.ndarray) -> tuple[np.ndarray, list[tuple[Any, ...]], np.ndarray]:
        p = self.parameters
        batch_size = token_ids.shape[0]
        active_steps = np.flatnonzero(np.any(token_ids != 0, axis=0))
        time_steps = int(active_steps[-1] + 1) if len(active_steps) else 1
        token_ids = token_ids[:, :time_steps]
        h = np.zeros((batch_size, self.hidden_size), dtype=np.float64)
        c = np.zeros_like(h)
        cache: list[tuple[Any, ...]] = []
        for step in range(time_steps):
            ids = token_ids[:, step]
            x = p["embedding"][ids]
            mask = (ids != 0).astype(np.float64).reshape(batch_size, 1)
            h_previous, c_previous = h, c
            joined = np.concatenate((x, h_previous), axis=1)
            gates = joined @ p["lstm_w"] + p["lstm_b"]
            i = self._sigmoid(gates[:, :self.hidden_size])
            f = self._sigmoid(gates[:, self.hidden_size:2 * self.hidden_size])
            o = self._sigmoid(gates[:, 2 * self.hidden_size:3 * self.hidden_size])
            g = np.tanh(gates[:, 3 * self.hidden_size:])
            c_candidate = f * c_previous + i * g
            h_candidate = o * np.tanh(c_candidate)
            c = mask * c_candidate + (1.0 - mask) * c_previous
            h = mask * h_candidate + (1.0 - mask) * h_previous
            cache.append((ids, x, h_previous, c_previous, i, f, o, g, c_candidate, mask, joined))
        logits = h @ p["classifier_w"] + p["classifier_b"]
        return logits, cache, h

    def _backward(self, cache: list[tuple[Any, ...]], last_hidden: np.ndarray,
                  probabilities: np.ndarray, targets: np.ndarray) -> dict[str, np.ndarray]:
        p = self.parameters
        batch_size = len(targets)
        gradients = {key: np.zeros_like(value) for key, value in p.items()}
        dlogits = probabilities.copy()
        dlogits[np.arange(batch_size), targets] -= 1.0
        dlogits /= batch_size
        gradients["classifier_w"] = last_hidden.T @ dlogits
        gradients["classifier_b"] = dlogits.sum(axis=0)
        dh = dlogits @ p["classifier_w"].T
        dc = np.zeros_like(dh)
        hidden = self.hidden_size

        for ids, x, h_previous, c_previous, i, f, o, g, c_current, mask, joined in reversed(cache):
            tanh_c = np.tanh(c_current)
            d_o = dh * tanh_c
            dc_total = dc + dh * o * (1.0 - tanh_c * tanh_c)
            d_f = dc_total * c_previous
            d_i = dc_total * g
            d_g = dc_total * i
            dc_from_cell = dc_total * f
            d_gates = np.concatenate((
                d_i * i * (1.0 - i),
                d_f * f * (1.0 - f),
                d_o * o * (1.0 - o),
                d_g * (1.0 - g * g),
            ), axis=1) * mask
            gradients["lstm_w"] += joined.T @ d_gates
            gradients["lstm_b"] += d_gates.sum(axis=0)
            d_joined = d_gates @ p["lstm_w"].T
            embedding_dim = p["embedding"].shape[1]
            d_x = d_joined[:, :embedding_dim]
            d_h_previous = d_joined[:, embedding_dim:] + dh * (1.0 - mask)
            dc = dc_from_cell * mask + dc * (1.0 - mask)
            dh = d_h_previous
            np.add.at(gradients["embedding"], ids, d_x)

        gradients["embedding"][0] = 0.0
        return gradients

    def _apply_adam(self, gradients: dict[str, np.ndarray], *, learning_rate: float,
                    beta1: float = 0.9, beta2: float = 0.999, epsilon: float = 1e-8,
                    clip_norm: float = 5.0) -> None:
        global_norm = np.sqrt(sum(float(np.sum(gradient * gradient)) for gradient in gradients.values()))
        if global_norm > clip_norm:
            scale = clip_norm / (global_norm + 1e-12)
            gradients = {key: value * scale for key, value in gradients.items()}
        self._optimizer_step += 1
        for key, parameter in self.parameters.items():
            self._first_moment[key] = beta1 * self._first_moment[key] + (1.0 - beta1) * gradients[key]
            self._second_moment[key] = beta2 * self._second_moment[key] + (1.0 - beta2) * gradients[key] ** 2
            first = self._first_moment[key] / (1.0 - beta1 ** self._optimizer_step)
            second = self._second_moment[key] / (1.0 - beta2 ** self._optimizer_step)
            parameter -= learning_rate * first / (np.sqrt(second) + epsilon)
        self.parameters["embedding"][0] = 0.0

    def fit(self, token_ids: np.ndarray, targets: np.ndarray, *, epochs: int = 18,
            batch_size: int = 32, learning_rate: float = 0.01, seed: int = 42) -> list[float]:
        rng = np.random.default_rng(seed)
        losses: list[float] = []
        for _epoch in range(epochs):
            order = rng.permutation(len(targets))
            epoch_loss = 0.0
            seen = 0
            for start in range(0, len(order), batch_size):
                batch_indices = order[start:start + batch_size]
                batch_tokens = token_ids[batch_indices]
                batch_targets = targets[batch_indices]
                logits, cache, hidden = self._forward(batch_tokens)
                logits -= logits.max(axis=1, keepdims=True)
                probabilities = np.exp(logits)
                probabilities /= probabilities.sum(axis=1, keepdims=True)
                loss = -np.log(np.maximum(probabilities[np.arange(len(batch_targets)), batch_targets], 1e-12)).mean()
                gradients = self._backward(cache, hidden, probabilities, batch_targets)
                self._apply_adam(gradients, learning_rate=learning_rate)
                epoch_loss += float(loss) * len(batch_targets)
                seen += len(batch_targets)
            losses.append(epoch_loss / seen)
        return losses

    def predict(self, token_ids: np.ndarray, *, batch_size: int = 128) -> np.ndarray:
        predictions = []
        for start in range(0, len(token_ids), batch_size):
            logits, _, _ = self._forward(token_ids[start:start + batch_size])
            predictions.extend(np.argmax(logits, axis=1).tolist())
        return np.asarray(predictions, dtype=np.int64)


def _fold_summary(values: list[float]) -> dict[str, float]:
    return {
        "mean": statistics.mean(values),
        "std_sample": statistics.stdev(values) if len(values) > 1 else 0.0,
        "min": min(values),
        "max": max(values),
    }


def _measure_inference_ms_per_message(
    model: NumpyLSTMClassifier,
    texts: list[str],
    vocabulary: dict[str, int],
    *,
    max_length: int,
    repeats: int = 5,
) -> tuple[float, np.ndarray]:
    """Time end-to-end token encoding and prediction; return the last predictions."""
    elapsed_ms_per_message: list[float] = []
    predictions = np.asarray([], dtype=np.int64)
    for _ in range(repeats):
        started = time.perf_counter()
        encoded = encode_texts(texts, vocabulary, max_length=max_length)
        predictions = model.predict(encoded)
        elapsed_ms_per_message.append((time.perf_counter() - started) * 1000 / max(1, len(texts)))
    return statistics.median(elapsed_ms_per_message), predictions


def run_lstm_cross_validation(train_texts: list[str], train_labels: list[str], *, n_splits: int = 5,
                              seed: int = SPLIT_SEED, epochs: int = 18, batch_size: int = 32,
                              embedding_dim: int = 24, hidden_size: int = 32,
                              max_length: int = 40, learning_rate: float = 0.01,
                              fold_index_audit: list[dict[str, list[int]]] | None = None,
                              duplicate_group_audit: dict[str, Any] | None = None) -> dict[str, Any]:
    labels = sorted(set(train_labels))
    label_to_id = {label: index for index, label in enumerate(labels)}
    target_ids = np.asarray([label_to_id[label] for label in train_labels], dtype=np.int64)
    if fold_index_audit is None:
        split_pairs, duplicate_group_audit = grouped_fold_splits(
            train_texts, train_labels, n_splits=n_splits, seed=seed
        )
        fold_index_audit = [
            {"fit": fit_indices, "validation": validation_indices}
            for fit_indices, validation_indices in split_pairs
        ]
    folds = []
    for fold, split in enumerate(fold_index_audit, start=1):
        fit_indices = np.asarray(split["fit"], dtype=int)
        validation_indices = np.asarray(split["validation"], dtype=int)
        pipeline_started = time.perf_counter()
        fit_texts = [train_texts[index] for index in fit_indices]
        vocabulary = build_vocabulary(fit_texts)
        encoded_fit = encode_texts(fit_texts, vocabulary, max_length=max_length)
        targets_fit = target_ids[fit_indices]
        targets_validation = target_ids[validation_indices]
        preprocessing_seconds = time.perf_counter() - pipeline_started
        model = NumpyLSTMClassifier(
            len(vocabulary), len(labels), embedding_dim=embedding_dim, hidden_size=hidden_size,
            seed=seed + fold,
        )
        model_started = time.perf_counter()
        losses = model.fit(encoded_fit, targets_fit, epochs=epochs, batch_size=batch_size,
                           learning_rate=learning_rate, seed=seed + fold)
        model_fit_seconds = time.perf_counter() - model_started
        training_seconds = time.perf_counter() - pipeline_started
        validation_texts = [train_texts[index] for index in validation_indices]
        inference_ms_per_message, predictions = _measure_inference_ms_per_message(
            model, validation_texts, vocabulary, max_length=max_length
        )
        predicted_labels = [labels[index] for index in predictions]
        gold_labels = [train_labels[index] for index in validation_indices]
        report = classification_report(gold_labels, predicted_labels, labels=labels,
                                       output_dict=True, zero_division=0)
        folds.append({
            "fold": fold,
            "accuracy": float(report["accuracy"]),
            "macro_precision": float(report["macro avg"]["precision"]),
            "macro_recall": float(report["macro avg"]["recall"]),
            "macro_f1": float(report["macro avg"]["f1-score"]),
            "weighted_f1": float(report["weighted avg"]["f1-score"]),
            "training_seconds": training_seconds,
            "preprocessing_seconds": preprocessing_seconds,
            "model_fit_seconds": model_fit_seconds,
            "inference_ms_per_message": inference_ms_per_message,
            "last_epoch_training_loss": losses[-1],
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

    metrics = ("accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1",
               "training_seconds", "preprocessing_seconds", "model_fit_seconds",
               "inference_ms_per_message")
    summary = {metric: _fold_summary([fold[metric] for fold in folds]) for metric in metrics}
    summary["per_class"] = {
        label: {
            metric: _fold_summary([fold["per_class"][label][metric] for fold in folds])
            for metric in ("precision", "recall", "f1")
        }
        | {"support_per_fold": [fold["per_class"][label]["support"] for fold in folds]}
        for label in labels
    }
    return {
        "model": "Experimental NumPy LSTM",
        "method": "StratifiedGroupKFold(shuffle=True)",
        "n_splits": n_splits,
        "random_state": seed,
        "training_rows_only": True,
        "labels": labels,
        "hyperparameters": {
            "embedding_dim": embedding_dim,
            "hidden_size": hidden_size,
            "max_length": max_length,
            "epochs": epochs,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "max_vocabulary_tokens": 8000,
            "optimizer": "Adam with global gradient clipping at 5.0",
        },
        "folds": folds,
        "summary": summary,
        "duplicate_group_audit": duplicate_group_audit,
        "fold_index_audit": fold_index_audit,
    }


def run_experiment(dataset_path: Path = DATASET_PATH, results_dir: Path | None = None, *,
                   split_seed: int = SPLIT_SEED, test_size: float = TEST_SIZE, n_splits: int = 5,
                   epochs: int = 18, batch_size: int = 32, embedding_dim: int = 24,
                   hidden_size: int = 32, max_length: int = 40, learning_rate: float = 0.01) -> dict[str, Any]:
    texts, labels, dataset_hash = load_dataset(Path(dataset_path))
    train_texts, _, train_labels, _ = stratified_split(texts, labels, test_size=test_size, seed=split_seed)
    classical = run_cross_validation(train_texts, train_labels, n_splits=n_splits, seed=split_seed)
    lstm = run_lstm_cross_validation(
        train_texts, train_labels, n_splits=n_splits, seed=split_seed, epochs=epochs, batch_size=batch_size,
        embedding_dim=embedding_dim, hidden_size=hidden_size, max_length=max_length, learning_rate=learning_rate,
        fold_index_audit=classical["fold_index_audit"],
        duplicate_group_audit=classical["duplicate_group_audit"],
    )
    created_at = datetime.now(timezone.utc)
    experiment_id = f"tourai_lstm_{created_at.strftime('%Y%m%dT%H%M%SZ')}_{dataset_hash[:8]}"
    output_dir = Path(results_dir).resolve() if results_dir else RESULTS_ROOT / experiment_id
    output_dir.mkdir(parents=True, exist_ok=False)

    comparison = []
    for model_name in MODEL_NAMES:
        metrics = classical["summary"][model_name]
        comparison.append({
            "model": model_name,
            "accuracy_mean": metrics["accuracy"]["mean"],
            "accuracy_std": metrics["accuracy"]["std_sample"],
            "macro_f1_mean": metrics["macro_f1"]["mean"],
            "macro_f1_std": metrics["macro_f1"]["std_sample"],
            "weighted_f1_mean": metrics["weighted_f1"]["mean"],
            "weighted_f1_std": metrics["weighted_f1"]["std_sample"],
            "training_seconds_mean": metrics["fit_seconds"]["mean"],
            "training_seconds_std": metrics["fit_seconds"]["std_sample"],
            "inference_ms_per_message_mean": metrics["inference_ms_per_message"]["mean"],
            "inference_ms_per_message_std": metrics["inference_ms_per_message"]["std_sample"],
        })
    comparison.append({
        "model": lstm["model"],
        "accuracy_mean": lstm["summary"]["accuracy"]["mean"],
        "accuracy_std": lstm["summary"]["accuracy"]["std_sample"],
        "macro_f1_mean": lstm["summary"]["macro_f1"]["mean"],
        "macro_f1_std": lstm["summary"]["macro_f1"]["std_sample"],
        "weighted_f1_mean": lstm["summary"]["weighted_f1"]["mean"],
        "weighted_f1_std": lstm["summary"]["weighted_f1"]["std_sample"],
        "training_seconds_mean": lstm["summary"]["training_seconds"]["mean"],
        "training_seconds_std": lstm["summary"]["training_seconds"]["std_sample"],
        "inference_ms_per_message_mean": lstm["summary"]["inference_ms_per_message"]["mean"],
        "inference_ms_per_message_std": lstm["summary"]["inference_ms_per_message"]["std_sample"],
    })

    report = {
        "experiment_id": experiment_id,
        "date_utc": created_at.isoformat(),
        "dataset_sha256": dataset_hash,
        "outer_split": {
            "method": "train_test_split",
            "test_size": test_size,
            "random_state": split_seed,
            "stratified": True,
            "training_rows_for_cv": len(train_texts),
            "fixed_holdout_rows": int(len(texts) - len(train_texts)),
            "holdout_rows_used_for_cv": False,
            "holdout_scored": False,
            "partitioning_note": (
                "The full source corpus is read to create the deterministic stratified split; "
                "only the historical training subset is used for CV, and historical holdout rows "
                "are excluded from fitting, CV predictions, and benchmark metrics."
            ),
            "holdout_status": "legacy fixed split; not used in this benchmark and not a fresh confirmatory set",
        },
        "classical_baselines": classical,
        "experimental_lstm": lstm,
        "comparison": comparison,
        "production_model_changed": False,
        "selection_note": "Offline CV comparison only; no holdout metric or production model was used or changed.",
        "implementation_note": "Hand-coded, single-layer, unidirectional NumPy LSTM with learned embeddings, softmax classifier, full backpropagation through time, mini-batch Adam, and global gradient clipping; parameters use NumPy float64. It is experimental only and is not wired to production inference.",
        "timing_note": "Classical fit time includes TF-IDF fitting plus classifier fitting. LSTM training time includes fold-local vocabulary construction, training-text encoding, and model fit. Inference time includes fold validation text encoding/vectorization and prediction, measured five times per fold and summarized by the median per-message duration. All costs are CPU timings on the same grouped folds; they are environment-dependent.",
    }
    write_json(output_dir / "lstm_benchmark.json", report)
    with (output_dir / "benchmark_comparison.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        fields = ["model", "accuracy_mean", "accuracy_std", "macro_f1_mean", "macro_f1_std",
                  "weighted_f1_mean", "weighted_f1_std", "training_seconds_mean", "training_seconds_std",
                  "inference_ms_per_message_mean", "inference_ms_per_message_std"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(comparison)
    with (output_dir / "benchmark_per_class_metrics.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        fields = ["model", "intent", "metric", "mean", "std_sample", "min", "max", "support_per_fold"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for model_name in ("Logistic Regression", "Linear SVM"):
            class_summary = classical["summary"][model_name]["per_class"]
            for label, class_metrics in class_summary.items():
                for metric in ("precision", "recall", "f1"):
                    writer.writerow({
                        "model": model_name,
                        "intent": label,
                        "metric": metric,
                        **class_metrics[metric],
                        "support_per_fold": json.dumps(class_metrics["support_per_fold"]),
                    })
        for label, class_metrics in lstm["summary"]["per_class"].items():
            for metric in ("precision", "recall", "f1"):
                writer.writerow({
                    "model": lstm["model"],
                    "intent": label,
                    "metric": metric,
                    **class_metrics[metric],
                    "support_per_fold": json.dumps(class_metrics["support_per_fold"]),
                })
    print(f"Experiment: {experiment_id}; rows={len(train_texts)}; folds={n_splits}; holdout not scored")
    print("CV benchmark (mean +/- sample SD):")
    for row in comparison:
        print(f"  {row['model']}: macro-F1={row['macro_f1_mean']:.4f} +/- {row['macro_f1_std']:.4f}; "
              f"accuracy={row['accuracy_mean']:.4f} +/- {row['accuracy_std']:.4f}; "
              f"fit={row['training_seconds_mean']:.2f} +/- {row['training_seconds_std']:.2f}s/fold; "
              f"inference={row['inference_ms_per_message_mean']:.4f} +/- "
              f"{row['inference_ms_per_message_std']:.4f}ms/message")
    print("Production model changed: no")
    print(f"Results: {output_dir}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET_PATH)
    parser.add_argument("--results-dir", type=Path, default=None)
    parser.add_argument("--split-seed", type=int, default=SPLIT_SEED)
    parser.add_argument("--test-size", type=float, default=TEST_SIZE)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--embedding-dim", type=int, default=24)
    parser.add_argument("--hidden-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=40)
    parser.add_argument("--learning-rate", type=float, default=0.01)
    args = parser.parse_args()
    run_experiment(args.dataset, args.results_dir, split_seed=args.split_seed, test_size=args.test_size,
                   n_splits=args.folds, epochs=args.epochs, batch_size=args.batch_size,
                   embedding_dim=args.embedding_dim, hidden_size=args.hidden_size,
                   max_length=args.max_length, learning_rate=args.learning_rate)


if __name__ == "__main__":
    main()
