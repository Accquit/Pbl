# TourAI engineering and evaluation report

Date: 2026-10-12  
Status: evaluation and documentation updated; no production classifier change, no dataset labels changed, and no live Gemini call made.

## Model comparison

The benchmark read the existing dataset (`19cfa5e1baee6d6683fa427916db5615ef0511b4b228b63bc92bb2bccd9ad42e`) to recreate its deterministic split and used only the historical 1,200-row training partition. The old 300-row partition was excluded from fitting, CV predictions, and metrics. It has already been examined in earlier audit work and is not fresh confirmatory evidence.

Each candidate used the same five `StratifiedGroupKFold` folds (seed 42). Texts were normalized by casefolding and collapsing whitespace; exact text and pairs meeting both token-set Jaccard ≥ 0.90 and `SequenceMatcher` ≥ 0.90 were joined into connected components before folding. The audit found 1,200 groups for 1,200 rows, with no exact or near-duplicate pairs under that rule, and verified no group crossed folds and every row was validated once. The historical dataset has no source/template group identifiers, so this text-based check does not rule out every paraphrase family; the fresh protocol requires provenance IDs and manual near-duplicate review.

The values below are mean ± sample standard deviation across the five folds. Inference is the median of five validation-batch timings per fold divided by messages, then summarized across folds; it is an amortized throughput measure, not single-request tail latency.

| Model | Accuracy | Macro precision | Macro recall | Macro F1 | Weighted F1 | Fit time / fold | Inference / message |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.8059 ± 0.0364 | 0.8421 ± 0.0257 | 0.7990 ± 0.0364 | 0.8089 ± 0.0346 | 0.8045 ± 0.0355 | 0.1587 ± 0.0435 s | 0.0136 ± 0.0038 ms |
| Linear SVM | 0.8559 ± 0.0197 | 0.8709 ± 0.0164 | 0.8581 ± 0.0198 | 0.8604 ± 0.0204 | 0.8553 ± 0.0204 | 0.0352 ± 0.0092 s | 0.0139 ± 0.0043 ms |
| Experimental NumPy LSTM | 0.8151 ± 0.0381 | 0.8226 ± 0.0388 | 0.8110 ± 0.0375 | 0.8111 ± 0.0402 | 0.8130 ± 0.0400 | 0.8500 ± 0.1338 s | 0.0260 ± 0.0031 ms |

Linear SVM had the highest mean macro F1 on these grouped development folds. The LSTM did not outperform the SVM and cost more to train and infer. These are exploratory results on the historical corpus; they do not justify a production model upgrade.

### Exact implementations

- Logistic Regression and Linear SVM use `TfidfVectorizer(lowercase=True, stop_words="english", ngram_range=(1, 2))`. Logistic Regression uses `random_state=42, max_iter=1000`; Linear SVM is `LinearSVC(random_state=42)`.
- The experimental model is the existing hand-coded `NumpyLSTMClassifier`: one unidirectional LSTM layer, learned 16-dimensional embeddings, 24 hidden units, final hidden-state softmax classifier, a vocabulary capped at 8,000 tokens, first 32 tokens per message, 12 epochs, batch size 32, learning rate 0.01, Adam, and global gradient clipping at 5.0. Parameters use NumPy float64; the fold-specific initialization/training seed is 42 plus the fold number. It uses custom forward/backpropagation through time and is not connected to production inference.
- Classical fit timing includes TF-IDF fitting and classifier fitting. LSTM fit timing includes fold-local vocabulary creation, training-text encoding, and model fitting. Inference timing includes TF-IDF transformation or LSTM tokenization/encoding and prediction. Results were measured on Windows 10, Python 3.11.9, NumPy 2.4.3, and scikit-learn 1.8.0; timings depend on the machine and batch size.

### Per-intent precision / recall / F1

Entries are fold-mean `P / R / F1`. Per-class sample deviations, fold support, minima, and maxima are in `benchmark_per_class_metrics.csv`.

| Intent | Logistic Regression | Linear SVM | NumPy LSTM |
| --- | ---: | ---: | ---: |
| `budget_query` | 0.8735 / 0.7179 / 0.7873 | 0.8388 / 0.8537 / 0.8451 | 0.6950 / 0.7389 / 0.7137 |
| `destination_recommendation` | 0.8538 / 0.8167 / 0.8336 | 0.8558 / 0.8833 / 0.8678 | 0.8024 / 0.7917 / 0.7941 |
| `explore_places` | 0.7937 / 0.9250 / 0.8516 | 0.8752 / 0.9250 / 0.8937 | 0.8843 / 0.8583 / 0.8644 |
| `hotel_query` | 0.8300 / 0.8426 / 0.8322 | 0.8566 / 0.9063 / 0.8783 | 0.8662 / 0.9058 / 0.8824 |
| `modify_itinerary` | 0.8233 / 0.5833 / 0.6806 | 0.8239 / 0.6750 / 0.7384 | 0.8576 / 0.7833 / 0.8159 |
| `out_of_scope` | 0.9107 / 0.6689 / 0.7643 | 0.9302 / 0.8237 / 0.8719 | 0.8085 / 0.6274 / 0.7007 |
| `plan_trip` | 0.6594 / 0.9375 / 0.7735 | 0.7638 / 0.8750 / 0.8134 | 0.8025 / 0.8313 / 0.8154 |
| `restaurant_query` | 0.9653 / 0.8953 / 0.9285 | 0.9678 / 0.9368 / 0.9519 | 0.9236 / 0.9168 / 0.9125 |
| `transport_query` | 0.9368 / 0.8437 / 0.8848 | 0.9267 / 0.8647 / 0.8927 | 0.8557 / 0.8553 / 0.8539 |
| `travel_information` | 0.7108 / 0.8083 / 0.7457 | 0.8540 / 0.8083 / 0.8246 | 0.7509 / 0.9000 / 0.8165 |
| `weather_query` | 0.9060 / 0.7500 / 0.8163 | 0.8874 / 0.8875 / 0.8871 | 0.8017 / 0.7125 / 0.7527 |

## `modify_itinerary` annotation queue

The 69-row queue has 43 false-negative candidates, 18 false-positive candidates, and 8 positive controls. All decision and note fields are blank. OOF predictions were used only to select review candidates, not as ground truth, and no label was changed.

Likely clear edit requests and ambiguous boundaries are grouped by row ID in `backend/dataset/MODIFY_ITINERARY_REVIEW_SUMMARY.md`. The ambiguous groups include budget-only fragments (574, 617), accommodation search versus replacing an existing stay (554, 579, 581, 586, 600, 607, 618, 621, 629), and context-dependent fragments such as “make it 5 days,” “skip shopping,” and “include local market.” Proposed action: annotate against the rubric, attach prior conversation context when it exists, and keep unresolved rows out of the next training version.

No versioned dataset was created because no human decisions have been entered. After annotation, record every accepted text, context, label, add, or removal in a new immutable dataset version and change ledger.

## Entity extraction

The manually authored evaluation now has 43 synthetic fixtures and explicit expected values/absences. The field-level results were all P/R/F1 = 1.000 on this fixture set:

| Field | Positive support | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: |
| destination | 41 | 1.000 | 1.000 | 1.000 |
| duration | 33 | 1.000 | 1.000 | 1.000 |
| budget | 9 | 1.000 | 1.000 | 1.000 |
| travel style | 26 | 1.000 | 1.000 | 1.000 |
| transport mode | 17 | 1.000 | 1.000 | 1.000 |
| accommodation type | 11 | 1.000 | 1.000 | 1.000 |
| group size | 12 | 1.000 | 1.000 | 1.000 |
| season | 14 | 1.000 | 1.000 | 1.000 |

This is a small, targeted regression result and is not a general entity-accuracy estimate. The final fixture evaluator output is in `tourai_entity_20261012T103400Z/entity_evaluation.json`; the earlier `tourai_entity_20261012T092113Z` run is superseded after fixture wording was corrected. The backend regression test also checks all 43 expected values with spaCy disabled to cover the deterministic rule fallback.

## Gemini and integration verification

No live Gemini request was made. The previously identified `GEMINI_API_KEY` must be rotated first, and current credential validity and quota are unknown. `backend/.env` was not accessed. Backend tests exercise mocked provider success, timeout, missing-credential fallback, and quota-error fallback; those outcomes are not live API evidence. The credential and coordinated history-cleanup checklist is `SECURITY_CREDENTIAL_ROTATION.md`.

The real-browser E2E uses headless Chrome with an isolated local mock API. It passed the chat success/fallback display and a mocked HTTP 503 error path. The backend unit tests exercise the Flask schema and real classifier/entity path with generation mocked. These tests do not verify live Gemini behavior.

## Fresh reserved evaluation

The fresh evaluation plan is in `backend/dataset/FRESH_EVALUATION_PROTOCOL.md`. It requires completed annotation, an immutable dataset hash and change ledger, source/template group IDs, exact and near-duplicate connected components, manual review of paraphrase families, and a one-time stratified grouped reserve partition frozen before model selection. The current historical dataset and old holdout are not eligible as fresh confirmatory data.

## Verification commands and outcomes

| Command | Outcome |
| --- | --- |
| `& .\backend\venv3\Scripts\python.exe -m unittest discover -s backend\tests -v` | 29 tests passed |
| `npm --prefix frontend test` | 4 tests passed |
| `npm --prefix frontend run lint` | Passed |
| `npm --prefix frontend run build` | Passed; final rerun was clean (an earlier run emitted a non-fatal plugin-timing notice) |
| `npm --prefix frontend run test:e2e` | 1 real-browser test passed against a local mocked API |
| `& .\backend\venv3\Scripts\python.exe backend\nlp\evaluate_entities.py` | 43-fixture field metrics recorded |
| `& .\backend\venv3\Scripts\python.exe backend\nlp\experimental_lstm.py --folds 5 --epochs 12 --batch-size 32 --embedding-dim 16 --hidden-size 24 --max-length 32 --learning-rate 0.01` | Grouped 5-fold comparison completed; old holdout not scored |

## Security and repository state

The previous audit found the Gemini key in historical commit `6a785946`; the credential value is omitted. Git history therefore requires coordinated cleanup after rotation. No rewrite was performed. Git ignore checks confirmed backend and frontend `.env` and `.env.local` are ignored, `.env.example` remains visible, and no `.env` is tracked. The safe rotation and all-ref rewrite checklist is in `SECURITY_CREDENTIAL_ROTATION.md`.

The pre-existing modified `backend_log.txt` and untracked `backend/nlp/confusion_matrix.png` remain preserved. No reset, clean, rebase, commit, force-push, or production model switch was performed.

## Remaining risks and next action

The primary open steps are to rotate/revoke the exposed Gemini key and coordinate all-ref history cleanup with repository collaborators; complete human review of the 69 candidates; version the adjudicated dataset; collect and reserve new grouped test data; and then run one frozen evaluation. Only after rotation and quota confirmation should a live Gemini generation check be attempted. The current fixture metrics, historical-corpus CV, mocked integration checks, and old holdout do not establish publication readiness or broad production accuracy.
