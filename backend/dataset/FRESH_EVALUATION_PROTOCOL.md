# Fresh reserved evaluation protocol

Status: protocol proposal only. The current 69-row annotation queue is not adjudicated, so no new dataset version or fresh reserved test set exists yet.

## Dataset freeze and provenance

1. Finish human adjudication before building the next dataset. Give the accepted dataset a new immutable version ID, store its SHA-256, and retain the prior source file unchanged.
2. Record every added, removed, rewritten, or relabeled sample in a change ledger: stable sample ID, old/new text and label (or a content-safe diff reference), context changes, rationale, annotator/adjudicator IDs, and timestamp. Keep unresolved rows out of training.
3. Record source/template/provenance groups. Samples derived from one source conversation, generator template, copied prompt, or paraphrase family share a group ID even if their surface text differs.

## Duplicate and near-duplicate grouping

Before partitioning or fitting any model:

- Normalize case and repeated whitespace for exact-text matching.
- Connect exact duplicates and near-duplicate pairs when both token-set Jaccard and character-level `SequenceMatcher` ratios are at least 0.90. Use connected components, so transitive pairs stay together.
- Union those components with source/template/provenance groups. This is the leakage unit for every split and fold.
- Manually review high-similarity pairs and templated paraphrases that the fixed threshold can miss. Record adjudicated links before assigning partitions.
- Save a non-sensitive partition manifest mapping sample IDs to group IDs and train/dev/reserve. Assert programmatically that no group ID occurs in more than one partition or fold.

The 0.90 text rule matches the current review-aid comparison. It does not catch every semantic paraphrase on its own; provenance and human near-duplicate review are required for the no-leakage claim.

## Partitioning and model selection

1. Set and record the per-intent support requirement before data collection. Recommended starting point: at least 50 independent adjudicated groups per intent in the reserved test partition; collect more data rather than weakening the split when a class cannot meet its minimum.
2. Once groups are frozen, use a deterministic stratified group split of the *new* dataset into approximately 70% training, 15% development, and 15% reserve. Keep every group intact. Publish the seed and actual row/group/class counts.
3. Select features, thresholds, and model settings using only grouped CV inside the training partition and the development partition. Fit vectorizers, vocabularies, and other learned preprocessing inside each training fold.
4. Before reserve access, freeze model code, weights/configuration, thresholds, class mapping, and evaluation script. Record hashes and the intended comparisons. The reserve set is not for selecting among models or tuning.

If grouping makes class balance or support insufficient, collect additional independent examples or report the affected class as exploratory. Do not split a group to force stratification.

## One-time reserved evaluation

After freeze, run each pre-registered candidate once on the same reserve partition. Report overall accuracy, macro and weighted precision/recall/F1, per-intent precision/recall/F1 and support, confusion matrix, abstentions/failures, and inference cost. Include uncertainty intervals bootstrapped by group, not by individual rows. Keep the reserve text and labels out of model-selection reports until the comparison is frozen.

If anyone inspects reserve examples or uses reserve results to alter a model or data, retire that reserve version for confirmatory use and collect a new independent reserve set.

## Current data status

The existing 1,500-row dataset and fixed 300-row holdout have already been inspected and scored in earlier audit work. The holdout remains separate from the current CV model-selection code, but it is not fresh confirmatory evidence. The current grouped CV comparison is exploratory and uses only the historical 1,200-row training partition; it cannot replace a future reserved evaluation on newly adjudicated data.
