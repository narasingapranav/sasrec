# Adaptive Context Fusion for Sequential Recommendation

## Implementation update, 17 December 2026

**Research question.** Does a learned gate improve next-item ranking over an equal blend when both models receive the same sequence and context? The controlled comparison is ready. The small validation run verified execution only. The earlier 65.78% and 75.38% sampled scores compared different architectures and training budgets. Their 9.60 percentage point difference cannot establish the gate's effect. The historical 27.43% full-catalogue score also predates this protocol.

## 1. Data preparation

`recommendation/preprocessing.py` reads RetailRocket events.csv. It normalizes event labels, keeps views, cart additions and transactions, and counts rejected events, missing or malformed numeric fields, negative IDs and invalid timestamps. Missing transaction IDs are valid for browsing. Within each visitor, the script removes duplicate rows matching timestamp, item, normalized action and transaction ID. It retains later visits to the same item and distinct transactions. Tied timestamps retain file order. The source does not establish their true order.

| Stage | Count |
| --- | ---: |
| Raw interactions | 2,756,101 |
| Invalid rows / unsupported actions | 0 / 0 |
| Duplicates removed | 460 |
| Clean interactions before visitor filtering | 2,755,641 |
| Distinct visitors before filtering | 1,407,580 |
| Visitors with at least three clean events | 199,983 |
| Training interactions across retained visitors | 942,072 |
| Visitors with at least two training events | 120,372 |
| Prefix and next-item pairs | 742,089 |
| Catalogue items | 235,061 |

The schema version 2 metadata records these counts and the timezone. The preprocessing run preserved the previous item mapping byte for byte. IDs 1 through 235,061 represent the catalogue from the complete cleaned log. Zero is padding. This assumes a known catalogue and a per-visitor holdout. A global time cutoff would answer a different deployment question.

Hours and Monday-based weekdays use a fixed UTC+05:30 offset to reproduce the original workstation convention across machines. This is an experimental choice. Visitor location is unknown. The file stores hour, weekday and event for each held-out interaction for auditing. Training never reads them.

For A, B, C, D, E in time order, training uses A to predict B and A,B to predict C. Validation predicts D from A,B,C. Test predicts E from A,B,C,D using D's actual context. A three-event visitor has only one training item and cannot form a training pair. Such visitors remain in the file but are excluded from both ranking protocols.

## 2. Model inputs and evaluation

- `recommendation/dataset.py` checks context alignment, uses an independent seeded generator for training negatives and rejects histories with no available negative. Both sampling paths exclude the visitor's training items. The loader keeps the latest 50 items, left-pads shorter prefixes and encodes weekend as 1 for Monday to Friday and 2 for Saturday or Sunday.
- `recommendation/sasrec.py` blocks future positions and padding keys for real queries. Padded queries may attend to themselves to avoid an undefined softmax. The context branch uses the latest observed action and time.
- `evaluate.py`, `evaluate_adaptive.py` and `evaluate_candidate_protocol.py` share eligibility and history construction. Missing validation time raises a preprocessing error instead of silently substituting training time. The target's action and timestamp stay out of the input. Neural weight loading checks parameter names and permits only the missing unused popularity buffer in older neural checkpoints. Explicit variant mismatches raise an error in the adaptive evaluator. Versioned result filenames preserve legacy neural reports.
- Full-catalogue ranking scores all 235,061 products. Repeat-aware Recall@10 counts a hit if the target is in the first ten. Novel-item evaluation excludes repeated targets and masks every previously seen product. NDCG@10 gives a hit at rank r a weight of 1/log2(r+1). For this single target task, Recall@10 equals HitRate@10 on the same candidates.
- Sampled ranking uses a local seeded random generator to draw eligible users without replacement. Each shuffled list contains one target and 99 distinct items outside the entire observed history and target. Insufficient candidates raise an error. A repeated target remains eligible. The sampled task is easier and its percentages must be reported separately.
- The training-only popularity reference ranked 104,033 products. Validation had 790 hits among 120,372 users and 208 among 59,473 novel targets. Test had 745 hits among 120,372 users and 162 among 56,286 novel targets. These are reference counts from the cleaned data.

## 3. Matched comparison

`experiments/run_grid.py` compares fixed fusion, 0.5 times each vector, with a learned feature-wise sigmoid gate. Each pair shares the same encoder initialization, data, example order, negatives per epoch, dropout seed, Adam settings, BPR loss, gradient clipping, training duration and evaluation cohort. The extra gate parameters consume random draws during initialization, so training randomness restarts after model construction. Each variant trains independently. The gate is the intended architectural difference.

The runner validates positive settings and unique seeds and variants. It separates runs by a hash of configuration, code and sequence content. Validation and test share the trained checkpoints under `models/grid_v2/<run>/` and write separate reports under `results/grid_v2/<run>/<split>/`. Keep all training settings identical for test. Changing code, device or configuration can create a new run. Check the run identifier before interpreting results. The JSON includes individual measurements, means, population standard deviations and adaptive minus fixed differences by seed. Positive differences favor adaptive fusion.

### Verification and limitations

The [validation smoke test](results/grid_v2/283123cfc7a5390b/validation/ablation_grid_results.json) used one epoch, 2,000 randomly selected training examples, 100 randomly selected eligible visitors, 50 novel targets, batch size 128, learning rate 0.0005 and seeds 42, 43 and 44 on CPU. Both models recorded zero hits across all three seeds. The sample is too small to assess the gate. Full matched training and held-out neural testing remain pending. The demo still loads its existing checkpoint. Changes to attention masking can change its rankings. Retrain before quoting model quality.

Eight regression tests in `tests/test_protocol.py` cover cleaning and timezone, observed context, candidate uniqueness, cohort and input parity, old checkpoints, padding, seed controls and paired difference signs. The five existing test scripts passed. A 12-user compatibility check exercised the standalone sampled evaluator with legacy weights. Its output is excluded from research results.

## 4. Reproduction

Run from the repository root in the active Python environment. Preprocessing regenerates local files under data/processed. The raw dataset and checkpoints stay outside Git.

```powershell
python -m recommendation.preprocessing
python -m unittest discover -s tests -p test_protocol.py
python -m experiments.run_grid --variants fixed adaptive --quick-test --batch-size 128 --num-threads 4
```

For a full experiment, the following example fixes the budget at ten epochs and uses the earlier GPU learning rate for both models. Choose settings on validation and reserve test for the final pair. Omit --force on test to reuse the validation checkpoints.

```powershell
python -m experiments.run_grid --variants fixed adaptive --seeds 42 43 44 --epochs 10 --batch-size 128 --lr 0.0004 --eval-split validation
python -m experiments.run_grid --variants fixed adaptive --seeds 42 43 44 --epochs 10 --batch-size 128 --lr 0.0004 --eval-split test
```

The separate forecasting, simulated inventory and offline cache experiments were unchanged. The recommendation results do not measure forecast accuracy or live latency.
