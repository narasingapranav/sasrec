# Adaptive Context Fusion for Sequential Recommendation

## Implementation update, 17 December 2026

**Research question.** Does a learned gate improve next-item ranking over an equal blend when both models receive the same sequence and context? Fixed fusion led on all three seeds. On the full catalogue, mean test Recall@10 reached **35.09% for fixed fusion and 32.39% for adaptive fusion**. The bounded adaptive gate is implemented. **Training and evaluation are pending.**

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

### Completed experiment

The Colab notebook trained six models on a Tesla T4 for ten epochs each. The 60 checkpoints cover seeds 42, 43 and 44. Each run used 742,089 training pairs, batch size 128, Adam at 0.0004, BPR loss and a gradient clipping threshold of 5. The team evaluated each model at epoch 10. These results supersede the initial CPU smoke test and earlier benchmarks with different training budgets or candidate sets.

| Full-catalogue test | Fixed Recall@10 | Adaptive Recall@10 | Fixed lead in percentage points |
| --- | ---: | ---: | ---: |
| Seed 42 | 35.31% | 32.68% | 2.63 |
| Seed 43 | 35.06% | 32.38% | 2.68 |
| Seed 44 | 34.89% | 32.10% | 2.80 |
| Mean | 35.09% | 32.39% | 2.70 |

The sample standard deviations across three seeds were 0.21 and 0.29 percentage points for fixed and adaptive fusion, respectively. The standard deviation of the paired lead was 0.09 points. Three seeds give limited precision.

| Evaluation at epoch 10 | Visitors | Fixed Recall@10 | Adaptive Recall@10 | Fixed NDCG@10 | Adaptive NDCG@10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Validation, repeats allowed | 120,372 | 36.99% | 34.03% | 0.2746 | 0.2461 |
| Test, repeats allowed | 120,372 | 35.09% | 32.39% | 0.2612 | 0.2347 |
| Test, novel targets only | 56,286 | 5.29% | 4.74% | 0.0280 | 0.0248 |
| Sampled test, 100 candidates | 5,000 | 85.61% | 85.40% | 0.7686 | 0.7658 |

Sampled HitRate@10 equals Recall@10 with one target. The two models differ by 0.21 points on the sampled task and 2.70 points against all 235,061 products. The dashboard continues to serve an earlier one-epoch checkpoint.

### Gate diagnostics on validation histories

We examined both models at three epochs across all three seeds, giving 18 checkpoints.

| Epoch | Fixed Recall@10 | Adaptive Recall@10 | Mean sequence coefficient | Gate components above 0.95 |
| --- | ---: | ---: | ---: | ---: |
| 4 | 24.03% | 25.71% | 0.8923 | 83.41% |
| 7 | 33.54% | 31.41% | 0.8945 | 84.49% |
| 10 | 36.99% | 34.03% | 0.8990 | 85.26% |

Adaptive fusion led at epoch 4. Both models improved, and fixed fusion led by epoch 7. At epoch 10, 6.19% of gate components fell below 0.05. Using unrounded counts, 91.44% lay outside the interval from 0.05 to 0.95. The mean weighted vector norms were 26.59 for sequence and 3.64 for context, a ratio of 7.30 to 1. These magnitudes describe the representations, not shares of prediction accuracy.

| Next validation item | Visitors | Fixed Recall@10 | Adaptive Recall@10 | Share of extra fixed hits |
| --- | ---: | ---: | ---: | ---: |
| Same as the last item | 37,564 | 81.85% | 76.36% | 57.9% |
| Earlier item in history | 23,335 | 44.60% | 39.76% | 31.7% |
| New to this visitor | 59,473 | 5.67% | 5.04% | 10.4% |

Repeated items accounted for **89.6% of the validation hit gap**. This breakdown ranks all products without masking. The separate novel-item test masks previously seen products.

With the trained adaptive encoders held fixed, moving gate coefficients halfway toward 0.5 reduced validation Recall@10 from 34.03% to 31.04%. Forcing equal coefficients reduced it to 22.52%. Training with equal weights from the start achieved 36.99%. Saturation is a possible explanation for the gap. These measurements alone cannot establish causation.

### Bounded adaptive gating

**Implemented in `recommendation/adaptive_fusion.py`. Full training and evaluation are pending.** The bounded variant uses 64 coefficients. For each feature, `g = 0.5 + 0.25 tanh(z)`, where `z` is the linear projection of the concatenated sequence and context vectors. Starting with zero weights and bias gives an equal blend. Each branch coefficient stays between 0.25 and 0.75. The limits do not guarantee equal vector magnitudes or better ranking.

The planned ten-epoch run in `notebooks/Team4B_Bounded_Seed42.ipynb` will compare with the original seed 42 scores of 35.31% fixed and 32.68% adaptive. This exploratory comparison changes initialization and bounds together. Additional seeds and a matched SASRec-only baseline remain open.

**Evidence.** Run `857386613e01` in `reports.zip` contains config.json, metrics.csv, summary.csv and effects.csv. The validation analysis uses means.csv, per_seed.csv and paired.csv in `gate_diagnostics.zip`. The 60 checkpoint entries are an index. The model weights remain on Drive.

### Software checks

Eight regression tests in `tests/test_protocol.py` cover cleaning and timezone, observed context, candidate uniqueness, cohort and input parity, old checkpoints, padding, seed controls and paired difference signs. The five existing test scripts passed. A 12-user compatibility check exercised the standalone sampled evaluator with legacy weights. Its output is excluded from research results.

## 4. Reproduction

Run from the repository root in the active Python environment. Preprocessing regenerates local files under data/processed. The raw dataset and checkpoints stay outside Git.

```powershell
python -m recommendation.preprocessing
python -m unittest discover -s tests -p test_protocol.py
python -m experiments.run_grid --variants fixed adaptive --quick-test --batch-size 128 --num-threads 4
```

The reported run used `notebooks/Team4B_Fusion_GPU.ipynb` and the original input ZIP. The local grid below uses the same training budget but a different random number schedule. Choose settings on validation and reserve test for the final pair. Omit --force on test to reuse the validation checkpoints.

```powershell
python -m experiments.run_grid --variants fixed adaptive --seeds 42 43 44 --epochs 10 --batch-size 128 --lr 0.0004 --eval-split validation
python -m experiments.run_grid --variants fixed adaptive --seeds 42 43 44 --epochs 10 --batch-size 128 --lr 0.0004 --eval-split test
```

The separate forecasting, simulated inventory and offline cache experiments were unchanged. The recommendation results do not measure forecast accuracy or live latency.
