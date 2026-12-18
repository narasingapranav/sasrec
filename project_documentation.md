# Adaptive Context Fusion for Sequential Recommendation

**The current UI is for the project review only.** It demonstrates model behavior and displays saved operational reports. The [future development plan](#future-development-plan) describes the five pages planned for the e-commerce application after the review.

## Future development plan

Keep the review dashboard at `/dashboard` available separately for demonstrations and model testing. In the prototype, clicking a product appends its ID to a test history. Selecting **Purchase** changes the model input. Neither action creates an order, charges a customer or updates stock.

The following pages are planned for development after the review. All five are pending.

| Planned page | Intended user | Purpose |
| --- | --- | --- |
| Admin dashboard | Administrator | Monitor business activity, review demand forecasts and identify products at risk of running out. |
| Customer page | Shopper | Browse and search the catalog, view product details and receive personalized recommendations. |
| Shopping cart | Shopper | Add or remove products, adjust quantities and review the order total before checkout. |
| Booking and checkout page | Shopper | Review the order, place it and receive confirmation. |
| Inventory page | Inventory staff | Manage stock levels, review replenishment needs and respond to stockout alerts. |

The planned shopping flow goes from browsing to the cart, then to checkout and confirmation. The admin dashboard will provide an overview for staff. The inventory page will support stock management. The current inventory panel displays simulated quantities and cannot issue replenishment orders.

## Implementation update, 17 December 2026

**Research question.** Does a learned gate improve next-item ranking over an equal blend when both models receive the same sequence and context? Fixed fusion led on all three seeds. Mean full-catalogue test Recall@10 was 35.09% for fixed fusion and 32.39% for adaptive fusion. Bounded gating is implemented and awaits training and evaluation. The earlier 65.78% and 75.38% sampled scores compared different architectures and training budgets. Their 9.60 percentage point difference cannot establish the gate's effect. The historical 27.43% full-catalogue score also predates this protocol.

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

The [validation smoke test](results/grid_v2/283123cfc7a5390b/validation/ablation_grid_results.json) used one epoch, 2,000 randomly selected training examples, 100 randomly selected eligible visitors, 50 novel targets, batch size 128, learning rate 0.0005 and seeds 42, 43 and 44 on CPU. Both models recorded zero hits across all three seeds. The sample is too small to assess the gate. The subsequent ten-epoch Colab study used seeds 42, 43 and 44. See the [comparison and gate diagnostics](Review/project_documentation.md#completed-experiment) for the measurements. Section 5 below supersedes the review copy on which checkpoint the dashboard serves.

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

## 5. Dashboard and catalog

This section covers the review prototype only. The instructions below demonstrate recommendations using the current UI.

Run these commands from the repository root with the raw CSVs, processed mapping and local model weights available. Rebuild the catalog after changes to source data.

```powershell
python -m data.product_catalog
python backend/app.py
```

Open [the local dashboard](http://127.0.0.1:8000/dashboard). The FastAPI service prefers `models/adaptive_sasrec_adaptive_seed42.pt` (the earlier local ten-epoch adaptive model). If absent, it falls back to `models/adaptive_sasrec_adaptive.pt` (one epoch locally). Check [API health](http://127.0.0.1:8000/api/health) for the loaded file, epoch, variant and device. The dashboard displays the epoch after inference. These local weights are separate from the matched Colab study.

### Reproduce a prediction

1. Select **Clear history** between examples. The initial history is empty. Search the catalog by raw ID, internal index (`idx:2760` or `#2760`), category (`cat:1171`), root (`root:1532`), department or demo name. Click the product name or icon to append its raw ID and run inference. Keyboard users can focus the product name and press Enter or Space. Repeated selections count as repeated interactions.
2. Alternatively, enter comma-separated raw IDs from oldest to newest or choose a sample visitor. Samples load up to five recent training items and the latest observed training hour, weekday and action. The visitor ID alone cannot generate recommendations.
3. Set hour, day and last action. After manual edits select **Generate Top-10 Recommendations**. Midnight and Monday both retain their zero encodings. The dashboard sends the selected context across the sequence. The encoder uses the latest observed context.
4. Check the accepted IDs and any skipped unknown IDs. The catalog previews the first three predictions and links to all ten. Editing inputs clears stale results. Late responses cannot overwrite a newer prediction.

`POST /api/recommend` converts raw IDs to internal indices, retains the last 50 valid interactions for scoring and ranks the full catalog. A request with no known ID fails. Supplied context arrays must align with the IDs. Valid hours are 0-23, weekdays 0-6 and events `view`, `addtocart` or `transaction`. The UI calls the latter two Add to Cart and Purchase. For parity with the dashboard, explicitly send Wednesday, hour 15 and View. Omitting the hour array at the API defaults to 12.

### Using the dashboard during a review

Only dotted section headings and technical terms open tooltips. Hover, focus with Tab or tap to read an explanation. Press Escape or tap elsewhere to dismiss it. The hour, weekday, action and search fields have no popups. Product names, IDs, badges and activity counts share one explanation under **Product Catalog Browser**. Use that heading for help before selecting a product. Clicking anywhere on a catalog card, including its ID or category, adds the product to the history and runs a prediction.

| Panel | What the tooltips explain |
| --- | --- |
| Historical benchmark | HitRate@10, NDCG@10, candidate-level decision accuracy and the earlier 100-candidate protocol. Training Users is a plain label. |
| Recommendation | The heading explains ranking, repeat visits and new discoveries. Technical labels explain the model epoch, gate weights, server latency and seven-day demand score. |
| Product catalog | The heading explains raw IDs, internal model indices, root categories and the period covered by activity counts. |
| Inventory | Simulated stock, risk thresholds, safety buffer, reorder point (ROP) and suggested replenishment. |
| Predictive caching | Cache capacity, least recently used (LRU) eviction, forecast-based preloading and the difference in hit rates during offline replay. |

### Historical benchmark banner

The banner shows five figures from the earlier sampled evaluation. See section 3 for the matched full-catalogue comparison. The redesign leaves all reported values and model predictions unchanged.

Smaller labels sit above bold values, with thin dividers between groups and compact comparison badges. At a viewport width of 954 px the heading and all five metrics fit in one 57 px row. Below 860 px the grid uses three columns. At 640 px or less it uses two, with the heading and benchmark protocol each spanning the full width. Browser checks at 320, 375, 641, 768, 860, 954 and 1366 px found no horizontal overflow in the banner.

The banner's hit-rate difference and the cache table's **Hit Gain** use percentage points (pp). For example, a hit rate rising from 40% to 45% gains 5 pp. The cache comparison measures hits, not live Redis response times.

### How to read the cards

- **Personal Care / Category 474 / Root 1452** combines an illustrative department with the observed numeric category and its root. Product names, departments and emojis are assigned for the demo. The model receives IDs and interaction context only.
- **Novel Discovery** means the item was absent from the supplied valid history. **Repeat Interactivity** means it was present. This check uses the whole supplied history even when scoring truncates it to 50. Neither label describes the entire visitor lifetime.
- **7-day demand score: 0.52** displays a saved forecast of 0.52 weighted activity points for this item across all visitors. It is independent of the personal ranking score. It does not mean a 52% purchase probability or 0.52 sales. Dashboard clicks do not update the saved forecast.
- **Score** orders candidate items. The gate meter averages feature-wise sequence weights and displays the complementary context weight. Neither is a calibrated probability. The timer measures backend inference request processing.

`forecasting/forecast_demand.py` gives each daily view 0.1 points, cart addition 1 and transaction 3. For items with at least five interactions and positive recent activity, it uses the last 30 dataset dates, filling missing item dates with zero. It initializes the exponential moving average with the first value, then uses 0.3 times today's score plus 0.7 times the previous average. The saved forecast is seven times the final daily average, rounded to two decimals. The horizon starts after the dataset ends. The API field remains `demand_velocity_7d`. The dashboard displays a zero score as **0.00** and omits the badge only when the forecast is missing.

### Mapping and coverage

`data/product_catalog.py` joins all 235,061 raw IDs to their one-based model indices. It reads the latest category assignment across both item property CSVs and follows parent links in `category_tree.csv`. Of 1,669 tree nodes and 25 roots, the mapped products cover 1,086 categories under 23 roots.

| Products | Display rule |
| ---: | --- |
| 185,246 | Root selects a demo department, its direct branch selects a product type and emoji, category selects a series, and the raw ID distinguishes variants. |
| 49,815 | Missing category. Keep the item ID, unknown category and package icon. |

`data/demo_names.py` supplies the illustrative vocabulary. For example, items 3 and 19 share category 1171 and the Orion Wireless Headphones label. Item 4 shares root 1532 but belongs to category 1038 and displays as Vista Wireless Earbuds. The catalog uses 94 distinct icons including the fallback. Brands, colors and prices remain unset. Names and icons also appear in sample previews, recommendation cards and inventory. Display counts use all 2,756,101 raw events (2,664,312 views, 69,332 cart additions and 22,457 transactions), before training deduplication. The locally generated cache is `data/processed/product_catalog.json`.

Run `python tests/test_backend.py` with local data and weights. With the service running, `node tests/test_catalog_click.cjs` checks rapid clicks, zero-valued context, reset and invalid IDs.

## 6. Dashboard sensitivity tests

The [14 selected histories](Team4B_Demo_Sequences.csv) are successful examples from a screen of 6,092 histories with three to five distinct items and a new next item in the same category. Under the dashboard defaults, 373 of the 6,092 targets appeared in the top ten and 41 ranked first. Selection favors successful cases. These figures are separate from the matched fusion evaluation.

The [7,084 test rows](Team4B_Context_Tests.csv) contain 14 x 24 hours x 7 weekdays x 3 actions = 7,056 original-order predictions plus 28 order checks. Each history was reversed and separately had its first two clicks swapped at Wednesday 15:00, View. The [84 live API checks](Team4B_One_Change.csv) are a subset of those rows, six per history. All 84 matched the batch top ID, original target rank and same-category count.

| Only change from Wednesday 15:00, View, original order | Comparisons | Changed first item | Share |
| --- | ---: | ---: | ---: |
| Hour | 322 | 65 | 20.2% |
| Weekday | 84 | 26 | 31.0% |
| Action | 28 | 2 | 7.1% |
| Click order | 28 | 7 | 25.0% |

These 462 comparisons isolate one change at a time. The other rows include the 14 baselines and combinations of changes. A weekday change can also change the derived weekend flag. A reversal changes which item is most recent.

| Click IDs in order | Single change | Original target | Rank before and after |
| --- | --- | ---: | --- |
| 9271, 199217, 346518 | Hour 15 to 20 | 420255 | 2 to 1 |
| 264604, 364073, 302289 | Wednesday to Thursday | 94121 | 1 to 6 |
| 158905, 140006, 39717 | View to Add to Cart | 351912 | 1 to 2 |
| 366029, 226143, 438484 | Reverse the clicks | 445351 | 1 to outside the top ten |

The CSV tracks the recorded next ID even when the inputs are hypothetical. A miss means that ID fell outside the top ten. Relatedness counts top-ten products with the target's exact numeric category, including repeats. The tests show how rankings respond to inputs. They cannot establish what a visitor would actually do under changed conditions, general feature importance or an accuracy gain from adaptive gating.
