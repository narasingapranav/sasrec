# Project Document

## Adaptive AI-Driven E-commerce Recommendation, Demand Forecasting, Inventory Management and Predictive Caching System

**Core research title:** Adaptive Context Fusion for Sequential Recommendation

**Domain:** Artificial Intelligence, Deep Learning, Sequential Recommendation Systems, Predictive Analytics, Intelligent E-commerce Systems

**Project type:** Final-year project (team of three)

**Current implementation, 17 December 2026.** The [updated project documentation](project_documentation.md) supersedes the historical preprocessing, evaluation and benchmark descriptions below. Removing 460 duplicates left 199,983 retained visitors, 120,372 training and evaluation users, and 742,089 training pairs. The matched three-seed fixed versus adaptive pilot verified execution only. Neither variant recorded a hit on 100 validation users. Full training is pending.

**Historical snapshot:** 8 November 2026

**Document status convention:**
- **Implemented and executed:** code was run and output was observed.
- **Smoke-tested:** basic behaviour and tensor shapes were checked.
- **Planned:** not implemented yet.

Do not report planned work as completed.

---

## 1. Project Overview

### 1.1 Summary

This project builds an intelligent e-commerce system with five connected parts:

1. A **sequential recommendation model** (SASRec) that predicts the next product a user will interact with.
2. A **context-fusion extension** that adds temporal and behavioural context (hour, weekday, weekend, event type) through a **learnable adaptive gate**. This is the central research contribution.
3. A **demand forecasting** module that predicts product-level demand from historical interactions.
4. An **inventory intelligence** module that flags stockout risks and suggests replenishment, using simulated stock and lead-time assumptions.
5. A **predictive caching** module that preloads likely-requested products into Redis and is compared against conventional cache policies.

A backend API and a lightweight frontend make the integrated system demonstrable.

### 1.2 Problem Statement

Conventional recommendation approaches may:
- not fully model the order of a user's interactions,
- underuse contextual signals such as time and event type,
- not adapt how much weight is given to sequential behaviour versus context for each prediction.

Separately, recommendation, demand forecasting, inventory decisions and caching are often built as disconnected functions. This project connects them.

### 1.3 Main Research Question

> Can a sequential recommendation model improve next-item prediction by adaptively combining a user's sequential behaviour with temporal and behavioural context?

### 1.4 Supporting Questions

1. Do contextual features improve recommendation quality over a SASRec baseline?
2. Can a learnable gate determine the relative importance of sequential and contextual representations?
3. Can historical product interactions support product-level demand forecasting?
4. Can demand predictions support stockout-risk identification and replenishment suggestions?
5. Can predicted request frequency improve caching performance compared with conventional policies?

### 1.5 Objectives

| ID | Objective | Measure of success |
|---|---|---|
| O1 | Sequential recommendation with SASRec | Fair Recall@10, HitRate@10, NDCG@10 against popularity |
| O2 | Adaptive context fusion with a learnable gate | Comparison and ablations on the same protocol |
| O3 | Product-level demand forecasting | MAE, RMSE, WAPE, MASE against naive baselines |
| O4 | Inventory intelligence | Stockout flags and replenishment suggestions, with simulated stock |
| O5 | Predictive caching with Redis | Hit ratio, miss ratio, latency, database query reduction versus LRU, LFU and popularity |

### 1.6 Scope

**In scope**
- Preprocessing of RetailRocket interaction data
- SASRec implementation and training on CPU
- Context encoder, adaptive gate and fused model
- Fair evaluation protocol with popularity baseline
- Daily demand aggregation and forecasting
- Simulated inventory and reorder logic
- Predictive caching simulation and a Redis demonstration
- Backend APIs, a minimal customer page and an admin dashboard (teammates)
- Test suite and final report

**Out of scope**
- Real warehouse stock data (not in the dataset)
- Real payment, shipping or order fulfilment
- Production-scale deployment, authentication, or multi-tenant security
- Commercial-grade UI design
- Claims that views or add-to-cart events are confirmed sales

---

## 2. Dataset

### 2.1 RetailRocket Dataset

RetailRocket is the primary real-world interaction dataset. Source: Kaggle (`retailrocket/ecommerce-dataset`).

**Raw files**

| File | Purpose |
|---|---|
| `events.csv` | User interaction events (view, addtocart, transaction) |
| `item_properties_part1.csv` | Product property snapshots (part 1) |
| `item_properties_part2.csv` | Product property snapshots (part 2) |
| `category_tree.csv` | Category hierarchy |

**Dataset statistics**

| Metric | Value |
|---|---|
| Total interactions | 2,756,101 |
| Unique users (visitors) | 1,407,580 |
| Unique items | 235,061 |
| View events | 2,664,312 |
| Add-to-cart events | 69,332 |
| Transaction events | 22,457 |

**Event weights used in preprocessing**

| Event | Meaning | Weight |
|---|---|---|
| view | User viewed a product | 1 |
| addtocart | User added a product to cart | 2 |
| transaction | User completed a purchase | 3 |

The weights are computed during preprocessing but are **not yet used** by the SASRec training objective. A decision on their use is required (see Section 9).

### 2.2 Dataset Limitations and Safeguards

- RetailRocket has **no warehouse stock-on-hand values**. Inventory experiments use simulated stock, clearly labelled.
- Views and add-to-cart events are **not completed sales**. Transactions are the closest signal to completed purchases.
- The data is highly sparse; many users have very short histories.
- Learned statistics (such as popularity) must be computed from **training data only** to avoid leakage.

### 2.3 Preprocessing Results (Implemented and Executed)

| Item | Value |
|---|---|
| Eligible users | 200,028 |
| Training interactions | 942,501 |
| Average training sequence length | 4.71 |
| Maximum training sequence length | 7,755 |
| Users with at least two training interactions | 120,416 |
| Users with exactly one training interaction | 79,612 |
| 99th percentile training sequence length | 36 |
| Maximum sequence length used by SASRec | 50 |

**Split strategy (per user, chronological):** all events except the last two go to training; the second-last event is validation; the last event is test. Users need at least three total events.

---

## 3. Technology Stack

### 3.1 Development Environment

| Item | Value |
|---|---|
| Operating system | Windows |
| Shell | Windows CMD (use exact commands) |
| Python | 3.13.5 |
| Deep learning | PyTorch 2.15.0+cpu |
| Training hardware | CPU only |
| IDE | Google Antigravity |
| Version control | Git and GitHub (recommended) |

### 3.2 Libraries

| Area | Libraries |
|---|---|
| Data handling | pandas, NumPy |
| Machine learning | PyTorch, scikit-learn |
| Forecasting | LightGBM or XGBoost (statsmodels optional for baselines) |
| Visualisation | Matplotlib |
| Backend | FastAPI, Uvicorn |
| Cache | Redis (via Docker or WSL), redis-py client |
| Testing | pytest (to be added to the environment) |
| Frontend | Lightweight web frontend (teammate's choice, for example HTML, CSS and JavaScript or a small React app) |
| Database | Teammate's choice (for example SQLite for development, PostgreSQL if available) |

### 3.3 Hardware Constraint

Training runs on CPU. Design choices (batch size, subsets for debugging, batched evaluation) must respect this. Three earlier CPU attempts with batch sizes 128, 1024 and 4096 were stopped because the pipeline was too slow. Optimising the DataLoader and sampling is a required early task.

---

## 4. Requirements

### 4.1 Functional Requirements

| ID | Requirement |
|---|---|
| FR-01 | The system shall preprocess RetailRocket events into chronologically ordered user sequences. |
| FR-02 | The system shall map original product IDs to contiguous IDs (1 to 235,061), reserving 0 for padding. |
| FR-03 | The system shall train a SASRec model that scores all items for a user sequence. |
| FR-04 | The system shall compute contextual representations from hour, weekday, weekend and event type. |
| FR-05 | The system shall fuse sequential and contextual representations with a learnable gate. |
| FR-06 | The system shall evaluate models with repeat-aware and novel-item protocols. |
| FR-07 | The system shall compute a popularity baseline from training data only. |
| FR-08 | The system shall produce top-10 next-item recommendations for a given user. |
| FR-09 | The system shall aggregate daily product-level interactions and forecast demand. |
| FR-10 | The system shall compute reorder points, safety stock and stockout-risk flags from simulated stock. |
| FR-11 | The system shall simulate cache policies (LRU, LFU, popularity, predictive) on a request stream. |
| FR-12 | The system shall load predicted products into Redis and report hit and miss statistics. |
| FR-13 | The backend shall expose recommendation, product, forecast, inventory and cache-statistics endpoints. |
| FR-14 | The frontend shall show the customer page, admin dashboard and system view. |
| FR-15 | Every result shall be saved to disk in a reproducible format (JSON or CSV). |

### 4.2 Non-Functional Requirements

| ID | Requirement | Target |
|---|---|---|
| NFR-01 | Reproducibility | Fixed random seeds; one command reproduces each result table |
| NFR-02 | Leakage prevention | Test data never used for popularity, tuning or model selection |
| NFR-03 | Fairness of comparison | All models use the same split, candidates and metrics |
| NFR-04 | Training feasibility on CPU | A full training epoch completes within a time budget agreed by the team (record actual time) |
| NFR-05 | API latency (recommendation) | Target under 500 ms per request on the development machine, excluding cold start |
| NFR-06 | Cache latency demonstration | Measured and reported with and without Redis |
| NFR-07 | Transparency | Simulated values labelled in code, UI and report |
| NFR-08 | Maintainability | Modules separated by folder; existing working code preserved when changed |
| NFR-09 | Documentation | README, assumptions file, API contract and report kept current |

### 4.3 Data Requirements

- Input: RetailRocket CSV files in `data/raw/`.
- Processed data: `data/processed/` (sequences, item mapping, metadata, forecast tables).
- Simulated data: generated by a documented script and stored under `data/simulated/`.

---

## 5. System Architecture

### 5.1 End-to-End Flow

```
RetailRocket CSVs
      |
      v
Preprocessing ----------------------------> sequences.jsonl, item_mapping.json, metadata.json
      |
      +--> Recommendation
      |       SASRec (h_s) + Context Encoder (h_c)
      |       -> Adaptive Gate -> fused h_f -> item scores -> top-10
      |
      +--> Demand Forecasting
      |       daily aggregation -> lag features -> forecasts
      |
      +--> Inventory Intelligence (simulated stock + lead times)
      |       reorder points -> stockout flags -> replenishment suggestions
      |
      +--> Predictive Caching
              forecast / request frequency -> Redis preload -> hit/miss stats

Backend (FastAPI) exposes all of the above -> Frontend (customer page, admin dashboard, system view)
```

### 5.2 Architecture Principles

- **Separation of concerns:** each module can run on its own from the command line.
- **Shared contracts:** product IDs, file formats and API responses follow `docs/API_CONTRACT.md`.
- **Research first:** the recommendation model is evaluated before the supporting modules are built on top of it.

---

## 6. Project Structure

```
adaptive-ecommerce-system/
├── data/
│   ├── raw/                     # RetailRocket CSV files (not committed to Git)
│   ├── processed/               # sequences.jsonl, item_mapping.json, metadata.json
│   └── simulated/               # simulated stock, lead times (labelled)
├── recommendation/
│   ├── preprocessing.py         # cleaning, features, sequences, ID mapping, split
│   ├── dataset.py               # PyTorch dataset, negative sampling
│   ├── sasrec.py                # SASRec architecture (unchanged baseline)
│   ├── context_sasrec.py        # context encoder + adaptive gate (new)
│   ├── train.py                 # training loop, checkpoints per epoch
│   ├── evaluate.py              # repeat-aware and novel-item evaluation
│   ├── popularity.py            # popularity baseline (training data only)
│   ├── diagnose.py              # diagnostics
│   ├── check_repeats.py         # repeated-target analysis
│   └── check_novel.py           # novel-target analysis
├── forecasting/
│   ├── aggregate.py             # daily product-level aggregation
│   ├── baselines.py             # moving average, seasonal naive
│   ├── features.py              # lag and rolling features
│   ├── train_forecast.py        # LightGBM/XGBoost training
│   └── metrics.py               # MAE, RMSE, WAPE, MASE
├── inventory/
│   ├── simulate_stock.py        # simulated stock and lead times
│   ├── reorder.py               # reorder points, safety stock
│   └── alerts.py                # stockout flags, replenishment suggestions
├── caching/
│   ├── policies.py              # LRU, LFU, popularity, predictive
│   ├── simulate_cache.py        # offline replay on request stream
│   └── redis_demo.py            # Redis preload and latency measurement
├── backend/
│   ├── main.py                  # FastAPI app entry point
│   ├── routes/                  # recommend, products, forecast, inventory, cache
│   ├── services/                # model loading, inference, Redis access
│   └── db/                      # database models and access (teammate)
├── frontend/                    # customer page, admin dashboard, system view (teammate)
├── models/
│   └── *.pt                     # checkpoints (sasrec_baseline.pt, context models)
├── results/
│   └── *.json                   # evaluation outputs, comparison tables
├── tests/
│   ├── test_sasrec.py           # smoke test (passed)
│   ├── test_preprocessing.py
│   ├── test_evaluate.py
│   ├── test_gate.py
│   ├── test_forecast.py
│   ├── test_inventory.py
│   ├── test_cache.py
│   └── test_api.py
├── notebooks/                   # exploration only; not used for final results
├── docs/
│   ├── PROJECT_HANDOVER.md      # full handover (copy of summary)
│   ├── PROJECT_DOCUMENT.md      # this document
│   ├── API_CONTRACT.md          # endpoints and JSON formats
│   ├── ASSUMPTIONS.md           # simulated-data assumptions
│   └── REPORT/                  # final report drafts
├── requirements.txt
├── README.md
└── .venv/                       # local virtual environment (not committed)
```

### 6.1 Current Repository Status

| File | Status |
|---|---|
| `recommendation/preprocessing.py` | Implemented and executed |
| `recommendation/dataset.py` | Implemented and smoke-tested |
| `recommendation/sasrec.py` | Implemented and smoke-tested |
| `recommendation/train.py` | Implemented; one epoch executed; per-epoch checkpoints added |
| `recommendation/evaluate.py` | Corrected protocol implemented; corrected evaluation executed for popularity; SASRec full evaluation pending on CPU |
| `recommendation/diagnose.py` | Popularity implementation aligned; rerun pending |
| `recommendation/check_repeats.py` | Executed |
| `recommendation/check_novel.py` | Executed |
| `tests/test_sasrec.py` | Passed |
| `models/sasrec_baseline.pt` | Saved (one epoch) |
| `context_sasrec.py`, forecasting, inventory, caching | Not implemented |

---

## 7. Module Specifications

### 7.1 Preprocessing

**Purpose:** convert raw events into clean, ordered sequences.

**Steps**
1. Load `events.csv`; remove rows with missing required fields.
2. Keep only view, addtocart and transaction events.
3. Convert millisecond Unix timestamps to datetime.
4. Derive hour, weekday and weekend indicator.
5. Assign event weights (view=1, addtocart=2, transaction=3).
6. Sort each visitor's events chronologically.
7. Map item IDs to contiguous IDs 1 to 235,061 (0 = padding).
8. Keep users with at least three events.
9. Split: training (all but last two), validation (second-last), test (last).

**Outputs:** `sequences.jsonl`, `item_mapping.json`, `metadata.json`.

### 7.2 SASRec (Baseline)

**Purpose:** learn next-item prediction from ordered interactions.

**Architecture:** item embeddings (64 dimensions) + positional embeddings, 2 Transformer blocks, 2 attention heads, feed-forward dimension 256, dropout 0.2, causal and padding masks, layer normalisation. Maximum sequence length 50. Scores all 235,061 items.

**Training:** BPR loss, `mean(softplus(negative_score - positive_score))`; Adam with learning rate 0.001; gradient clipping at norm 5; batch size tuned for CPU.

### 7.3 Context Encoder and Adaptive Gate (Core Contribution, Planned)

**Context inputs (per input position):** hour of day, day of week, weekend indicator, event type (view, addtocart, transaction).

**Encoder:** embeddings for each context field, combined into a contextual representation h_c per position.

**Gate:**

```
g   = sigmoid(W_g [h_s ; h_c] + b_g)
h_f = g ⊙ h_s + (1 − g) ⊙ h_c
```

- h_s: SASRec sequential representation
- h_c: contextual representation
- g: learned gate (per dimension, unless the team decides otherwise)
- h_f: fused representation used to score items

**Leakage rule:** only context from input positions is used. The target event's own hour and event type are never used to predict the target.

**Research caution:** gated context fusion is a proposed mechanism, not a proven novel idea. The literature review must establish the gap, and the novelty claim is limited to the architecture, context signals, training and evaluation design, and demonstrated results.

### 7.4 Evaluation Protocol

**Experiment A: repeat-aware next-item prediction**
- Users: all 120,416 eligible users.
- History is not masked; repeat items are allowed.
- Metrics: Recall@10, NDCG@10, HitRate@10.

**Experiment B: novel-item recommendation**
- Users: 56,281 users whose test target is not in training-plus-validation history.
- History is masked; the candidate list is backfilled from the popularity ranking until 10 eligible items are found.
- Reported separately from Experiment A.

**Popularity baseline:** computed from training interactions only.

**Model selection:** validation split only. The test split is used once for final reporting.

### 7.5 Demand Forecasting (Planned)

- Aggregate interactions to daily counts per product, keeping views, add-to-cart and transactions as separate series.
- Restrict to products with enough history.
- Baselines: moving average, seasonal naive.
- Stronger model: LightGBM or XGBoost with lag and rolling-window features.
- Metrics: MAE, RMSE, WAPE, MASE on the test period.
- Output: per-product forecast table.

### 7.6 Inventory Intelligence (Planned)

- Simulated starting stock = forecast demand over a cover period, multiplied by a documented factor.
- Simulated supplier lead time per product or category, and a safety-stock factor.
- Reorder point = average demand over lead time + safety stock.
- Stockout-risk flag when simulated stock falls below the reorder point.
- Replenishment quantity suggestion.
- Simulation over the test period: stockouts with and without the suggestions.

### 7.7 Predictive Caching (Planned)

- **Offline simulation:** replay the test-period request stream against LRU, LFU, popularity and predictive policies with a fixed cache size.
- Predictive policy: keep the top-k products by forecast demand or request frequency.
- Metrics: hit ratio, miss ratio, simulated database query reduction.
- **Live demo:** load selected products into Redis; measure response latency with and without the cache.

### 7.8 Backend (Teammate)

Endpoints are defined in `docs/API_CONTRACT.md`. Model, forecasts and product metadata are loaded at startup.

### 7.9 Frontend (Teammate)

- Customer page: catalogue, search, product details, personalised recommendations.
- Admin dashboard: forecasts, stockout alerts, replenishment suggestions (simulated labels visible).
- System view: cache hit/miss ratio, latency, frequently requested products.

---

## 8. Inputs and Outputs

| Module | Inputs | Outputs |
|---|---|---|
| Preprocessing | `events.csv`, item properties (optional), category tree | `sequences.jsonl`, `item_mapping.json`, `metadata.json` |
| SASRec training | `sequences.jsonl`, config (epochs, batch size, learning rate) | `models/*.pt` checkpoints, training log |
| Context-SASRec training | sequences with context fields, config | `models/context_*.pt`, training log |
| Evaluation | checkpoint, split name (`validation` or `test`), popularity counts | `results/*_evaluation.json` (Recall@10, NDCG@10, HitRate@10, hits, counts) |
| Recommendation (inference) | user ID or event sequence, checkpoint, item mapping | top-10 product IDs with scores |
| Demand forecasting | daily aggregates | forecast table per product, error metrics |
| Inventory | forecasts, simulated stock, lead times, safety factor | reorder points, stockout flags, replenishment suggestions |
| Caching simulation | test request stream, forecasts, cache size, policy | hit ratio, miss ratio, query reduction per policy |
| Redis demo | selected product IDs, sample requests | hit/miss counts, latency measurements |
| Backend API | HTTP requests | JSON responses per API contract |
| Frontend | API responses | rendered pages and dashboards |

### 8.1 Example Output Formats

**Recommendation response**

```json
{
  "visitor_id": 123456,
  "recommendations": [
    {"item_id": 2184, "score": 7.31, "rank": 1},
    {"item_id": 9921, "score": 6.84, "rank": 2}
  ],
  "model": "context_sasrec_gate",
  "checkpoint": "models/context_sasrec_gate_seed42.pt"
}
```

**Stockout alert (simulated stock)**

```json
{
  "item_id": 2184,
  "current_simulated_stock": 14,
  "reorder_point": 22,
  "lead_time_days": 5,
  "stockout_risk": true,
  "suggested_order_quantity": 40,
  "data_label": "SIMULATED"
}
```

**Evaluation result**

```json
{
  "model": "sasrec_baseline",
  "split": "test",
  "task": "repeat_aware",
  "users": 120416,
  "recall_at_10": 0.0014449907,
  "ndcg_at_10": 0.0009388642,
  "hits": 174
}
```

---

## 9. Design Decisions to Make and Record

| Decision | Options | Recommendation | Where recorded |
|---|---|---|---|
| Use of event weights | Loss weighting, or context only | Test both; report the choice | `docs/ASSUMPTIONS.md` |
| Gate granularity | Per dimension or per position | Start per dimension | Report methodology |
| Forecast target | Views, cart adds, transactions | Report each; transactions as primary sales proxy | Report methodology |
| Simulated stock rules | Cover period, safety factor, lead time | Fixed, documented values; sensitivity check | `docs/ASSUMPTIONS.md` |
| Cache size | Fixed fraction of catalogue | Fixed size used for all policies | Report methodology |
| Evaluation candidates | Full catalogue or sampled | Full catalogue for final results | Report methodology |

---

## 10. Use Cases

### 10.1 Actors

| Actor | Description |
|---|---|
| Customer | Browses the catalogue and receives recommendations |
| Administrator | Monitors forecasts, stockout alerts and replenishment suggestions |
| ML Developer (you) | Trains, evaluates and runs experiments |
| Backend Service | Loads models and serves API requests |
| Redis Cache | Stores preloaded product data |
| Evaluator / Examiner | Reviews results, reproduces experiments |

### 10.2 Use Case Summary

| ID | Use case | Primary actor |
|---|---|---|
| UC-01 | Preprocess RetailRocket data | ML Developer |
| UC-02 | Train SASRec baseline | ML Developer |
| UC-03 | Evaluate model on validation and test | ML Developer |
| UC-04 | Train context-fusion model with gate | ML Developer |
| UC-05 | Run ablation experiments | ML Developer |
| UC-06 | Get personalised recommendations | Customer |
| UC-07 | Browse product details | Customer |
| UC-08 | View demand forecasts | Administrator |
| UC-09 | View stockout alerts and replenishment suggestions | Administrator |
| UC-10 | Run cache policy simulation | ML Developer |
| UC-11 | Preload products into Redis and view cache statistics | Administrator |
| UC-12 | Reproduce all results | Examiner |

### 10.3 Detailed Use Cases

**UC-01: Preprocess RetailRocket data**
- **Precondition:** raw CSVs in `data/raw/`.
- **Main flow:** run the preprocessing command; the system cleans, derives features, maps IDs, splits and writes processed files.
- **Postcondition:** processed files exist; metadata records counts matching Section 2.3.
- **Exception:** missing file or missing required column stops the run with a clear error message.

**UC-02: Train SASRec baseline**
- **Precondition:** processed sequences exist.
- **Main flow:** start training with a config; the system saves a checkpoint each epoch and logs loss.
- **Postcondition:** checkpoints saved; training log written.
- **Exception:** out-of-memory or interrupted run resumes from the last saved checkpoint.

**UC-03: Evaluate model on validation and test**
- **Precondition:** a checkpoint and processed data exist.
- **Main flow:** the system computes repeat-aware and novel-item metrics for the chosen split and writes a JSON result.
- **Postcondition:** result file written; validation used for selection, test reported once.
- **Exception:** split name not `validation` or `test` causes a validation error.

**UC-04: Train context-fusion model with gate**
- **Precondition:** sequences include context fields.
- **Main flow:** the system trains the context encoder, gate and SASRec branch jointly; it logs gate statistics.
- **Postcondition:** checkpoint and gate statistics saved.

**UC-05: Run ablation experiments**
- **Main flow:** train and evaluate each variant (concatenation, gate, no context, no gate) over three seeds; generate a comparison table.
- **Postcondition:** comparison table with mean and spread.

**UC-06: Get personalised recommendations**
- **Precondition:** backend running; model loaded.
- **Main flow:** customer opens the customer page; the frontend requests `/recommend/{visitor_id}`; the backend returns the top-10 products; the page displays them.
- **Alternative flow:** user with no history receives popularity-based recommendations, clearly labelled.
- **Exception:** unknown visitor returns a clear empty or fallback response, not an error page.

**UC-07: Browse product details**
- **Main flow:** the customer selects a product; the frontend requests `/products/{id}`; details are shown.
- **Exception:** unknown product ID returns a 404-style response.

**UC-08: View demand forecasts**
- **Precondition:** forecast table generated.
- **Main flow:** the administrator selects a product; the dashboard shows the forecast with actuals and error metrics.

**UC-09: View stockout alerts and replenishment suggestions**
- **Precondition:** inventory module has run.
- **Main flow:** the dashboard lists products at stockout risk with suggested order quantities, each marked as simulated.

**UC-10: Run cache policy simulation**
- **Main flow:** the researcher selects a cache size and policies; the system replays the test request stream and writes hit and miss statistics.
- **Postcondition:** comparison table saved in `results/`.

**UC-11: Preload products into Redis and view cache statistics**
- **Precondition:** Redis running.
- **Main flow:** the administrator triggers preloading of the top-k predicted products; the system reports hits, misses and latency on the system view.
- **Exception:** Redis unavailable returns a clear error and the system falls back to the database.

**UC-12: Reproduce all results**
- **Main flow:** the examiner runs the reproduction command in the README; the system regenerates the tables in `results/` from the same seeds and data.
- **Postcondition:** tables match the report, within any stated tolerance from non-deterministic hardware.

---

## 11. Test Cases

### 11.1 Test Levels

| Level | Purpose | Tools |
|---|---|---|
| Unit | Single functions (preprocessing steps, gate maths, metrics) | pytest |
| Integration | Modules working together (preprocessing to dataset to model) | pytest |
| System | End-to-end experiment and API flow | Script runs, API client |
| Acceptance | Use cases from the customer and admin viewpoint | Manual checklist |
| Regression | Previously passing results still reproduce | Saved JSON comparison |

### 11.2 Preprocessing Tests

| ID | Description | Input | Expected result |
|---|---|---|---|
| TC-P01 | Remove rows with missing required fields | Event row with empty `itemid` | Row dropped; count logged |
| TC-P02 | Keep only supported event types | Row with event `"comment"` | Row dropped |
| TC-P03 | Convert millisecond timestamp | `1438968000000` | Correct UTC datetime |
| TC-P04 | Derive hour, weekday, weekend | Saturday 14:00 timestamp | hour=14, weekday=5, weekend=1 |
| TC-P05 | Assign event weights | view, addtocart, transaction | 1, 2, 3 |
| TC-P06 | Chronological ordering | Shuffled events for one visitor | Sorted ascending by timestamp |
| TC-P07 | ID mapping range | All item IDs | Contiguous 1..235,061; 0 unused by items |
| TC-P08 | Minimum history filter | User with 2 events | User excluded |
| TC-P09 | Split correctness | User with 5 events | 3 training, 1 validation, 1 test |
| TC-P10 | Full-run counts | Full dataset | Matches Section 2.3 counts |

### 11.3 Dataset and Model Tests

| ID | Description | Input | Expected result |
|---|---|---|---|
| TC-D01 | Skip users with fewer than two training interactions | User with 1 training event | Not in dataset |
| TC-D02 | Prefix-next-item examples | Sequence A, B, C | Examples (A→B), (A,B→C) |
| TC-D03 | Left-padding to length 50 | Sequence of length 3 | Shape [50]; zeros at start |
| TC-D04 | Negative sample is not the positive | Any example | Negative ≠ positive item |
| TC-D05 | SASRec output shape | Batch of 4 sequences | Representation [4, 64] |
| TC-D06 | Catalogue scoring shape | Batch of 4 | Scores [4, 235061] |
| TC-D07 | Padding item not recommended | Any user | Item 0 never in top-10 |
| TC-D08 | Gate output range | Any input | g in (0, 1) per dimension |
| TC-D09 | Fusion formula | Known h_s, h_c, g | h_f = g*h_s + (1-g)*h_c exactly |
| TC-D10 | Gate with context removed | Context set to zero | Output equals sequential branch behaviour (documented) |
| TC-D11 | No leakage of target context | Target event context modified | Prediction unchanged |

### 11.4 Evaluation Tests

| ID | Description | Input | Expected result |
|---|---|---|---|
| TC-E01 | Repeat-aware keeps history | Target is a repeat item | Target can appear in top-10 |
| TC-E02 | Novel-item masks history | Any user | No previously interacted item in top-10 |
| TC-E03 | Novel user filter | User whose target is in history | Excluded from novel task |
| TC-E04 | Backfill to 10 candidates | Popular items mostly seen | Still returns 10 eligible candidates |
| TC-E05 | Popularity uses training only | Test interactions altered | Popularity counts unchanged |
| TC-E06 | Recall@10 hand check | 2 users, known top-10 | Recall matches hand calculation |
| TC-E07 | NDCG@10 hand check | Known rank of target | NDCG matches formula |
| TC-E08 | Split name validation | `--split train` | Error message; no result written |
| TC-E09 | Validation history | Split = validation | History = train_items only |
| TC-E10 | Test history | Split = test | History = train + validation |
| TC-E11 | Reproducibility | Same seed twice | Identical metrics (within floating-point tolerance) |
| TC-E12 | Result file written | Completed evaluation | JSON file exists with required keys |

**Reference values (for regression check, Section 14):**

| Result | Recall@10 | NDCG@10 | Hits |
|---|---|---|---|
| Popularity, repeat-aware, test | 0.0061868855 | 0.0034714614 | 745 / 120,416 |
| Popularity, novel-item, test | 0.0028784137 | 0.0013779202 | 162 / 56,281 |
| SASRec (1 epoch), repeat-aware, test | 0.0014449907 | 0.0009388642 | 174 / 120,416 |
| SASRec (1 epoch), novel-item, test | 0.0000533040 | 0.0000193688 | 3 / 56,281 |

### 11.5 Forecasting Tests (Planned)

| ID | Description | Input | Expected result |
|---|---|---|---|
| TC-F01 | Daily aggregation | Events across two days | Correct daily counts per item |
| TC-F02 | Separate series | Views and transactions | Stored as separate columns |
| TC-F03 | Lag features | Series 1..7 | Lag-1 equals previous day |
| TC-F04 | No future leakage in features | Rolling mean at day t | Uses only days before t |
| TC-F05 | Metric correctness | Known actual and forecast | MAE, RMSE, WAPE, MASE match hand values |
| TC-F06 | Baseline comparison | Test period | Table includes naive baselines |

### 11.6 Inventory Tests (Planned)

| ID | Description | Input | Expected result |
|---|---|---|---|
| TC-I01 | Reorder point formula | Demand 5/day, lead time 4 days, safety 6 | Reorder point = 26 |
| TC-I02 | Stockout flag trigger | Stock below reorder point | stockout_risk = true |
| TC-I03 | No flag above threshold | Stock above reorder point | stockout_risk = false |
| TC-I04 | Order quantity | Demand and cover period known | Quantity matches formula |
| TC-I05 | Simulated label present | Any alert | data_label = "SIMULATED" |
| TC-I06 | Non-negative stock | Simulation run | Stock never below zero |

### 11.7 Caching Tests (Planned)

| ID | Description | Input | Expected result |
|---|---|---|---|
| TC-C01 | LRU eviction | Cache size 2, requests A B C | A evicted |
| TC-C02 | LFU eviction | Frequencies A=3, B=1, C=2 | B evicted when full |
| TC-C03 | Hit and miss counting | Known sequence | Counts match hand calculation |
| TC-C04 | Predictive policy selection | Forecast ranking | Top-k loaded |
| TC-C05 | Same stream across policies | Fixed test stream | Identical request count for every policy |
| TC-C06 | Redis preload | Top-k product IDs | Keys present in Redis |
| TC-C07 | Redis unavailable | Redis stopped | Clear error; fallback to database |

### 11.8 Backend and API Tests (Teammate, with ML support)

| ID | Endpoint | Test | Expected result |
|---|---|---|---|
| TC-A01 | GET `/recommend/{visitor_id}` | Known visitor | 200; 10 items; ranks 1..10 |
| TC-A02 | GET `/recommend/{visitor_id}` | Unknown visitor | 200 with fallback flag, or documented empty response |
| TC-A03 | GET `/recommend/{visitor_id}` | Matches evaluation script for same user | Same top-10 |
| TC-A04 | GET `/products/{id}` | Valid ID | 200 with product fields |
| TC-A05 | GET `/products/{id}` | Invalid ID | 404 |
| TC-A06 | GET `/forecast/{product_id}` | Valid product | Forecast values; data_label present |
| TC-A07 | GET `/inventory/alerts` | Run after inventory module | List of alerts with SIMULATED label |
| TC-A08 | GET `/cache/stats` | After simulated requests | Hit ratio, miss ratio returned |
| TC-A09 | Any endpoint | Malformed input | 422 or 400 with a clear message |

### 11.9 Frontend and Acceptance Tests

| ID | Scenario | Expected result |
|---|---|---|
| TC-U01 | Open customer page and search a product | Matching products displayed |
| TC-U02 | Open a product | Details displayed; recommendations shown |
| TC-U03 | Admin opens dashboard | Forecasts, alerts and suggestions visible |
| TC-U04 | Simulated values | Every simulated figure is labelled |
| TC-U05 | System view | Cache statistics update after requests |
| TC-U06 | Layout on a laptop screen | No overlapping elements; readable text |

### 11.10 System and Regression Tests

| ID | Scenario | Expected result |
|---|---|---|
| TC-S01 | Clean clone, follow README | Project runs without manual edits beyond data download |
| TC-S02 | Full reproduction command | Result tables regenerated |
| TC-S03 | Regression of popularity and SASRec numbers | Matches reference values in TC-E section |
| TC-S04 | Backend and model together | Recommendation endpoint returns results within latency target |

---

## 12. Build Prompts for Google Antigravity

Use these prompts with the Antigravity agent, one at a time. Before each prompt, tell the agent to read `docs/PROJECT_HANDOVER.md` and `docs/PROJECT_DOCUMENT.md`. Ask it to show a summary and diff before applying changes, and to preserve existing working code.

**General rules to include in every session**
> Read docs/PROJECT_HANDOVER.md and docs/PROJECT_DOCUMENT.md first. Do not assume any file is already changed; inspect it. Preserve working code and make incremental changes. Use Windows CMD commands. Label any simulated data. Do not report anything as passed unless you have shown the execution output.

**Prompt 1: Inspect the evaluation code**
> Inspect recommendation/evaluate.py and recommendation/diagnose.py. Do not change anything. Summarise how repeat-aware and novel-item evaluation are computed, whether history is masked correctly, and whether the popularity baseline uses training data only. List any issues you find.

**Prompt 2: Fix popularity baseline**
> Create recommendation/popularity.py that computes item popularity from training interactions only and returns a ranked list. For novel-item evaluation, backfill candidates until 10 eligible items are found after excluding the user's history. Update evaluate.py and diagnose.py to import it. Show the diff before applying.

**Prompt 3: Run corrected evaluation**
> Run the corrected evaluation for the popularity baseline on the validation split and then the test split. Print the output and save JSON results to results/. Do not change any code in this step.

**Prompt 4: Speed up CPU training**
> In recommendation/train.py and dataset.py, set num_workers to 0, vectorise negative sampling, and add an option to train on a fraction of users for debugging. Keep the full-data path unchanged. Explain the expected speed effect.

**Prompt 5: Batched catalogue evaluation**
> Modify the scoring in evaluate.py so that the 235,061-item catalogue is scored in batches and top-10 is taken with torch.topk. Confirm results on a 1,000-user subset match the previous implementation.

**Prompt 6: Write unit tests for preprocessing**
> Create tests/test_preprocessing.py covering TC-P01 to TC-P09 in docs/PROJECT_DOCUMENT.md. Use small hand-made CSV fixtures. Run pytest and show the output.

**Prompt 7: Write evaluation tests**
> Create tests/test_evaluate.py covering TC-E01 to TC-E12 from docs/PROJECT_DOCUMENT.md. Include hand-calculated examples for Recall@10 and NDCG@10. Run pytest and show the output.

**Prompt 8: Add context features**
> In preprocessing.py, keep hour, weekday, weekend and event type for each event in the sequences. Update dataset.py to return context ids aligned with input positions only. Do not include the target event's context. Add tests TC-D11 for leakage.

**Prompt 9: Implement the context encoder and gate**
> Create recommendation/context_sasrec.py with: a context encoder that embeds hour, weekday, weekend and event type into h_c per position; the SASRec sequential representation h_s; the gate g = sigmoid(W_g [h_s ; h_c] + b_g); and the fused h_f = g * h_s + (1 - g) * h_c used to score items. Do not modify sasrec.py. Add tests TC-D08 and TC-D09 and run them.

**Prompt 10: Add ablation variants**
> Add configuration flags to context_sasrec.py for: concatenation fusion, gate on, gate off, context off. Make train.py accept these flags and save checkpoints named by variant and seed.

**Prompt 11: Run the experiment grid**
> Write a script experiments/run_grid.py that trains and evaluates each variant (popularity, SASRec, concatenation, gate, gate without context, context without gate) for seeds 42, 43 and 44 on the validation split. Save results to results/grid_validation.json. Do not run test evaluation in this step.

**Prompt 12: Final test evaluation**
> Using the model and configuration chosen on validation, run test evaluation once for each variant. Save results to results/grid_test.json and generate a comparison table with mean and standard deviation across seeds.

**Prompt 13: Forecasting aggregation**
> Create forecasting/aggregate.py that builds daily product-level counts of views, add-to-cart and transactions from the processed events. Write tests TC-F01 and TC-F02 and run them.

**Prompt 14: Forecasting baselines and model**
> Create forecasting/baselines.py (moving average and seasonal naive), forecasting/features.py (lag and rolling features using only past days), forecasting/train_forecast.py (LightGBM), and forecasting/metrics.py (MAE, RMSE, WAPE, MASE). Add tests TC-F03 to TC-F06. Report results on the test period.

**Prompt 15: Inventory module**
> Create inventory/simulate_stock.py, inventory/reorder.py and inventory/alerts.py implementing simulated stock from forecast demand, reorder points, stockout flags and replenishment quantities. Every output must include data_label = "SIMULATED". Add tests TC-I01 to TC-I06.

**Prompt 16: Caching simulation**
> Create caching/policies.py (LRU, LFU, popularity, predictive top-k) and caching/simulate_cache.py that replays the test request stream with a fixed cache size and reports hit and miss ratios per policy. Add tests TC-C01 to TC-C05.

**Prompt 17: Redis demo**
> Create caching/redis_demo.py that loads top-k predicted product IDs into Redis and measures latency with and without the cache. Handle Redis being unavailable with a clear error. Add tests TC-C06 and TC-C07.

**Prompt 18: Backend endpoints (for teammate)**
> Using docs/API_CONTRACT.md, create the FastAPI endpoints in backend/routes for recommend, products, forecast, inventory alerts and cache stats. Load the model and forecasts at startup. Add tests TC-A01 to TC-A09.

**Prompt 19: Consistency check**
> Write a test that calls the recommendation endpoint for a fixed user and compares the top-10 with the evaluation script's output for the same user and checkpoint. Run it and show the output.

**Prompt 20: Reproduction command**
> Add a single command (for example `python run_all.py`) to the README that reproduces the preprocessing, evaluation and result tables. Test it from a clean clone-like folder and report the output.

---

## 13. Deliverables Checklist

| # | Deliverable | Owner | Done when |
|---|---|---|---|
| D1 | Source code (all modules) | Team | Runs from README |
| D2 | Trained models and checkpoints | ML | Saved in `models/` |
| D3 | Evaluation results (JSON and tables) | ML | Reproducible from script |
| D4 | Forecast and inventory outputs | ML | Labelled as simulated |
| D5 | Caching comparison and Redis measurements | ML | Table and latency measured |
| D6 | Backend API with contract | Backend | Tests pass |
| D7 | Frontend pages | Frontend | Acceptance tests pass |
| D8 | Test suite results | Team | pytest output saved |
| D9 | README, API contract, assumptions file | Team | Up to date |
| D10 | Final report | Team | Reviewed and submitted |
| D11 | Demo and presentation | Team | Rehearsed within time limit |

---

## 14. Risk Register

| ID | Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|---|
| R-01 | Popularity baseline is not beaten | High | Medium | Report honestly; analyse why; still a valid result |
| R-02 | CPU training too slow | High | High | Prompt 4 and 5; subsets for debugging; early checkpointing |
| R-03 | Evaluation leakage | Medium | High | Training-only statistics; validation for tuning; test used once |
| R-04 | Simulated data mistaken for real | Medium | High | Labels in code, API, UI and report |
| R-05 | Integration failure | Medium | High | API contract in week one; consistency test (Prompt 19) |
| R-06 | Scope creep | High | Medium | Finish Phases 1 and 2 before UI polish |
| R-07 | Redis setup on Windows | Medium | Medium | Docker or WSL set up early; fallback to simulation |
| R-08 | Teammate dependency delays | Medium | Medium | Mock API responses for frontend development |
| R-09 | Overclaiming novelty | Medium | High | Literature review; limit claims to demonstrated results |
| R-10 | Non-reproducible results | Medium | High | Fixed seeds; saved configs; reproduction command |

---

## 15. Assumptions

1. RetailRocket is representative enough to demonstrate next-item prediction, with its limitations stated.
2. Simulated inventory values are sufficient to demonstrate the logic, not to represent a real warehouse.
3. Transactions are the closest available proxy for completed sales.
4. Team members can work in parallel once the API contract is agreed.
5. CPU training time is acceptable if results are reported with the time taken.

---

## 16. Build Phases and Timeline (Reference)

| Phase | Focus | Indicative weeks |
|---|---|---|
| 0 | Setup, API contract, assumptions file | Week 1 |
| 1 | Reliable SASRec baseline and fair popularity evaluation | Weeks 2–3 |
| 2 | Context encoder, adaptive gate, ablation experiments | Weeks 4–6 |
| 3 | Demand forecasting | Weeks 7–8 |
| 4 | Inventory intelligence (simulated) | Week 9 |
| 5 | Predictive caching (simulation and Redis demo) | Weeks 10–11 |
| 6 | Integration and delivery | Weeks 11–13 |
| 7 | Testing, documentation and report | Week 14 |

Adjust these weeks to your submission date.

---

## 17. Final Report Structure

1. Abstract
2. Introduction (problem, motivation, research question, contributions)
3. Literature review (sequential recommendation, SASRec, gated fusion, demand forecasting, predictive caching; establish the gap)
4. Dataset and preprocessing (including RetailRocket limitations)
5. Methodology (SASRec, context encoder, gate, forecasting, inventory, caching)
6. System implementation and architecture
7. Experimental setup (splits, metrics, seeds, baselines)
8. Results and discussion (report negative results honestly)
9. Limitations (no real stock, views are not sales, CPU constraints)
10. Conclusion and future work
11. References
12. Appendices (test results, API contract, configuration files)

---

## 18. Demo Plan (5 Minutes)

1. Show a user's history and the top-10 recommendations.
2. Show the baseline comparison table and the gate ablation result.
3. Show a forecast and a stockout alert, marked as simulated.
4. Show the cache policy comparison and the Redis latency difference.
5. Close with limitations and future work.

---

## 19. Glossary

| Term | Meaning |
|---|---|
| SASRec | Self-Attentive Sequential Recommendation; a Transformer-based next-item model |
| Sequential recommendation | Predicting the next item from an ordered history |
| Context | Extra signals such as hour, weekday, weekend and event type |
| Gate | Learned weight (0 to 1) that balances sequential and contextual representations |
| BPR loss | Bayesian Personalised Ranking loss; trains a model to rank positives above negatives |
| Recall@10 | Share of test targets appearing in the top 10 recommendations |
| NDCG@10 | Ranking-quality metric that rewards higher positions in the top 10 |
| Repeat-aware task | Next-item prediction where previously interacted items can be recommended |
| Novel-item task | Next-item prediction restricted to items the user has not interacted with |
| WAPE | Weighted absolute percentage error |
| MASE | Mean absolute scaled error (compared with a naive forecast) |
| Reorder point | Stock level at which a replenishment order should be placed |
| Safety stock | Extra stock held to cover demand variability |
| LRU / LFU | Least recently used / least frequently used cache eviction policies |
| Predictive caching | Preloading items expected to be requested, based on forecasts |

---

## 20. Document Control

| Version | Date | Change |
|---|---|---|
| 1.0 | 8 November 2026 | Initial full project document |

Keep this document updated as modules are completed. Mark each item as implemented, executed, smoke-tested or planned, and do not describe planned work as complete.
