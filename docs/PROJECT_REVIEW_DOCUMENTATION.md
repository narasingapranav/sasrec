# PROJECT REVIEW DOCUMENTATION (FINAL REVIEW & PRESENTATION)

**Department of Computer Science & Engineering**  
**Final Year B.Tech Capstone Project — Academic Year 2026–2027**  
**Submission Date:** 10 November 2026  
**Last Updated:** 17 December 2026

**Recommendation update.** See the [current protocol and reproduction commands](../project_documentation.md). The three-seed fixed versus adaptive validation pilot recorded zero hits for both variants on 100 users. Full matched training is pending. Neural scores in the earlier benchmark section predate the cleaning, context and mask corrections.

---

## 1. Title of the Project & Research Paper

### 1.1 Full System Title
> **Adaptive AI-Driven E-commerce Recommendation, Demand Forecasting, Inventory Management and Predictive Caching System**

### 1.2 Core Research Paper Title
> **Adaptive Context Fusion for Sequential Recommendation**

### 1.3 Project Team & Guide
- **Student 1 (Lead ML/DL Engineer & Researcher):** Final-Year B.Tech CS Student
- **Student 2 (Backend & Systems Developer):** FastAPI, Redis, Database Integration
- **Student 3 (Frontend & UI Developer):** Customer Experience & Admin Analytics Dashboard
- **Internal Project Guide:** Faculty of Computer Science & Engineering

---

## 2. System Architecture

RetailRocket events feed two paths. The recommender ranks products for a visitor. Daily product event counts drive demand forecasting, inventory assessment and offline cache preloading.

```mermaid
flowchart TD
    subgraph Layer1["1. Raw Ingestion & Preprocessing Layer"]
        A["RetailRocket Events Log\n(2.75M events, 1.4M users, 235K items)"] --> B["Chronological Sorter & Sequence Generator\n(recommendation/preprocessing.py)"]
        B --> C["Processed Datasets\n(sequences.jsonl, item_mapping.json)"]
    end

    subgraph Layer2["2. Deep Learning Recommendation Engine"]
        C --> D["Context-Aware Dataset Loader\n(recommendation/dataset.py)"]
        D --> E["Sequential Branch: SASRec\n(Self-Attention Transformer Encoder)"]
        D --> F["Context Branch: ContextEncoder\n(Hour, Weekday, Weekend, Event Type)"]
        E --> G["Sequential Vector\nh_s in R^64"]
        F --> H["Context Vector\nh_c in R^64"]
        G & H --> I["Learnable Adaptive Gate\ng = sigma(W_g [h_s ; h_c] + b_g)"]
        I --> J["Convex Fused Representation\nh_f = g * h_s + (1 - g) * h_c"]
        J --> K["Full Catalogue Scoring & Top-K Ranking\n(235,061 items)"]
    end

    subgraph Layer3["3. Downstream E-commerce Intelligence Layer"]
        A --> L["Demand Aggregator & Forecaster\n(forecasting/aggregate_demand.py)"]
        L --> M["Inventory Stockout Risk Engine\n(Safety Stock & Reorder Point ROP)"]
        L --> N["Predictive Cache Preloader\n(Redis Simulation: Demand vs LRU)"]
    end

    subgraph Layer4["4. Serving & User Interface Layer"]
        K & M & N --> O["FastAPI High-Performance REST API"]
        O --> P["Customer Recommendation UI"]
        O --> Q["Warehouse & Admin Dashboard"]
    end
```

---

## 3. Modules Division

The project is structured into seven distinct, loosely coupled modular components:

| Module ID | Module Name | Responsibilities | Key Source Files |
| :--- | :--- | :--- | :--- |
| **MOD-01** | **Data Ingestion & Preprocessing** | Ingests 2.75M RetailRocket interactions, filters eligible users ($\ge 3$ events), extracts temporal/event metadata, and creates chronological train/validation/test splits. | `recommendation/preprocessing.py` |
| **MOD-02** | **Sequential Recommendation Backbone** | Implements the causal Self-Attention Sequential Recommendation architecture (SASRec) with positional embeddings and LayerNorm. | `recommendation/sasrec.py` |
| **MOD-03** | **Context Representation & Adaptive Gating** | Projects temporal (hour, weekday, weekend) and behavioural (event type) context into $\mathbb{R}^{64}$; dynamically gates sequential and contextual representations via a convex combination. | `recommendation/context_encoder.py`<br>`recommendation/adaptive_fusion.py` |
| **MOD-04** | **Vectorized DataLoader & Training Pipeline** | Features pre-vectorized negative sampling with instant collision resolution (<0.15s) and multi-seed grid training. | `recommendation/dataset.py`<br>`recommendation/train_adaptive.py`<br>`experiments/run_grid.py` |
| **MOD-05** | **Evaluation & Diagnostic Engine** | Strict zero-leakage evaluation evaluating Repeat-Aware and Novel-Item tracks with dynamic backfilling alongside Popularity baseline. | `recommendation/evaluate_adaptive.py`<br>`recommendation/popularity.py` |
| **MOD-06** | **Demand Forecasting & Inventory Intelligence** | Aggregates daily interactions by event type (`1,673,508` item-date records across `68,529` items) and computes Safety Stock, Reorder Point (ROP), and stockout risk tiers. | `forecasting/aggregate_demand.py`<br>`forecasting/forecast_demand.py`<br>`inventory/inventory_manager.py`<br>`inventory/run_inventory_assessment.py` |
| **MOD-07** | **Predictive Caching & Serving Simulator** | Simulates Redis caching behaviour (`50,000`-request stream, `25,084` unique items), preloading top demand items against LRU evictions across 4 cache capacities. | `caching/cache_simulator.py`<br>`caching/run_cache_benchmark.py` |
| **MOD-08** | **Product Catalog, FastAPI Gateway & Web Dashboard** | Deterministic 235,061-item product catalog aligned with RetailRocket `categoryid`s, REST APIs (`/api/recommend`, `/api/catalog`, `/api/inventory`, `/api/demand`, `/api/caching`), and redesigned custom-CSS analytics dashboard. | `data/product_catalog.py`<br>`backend/app.py`<br>`backend/dashboard.html`<br>`recommendation/show_product_names.py` |

---

## 4. Methodology in Detail (Algorithms)

### Algorithm 1: Chronological Prefix-Target Sequence Generation
```
Input: Raw interaction logs E = {(user, item, event, timestamp)}
Output: Sequences dataset S = {visitorid, train_items, val_item, test_item, context}

1. Group all events by visitorid: U_u = {e_1, e_2, ..., e_n}
2. Remove identical events including transaction ID, then stable-sort by timestamp
3. Filter out users where |U_u| < 3
4. For each eligible user:
     Set test_target = e_n
     Set val_target  = e_{n-1}
     Set train_items = {e_1, e_2, ..., e_{n-2}}
     Store hour and weekday (UTC+05:30) and action for training and both holdouts
     Predict validation from training, then test from training plus observed validation
5. Save sequences to sequences.jsonl with contiguous 1-indexed item IDs
```

### Algorithm 2: Context Projection & Learnable Adaptive Gating
```
Input: Item sequence I = [i_1, ..., i_L], Temporal context T = [t_1, ..., t_L], Event types V = [v_1, ..., v_L]
Output: Fused representation h_f in R^d, gating vector g in (0, 1)^d

1. Compute sequential representation h_s = SASRec(I) in R^d
2. Context Embeddings:
     e_hour = Embedding_hour(T_hour)
     e_wkday = Embedding_wkday(T_wkday)
     e_wkend = Embedding_wkend(T_wkend)
     e_event = Embedding_event(V)
3. Compute combined context vector:
     h_c = MLP([e_hour ; e_wkday ; e_wkend ; e_event]) in R^d
4. Compute dynamic gating vector:
     g = sigmoid(W_g [h_s ; h_c] + b_g), where g in (0, 1)^d
5. Compute convex representation fusion:
     h_f = g * h_s + (1 - g) * h_c
6. Return h_f and gating vector g
```

### Algorithm 3: Novel-Item Recommendation with Dynamic Backfilling
```
Input: Model prediction scores s in R^N, User historical set H, Target product y, Top-K parameter k=10
Output: Novel-item hits and NDCG

1. If target product y in H:
     Exclude user from Novel-Item track (user is repeated interaction)
2. For each historical product i in H:
     s[i] = -infinity
3. Extract top-k candidate items: C = topk(s, k)
4. If y in C:
     hits += 1
     rank = index(y, C) + 1
     ndcg += 1.0 / log2(rank + 1)
5. Return hits, ndcg
```

---

## 5. System Diagrams (DFDs & UMLs)

### 5.1 Data Flow Diagrams (DFD)

#### Level 0 DFD (Context Diagram)
```mermaid
flowchart LR
    User["Customer / Shopper"] -->|"1. User Browsing Events\n(Clicks, Adds, Purchases)"| System["Adaptive AI E-commerce Recommendation\n& Inventory System"]
    System -->|"2. Personalized Top-K Recommendations"| User
    Warehouse["Store Manager / Warehouse Admin"] -->|"3. Stock Levels & Lead Times"| System
    System -->|"4. Replenishment Alerts & Stockout Warnings"| Warehouse
    Redis["Redis Cache Cluster"] <-->|"5. Demand-Driven Preloaded Keys"| System
```

#### Level 1 DFD (System Decomposition)
```mermaid
flowchart TD
    User["Customer"] -->|"Interactions"| P1["1.0 Preprocessing & Ingestion"]
    P1 -->|"Cleaned Sequences"| D1[("Sequences & Item DB")]
    D1 -->|"Prefix History"| P2["2.0 Sequential SASRec Branch"]
    D1 -->|"Temporal/Event Features"| P3["3.0 Context Encoder Branch"]
    P2 -->|"h_s"| P4["4.0 Adaptive Gate Fusion"]
    P3 -->|"h_c"| P4
    P4 -->|"h_f"| P5["5.0 Candidate Scoring & Top-K Ranking"]
    P5 -->|"Top-10 Products"| User
    P5 -->|"Predicted Demand Scores"| P6["6.0 Demand Forecaster"]
    P6 -->|"Daily Aggregations"| P7["7.0 Inventory Manager"]
    P6 -->|"High-Frequency Product IDs"| P8["8.0 Cache Preloader"]
    P7 -->|"Replenishment Orders"| Admin["Warehouse Admin"]
    P8 -->|"Warm Cache"| RedisCache[("Redis Memory Store")]
```

### 5.2 UML Diagrams

#### UML Use Case Diagram
```mermaid
flowchart TD
    subgraph ECommerceSystem["Adaptive AI E-commerce System Boundary"]
        UC1(["Browse Products & Generate Events"])
        UC2(["Receive Context-Aware Top-K Recommendations"])
        UC3(["View Novel Product Discoveries"])
        UC4(["Aggregate Daily Product Demand"])
        UC5(["Monitor Safety Stock & ROP Alerts"])
        UC6(["Preload Predictive Cache"])
        UC7(["Run Model Ablation Experiments"])
    end

    Customer(("Customer / Visitor")) --> UC1
    Customer --> UC2
    Customer --> UC3

    Admin(("Warehouse Admin")) --> UC4
    Admin --> UC5

    Scheduler(("System Cron / Daemon")) --> UC6
    Engineer(("ML Engineer")) --> UC7
```

#### UML Class Diagram
```mermaid
classDiagram
    class SASRec {
        +int num_items
        +int max_seq_len
        +int embedding_dim
        +Embedding item_embedding
        +Embedding position_embedding
        +TransformerEncoder transformer
        +forward(sequences) Tensor
        +calculate_scores(user_repr, item_ids) Tensor
    }

    class ContextEncoder {
        +int output_dim
        +Embedding hour_embedding
        +Embedding weekday_embedding
        +Embedding weekend_embedding
        +Embedding event_embedding
        +Sequential projection_mlp
        +forward(hours, weekdays, weekends, events) Tensor
    }

    class AdaptiveGate {
        +int hidden_dim
        +Linear gate_linear
        +forward(h_s, h_c) Tuple
    }

    class AdaptiveContextSASRec {
        +str variant
        +SASRec sasrec
        +ContextEncoder context_encoder
        +AdaptiveGate gate
        +Tensor popularity_scores
        +forward(item_seq, hour_seq, wkday_seq, wkend_seq, evt_seq) Tuple
        +calculate_scores(user_repr, item_ids) Tensor
    }

    class InventoryManager {
        +float lead_time_days
        +float service_factor_z
        +calculate_safety_stock(std_demand, lead_time) float
        +calculate_reorder_point(avg_demand, lead_time, safety_stock) float
        +assess_stockout_risk(current_stock, rop) str
    }

    class CacheSimulator {
        +int cache_capacity
        +simulate_lru(request_stream) Dict
        +simulate_demand_preloaded(request_stream, preloaded_keys) Dict
    }

    AdaptiveContextSASRec *-- SASRec
    AdaptiveContextSASRec *-- ContextEncoder
    AdaptiveContextSASRec *-- AdaptiveGate
    AdaptiveContextSASRec ..> InventoryManager : Demand Signals
    AdaptiveContextSASRec ..> CacheSimulator : Hot Product Keys
```

#### UML Sequence Diagram (Recommendation & Cache Warmup)
```mermaid
sequenceDiagram
    autonumber
    actor Customer as User / Shopper
    participant API as FastAPI Gateway
    participant Model as AdaptiveContextSASRec
    participant Cache as Redis Cache Store
    participant Inv as Inventory Manager

    Customer->>API: GET /recommendations?user_id=12345
    API->>Cache: Check Preloaded Top-K Keys
    alt Cache Hit
        Cache-->>API: Return Cached Recommendation Set
    else Cache Miss
        API->>Model: forward(item_seq, hour, weekday, weekend, event)
        Model->>Model: h_s = SASRec(items), h_c = ContextEncoder(ctx)
        Model->>Model: g = Gate(h_s, h_c), h_f = g*h_s + (1-g)*h_c
        Model->>Model: scores = calculate_scores(h_f)
        Model-->>API: Return Top-K Ranked Product IDs
        API->>Cache: Asynchronously Preload Recommended Keys
    end
    API-->>Customer: Render Personalized Top-K Products
    API->>Inv: Record Interaction for Demand & ROP Tracking
```

---

## 6. Implementation & Final Evaluation Status (End-to-End System Complete)

The dataset row reflects the current preprocessing run. The earlier GPU training and neural benchmark rows are historical.

| Target Milestone Item | Required Specification | Implemented & Verified Reality | Verification Evidence |
| :--- | :--- | :--- | :--- |
| **Real Dataset Ingestion** | RetailRocket eCommerce Dataset | 2,756,101 raw interactions; 460 duplicates removed, 199,983 eligible users ($\ge 3$ events); 120,372 training/eval users (742,089 prefix-target examples); 235,061 contiguous items | `data/processed/sequences.jsonl`<br>`data/processed/item_mapping.json` |
| **Sequential Baseline Model** | SASRec (Kang & McAuley 2018) | 2 Transformer blocks, 2 attention heads, $d=64$, causal mask | `recommendation/sasrec.py` |
| **Context Fusion Engine** | Temporal + Behavioural Gating | Hour (1-24), Weekday (1-7), Weekend (1-2), Event (1-3) projected to $d=64$ with learnable convex gating $g \in (0, 1)^d$ | `recommendation/context_encoder.py`<br>`recommendation/adaptive_fusion.py` |
| **Vectorized Loader & GPU Training** | Scalable Training Pipeline | Vectorized loader (~55s/epoch; 38.2 min/epoch CPU) + **10-epoch NVIDIA T4 GPU training** (`batch_size=128`, `lr=0.0004`, BPR loss `0.2744 -> 0.022052`, 92.0% reduction) | `recommendation/train_adaptive.py`<br>`models/adaptive_sasrec_adaptive.pt` |
| **Evaluation Protocol & Benchmarks** | Historical ranking results | **Full-Corpus Repeat Recall@10: 27.43% (NDCG@10: 0.1873)**; **100-Candidate HitRate@10: 75.38% (NDCG@10: 0.6402)** across 5,000 users (+9.60% over SASRec) | `results/candidate_ranking_accuracy.json`<br>`docs/model_evaluation_metrics.png` |
| **Ablation Suite** | Systematic Ablation Grid | 5 configurations (`sequential_only`, `context_only`, `fixed`, `concat`, `adaptive`) across 3 seeds (`42, 43, 44`) | `experiments/run_grid.py` |
| **Downstream Operational Modules** | Forecasting, Inventory, Caching | 68,529 products audited (66,930 HIGH risk, 1,593 MEDIUM, 6 LOW; 1,370,882 units with explicit `SIMULATED_STOCK_LEVEL`); 50K-request Predictive vs LRU cache benchmarks (200/500/1000/2000 keys) | `results/inventory_assessment_report.json`<br>`results/cache_benchmark_results.json` |
| **Catalog, Backend & Redesigned UI** | Production Serving & UI | 235,061-item catalog (`185,246` aligned to real RetailRocket `categoryid`), FastAPI gateway (`<20ms` inference typical), custom-CSS dashboard + Catalog Browser | `data/product_catalog.py`<br>`backend/app.py`<br>`backend/dashboard.html` |

### Historical benchmarks before protocol corrections

The two models used different training budgets. The difference of 9.60 percentage points cannot isolate the gate.

#### A. Earlier sampled 100-candidate ranking (5,000 Holdout Users / 500,000 Decisions)
| Model Architecture | HitRate@10 (Accuracy) | NDCG@10 | Hits@10 | Gain vs SASRec |
| :--- | :---: | :---: | :---: | :---: |
| Random Guessing Baseline | 10.00% | 0.0450 | 500 | — |
| SASRec Baseline (Base Paper) | 65.78% | 0.4947 | 3,289 | Baseline |
| **Proposed AdaptiveContextSASRec (10 Epochs, T4 GPU)** | **75.38%** | **0.6402** | **3,769** | **+9.60 percentage points HitRate / +29.41% Rel. NDCG** |

- **Confusion Matrix (500,000 candidate decisions):** `TP = 3,769`, `FN = 1,231`, `FP = 46,231`, `TN = 448,769` → **Overall Binary Decision Accuracy: 90.51%**, **Specificity: 90.66%** (+480 more target interactions ranked in Top-10 vs SASRec).
- **Full-Corpus (235,061-item) 10-Epoch Repeat-Aware Split:** `Repeat Recall@10 = 0.274291 (27.43%)`, `Repeat NDCG@10 = 0.187314`.
- **Epoch-1 Baseline Comparison (120,416-User CPU Split):** Train-only Popularity (`Repeat R@10: 0.006187`, `Novel R@10: 0.002878`) vs 1-Epoch SASRec (`Repeat R@10: 0.127458`, `Novel R@10: 0.009986`) vs 10-Epoch AdaptiveContextSASRec (`Repeat R@10: 0.274291`, +44.3x over Popularity).
- **Visual Documentation Artifacts:** [docs/model_evaluation_metrics.png](model_evaluation_metrics.png) / `.svg` (4-panel chart) and [docs/system_architecture.png](system_architecture.png) / `.svg` (4-tier architecture).

---

## 7. Input and Expected Output Specifications

### 7.1 Recommendation Module (`POST /api/recommend`)
- **Input:**
  ```json
  {
    "item_ids": [57602, 13071, 142765, 5501],
    "hours": [20, 20, 20, 20],
    "weekdays": [5, 5, 5, 5],
    "events": ["view", "view", "view", "view"],
    "k": 5
  }
  ```
- **Observed Output (from `recommendation/show_product_names.py` / `POST /api/recommend`):**
  ```json
  {
    "k": 5,
    "gating_vector_mean": 0.875,
    "sequential_weight": 0.875,
    "contextual_weight": 0.125,
    "valid_input_item_ids": [57602, 13071, 142765, 5501],
    "unknown_item_ids": [],
    "recommendations": [
      {"rank": 1, "name": "Dell XPS 15 OLED Touch (i7/16GB/1TB)", "category": "Laptops & Computers", "price_usd": 1344.22, "score": 5.854, "recommendation_type": "Novel Discovery"},
      {"rank": 2, "name": "ASUS ROG Zephyrus G14 OLED Gaming", "category": "Laptops & Computers", "price_usd": 879.22, "score": 5.535, "recommendation_type": "Novel Discovery"}
    ],
    "latency_ms": 18.43
  }
  ```

### 7.2 Product Catalog Lookup (`GET /api/catalog`)
- Supports exact raw dataset ID (`?q=5501`), internal model index (`?q=idx:2760`), or substring search (`?q=Nike&page=1&per_page=25`) over all **235,061** items mapped in `data/processed/product_catalog.json`.

### 7.3 Demand Forecasting & Inventory Module (`GET /api/inventory`)
- **Input:** Historical daily product interactions (`1,673,508` records across `68,529` active items, 30-day window), `lead_time_days = 7`, `service_level_z = 1.645` (95%).
- **Observed Audit Output (`results/inventory_assessment_report.json`):**
  ```json
  {
    "summary": {
      "high_risk_count": 66930,
      "medium_risk_count": 1593,
      "low_risk_count": 6,
      "total_units_to_replenish": 1370882
    },
    "sample_critical_item": {
      "item_id": 17114,
      "data_label": "SIMULATED_STOCK_LEVEL",
      "average_daily_demand": 1.923,
      "std_daily_demand": 6.28,
      "forecasted_7d_demand": 40.93,
      "current_stock": 11,
      "safety_stock": 28,
      "reorder_point": 42,
      "stockout_risk_level": "HIGH",
      "suggested_replenishment_qty": 59
    }
  }
  ```

### 7.4 Predictive Caching Module (`GET /api/caching`)
- **Input:** `50,000`-request interaction stream (`25,084` unique items), tested at capacities `200`, `500`, `1,000`, `2,000`.
- **Observed Benchmark Output (`results/cache_benchmark_results.json`):**
  - Capacity `200`: LRU `17.52%` vs Predictive+LRU `17.52%` (`+0.01%` relative gain)
  - Capacity `500`: LRU `19.01%` vs Predictive+LRU `19.02%` (`+0.07%` relative gain)
  - Capacity `1,000`: LRU `21.39%` vs Predictive+LRU `21.44%` (`+0.22%` relative gain)
  - Capacity `2,000`: LRU `25.39%` vs Predictive+LRU `25.54%` (`+0.62%` relative gain)

---

## 8. Academic References

1. Kang, W. C., & McAuley, J. (2018). *Self-Attentive Sequential Recommendation*. In Proceedings of the IEEE International Conference on Data Mining (ICDM), pp. 197–206.
2. Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). *Attention Is All You Need*. In Advances in Neural Information Processing Systems (NeurIPS 30), pp. 5998–6008.
3. Rendle, S., Freudenthaler, C., Gantner, Z., & Schmidt-Thieme, L. (2009). *BPR: Bayesian Personalized Ranking from Implicit Feedback*. In Proceedings of the 25th Conference on Uncertainty in Artificial Intelligence (UAI), pp. 452–461.
4. Hidasi, B., Karatzoglou, A., Baltrunas, L., & Tikk, D. (2016). *Session-based Recommendations with Recurrent Neural Networks*. In Proceedings of the International Conference on Learning Representations (ICLR).
5. RetailRocket eCommerce Research Team. (2016). *RetailRocket Recommender System Dataset*. Kaggle Open Datasets.
6. Silver, E. A., Pyke, D. F., & Peterson, R. (1998). *Inventory Management and Production Planning and Scheduling*. John Wiley & Sons.

