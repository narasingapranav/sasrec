# Research Methodology & Theoretical Architecture

**Title:** Adaptive Context Fusion for Sequential Recommendation  
**Domain:** Deep Learning, Recommender Systems, Sequential Representation Learning  
**Author / Lead:** Student Lead ML/DL Researcher  
**Mentor & Engineering Architecture:** Antigravity AI/ML Engineering  

---

## 1. Problem Statement & Research Questions

Traditional sequential recommendation algorithms (such as SASRec) learn temporal item dependencies from the chronological sequence of interactions:
$$S_u = [i_1, i_2, \dots, i_t]$$
However, e-commerce consumer behavior is profoundly influenced by **extrinsic contextual signals**:
- **Temporal Context:** Time of day (hour) and day of week (weekday/weekend) influence browsing intent (e.g., impulsive evening browsing vs. focused weekday shopping).
- **Behavioural Context:** The nature of the interaction (browsing a product `view`, showing purchase intent `addtocart`, or finalizing a `transaction`).

Existing context-aware methods often either concatenate context features with item embeddings before the Transformer layers or use fixed weighting schemes. 

### Core Research Questions
- **RQ1 (Context Utility):** Does augmenting sequential item representations with temporal and behavioural context improve next-item recommendation accuracy?
- **RQ2 (Adaptive Gating vs. Static Fusion):** Can a learnable, differentiable gating mechanism adaptively balance the relative influence of sequential history ($h_s$) and contextual cues ($h_c$) dynamically per user and interaction?
- **RQ3 (Repeat vs. Novel Generalization):** How does adaptive context fusion perform on repeat product interactions (53.26% of RetailRocket interactions) compared to novel item discovery (46.74%)?

---

## 2. Mathematical Formulation

```mermaid
flowchart TD
    subgraph Sequential Branch
        Items["Item Sequence [i_1 ... i_L]"] --> ItemEmb["Item Embedding + Positional Embedding"]
        ItemEmb --> Transformer["Multi-Head Self-Attention Blocks (Causal)"]
        Transformer --> LayerNorm1["LayerNorm"]
        LayerNorm1 --> HS["Sequential Representation h_s in R^d"]
    end

    subgraph Contextual Branch
        Context["Temporal & Event Signals (Hour, Weekday, Weekend, Event)"] --> ContEmb["Discrete Feature Embeddings"]
        ContEmb --> Proj["Non-linear Projection (Linear + GELU + Linear)"]
        Proj --> LayerNorm2["LayerNorm"]
        LayerNorm2 --> HC["Contextual Representation h_c in R^d"]
    end

    HS --> Concat["Concatenation [h_s ; h_c] in R^(2d)"]
    HC --> Concat
    Concat --> GateLinear["Linear Layer (W_g, b_g)"]
    GateLinear --> Sigmoid["Sigmoid Activation"]
    Sigmoid --> GateVector["Adaptive Gating Vector g in (0, 1)^d"]

    HS --> Fusion["Element-wise Convex Combination: h_f = g * h_s + (1 - g) * h_c"]
    HC --> Fusion
    GateVector --> Fusion

    Fusion --> HF["Fused User Representation h_f in R^d"]
    HF --> Scoring["Dot Product Scoring: y_i = h_f . E(i)^T"]
    Scoring --> Ranking["Top-K Candidate Ranking & BPR Loss"]
```

### 2.1 Sequential Branch: SASRec ($h_s$)
Given a user's ordered interaction prefix $S_u = [i_1, i_2, \dots, i_L]$ padded to maximum length $L=50$:
1. Item lookup and learnable positional encodings:
   $$\mathbf{E}_0 = \mathbf{M}_{item}(S_u) + \mathbf{P}$$
2. Self-attention with causal masking (preventing information leakage from future tokens):
   $$\mathbf{S} = \text{Softmax}\left(\frac{\mathbf{Q}\mathbf{K}^T}{\sqrt{d}} + \mathbf{M}_{causal}\right)\mathbf{V}$$
3. Feed-forward blocks with residual connections and layer normalization yield sequence representations $\mathbf{H} \in \mathbb{R}^{L \times d}$.
4. The sequential state is extracted at the most recent interaction position:
   $$h_s = \mathbf{H}_{L, :} \in \mathbb{R}^d$$

### 2.2 Contextual Branch: ContextEncoder ($h_c$)
At each timestep $t$, four discrete contextual signals are extracted:
- Hour $h_t \in \{0, \dots, 23\}$ mapped to embedding $\mathbf{e}_t^h \in \mathbb{R}^{d_h}$
- Day of week $w_t \in \{0, \dots, 6\}$ mapped to embedding $\mathbf{e}_t^w \in \mathbb{R}^{d_w}$
- Weekend indicator $wk_t \in \{1, 2\}$ mapped to embedding $\mathbf{e}_t^{wk} \in \mathbb{R}^{d_{wk}}$
- Event type $e_t \in \{1, 2, 3\}$ mapped to embedding $\mathbf{e}_t^e \in \mathbb{R}^{d_e}$

The features are concatenated:
$$\mathbf{c}_t = [\mathbf{e}_t^h \,\|\, \mathbf{e}_t^w \,\|\, \mathbf{e}_t^{wk} \,\|\, \mathbf{e}_t^e] \in \mathbb{R}^{d_h + d_w + d_{wk} + d_e}$$
And projected into the $d$-dimensional space:
$$\tilde{\mathbf{c}}_t = \text{LayerNorm}(\mathbf{W}_2 \cdot \text{GELU}(\mathbf{W}_1 \mathbf{c}_t + \mathbf{b}_1) + \mathbf{b}_2)$$
The final contextual state is:
$$h_c = \tilde{\mathbf{c}}_L \in \mathbb{R}^d$$

### 2.3 Adaptive Gating Mechanism ($h_f$)
Rather than forcing a static scalar hyperparameter or uniform concatenation, the gate is **feature-wise and dynamic**:
$$g = \sigma\left(\mathbf{W}_g [h_s \,\|\, h_c] + \mathbf{b}_g\right) \in (0, 1)^d$$
Where:
- $[h_s \,\|\, h_c] \in \mathbb{R}^{2d}$
- $\mathbf{W}_g \in \mathbb{R}^{d \times 2d}$ and $\mathbf{b}_g \in \mathbb{R}^d$ are trainable parameters.
- $\sigma(z) = \frac{1}{1 + e^{-z}}$ guarantees $g_j \in (0, 1)$ for every feature $j \in \{1, \dots, d\}$.

The fused representation is computed as:
$$h_f = g \odot h_s + (\mathbf{1} - g) \odot h_c \in \mathbb{R}^d$$
Where $\odot$ represents the Hadamard (element-wise) product.

### 2.4 Optimization Objective
The model is trained using Bayesian Personalized Ranking (BPR) loss:
$$\mathcal{L}_{BPR} = - \sum_{(u, i^+, i^-)} \ln \sigma\left(\hat{y}_{u, i^+} - \hat{y}_{u, i^-}\right)$$
Where $\hat{y}_{u, i} = h_f \cdot \mathbf{m}_i^T$ represents the predicted preference score for item $i$.

---

## 3. Evaluation Protocol & Fairness Safeguards

To prevent metric corruption and ensure reproducibility:

### Track 1: Repeat-Aware Next-Item Prediction
- **Population:** All 120,416 eligible users with $\ge 2$ training interactions.
- **Rule:** Full-catalogue ranking without history masking (representing real-world e-commerce where users frequently repurchase or re-examine items).
- **Metrics:** Recall@5, Recall@10, NDCG@5, NDCG@10, HitRate@10.

### Track 2: Novel-Item Recommendation
- **Population:** The 56,281 users whose test interaction is strictly outside their train and validation history.
- **Rule:** Seen items are masked ($-\infty$) and candidate lists are backfilled to top-10.
- **Metrics:** Novel Recall@10, Novel NDCG@10.

### Baseline Benchmark Protocol
- **Popularity Baseline:** Calculated strictly on training interactions (no test set leakage).
- Evaluated on identical test sets under identical candidate generation rules.

---

## 4. Controlled Ablation Study Matrix

| Model Variant | Sequential ($h_s$) | Context ($h_c$) | Fusion Mechanism | Purpose |
| :--- | :---: | :---: | :---: | :--- |
| **Popularity** | No | No | Frequency-based | Simple non-personalized baseline |
| **SASRec Baseline** | Yes | No | None ($h_f = h_s$) | Pure sequential self-attention baseline |
| **Context-Only** | No | Yes | None ($h_f = h_c$) | Contextual feature baseline without sequence |
| **Fixed 50/50 Fusion** | Yes | Yes | $0.5 h_s + 0.5 h_c$ | Tests whether static weighting suffices |
| **Concatenation Proj.** | Yes | Yes | $\mathbf{W}_{proj} [h_s ; h_c]$ | Tests un-gated linear feature mixing |
| **Adaptive Fusion (Ours)** | Yes | Yes | $\mathbf{g} \odot h_s + (\mathbf{1}-\mathbf{g}) \odot h_c$ | **Core proposed contribution** |
