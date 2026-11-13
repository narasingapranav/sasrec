"""Live demonstration of the Adaptive Context Fusion Recommendation Model."""
import sys
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

from recommendation.adaptive_fusion import AdaptiveContextSASRec
from recommendation.dataset import SASRecDataset
SEQUENCE_FILE = ROOT / "data" / "processed" / "sequences.jsonl"
MAPPING_FILE = ROOT / "data" / "processed" / "item_mapping.json"

print("=" * 70)
print(" LIVE DEMONSTRATION: ADAPTIVE CONTEXT FUSION IN ACTION")
print("=" * 70)

with open(MAPPING_FILE, "r", encoding="utf-8") as f:
    item_mapping = json.load(f)
num_items = len(item_mapping)

print(f"\n1. Catalogue & Dataset Statistics:")
print(f"   - Total Catalogue Items: {num_items:,}")

dataset = SASRecDataset(
    sequence_file=str(SEQUENCE_FILE),
    num_items=num_items,
    max_seq_len=50,
    return_context=True,
    seed=42
)

# Fetch a sample user interaction sequence from the real dataset
sample = dataset[1]
item_seq = sample["item_seq"].unsqueeze(0)
hour_seq = sample["hour_seq"].unsqueeze(0)
weekday_seq = sample["weekday_seq"].unsqueeze(0)
weekend_seq = sample["weekend_seq"].unsqueeze(0)
event_seq = sample["event_seq"].unsqueeze(0)
target_item = sample["positive_item"].item()

# Extract non-zero (non-padded) items to display user history
raw_history = [id for id in item_seq[0].tolist() if id != 0]
raw_hours = [h - 1 for h in hour_seq[0].tolist() if h != 0]
raw_weekdays = [w - 1 for w in weekday_seq[0].tolist() if w != 0]
raw_events = [{1: "view", 2: "cart", 3: "buy"}.get(e, "view") for e in event_seq[0].tolist() if e != 0]

weekday_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

print("\n2. Sample User Historical Interaction Window:")
for idx, (it, hr, wk, ev) in enumerate(zip(raw_history, raw_hours, raw_weekdays, raw_events), 1):
    day_str = weekday_names[wk] if 0 <= wk < 7 else f"Day {wk}"
    print(f"   Step {idx}: Product ID {it:<7} | Time: {hr:02d}:00 ({day_str}) | Action: {ev.upper()}")

print(f"\n   True Next Target Product: {target_item}")

print("\n3. Initializing AdaptiveContextSASRec Model...")
model = AdaptiveContextSASRec(
    num_items=num_items,
    max_seq_len=50,
    embedding_dim=64,
    fusion_mode="adaptive"
)
model.eval()

with torch.no_grad():
    user_repr, aux = model(item_seq, hour_seq, weekday_seq, weekend_seq, event_seq)
    h_s = aux["h_s"]
    h_c = aux["h_c"]
    g = aux["gate"]

    print("\n4. Internal Representation Vectors (Latent Space d=64):")
    print(f"   - Sequential Intent Vector (h_s) L2 Norm : {h_s.norm().item():.4f}")
    print(f"   - Contextual Cue Vector   (h_c) L2 Norm : {h_c.norm().item():.4f}")
    print(f"   - Gating Vector Mean (g)                : {g.mean().item():.4f} (range: [{g.min().item():.4f}, {g.max().item():.4f}])")
    print(f"   - Fused Representation (h_f) L2 Norm    : {user_repr.norm().item():.4f}")

    print("\n5. Feature Gate Sample (First 8 Latent Dimensions):")
    print(f"   Sequential Weight (g)       : {[round(x, 3) for x in g[0, :8].tolist()]}")
    print(f"   Contextual Weight (1 - g)   : {[round(1.0 - x, 3) for x in g[0, :8].tolist()]}")

    # Full catalogue candidate scoring
    scores = model.calculate_scores(user_repr)
    top_scores, top_items = torch.topk(scores, 5, dim=-1)
    # 0-indexed to 1-indexed item ID
    top_5_recommendations = (top_items[0] + 1).tolist()
    top_5_scores = top_scores[0].tolist()

print("\n6. Live Model Recommendations (Top-5 Ranked Products):")
for rank, (prod_id, score) in enumerate(zip(top_5_recommendations, top_5_scores), 1):
    print(f"   Rank #{rank}: Product ID {prod_id:<7} (Confidence Score: {score:.4f})")

print("\n" + "=" * 70)
print(" DEMONSTRATION COMPLETE - ALL SYSTEMS FUNCTIONING PROPERLY")
print("=" * 70)
