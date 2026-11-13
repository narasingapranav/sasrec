"""Test the trained Adaptive Context Fusion model on validation/test subsets and show detailed metrics."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

from recommendation.adaptive_fusion import AdaptiveContextSASRec
from recommendation.evaluate_adaptive import load_data, prepare_sequences, update_metric_totals

CHECKPOINT_PATH = ROOT / "models" / "adaptive_sasrec_adaptive.pt"
MAPPING_FILE = ROOT / "data" / "processed" / "item_mapping.json"
MAX_SEQ_LEN = 50
EMBEDDING_DIM = 64


def test_on_data(num_samples=2000, k=10, split="test"):
    print("=" * 70)
    print(f" TESTING TRAINED ADAPTIVE CONTEXT FUSION MODEL ON {num_samples:,} USERS ({split.upper()} SPLIT)")
    print("=" * 70)

    device = torch.device("cpu")
    torch.set_num_threads(8)

    with open(MAPPING_FILE, "r", encoding="utf-8") as f:
        item_mapping = json.load(f)
    num_items = len(item_mapping)

    records, _ = load_data()

    # Filter eligible records
    eligible = [r for r in records if len(r["train_items"]) >= 2]
    eval_records = eligible[:num_samples]

    print(f"\n1. Evaluation Sample Size: {len(eval_records):,} users")
    print(f"   Catalogue Size: {num_items:,} items")
    print(f"   Checkpoint: {CHECKPOINT_PATH.name}")

    # Load model
    model = AdaptiveContextSASRec(
        num_items=num_items,
        max_seq_len=MAX_SEQ_LEN,
        embedding_dim=EMBEDDING_DIM,
        fusion_mode="adaptive"
    ).to(device)

    ckpt = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    print("   Model weights loaded successfully.")

    # 1. Inspect dynamic gate behavior across real user sequences
    print("\n2. Dynamic Gate Analysis across test users:")
    sample_gate_means = []

    batch_size = 128
    repeat_records = []
    novel_records = []

    for r in eval_records:
        if split == "validation":
            hist_items = r["train_items"]
            hist_hours = r["train_hours"]
            hist_weekdays = r["train_weekdays"]
            hist_events = r["train_events"]
            target = r["validation_item"]
        else:
            hist_items = r["train_items"] + [r["validation_item"]]
            hist_hours = r["train_hours"] + [r["train_hours"][-1]]
            hist_weekdays = r["train_weekdays"] + [r["train_weekdays"][-1]]
            hist_events = r["train_events"] + [r.get("validation_event", "view")]
            target = r["test_item"]

        rec = (hist_items, hist_hours, hist_weekdays, hist_events, target)
        repeat_records.append(rec)

        if target not in set(hist_items):
            novel_records.append(rec)

    # Evaluate Repeat-aware
    def evaluate_list(data_list, mask_seen=False):
        hits = 0
        ndcg_sum = 0.0
        total = len(data_list)
        all_gates = []

        for i in range(0, total, batch_size):
            batch = data_list[i : i + batch_size]
            b_item, b_hour, b_wkday, b_wkend, b_evt = [], [], [], [], []
            targets = []

            for items, hours, weekdays, events, target in batch:
                si, sh, sw, swk, se = prepare_sequences(
                    items[-MAX_SEQ_LEN:], hours[-MAX_SEQ_LEN:], weekdays[-MAX_SEQ_LEN:], events[-MAX_SEQ_LEN:]
                )
                b_item.append(si)
                b_hour.append(sh)
                b_wkday.append(sw)
                b_wkend.append(swk)
                b_evt.append(se)
                targets.append(target)

            ti = torch.tensor(b_item, dtype=torch.long, device=device)
            th = torch.tensor(b_hour, dtype=torch.long, device=device)
            tw = torch.tensor(b_wkday, dtype=torch.long, device=device)
            twk = torch.tensor(b_wkend, dtype=torch.long, device=device)
            te = torch.tensor(b_evt, dtype=torch.long, device=device)

            with torch.no_grad():
                user_repr, aux = model(ti, th, tw, twk, te)
                g = aux["gate"]
                all_gates.append(g.mean().item())

                scores = model.calculate_scores(user_repr)

                if mask_seen:
                    for row_idx, (items, _, _, _, _) in enumerate(batch):
                        for seen in set(items):
                            if 1 <= seen <= scores.size(1):
                                scores[row_idx, seen - 1] = float("-inf")

                _, top_indices = torch.topk(scores, k, dim=-1)
                top_items = top_indices + 1
                hits, ndcg_sum = update_metric_totals(top_items, targets, hits, ndcg_sum)

        avg_gate = sum(all_gates) / len(all_gates) if all_gates else 0.5
        return {
            "users": total,
            "hits": hits,
            "recall": hits / total if total else 0.0,
            "ndcg": ndcg_sum / total if total else 0.0,
            "hit_rate": hits / total if total else 0.0,
            "avg_gate": avg_gate
        }

    print("   Running Repeat-Aware Evaluation (Full Catalogue Ranking)...")
    res_repeat = evaluate_list(repeat_records, mask_seen=False)

    print("   Running Novel-Item Evaluation (Seen Items Masked)...")
    res_novel = evaluate_list(novel_records, mask_seen=True)

    print("\n" + "=" * 70)
    print(f" EXPERIMENTAL RESULTS SUMMARY (Top-{k})")
    print("=" * 70)
    print(f"1. Repeat-Aware Next-Item Prediction ({res_repeat['users']:,} users):")
    print(f"   - Recall@{k}   : {res_repeat['recall']:.6f}")
    print(f"   - NDCG@{k}     : {res_repeat['ndcg']:.6f}")
    print(f"   - Hit Rate@{k} : {res_repeat['hit_rate']:.6f} ({res_repeat['hits']} hits)")
    print(f"   - Average Gate Weight g (Sequential vs Context): {res_repeat['avg_gate']:.4f} sequential / {1 - res_repeat['avg_gate']:.4f} context")

    print(f"\n2. Novel-Item Recommendation ({res_novel['users']:,} users):")
    print(f"   - Recall@{k}   : {res_novel['recall']:.6f}")
    print(f"   - NDCG@{k}     : {res_novel['ndcg']:.6f}")
    print(f"   - Hit Rate@{k} : {res_novel['hit_rate']:.6f} ({res_novel['hits']} hits)")

    print("\n3. Demonstration of 3 Individual User Predictions:")
    weekday_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    for i in range(3):
        items, hours, weekdays, events, target = repeat_records[i]
        si, sh, sw, swk, se = prepare_sequences(items[-MAX_SEQ_LEN:], hours[-MAX_SEQ_LEN:], weekdays[-MAX_SEQ_LEN:], events[-MAX_SEQ_LEN:])
        ti = torch.tensor([si], dtype=torch.long, device=device)
        th = torch.tensor([sh], dtype=torch.long, device=device)
        tw = torch.tensor([sw], dtype=torch.long, device=device)
        twk = torch.tensor([swk], dtype=torch.long, device=device)
        te = torch.tensor([se], dtype=torch.long, device=device)

        with torch.no_grad():
            user_repr, aux = model(ti, th, tw, twk, te)
            scores = model.calculate_scores(user_repr)
            top_scores, top_idx = torch.topk(scores, 5, dim=-1)
            rec_items = (top_idx[0] + 1).tolist()
            gate_val = aux["gate"].mean().item()

        last_item = items[-1]
        last_hr = hours[-1]
        last_day = weekday_names[weekdays[-1]] if 0 <= weekdays[-1] < 7 else f"Day {weekdays[-1]}"
        last_evt = events[-1]

        hit_indicator = "[HIT!]" if target in rec_items else "[Miss]"

        print(f"\n   User #{i+1}:")
        print(f"     Last Interaction: Product {last_item} at {last_hr:02d}:00 ({last_day}) - Action: {last_evt.upper()}")
        print(f"     Learned Gate: g = {gate_val:.3f} (Sequential: {gate_val*100:.1f}%, Context: {(1-gate_val)*100:.1f}%)")
        print(f"     Ground Truth Target: {target}")
        print(f"     Top-5 Model Recommendations: {rec_items} {hit_indicator}")

    print("\n" + "=" * 70)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=2000)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--split", type=str, default="test")
    args = parser.parse_args()
    test_on_data(num_samples=args.samples, k=args.k, split=args.split)
