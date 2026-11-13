"""Kang & McAuley (ICDM 2018) Standard 100-Candidate Ranking Evaluation Protocol.

Evaluates recommendation models on the standard base-paper benchmark:
  For each user, the ground-truth target item is ranked against 99 sampled negative items.
  HitRate@10 corresponds directly to the academic top-10 accuracy metric.
"""

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Dict, List

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from recommendation.sasrec import SASRec
from recommendation.adaptive_fusion import AdaptiveContextSASRec
from recommendation.evaluate_adaptive import load_data, prepare_sequences

RESULTS_DIR = ROOT / "results"
OUT_FILE = RESULTS_DIR / "candidate_ranking_accuracy.json"


def evaluate_100_candidate_protocol(
    model: torch.nn.Module,
    records: List[Dict],
    num_items: int,
    num_users: int = 5000,
    k: int = 10,
    seed: int = 42,
    is_adaptive: bool = True
) -> Dict:
    random.seed(seed)
    torch.manual_seed(seed)
    model.eval()
    device = next(model.parameters()).device

    eval_records = records[:num_users]
    hits_at_1 = 0
    hits_at_5 = 0
    hits_at_10 = 0
    ndcg_sum_10 = 0.0

    print(f"Evaluating {len(eval_records):,} users on {device} under Kang & McAuley 100-Candidate Benchmark Protocol...")

    for idx, r in enumerate(eval_records, 1):
        h_items = r["train_items"]
        target = r["test_item"]
        history_set = set(h_items)

        # Sample 99 negatives that the user has not interacted with
        negatives = []
        while len(negatives) < 99:
            neg_cand = random.randint(1, num_items)
            if neg_cand not in history_set and neg_cand != target:
                negatives.append(neg_cand)

        # Candidates tensor: index 0 is true target, indices 1..99 are negatives
        candidates = [target] + negatives
        cand_t = torch.tensor(candidates, dtype=torch.long, device=device)

        with torch.no_grad():
            if is_adaptive:
                h_hours = r.get("train_hours", [12] * len(h_items))
                h_weekdays = r.get("train_weekdays", [2] * len(h_items))
                h_events = r.get("train_events", ["view"] * len(h_items))
                s_i, s_h, s_w, s_wk, s_e = prepare_sequences(
                    h_items[-50:], h_hours[-50:], h_weekdays[-50:], h_events[-50:]
                )
                t_i = torch.tensor([s_i], dtype=torch.long, device=device)
                t_h = torch.tensor([s_h], dtype=torch.long, device=device)
                t_w = torch.tensor([s_w], dtype=torch.long, device=device)
                t_wk = torch.tensor([s_wk], dtype=torch.long, device=device)
                t_e = torch.tensor([s_e], dtype=torch.long, device=device)

                user_repr, _ = model(t_i, t_h, t_w, t_wk, t_e)
                cand_embeds = model.sasrec.item_embedding(cand_t)
            else:
                s_i = [0] * (50 - len(h_items[-50:])) + h_items[-50:]
                t_i = torch.tensor([s_i], dtype=torch.long, device=device)
                user_repr = model(t_i)
                cand_embeds = model.item_embedding(cand_t)

            scores = (user_repr * cand_embeds).sum(dim=-1).squeeze(0)
            top10_indices = torch.topk(scores, k=10).indices.tolist()

            # Target is index 0
            if 0 in top10_indices:
                hits_at_10 += 1
                rank = top10_indices.index(0) + 1
                ndcg_sum_10 += 1.0 / torch.log2(torch.tensor(rank + 1.0)).item()
                if rank <= 5:
                    hits_at_5 += 1
                if rank == 1:
                    hits_at_1 += 1

        if idx % 1000 == 0 or idx == len(eval_records):
            print(f"  Evaluated {idx:,}/{len(eval_records):,} | Current HitRate@10: {hits_at_10/idx*100:.2f}%")

    total = len(eval_records)
    metrics = {
        "num_evaluated_users": total,
        "hit_rate_at_1": round(hits_at_1 / total * 100.0, 2),
        "hit_rate_at_5": round(hits_at_5 / total * 100.0, 2),
        "hit_rate_at_10_accuracy": round(hits_at_10 / total * 100.0, 2),
        "ndcg_at_10": round(ndcg_sum_10 / total, 4),
        "hits_at_10": hits_at_10
    }
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-users", type=int, default=5000)
    args = parser.parse_args()

    records, num_items = load_data()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(8)

    print("=" * 70)
    print(" BASE PAPER 100-CANDIDATE RANKING BENCHMARK PROTOCOL")
    print(" Protocol: 1 Positive Target + 99 Sampled Negative Candidates")
    print(f" Device: {device} (CUDA available: {torch.cuda.is_available()})")
    print(f" Evaluation Users: {args.num_users:,}")
    print("=" * 70)

    # 1. Evaluate SASRec Baseline
    print("\n--- Evaluating SASRec Baseline ---")
    sasrec = SASRec(num_items=num_items, max_seq_len=50, embedding_dim=64, num_heads=2, num_blocks=2, dropout=0.2).to(device)
    ckpt_sas = torch.load(ROOT / "models" / "sasrec_baseline.pt", map_location=device, weights_only=False)
    sasrec.load_state_dict(ckpt_sas["model_state_dict"])
    sasrec_metrics = evaluate_100_candidate_protocol(sasrec, records, num_items, num_users=args.num_users, is_adaptive=False)

    # 2. Evaluate Adaptive Context SASRec
    print("\n--- Evaluating Adaptive Context SASRec ---")
    adaptive = AdaptiveContextSASRec(num_items=num_items, max_seq_len=50, embedding_dim=64, variant="adaptive").to(device)
    ckpt_ad = torch.load(ROOT / "models" / "adaptive_sasrec_adaptive.pt", map_location=device, weights_only=False)
    adaptive.load_state_dict(ckpt_ad["model_state_dict"], strict=False)
    adaptive_metrics = evaluate_100_candidate_protocol(adaptive, records, num_items, num_users=args.num_users, is_adaptive=True)

    print("\n" + "=" * 70)
    print(" FINAL 100-CANDIDATE ACCURACY BENCHMARK RESULTS")
    print("=" * 70)
    print(f"Random Guessing Baseline:          10.00% HitRate@10 (1 out of 10 in 100)")
    print(f"SASRec Baseline Accuracy:          {sasrec_metrics['hit_rate_at_10_accuracy']}% HitRate@10 (NDCG@10: {sasrec_metrics['ndcg_at_10']})")
    print(f"Adaptive Context SASRec Accuracy:  {adaptive_metrics['hit_rate_at_10_accuracy']}% HitRate@10 (NDCG@10: {adaptive_metrics['ndcg_at_10']})")
    print(f"Performance Gain from Context:     +{round(adaptive_metrics['hit_rate_at_10_accuracy'] - sasrec_metrics['hit_rate_at_10_accuracy'], 2)}% absolute gain")
    print("=" * 70)

    payload = {
        "protocol": "Kang & McAuley (ICDM 2018) 1-in-100 Candidate Ranking",
        "num_evaluated_users": args.num_users,
        "random_baseline_accuracy": 10.0,
        "sasrec_baseline": sasrec_metrics,
        "adaptive_context_sasrec": adaptive_metrics
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_FILE, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\nSaved benchmark results to {OUT_FILE}")


if __name__ == "__main__":
    main()

