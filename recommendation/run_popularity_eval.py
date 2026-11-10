"""Command-line runner for Popularity Baseline evaluation.

Evaluates the training-only popularity baseline across validation or test splits
and saves standardized result JSONs to results/popularity_{split}_evaluation.json.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from recommendation.popularity import evaluate_popularity_split
SEQUENCE_FILE = ROOT / "data" / "processed" / "sequences.jsonl"
RESULTS_DIR = ROOT / "results"


def main():
    parser = argparse.ArgumentParser(description="Evaluate Popularity Baseline")
    parser.add_argument("--split", choices=["validation", "test"], default="test",
                        help="Data split to evaluate (validation or test)")
    parser.add_argument("--k", type=int, default=10, help="Cutoff for top-k metrics")
    args = parser.parse_args()

    print(f"Loading user interaction sequences from {SEQUENCE_FILE}...")
    with open(SEQUENCE_FILE, "r", encoding="utf-8") as f:
        records = [json.loads(line) for line in f]

    print(f"\nEvaluating Popularity Baseline on '{args.split.upper()}' split (K={args.k})...")
    metrics = evaluate_popularity_split(records, k=args.k, split=args.split)

    print("\n" + "=" * 65)
    print(f" POPULARITY BASELINE RESULTS — {args.split.upper()} SPLIT (K={args.k})")
    print("=" * 65)
    print(f"Total Ranked Training Items: {metrics['ranking_size']:,}")
    print(f"\n1. Repeat-Aware Task ({metrics['repeat_aware']['users']:,} users):")
    print(f"   - Recall@{args.k}   : {metrics['repeat_aware']['recall']:.6f}")
    print(f"   - NDCG@{args.k}     : {metrics['repeat_aware']['ndcg']:.6f}")
    print(f"   - Hit Rate@{args.k} : {metrics['repeat_aware']['hit_rate']:.6f} ({metrics['repeat_aware']['hits']} hits)")

    print(f"\n2. Novel-Item Task ({metrics['novel_item']['users']:,} users with unobserved target):")
    print(f"   - Recall@{args.k}   : {metrics['novel_item']['recall']:.6f}")
    print(f"   - NDCG@{args.k}     : {metrics['novel_item']['ndcg']:.6f}")
    print(f"   - Hit Rate@{args.k} : {metrics['novel_item']['hit_rate']:.6f} ({metrics['novel_item']['hits']} hits)")
    print("=" * 65)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_file = RESULTS_DIR / f"popularity_{args.split}_evaluation.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"\nSaved standardized results to: {out_file}")


if __name__ == "__main__":
    main()
