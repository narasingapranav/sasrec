import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FILE = ROOT / "data" / "processed" / "sequences.jsonl"


def main():
    with FILE.open(encoding="utf-8") as file:
        records = [json.loads(line) for line in file]

    from recommendation.popularity import (
        build_popularity_ranking,
        evaluate_popularity_split,
    )

    ranking = build_popularity_ranking(records)
    metrics = evaluate_popularity_split(
        records,
        k=10,
        split="test"
    )

    print("\n========== Popularity Baseline Diagnostic ==========")
    print("Training-ranked items:", len(ranking))
    print("Repeat-aware metrics:", metrics["repeat_aware"])
    print("Novel-item metrics:", metrics["novel_item"])
    print("====================================================")


if __name__ == "__main__":
    main()
