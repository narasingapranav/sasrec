import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FILE = ROOT / "data" / "processed" / "sequences.jsonl"


def main():
    with FILE.open(encoding="utf-8") as file:
        records = [json.loads(line) for line in file]

    from recommendation.evaluate import (
        build_popularity_ranking,
        evaluate_popularity,
    )

    ranking = build_popularity_ranking(records)
    metrics = evaluate_popularity(
        records,
        k=10,
        target_field="test_item"
    )

    print("\n========== Popularity Baseline Diagnostic ==========")
    print("Training-ranked items:", len(ranking))
    print("Repeat-aware metrics:", metrics["repeat_aware"])
    print("Novel-item metrics:", metrics["novel_item"])
    print("====================================================")


if __name__ == "__main__":
    main()
