
import json
import argparse
from collections import Counter
from pathlib import Path

import torch

from recommendation.sasrec import SASRec


ROOT = Path(__file__).resolve().parents[1]

SEQUENCE_FILE = ROOT / "data" / "processed" / "sequences.jsonl"
MAPPING_FILE = ROOT / "data" / "processed" / "item_mapping.json"
CHECKPOINT_FILE = ROOT / "models" / "sasrec_baseline.pt"

K = 10
BATCH_SIZE = 128
MAX_SEQ_LEN = 50
EMBEDDING_DIM = 64
RESULTS_DIR = ROOT / "results"


def load_data():
    with open(SEQUENCE_FILE, "r", encoding="utf-8") as file:
        records = [json.loads(line) for line in file]

    with open(MAPPING_FILE, "r", encoding="utf-8") as file:
        item_mapping = json.load(file)

    return records, len(item_mapping)


def prepare_sequence(items):
    items = items[-MAX_SEQ_LEN:]
    return [0] * (MAX_SEQ_LEN - len(items)) + items


def calculate_metrics(top_items, targets):
    hits = 0
    ndcg_sum = 0.0

    for i, target in enumerate(targets):
        ranked_items = top_items[i].tolist()

        if target in ranked_items:
            hits += 1
            rank = ranked_items.index(target) + 1
            ndcg_sum += 1.0 / torch.log2(
                torch.tensor(rank + 1.0)
            ).item()

    total = len(targets)

    return {
        "hits": hits,
        "recall": hits / total if total else 0.0,
        "ndcg": ndcg_sum / total if total else 0.0,
        "hit_rate": hits / total if total else 0.0
    }


def update_metric_totals(top_items, targets, hits, ndcg_sum):
    """Update one-target ranking totals without retaining all predictions."""
    for ranked_items, target in zip(top_items, targets):
        ranked_list = ranked_items.tolist()
        if target in ranked_list:
            hits += 1
            rank = ranked_list.index(target) + 1
            ndcg_sum += 1.0 / torch.log2(
                torch.tensor(rank + 1.0)
            ).item()
    return hits, ndcg_sum


def build_popularity_ranking(records):
    """Rank items using training interactions only."""
    popularity = Counter()
    for record in records:
        if len(record["train_items"]) >= 2:
            popularity.update(record["train_items"])
    return [item for item, _ in popularity.most_common()]


def popularity_recommendations(ranking, history, k, exclude_history):
    """Return up to k popularity-ranked items, backfilling after filtering."""
    if not exclude_history:
        return ranking[:k]

    recommendations = []
    for item in ranking:
        if item in history:
            continue
        recommendations.append(item)
        if len(recommendations) == k:
            break
    return recommendations


def evaluate_popularity(records, k, target_field):
    ranking = build_popularity_ranking(records)
    repeat_hits = 0
    repeat_ndcg = 0.0
    novel_hits = 0
    novel_ndcg = 0.0
    repeat_users = 0
    novel_users = 0

    for record in records:
        if len(record["train_items"]) < 2:
            continue

        history_items = list(record["train_items"])
        if target_field == "test_item":
            history_items.append(record["validation_item"])

        history = set(history_items)
        target = record[target_field]

        top_items = popularity_recommendations(
            ranking,
            history,
            k,
            exclude_history=False
        )
        repeat_hits, repeat_ndcg = update_metric_totals(
            [torch.tensor(top_items)],
            [target],
            repeat_hits,
            repeat_ndcg
        )
        repeat_users += 1

        if target not in history:
            top_items = popularity_recommendations(
                ranking,
                history,
                k,
                exclude_history=True
            )
            novel_hits, novel_ndcg = update_metric_totals(
                [torch.tensor(top_items)],
                [target],
                novel_hits,
                novel_ndcg
            )
            novel_users += 1

    return {
        "repeat_aware": {
            "users": repeat_users,
            "hits": repeat_hits,
            "recall": repeat_hits / repeat_users if repeat_users else 0.0,
            "ndcg": repeat_ndcg / repeat_users if repeat_users else 0.0,
            "hit_rate": repeat_hits / repeat_users if repeat_users else 0.0,
        },
        "novel_item": {
            "users": novel_users,
            "hits": novel_hits,
            "recall": novel_hits / novel_users if novel_users else 0.0,
            "ndcg": novel_ndcg / novel_users if novel_users else 0.0,
            "hit_rate": novel_hits / novel_users if novel_users else 0.0,
        },
        "ranking_size": len(ranking),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--split",
        choices=("validation", "test"),
        default="test"
    )
    args = parser.parse_args()

    device = torch.device("cpu")

    records, num_items = load_data()

    checkpoint = torch.load(
        CHECKPOINT_FILE,
        map_location=device,
        weights_only=True
    )

    model = SASRec(
        num_items=num_items,
        max_seq_len=MAX_SEQ_LEN,
        embedding_dim=EMBEDDING_DIM,
        num_heads=2,
        num_blocks=2,
        dropout=0.2
    ).to(device)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    target_field = (
        "validation_item"
        if args.split == "validation"
        else "test_item"
    )
    eligible_records = [
        record for record in records
        if len(record["train_items"]) >= 2
    ]

    print("Evaluation users:", len(eligible_records))

    repeat_hits = 0
    repeat_ndcg = 0.0
    novel_hits = 0
    novel_ndcg = 0.0
    evaluated_users = 0
    novel_users = 0
    repeated_count = 0

    with torch.no_grad():

        for start in range(0, len(eligible_records), BATCH_SIZE):

            batch_records = eligible_records[
                start:start + BATCH_SIZE
            ]

            sequences = []
            histories = []
            targets = []

            for record in batch_records:

                history_items = list(record["train_items"])
                if target_field == "test_item":
                    history_items.append(record["validation_item"])

                sequences.append(prepare_sequence(history_items))
                histories.append(set(history_items))
                targets.append(record[target_field])

            sequences = torch.tensor(
                sequences,
                dtype=torch.long,
                device=device
            )

            user_repr = model(sequences)
            scores = model.calculate_scores(user_repr)

            # Experiment 1: Repeat-aware evaluation.
            # Previously interacted products remain eligible.
            all_top = torch.topk(
                scores, k=K, dim=1
            ).indices + 1

            repeat_hits, repeat_ndcg = update_metric_totals(
                all_top.cpu(),
                targets,
                repeat_hits,
                repeat_ndcg
            )
            evaluated_users += len(targets)

            # Experiment 2: Novel-item evaluation.
            # Historical products are excluded only for novel targets.
            novel_scores = scores.clone()
            novel_batch_indices = [
                i for i, target in enumerate(targets)
                if target not in histories[i]
            ]

            if novel_batch_indices:
                for i in novel_batch_indices:
                    for item in histories[i]:
                        novel_scores[i, item - 1] = float("-inf")

                batch_novel_scores = novel_scores[
                    novel_batch_indices
                ]

                batch_novel_top = torch.topk(
                    batch_novel_scores, k=K, dim=1
                ).indices + 1

                novel_batch_targets = [
                    targets[i] for i in novel_batch_indices
                ]
                novel_hits, novel_ndcg = update_metric_totals(
                    batch_novel_top.cpu(),
                    novel_batch_targets,
                    novel_hits,
                    novel_ndcg
                )
                novel_users += len(novel_batch_indices)

            repeated_count += len(batch_records) - len(novel_batch_indices)

            if (start // BATCH_SIZE) % 100 == 0:
                print(
                    f"Evaluated: "
                    f"{min(start + BATCH_SIZE, len(eligible_records)):,}"
                    f"/{len(eligible_records):,}"
                )

    repeat_metrics = {
        "users": evaluated_users,
        "hits": repeat_hits,
        "recall": repeat_hits / evaluated_users if evaluated_users else 0.0,
        "ndcg": repeat_ndcg / evaluated_users if evaluated_users else 0.0,
        "hit_rate": repeat_hits / evaluated_users if evaluated_users else 0.0,
    }
    novel_metrics = {
        "users": novel_users,
        "hits": novel_hits,
        "recall": novel_hits / novel_users if novel_users else 0.0,
        "ndcg": novel_ndcg / novel_users if novel_users else 0.0,
        "hit_rate": novel_hits / novel_users if novel_users else 0.0,
    }
    popularity_metrics = evaluate_popularity(
        eligible_records, K, target_field
    )

    print(f"\n========== {args.split.upper()} REPEAT-AWARE EVALUATION ==========")
    print("Users:", repeat_metrics["users"])
    print("Hits:", repeat_metrics["hits"])
    print(f"Recall@{K}: {repeat_metrics['recall']:.6f}")
    print(f"NDCG@{K}: {repeat_metrics['ndcg']:.6f}")
    print(f"Hit Rate@{K}: {repeat_metrics['hit_rate']:.6f}")

    print(f"\n========== {args.split.upper()} NOVEL-ITEM EVALUATION ==========")
    print("Novel users:", novel_metrics["users"])
    print("Repeated targets excluded:", repeated_count)
    print(f"Recall@{K}: {novel_metrics['recall']:.6f}")
    print(f"NDCG@{K}: {novel_metrics['ndcg']:.6f}")
    print(f"Hit Rate@{K}: {novel_metrics['hit_rate']:.6f}")

    print(f"\n========== {args.split.upper()} POPULARITY BASELINE ==========")
    print("Training-ranked items:", popularity_metrics["ranking_size"])
    print(
        f"Repeat-aware Recall@{K}: "
        f"{popularity_metrics['repeat_aware']['recall']:.6f}"
    )
    print(
        f"Novel-item Recall@{K}: "
        f"{popularity_metrics['novel_item']['recall']:.6f}"
    )

    results = {
        "k": K,
        "split": args.split,
        "evaluation_users": len(eligible_records),
        "model": {
            "checkpoint": str(CHECKPOINT_FILE),
            "repeat_aware": repeat_metrics,
            "novel_item": novel_metrics,
        },
        "popularity_baseline": popularity_metrics,
    }
    results_file = (
        RESULTS_DIR
        / f"sasrec_baseline_{args.split}_evaluation.json"
    )
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with results_file.open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=2)
    print(f"Saved results: {results_file}")

    print("\nEvaluation completed.")


if __name__ == "__main__":
    main()
