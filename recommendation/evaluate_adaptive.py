import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from recommendation.adaptive_fusion import AdaptiveContextSASRec
from recommendation.popularity import evaluate_popularity_split

SEQUENCE_FILE = ROOT / "data" / "processed" / "sequences.jsonl"
MAPPING_FILE = ROOT / "data" / "processed" / "item_mapping.json"
RESULTS_DIR = ROOT / "results"
DEFAULT_CHECKPOINT = ROOT / "models" / "adaptive_sasrec_adaptive.pt"

MAX_SEQ_LEN = 50
EMBEDDING_DIM = 64
K = 10
BATCH_SIZE = 128
EVENT_MAP = {"view": 1, "addtocart": 2, "transaction": 3}


def load_data():
    with open(SEQUENCE_FILE, "r", encoding="utf-8") as file:
        records = [json.loads(line) for line in file]
    with open(MAPPING_FILE, "r", encoding="utf-8") as file:
        item_mapping = json.load(file)
    return records, len(item_mapping)


def load_neural_weights(model, checkpoint):
    """Older neural checkpoints predate the unused popularity buffer."""
    state = dict(checkpoint.get("model_state_dict", checkpoint))
    state.setdefault("popularity_scores", model.popularity_scores)
    model.load_state_dict(state)


def eligible_records_for_eval(records):
    return [r for r in records if len(r["train_items"]) >= 2]


def evaluation_example(record, split):
    """Return aligned observed history and the next item, never its context."""
    if split not in ("validation", "test"):
        raise ValueError(f"Invalid split: {split}")
    try:
        items, hours, weekdays, events = [
            list(record["train_" + key]) for key in ("items", "hours", "weekdays", "events")
        ]
        if split == "test":
            items.append(record["validation_item"])
            hours.append(record["validation_hour"])
            weekdays.append(record["validation_weekday"])
            events.append(record["validation_event"])
    except KeyError as exc:
        raise ValueError(f"Missing {exc}. Rerun recommendation/preprocessing.py") from exc
    if not len(items) == len(hours) == len(weekdays) == len(events):
        raise ValueError("Misaligned history. Rerun recommendation/preprocessing.py")
    return items, hours, weekdays, events, record[split + "_item"]


def prepare_sequences(items, hours, weekdays, events):
    pad_len = MAX_SEQ_LEN - len(items)
    item_seq = [0] * pad_len + items
    hour_seq = [0] * pad_len + [h + 1 for h in hours]
    weekday_seq = [0] * pad_len + [w + 1 for w in weekdays]
    weekend_seq = [0] * pad_len + [2 if w in (5, 6) else 1 for w in weekdays]
    event_seq = [0] * pad_len + [EVENT_MAP.get(e, 1) if isinstance(e, str) else int(e) for e in events]
    return item_seq, hour_seq, weekday_seq, weekend_seq, event_seq


def update_metric_totals(top_items, targets, hits, ndcg_sum):
    for ranked_items, target in zip(top_items, targets):
        ranked_list = ranked_items.tolist()
        if target in ranked_list:
            hits += 1
            rank = ranked_list.index(target) + 1
            ndcg_sum += 1.0 / torch.log2(torch.tensor(rank + 1.0)).item()
    return hits, ndcg_sum


def evaluate_records(
    model: torch.nn.Module,
    records: List[Dict],
    split: str = "validation",
    k: int = 10,
    batch_size: int = 128,
    device: torch.device = torch.device("cpu"),
    progress: bool = True
) -> Dict[str, Union[Dict, int, str]]:
    """Evaluate recommendation model on repeat-aware and novel-item tasks."""
    model.eval()

    eligible_records = eligible_records_for_eval(records)
    total_users = len(eligible_records)

    repeat_hits = 0
    repeat_ndcg = 0.0
    novel_hits = 0
    novel_ndcg = 0.0
    evaluated_users = 0
    novel_users = 0
    repeated_count = 0

    with torch.no_grad():
        for start in range(0, total_users, batch_size):
            batch_records = eligible_records[start : start + batch_size]

            b_item, b_hour, b_wkday, b_wkend, b_evt = [], [], [], [], []
            histories = []
            targets = []

            for r in batch_records:
                h_items, h_hours, h_weekdays, h_events, target = evaluation_example(r, split)
                s_i, s_h, s_w, s_wk, s_e = prepare_sequences(
                    h_items[-MAX_SEQ_LEN:],
                    h_hours[-MAX_SEQ_LEN:],
                    h_weekdays[-MAX_SEQ_LEN:],
                    h_events[-MAX_SEQ_LEN:]
                )
                b_item.append(s_i)
                b_hour.append(s_h)
                b_wkday.append(s_w)
                b_wkend.append(s_wk)
                b_evt.append(s_e)
                histories.append(set(h_items))
                targets.append(target)

            t_item = torch.tensor(b_item, dtype=torch.long, device=device)
            t_hour = torch.tensor(b_hour, dtype=torch.long, device=device)
            t_wkday = torch.tensor(b_wkday, dtype=torch.long, device=device)
            t_wkend = torch.tensor(b_wkend, dtype=torch.long, device=device)
            t_evt = torch.tensor(b_evt, dtype=torch.long, device=device)

            user_repr, _ = model(t_item, t_hour, t_wkday, t_wkend, t_evt)
            scores = model.calculate_scores(user_repr)

            # Repeat-aware evaluation
            all_top = torch.topk(scores, k=min(k, scores.size(1)), dim=1).indices + 1
            repeat_hits, repeat_ndcg = update_metric_totals(
                all_top.cpu(), targets, repeat_hits, repeat_ndcg
            )
            evaluated_users += len(targets)

            # Novel-item evaluation
            novel_batch_indices = [
                i for i, target in enumerate(targets)
                if target not in histories[i]
            ]
            if novel_batch_indices:
                novel_scores = scores.clone()
                for i in novel_batch_indices:
                    for item in histories[i]:
                        if 1 <= item <= scores.size(1):
                            novel_scores[i, item - 1] = float("-inf")

                batch_novel_scores = novel_scores[novel_batch_indices]
                batch_novel_top = torch.topk(batch_novel_scores, k=min(k, scores.size(1)), dim=1).indices + 1
                novel_batch_targets = [targets[i] for i in novel_batch_indices]

                novel_hits, novel_ndcg = update_metric_totals(
                    batch_novel_top.cpu(), novel_batch_targets, novel_hits, novel_ndcg
                )
                novel_users += len(novel_batch_indices)

            repeated_count += len(batch_records) - len(novel_batch_indices)

            if progress and (start // batch_size) % 100 == 0:
                print(f"Evaluated: {min(start + batch_size, total_users):,}/{total_users:,}")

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
    popularity_metrics = evaluate_popularity_split(records, k=k, split=split)

    return {
        "k": k,
        "split": split,
        "evaluation_users": total_users,
        "repeat_aware": repeat_metrics,
        "novel_item": novel_metrics,
        "popularity_baseline": popularity_metrics
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate Adaptive Context Fusion SASRec")
    parser.add_argument("--checkpoint", type=str, default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--variant", "--fusion-mode", dest="variant", type=str, default=None,
                        choices=["popularity", "sequential_only", "context_only", "fixed", "concat", "adaptive", "bounded"])
    args = parser.parse_args()

    k = args.k
    batch_size = args.batch_size
    device = torch.device("cpu")
    torch.set_num_threads(8)

    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.is_absolute():
        checkpoint_path = ROOT / checkpoint_path

    records, num_items = load_data()

    variant = args.variant or "adaptive"
    checkpoint = None
    if checkpoint_path.exists() and variant != "popularity":
        print(f"Loading checkpoint from: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        variant = checkpoint.get("variant", checkpoint.get("fusion_mode", variant))
        if args.variant and variant != args.variant:
            raise ValueError(f"Requested {args.variant}, checkpoint contains {variant}")

    model = AdaptiveContextSASRec(
        num_items=num_items,
        max_seq_len=MAX_SEQ_LEN,
        embedding_dim=EMBEDDING_DIM,
        variant=variant
    ).to(device)

    if variant == "popularity":
        print("Initializing popularity scores from training interactions...")
        model.load_training_popularity(SEQUENCE_FILE)
    elif checkpoint is not None:
        load_neural_weights(model, checkpoint)
    else:
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found at: {checkpoint_path}")

    print(f"Evaluation users: {len(records):,}")
    print(f"Variant: {variant} | Split: {args.split} | Top-K: {k}")

    res = evaluate_records(
        model=model,
        records=records,
        split=args.split,
        k=k,
        batch_size=batch_size,
        device=device,
        progress=True
    )

    repeat_metrics = res["repeat_aware"]
    novel_metrics = res["novel_item"]
    popularity_metrics = res["popularity_baseline"]

    print(f"\n========== {args.split.upper()} REPEAT-AWARE EVALUATION ==========")
    print("Users:", repeat_metrics["users"])
    print("Hits:", repeat_metrics["hits"])
    print(f"Recall@{k}: {repeat_metrics['recall']:.6f}")
    print(f"NDCG@{k}: {repeat_metrics['ndcg']:.6f}")
    print(f"Hit Rate@{k}: {repeat_metrics['hit_rate']:.6f}")

    print(f"\n========== {args.split.upper()} NOVEL-ITEM EVALUATION ==========")
    print("Novel users:", novel_metrics["users"])
    print(f"Recall@{k}: {novel_metrics['recall']:.6f}")
    print(f"NDCG@{k}: {novel_metrics['ndcg']:.6f}")
    print(f"Hit Rate@{k}: {novel_metrics['hit_rate']:.6f}")

    print(f"\n========== {args.split.upper()} POPULARITY BASELINE ==========")
    print("Training-ranked items:", popularity_metrics["ranking_size"])
    print(f"Repeat-aware Recall@{k}: {popularity_metrics['repeat_aware']['recall']:.6f}")
    print(f"Novel-item Recall@{k}: {popularity_metrics['novel_item']['recall']:.6f}")

    results = {
        "k": k,
        "split": args.split,
        "variant": variant,
        "fusion_mode": variant,
        "evaluation_users": res["evaluation_users"],
        "model": {
            "checkpoint": str(checkpoint_path) if checkpoint is not None else "non_parametric_popularity",
            "repeat_aware": repeat_metrics,
            "novel_item": novel_metrics,
        },
        "popularity_baseline": popularity_metrics,
    }

    out_file = RESULTS_DIR / f"adaptive_sasrec_{variant}_{args.split}_evaluation_v2.json"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved results: {out_file}")
    print("Evaluation completed.")


if __name__ == "__main__":
    main()
