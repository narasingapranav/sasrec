import argparse
import json
from pathlib import Path
import torch

from recommendation.adaptive_fusion import AdaptiveContextSASRec

ROOT = Path(__file__).resolve().parents[1]
SEQUENCE_FILE = ROOT / "data" / "processed" / "sequences.jsonl"
MAPPING_FILE = ROOT / "data" / "processed" / "item_mapping.json"
RESULTS_DIR = ROOT / "results"

MAX_SEQ_LEN = 50
EMBEDDING_DIM = 64
EVENT_MAP = {"view": 1, "addtocart": 2, "transaction": 3}


def load_data():
    with open(SEQUENCE_FILE, "r", encoding="utf-8") as file:
        records = [json.loads(line) for line in file]
    with open(MAPPING_FILE, "r", encoding="utf-8") as file:
        item_mapping = json.load(file)
    return records, len(item_mapping)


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


def evaluate_adaptive_model(model, records, split="test", k=10, batch_size=128, device=torch.device("cpu")):
    model.eval()
    repeat_records = []
    novel_records = []

    for r in records:
        if len(r["train_items"]) < 2:
            continue
        if split == "validation":
            history_items = r["train_items"]
            history_hours = r["train_hours"]
            history_weekdays = r["train_weekdays"]
            history_events = r["train_events"]
            target_item = r["validation_item"]
        else:
            history_items = r["train_items"] + [r["validation_item"]]
            history_hours = r["train_hours"] + [r["train_hours"][-1]]
            history_weekdays = r["train_weekdays"] + [r["train_weekdays"][-1]]
            val_event = r.get("validation_event", "view")
            history_events = r["train_events"] + [val_event]
            target_item = r["test_item"]

        record_tuple = (history_items, history_hours, history_weekdays, history_events, target_item)
        repeat_records.append(record_tuple)

        # Novel item check
        history_set = set(history_items)
        if target_item not in history_set:
            novel_records.append(record_tuple)

    print(f"\nEvaluating split='{split}' with k={k}")
    print(f"Repeat-aware candidates: {len(repeat_records):,}")
    print(f"Novel-item candidates: {len(novel_records):,}")

    def run_eval(records_list, mask_history=False):
        hits = 0
        ndcg_sum = 0.0
        total = len(records_list)

        for i in range(0, total, batch_size):
            batch = records_list[i : i + batch_size]
            b_item_seq, b_hour_seq, b_wkday_seq, b_wkend_seq, b_evt_seq = [], [], [], [], []
            targets = []

            for items, hours, weekdays, events, target in batch:
                seq_i, seq_h, seq_w, seq_wk, seq_e = prepare_sequences(
                    items[-MAX_SEQ_LEN:], hours[-MAX_SEQ_LEN:], weekdays[-MAX_SEQ_LEN:], events[-MAX_SEQ_LEN:]
                )
                b_item_seq.append(seq_i)
                b_hour_seq.append(seq_h)
                b_wkday_seq.append(seq_w)
                b_wkend_seq.append(seq_wk)
                b_evt_seq.append(seq_e)
                targets.append(target)

            t_item = torch.tensor(b_item_seq, dtype=torch.long, device=device)
            t_hour = torch.tensor(b_hour_seq, dtype=torch.long, device=device)
            t_wkday = torch.tensor(b_wkday_seq, dtype=torch.long, device=device)
            t_wkend = torch.tensor(b_wkend_seq, dtype=torch.long, device=device)
            t_evt = torch.tensor(b_evt_seq, dtype=torch.long, device=device)

            with torch.no_grad():
                user_repr, _ = model(t_item, t_hour, t_wkday, t_wkend, t_evt)
                scores = model.calculate_scores(user_repr)

                if mask_history:
                    for row_idx, (items, _, _, _, _) in enumerate(batch):
                        for seen in set(items):
                            if 1 <= seen <= scores.size(1):
                                scores[row_idx, seen - 1] = float("-inf")

                top_scores, top_indices = torch.topk(scores, k, dim=-1)
                # 0-indexed to 1-indexed item IDs
                top_items = top_indices + 1
                hits, ndcg_sum = update_metric_totals(top_items, targets, hits, ndcg_sum)

        return {
            "users": total,
            "hits": hits,
            "recall": hits / total if total else 0.0,
            "ndcg": ndcg_sum / total if total else 0.0,
            "hit_rate": hits / total if total else 0.0,
        }

    print("Running repeat-aware evaluation...")
    repeat_res = run_eval(repeat_records, mask_history=False)
    print(f"Repeat-aware Recall@{k}: {repeat_res['recall']:.6f}, NDCG@{k}: {repeat_res['ndcg']:.6f}, Hits: {repeat_res['hits']}")

    print("Running novel-item evaluation...")
    novel_res = run_eval(novel_records, mask_history=True)
    print(f"Novel-item Recall@{k}: {novel_res['recall']:.6f}, NDCG@{k}: {novel_res['ndcg']:.6f}, Hits: {novel_res['hits']}")

    return {"repeat_aware": repeat_res, "novel_item": novel_res}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--split", type=str, default="test", choices=["validation", "test"])
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--fusion-mode", type=str, default="adaptive")
    args = parser.parse_args()

    records, num_items = load_data()
    device = torch.device("cpu")
    torch.set_num_threads(8)

    model = AdaptiveContextSASRec(
        num_items=num_items,
        max_seq_len=MAX_SEQ_LEN,
        embedding_dim=EMBEDDING_DIM,
        fusion_mode=args.fusion_mode
    ).to(device)

    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.is_absolute():
        checkpoint_path = ROOT / checkpoint_path

    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if "model_state_dict" in ckpt:
        model.load_state_dict(ckpt["model_state_dict"])
    else:
        model.load_state_dict(ckpt)

    print(f"Loaded checkpoint from {checkpoint_path}")
    results = evaluate_adaptive_model(
        model, records, split=args.split, k=args.k, batch_size=args.batch_size, device=device
    )

    out_file = RESULTS_DIR / f"adaptive_sasrec_{args.fusion_mode}_{args.split}_evaluation.json"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(
            {
                "k": args.k,
                "split": args.split,
                "fusion_mode": args.fusion_mode,
                "checkpoint": str(checkpoint_path),
                "results": results
            },
            f,
            indent=2
        )
    print(f"Saved evaluation results to {out_file}")


if __name__ == "__main__":
    main()
