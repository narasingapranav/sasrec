import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from recommendation.dataset import SASRecDataset
from recommendation.adaptive_fusion import AdaptiveContextSASRec
SEQUENCE_FILE = ROOT / "data" / "processed" / "sequences.jsonl"
MAPPING_FILE = ROOT / "data" / "processed" / "item_mapping.json"
MODEL_DIR = ROOT / "models"

MAX_SEQ_LEN = 50
EMBEDDING_DIM = 64


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_epoch(model, loader, optimizer, device):
    model.train()
    total_loss = 0.0
    total_samples = 0

    for batch in loader:
        item_seq = batch["item_seq"].to(device)
        hour_seq = batch["hour_seq"].to(device)
        weekday_seq = batch["weekday_seq"].to(device)
        weekend_seq = batch["weekend_seq"].to(device)
        event_seq = batch["event_seq"].to(device)
        pos_items = batch["positive_item"].to(device)
        neg_items = batch["negative_item"].to(device)

        optimizer.zero_grad()

        # Forward pass through adaptive model
        user_repr, aux_info = model(
            item_seq=item_seq,
            hour_seq=hour_seq,
            weekday_seq=weekday_seq,
            weekend_seq=weekend_seq,
            event_seq=event_seq
        )

        pos_scores = model.calculate_scores(user_repr, pos_items)
        neg_scores = model.calculate_scores(user_repr, neg_items)

        # BPR Loss: -ln(sigmoid(pos_score - neg_score)) = softplus(neg_score - pos_score)
        loss = F.softplus(neg_scores - pos_scores).mean()
        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()

        batch_size = item_seq.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size

    return total_loss / total_samples if total_samples > 0 else 0.0


def main():
    parser = argparse.ArgumentParser(description="Train Adaptive Context Fusion SASRec")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--variant", "--fusion-mode", dest="variant", type=str, default="adaptive",
                        choices=["bounded", "adaptive", "sequential_only", "context_only", "fixed", "concat"],
                        help="Ablation variant configuration")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true", help="Resume from existing checkpoint if available")

    args = parser.parse_args()
    set_seed(args.seed)

    # Use CPU threads appropriately for Intel Core Ultra 5 125H Performance cores
    torch.set_num_threads(8)
    device = torch.device("cpu")

    variant = getattr(args, "variant", None) or getattr(args, "fusion_mode", "adaptive")

    print(f"============================================================")
    print(f" Training Adaptive Context Fusion Recommendation Model")
    print(f" Device: {device} | CPU Threads: {torch.get_num_threads()}")
    print(f" Variant / Fusion Mode: {variant} | Batch Size: {args.batch_size} | LR: {args.lr}")
    print(f"============================================================")

    with open(MAPPING_FILE, "r", encoding="utf-8") as file:
        item_mapping = json.load(file)
    num_items = len(item_mapping)

    dataset = SASRecDataset(
        sequence_file=str(SEQUENCE_FILE),
        num_items=num_items,
        max_seq_len=MAX_SEQ_LEN,
        return_context=True,
        seed=args.seed
    )

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=False
    )

    model = AdaptiveContextSASRec(
        num_items=num_items,
        max_seq_len=MAX_SEQ_LEN,
        embedding_dim=EMBEDDING_DIM,
        variant=variant
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    checkpoint_name = f"adaptive_sasrec_{variant}.pt"
    checkpoint_path = MODEL_DIR / checkpoint_name
    start_epoch = 0

    if args.resume and checkpoint_path.exists():
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
        if "model_state_dict" in ckpt:
            model.load_state_dict(ckpt["model_state_dict"])
            if "optimizer_state_dict" in ckpt:
                optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            start_epoch = ckpt.get("epoch", 1)
        else:
            model.load_state_dict(ckpt)
            start_epoch = 1
        print(f"Resumed from {checkpoint_path} (completed epochs: {start_epoch})")

    print(f"Loaded {len(dataset):,} training examples. Training {args.epochs} epoch(s)...")
    total_batches = len(loader)

    for epoch_idx in range(args.epochs):
        epoch = start_epoch + epoch_idx
        if epoch_idx > 0 and hasattr(dataset, "resample_negatives"):
            dataset.resample_negatives()

        model.train()
        total_loss = 0.0
        total_samples = 0

        for b_idx, batch in enumerate(loader, 1):
            item_seq = batch["item_seq"].to(device)
            hour_seq = batch["hour_seq"].to(device)
            weekday_seq = batch["weekday_seq"].to(device)
            weekend_seq = batch["weekend_seq"].to(device)
            event_seq = batch["event_seq"].to(device)
            pos_items = batch["positive_item"].to(device)
            neg_items = batch["negative_item"].to(device)

            optimizer.zero_grad()

            user_repr, _ = model(
                item_seq=item_seq,
                hour_seq=hour_seq,
                weekday_seq=weekday_seq,
                weekend_seq=weekend_seq,
                event_seq=event_seq
            )

            pos_scores = model.calculate_scores(user_repr, pos_items)
            neg_scores = model.calculate_scores(user_repr, neg_items)

            loss = F.softplus(neg_scores - pos_scores).mean()
            loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            batch_size = item_seq.size(0)
            total_loss += loss.item() * batch_size
            total_samples += batch_size

            if b_idx % 500 == 0 or b_idx == total_batches:
                avg_l = total_loss / total_samples
                print(f"  Epoch [{epoch + 1}/{start_epoch + args.epochs}] Step [{b_idx}/{total_batches}] - Running Loss: {avg_l:.6f}")

        epoch_loss = total_loss / total_samples
        print(f"Epoch [{epoch + 1}/{start_epoch + args.epochs}] Complete - Average Loss: {epoch_loss:.6f}")

        checkpoint = {
            "epoch": epoch + 1,
            "variant": variant,
            "fusion_mode": variant,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "num_items": num_items,
            "max_seq_len": MAX_SEQ_LEN,
            "embedding_dim": EMBEDDING_DIM,
            "loss": epoch_loss
        }
        torch.save(checkpoint, MODEL_DIR / checkpoint_name)
        print(f"Checkpoint saved to models/{checkpoint_name}")

    print("\nTraining completed.")


if __name__ == "__main__":
    main()
