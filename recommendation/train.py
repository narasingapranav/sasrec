
import argparse
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from torch.utils.data import DataLoader

from recommendation.dataset import SASRecDataset
from recommendation.sasrec import SASRec


ROOT = Path(__file__).resolve().parents[1]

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
    total_examples = 0

    for sequences, positive_items, negative_items in loader:

        sequences = sequences.to(device)
        positive_items = positive_items.to(device)
        negative_items = negative_items.to(device)

        optimizer.zero_grad()

        user_repr = model(sequences)

        positive_scores = model.calculate_scores(
            user_repr, positive_items
        )

        negative_scores = model.calculate_scores(
            user_repr, negative_items
        )

        loss = F.softplus(
            negative_scores - positive_scores
        ).mean()

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(), max_norm=5.0
        )

        optimizer.step()

        batch_size = sequences.size(0)

        total_loss += loss.item() * batch_size
        total_examples += batch_size

    return total_loss / total_examples


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"],
                        help="Compute device: 'auto' (detects CUDA), 'cuda', or 'cpu'")

    args = parser.parse_args()

    set_seed(args.seed)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    print("Training device:", device, f"(CUDA available: {torch.cuda.is_available()})")

    import json

    with open(MAPPING_FILE, "r", encoding="utf-8") as file:
        item_mapping = json.load(file)

    num_items = len(item_mapping)

    dataset = SASRecDataset(
        sequence_file=SEQUENCE_FILE,
        num_items=num_items,
        max_seq_len=MAX_SEQ_LEN,
        seed=args.seed
    )

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=False
    )

    model = SASRec(
        num_items=num_items,
        max_seq_len=MAX_SEQ_LEN,
        embedding_dim=EMBEDDING_DIM,
        num_heads=2,
        num_blocks=2,
        dropout=0.2
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001
    )

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    print("\nStarting SASRec training...")

    for epoch in range(args.epochs):

        loss = train_epoch(
            model,
            loader,
            optimizer,
            device
        )

        print(
            f"Epoch [{epoch + 1}/{args.epochs}] "
            f"Loss: {loss:.6f}"
        )

        checkpoint = {
            "epoch": epoch + 1,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "num_items": num_items,
            "max_seq_len": MAX_SEQ_LEN,
            "embedding_dim": EMBEDDING_DIM,
            "learning_rate": 0.001,
            "seed": args.seed,
            "loss": loss
        }

        torch.save(
            checkpoint,
            MODEL_DIR / "sasrec_baseline.pt"
        )
        torch.save(
            checkpoint,
            MODEL_DIR / f"sasrec_baseline_epoch_{epoch + 1}.pt"
        )

        print("Checkpoint saved.")

    print("\nTraining completed.")


if __name__ == "__main__":
    main()
