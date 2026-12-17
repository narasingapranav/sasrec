"""Ablation Grid Experiment Runner across Fixed Random Seeds.

Trains and evaluates all ablation configurations on CPU:
  - Variants: 'sequential_only', 'context_only', 'fixed', 'concat', 'adaptive' (and 'popularity')
  - Seeds: 42, 43, 44
  - CPU-optimized Hyperparameters: batch_size=32, lr=0.0005, num_threads=8
  - Checkpoints: models/grid_v2/<run>/adaptive_sasrec_{variant}_seed{seed}.pt
  - Evaluation: Validation split (Repeat-aware & Novel-item Recall@10, NDCG@10)
"""

import argparse
import json
import hashlib
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from recommendation.adaptive_fusion import AdaptiveContextSASRec, SUPPORTED_VARIANTS
from recommendation.dataset import SASRecDataset
from recommendation.evaluate_adaptive import evaluate_records, load_data, eligible_records_for_eval

SEQUENCE_FILE = ROOT / "data" / "processed" / "sequences.jsonl"
MAPPING_FILE = ROOT / "data" / "processed" / "item_mapping.json"
MODEL_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

DEFAULT_SEEDS = [42, 43, 44]
DEFAULT_VARIANTS = ["sequential_only", "context_only", "fixed", "concat", "adaptive"]
DEFAULT_BATCH_SIZE = 32
DEFAULT_LR = 0.0005
DEFAULT_NUM_THREADS = 8
MAX_SEQ_LEN = 50
EMBEDDING_DIM = 64


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_single_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epoch: int,
    total_epochs: int,
    variant: str,
    seed: int,
    log_interval: int = 500
) -> float:
    """Train model for a single epoch using BPR loss."""
    model.train()
    total_loss = 0.0
    total_samples = 0
    total_batches = len(loader)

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

        if b_idx % log_interval == 0 or b_idx == total_batches:
            avg_loss = total_loss / total_samples
            print(
                f"  [{variant} | Seed {seed}] Epoch [{epoch}/{total_epochs}] "
                f"Step [{b_idx}/{total_batches}] - Loss: {avg_loss:.6f}"
            )

    return total_loss / total_samples if total_samples > 0 else 0.0


def run_experiment_cell(
    variant: str,
    seed: int,
    epochs: int,
    batch_size: int,
    lr: float,
    num_items: int,
    dataset: SASRecDataset,
    records: List[Dict],
    eval_split: str,
    device: torch.device,
    force: bool = False,
    checkpoint_dir: Path = MODEL_DIR / "grid_v2",
    max_train_samples: Optional[int] = None
) -> Dict:
    """Train and evaluate a single grid cell (variant, seed)."""
    set_seed(seed)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_name = f"adaptive_sasrec_{variant}_seed{seed}.pt"
    checkpoint_path = checkpoint_dir / checkpoint_name

    print("\n" + "=" * 70)
    print(f" EXPERIMENT CELL: Variant='{variant}' | Seed={seed}")
    print(f" Checkpoint: {checkpoint_path}")
    print(f" Hyperparameters: batch_size={batch_size}, lr={lr}, epochs={epochs}")
    print("=" * 70)

    # 1. Non-parametric Popularity Baseline
    if variant == "popularity":
        print(f"Variant 'popularity' is non-parametric. Initializing training popularity buffer...")
        model = AdaptiveContextSASRec(
            num_items=num_items,
            max_seq_len=MAX_SEQ_LEN,
            embedding_dim=EMBEDDING_DIM,
            variant="popularity"
        ).to(device)
        model.load_training_popularity(SEQUENCE_FILE)

        # Save checkpoint buffer for reproducibility
        torch.save({
            "variant": variant,
            "seed": seed,
            "epoch": 0,
            "loss": 0.0,
            "model_state_dict": model.state_dict()
        }, checkpoint_path)

        eval_res = evaluate_records(
            model=model,
            records=records,
            split=eval_split,
            k=10,
            batch_size=128,
            device=device,
            progress=False
        )

        return {
            "variant": variant,
            "seed": seed,
            "checkpoint": checkpoint_path.relative_to(ROOT).as_posix(),
            "epochs": 0,
            "final_loss": 0.0,
            "eval_split": eval_split,
            "repeat_aware": eval_res["repeat_aware"],
            "novel_item": eval_res["novel_item"]
        }

    # 2. Check if already trained
    if checkpoint_path.exists() and not force:
        print(f"Found existing checkpoint at {checkpoint_path}. Loading...")
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
        model = AdaptiveContextSASRec(
            num_items=num_items,
            max_seq_len=MAX_SEQ_LEN,
            embedding_dim=EMBEDDING_DIM,
            variant=variant
        ).to(device)
        model.load_state_dict(ckpt["model_state_dict"])
        model_loss = ckpt.get("loss", 0.0)
        completed_epochs = ckpt.get("epoch", epochs)
    else:
        # 3. Training Loop
        model = AdaptiveContextSASRec(
            num_items=num_items,
            max_seq_len=MAX_SEQ_LEN,
            embedding_dim=EMBEDDING_DIM,
            variant=variant
        ).to(device)

        optimizer = torch.optim.Adam(model.parameters(), lr=lr)

        # Prepare dataloader (optionally subsampled for testing)
        train_ds = dataset
        if max_train_samples is not None and max_train_samples < len(dataset):
            indices = random.Random(42).sample(range(len(dataset)), max_train_samples)
            train_ds = Subset(dataset, indices)
            print(f"Subsampled dataset to {len(train_ds):,} examples for testing.")

        loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            generator=torch.Generator().manual_seed(seed),
            num_workers=2 if device.type == "cuda" else 0,
            pin_memory=True if device.type == "cuda" else False
        )

        completed_epochs = epochs
        model_loss = 0.0

        # Gate initialization consumes extra random draws. Restart dropout,
        # negative sampling and shuffle independently for each paired cell.
        set_seed(seed)
        dataset.reset_sampling(seed)
        for epoch in range(1, epochs + 1):
            dataset.resample_negatives()

            t0 = time.time()
            epoch_loss = train_single_epoch(
                model=model,
                loader=loader,
                optimizer=optimizer,
                device=device,
                epoch=epoch,
                total_epochs=epochs,
                variant=variant,
                seed=seed
            )
            epoch_duration = time.time() - t0
            model_loss = epoch_loss

            print(
                f"[{variant} | Seed {seed}] Epoch {epoch}/{epochs} Complete - "
                f"Loss: {epoch_loss:.6f} ({epoch_duration:.1f}s)"
            )

        # Save intermediate checkpoint
        checkpoint = {
            "epoch": completed_epochs,
            "variant": variant,
            "seed": seed,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "num_items": num_items,
            "max_seq_len": MAX_SEQ_LEN,
            "embedding_dim": EMBEDDING_DIM,
            "batch_size": batch_size,
            "lr": lr,
            "loss": model_loss
        }
        torch.save(checkpoint, checkpoint_path)
        print(f"Saved checkpoint to {checkpoint_path}")

    # 4. Evaluation on requested split
    print(f"\nEvaluating '{variant}' (Seed {seed}) on {eval_split} split...")
    eval_res = evaluate_records(
        model=model,
        records=records,
        split=eval_split,
        k=10,
        batch_size=128,
        device=device,
        progress=False
    )

    r_met = eval_res["repeat_aware"]
    n_met = eval_res["novel_item"]
    print(
        f"Results -> Repeat R@10: {r_met['recall']:.6f}, NDCG@10: {r_met['ndcg']:.6f} | "
        f"Novel R@10: {n_met['recall']:.6f}, NDCG@10: {n_met['ndcg']:.6f}"
    )

    return {
        "variant": variant,
        "seed": seed,
        "checkpoint": checkpoint_path.relative_to(ROOT).as_posix(),
        "epochs": completed_epochs,
        "final_loss": model_loss,
        "eval_split": eval_split,
        "repeat_aware": r_met,
        "novel_item": n_met
    }


def aggregate_grid_results(results_list: List[Dict]) -> Dict:
    """Aggregate metric means and standard deviations across seeds for each variant."""
    by_variant = {}
    for res in results_list:
        var = res["variant"]
        if var not in by_variant:
            by_variant[var] = []
        by_variant[var].append(res)

    summary = {}
    for var, runs in by_variant.items():
        rep_recalls = [r["repeat_aware"]["recall"] for r in runs]
        rep_ndcgs = [r["repeat_aware"]["ndcg"] for r in runs]
        nov_recalls = [r["novel_item"]["recall"] for r in runs]
        nov_ndcgs = [r["novel_item"]["ndcg"] for r in runs]
        losses = [r["final_loss"] for r in runs]

        summary[var] = {
            "num_seeds": len(runs),
            "seeds": [r["seed"] for r in runs],
            "repeat_recall_mean": float(np.mean(rep_recalls)),
            "repeat_recall_std": float(np.std(rep_recalls)),
            "repeat_ndcg_mean": float(np.mean(rep_ndcgs)),
            "repeat_ndcg_std": float(np.std(rep_ndcgs)),
            "novel_recall_mean": float(np.mean(nov_recalls)),
            "novel_recall_std": float(np.std(nov_recalls)),
            "novel_ndcg_mean": float(np.mean(nov_ndcgs)),
            "novel_ndcg_std": float(np.std(nov_ndcgs)),
            "loss_mean": float(np.mean(losses)),
            "loss_std": float(np.std(losses)),
        }
    return summary


def paired_differences(results):
    cells = {(row["variant"], row["seed"]): row for row in results}
    pairs = []
    for seed in sorted({row["seed"] for row in results}):
        fixed = cells.get(("fixed", seed))
        adaptive = cells.get(("adaptive", seed))
        if not fixed or not adaptive:
            continue
        delta = {"seed": seed}
        for task in ("repeat_aware", "novel_item"):
            for metric in ("recall", "ndcg"):
                delta[f"{task}_{metric}"] = adaptive[task][metric] - fixed[task][metric]
        pairs.append(delta)
    return pairs


def save_summary_table(summary: Dict, output_path: Path, eval_split: str, config):
    """Save markdown summary table with mean +/- std."""
    lines = [
        f"# Ablation Grid Experiment Summary ({eval_split.upper()} Split)",
        "",
        f"Run settings `{json.dumps(config)}`",
        "",
        "| Variant | Repeat Recall@10 | Repeat NDCG@10 | Novel Recall@10 | Novel NDCG@10 | Avg Loss |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |"
    ]

    for var, met in summary.items():
        r_rec = f"{met['repeat_recall_mean']:.6f} +/- {met['repeat_recall_std']:.6f}"
        r_ndc = f"{met['repeat_ndcg_mean']:.6f} +/- {met['repeat_ndcg_std']:.6f}"
        n_rec = f"{met['novel_recall_mean']:.6f} +/- {met['novel_recall_std']:.6f}"
        n_ndc = f"{met['novel_ndcg_mean']:.6f} +/- {met['novel_ndcg_std']:.6f}"
        loss = f"{met['loss_mean']:.4f}"
        lines.append(f"| **{var}** | {r_rec} | {r_ndc} | {n_rec} | {n_ndc} | {loss} |")

    lines.append("")
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description="Run Ablation Grid across Seeds on CPU")
    parser.add_argument(
        "--variants", nargs="+", default=DEFAULT_VARIANTS,
        choices=list(SUPPORTED_VARIANTS.keys()) + ["all"],
        help="Ablation variants to run"
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS,
                        help="Random seeds to train across")
    parser.add_argument("--epochs", type=int, default=1, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE,
                        help="Batch size (default: 32 for CPU, recommended 256 for GPU)")
    parser.add_argument("--lr", type=float, default=DEFAULT_LR, help="Learning rate (default: 0.0005)")
    parser.add_argument("--num-threads", type=int, default=DEFAULT_NUM_THREADS,
                        help="PyTorch CPU threads (default: 8)")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"],
                        help="Compute device: 'auto' (detects CUDA), 'cuda', or 'cpu'")
    parser.add_argument("--eval-split", choices=("validation", "test"), default="validation",
                        help="Evaluation split (default: validation)")
    parser.add_argument("--force", action="store_true",
                        help="Force re-training even if checkpoint already exists")
    parser.add_argument("--max-train-samples", type=int, default=None,
                        help="Max training samples for quick testing/debugging")
    parser.add_argument("--quick-test", action="store_true",
                        help="Run quick smoke test with 2000 samples and 100 eval users")
    args = parser.parse_args()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    if device.type == "cpu":
        torch.set_num_threads(args.num_threads)

    variants = list(SUPPORTED_VARIANTS.keys()) if "all" in args.variants else args.variants
    seeds = args.seeds
    if len(set(seeds)) != len(seeds) or len(set(variants)) != len(variants):
        parser.error("Use distinct seeds and variants")
    if min(args.epochs, args.batch_size, args.lr) <= 0 or (
        args.max_train_samples is not None and args.max_train_samples <= 0
    ):
        parser.error("Epochs, batch size, learning rate and sample limit must be positive")

    print("=" * 70)
    print(" ABLATION GRID EXPERIMENT SUITE")
    print(f" Variants ({len(variants)}): {variants}")
    print(f" Seeds ({len(seeds)}): {seeds}")
    print(f" Device: {device} (CUDA available: {torch.cuda.is_available()})")
    print(f" Hyperparameters: batch_size={args.batch_size}, lr={args.lr}, threads={args.num_threads}")
    print(f" Evaluation Split: {args.eval_split}")
    print("=" * 70)

    records, num_items = load_data()

    metadata = json.loads(SEQUENCE_FILE.with_name("metadata.json").read_text())
    if metadata.get("schema_version") != 2:
        raise ValueError("Rerun recommendation/preprocessing.py before training")
    records = eligible_records_for_eval(records)
    if args.quick_test:
        print("[QUICK-TEST MODE ENABLED] Limiting training and evaluation for fast verification.")
        args.max_train_samples = 2000
        records = random.Random(42).sample(records, min(100, len(records)))

    print("\nLoading dataset with vectorized negative sampling...")
    dataset = SASRecDataset(
        sequence_file=str(SEQUENCE_FILE),
        num_items=num_items,
        max_seq_len=MAX_SEQ_LEN,
        return_context=True,
        seed=42
    )

    config = {
        "variants": variants, "seeds": seeds, "epochs": args.epochs,
        "batch_size": args.batch_size, "lr": args.lr, "num_threads": args.num_threads,
        "device": str(device), "torch": str(torch.__version__), "eval_split": args.eval_split,
        "quick_test": args.quick_test, "evaluation_users": len(records),
        "train_examples": min(args.max_train_samples or len(dataset), len(dataset)),
        "sequence_sha256": hashlib.sha256(SEQUENCE_FILE.read_bytes()).hexdigest(),
        "code_sha256": hashlib.sha256(b"".join(
            path.read_bytes() for path in [Path(__file__), *sorted((ROOT / "recommendation").glob("*.py"))]
        )).hexdigest(),
    }
    # Test the same trained weights after selecting settings on validation.
    training_config = {key: value for key, value in config.items() if key != "eval_split"}
    run_id = hashlib.sha256(json.dumps(training_config, sort_keys=True).encode()).hexdigest()[:16]
    checkpoint_dir = MODEL_DIR / "grid_v2" / run_id
    all_results = []
    total_runs = len(variants) * len(seeds)
    current_run = 0

    for var in variants:
        for seed in seeds:
            current_run += 1
            print(f"\n>>> Running Grid Cell [{current_run}/{total_runs}]: {var} (Seed {seed}) <<<")
            res = run_experiment_cell(
                variant=var,
                seed=seed,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                num_items=num_items,
                dataset=dataset,
                records=records,
                eval_split=args.eval_split,
                device=device,
                force=args.force,
                checkpoint_dir=checkpoint_dir,
                max_train_samples=args.max_train_samples
            )
            all_results.append(res)

    # Save detailed JSON results
    output_dir = RESULTS_DIR / "grid_v2" / run_id / args.eval_split
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "ablation_grid_results.json"
    summary_path = output_dir / "ablation_grid_summary.md"

    summary = aggregate_grid_results(all_results)
    final_payload = {
        "config": config,
        "adaptive_minus_fixed": paired_differences(all_results),
        "raw_results": all_results,
        "aggregated_summary": summary
    }

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(final_payload, f, indent=2)

    save_summary_table(summary, summary_path, args.eval_split, config)

    print("\n" + "=" * 70)
    print(" ABLATION GRID EXECUTION COMPLETED")
    print(f" Detailed results saved to: {json_path}")
    print(f" Summary table saved to:     {summary_path}")
    print("=" * 70)

    # Print summary table directly to console
    print("\nAggregated Results (Mean +/- Std Across Seeds):")
    with open(summary_path, "r", encoding="utf-8") as f:
        print(f.read())


if __name__ == "__main__":
    main()

