import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F

from recommendation.dataset import SASRecDataset
from recommendation.context_encoder import ContextEncoder
from recommendation.adaptive_fusion import AdaptiveGate, AdaptiveContextSASRec

SEQUENCE_FILE = ROOT / "data" / "processed" / "sequences.jsonl"
NUM_ITEMS = 235061
MAX_SEQ_LEN = 50
EMBEDDING_DIM = 64
BATCH_SIZE = 4


def test_dataset_context():
    print("Testing SASRecDataset with return_context=True...")
    dataset = SASRecDataset(
        sequence_file=str(SEQUENCE_FILE),
        num_items=NUM_ITEMS,
        max_seq_len=MAX_SEQ_LEN,
        return_context=True
    )

    sample = dataset[0]
    required_keys = [
        "item_seq", "hour_seq", "weekday_seq",
        "weekend_seq", "event_seq", "positive_item", "negative_item"
    ]
    for key in required_keys:
        assert key in sample, f"Missing key {key} in dataset sample"
        assert sample[key] is not None, f"Sample key {key} is None"

    assert sample["item_seq"].shape == (MAX_SEQ_LEN,), f"Unexpected item_seq shape: {sample['item_seq'].shape}"
    assert sample["hour_seq"].shape == (MAX_SEQ_LEN,), f"Unexpected hour_seq shape: {sample['hour_seq'].shape}"
    assert sample["event_seq"].shape == (MAX_SEQ_LEN,), f"Unexpected event_seq shape: {sample['event_seq'].shape}"

    print(f"Dataset test PASSED. Total examples: {len(dataset):,}")
    return dataset


def test_context_encoder():
    print("\nTesting ContextEncoder...")
    encoder = ContextEncoder(output_dim=EMBEDDING_DIM)

    # Dummy batch of shape (batch_size, max_seq_len)
    hour_seq = torch.randint(0, 25, (BATCH_SIZE, MAX_SEQ_LEN))
    weekday_seq = torch.randint(0, 8, (BATCH_SIZE, MAX_SEQ_LEN))
    weekend_seq = torch.randint(0, 3, (BATCH_SIZE, MAX_SEQ_LEN))
    event_seq = torch.randint(0, 4, (BATCH_SIZE, MAX_SEQ_LEN))

    h_c = encoder(hour_seq, weekday_seq, weekend_seq, event_seq)

    assert h_c.shape == (BATCH_SIZE, EMBEDDING_DIM), f"Unexpected h_c shape: {h_c.shape}"
    assert not torch.isnan(h_c).any(), "NaN found in ContextEncoder output"
    assert not torch.isinf(h_c).any(), "Inf found in ContextEncoder output"

    print(f"ContextEncoder test PASSED. Output shape: {h_c.shape}")


def test_adaptive_gate():
    print("\nTesting AdaptiveGate...")
    gate = AdaptiveGate(hidden_dim=EMBEDDING_DIM)

    h_s = torch.randn(BATCH_SIZE, EMBEDDING_DIM)
    h_c = torch.randn(BATCH_SIZE, EMBEDDING_DIM)

    h_f, g = gate(h_s, h_c)

    assert h_f.shape == (BATCH_SIZE, EMBEDDING_DIM), f"Unexpected h_f shape: {h_f.shape}"
    assert g.shape == (BATCH_SIZE, EMBEDDING_DIM), f"Unexpected g shape: {g.shape}"

    # Verify gating values are strictly in (0, 1)
    assert (g > 0.0).all() and (g < 1.0).all(), "Gate values out of (0, 1) range"

    # Verify convex combination formula: h_f == g * h_s + (1 - g) * h_c
    expected_hf = g * h_s + (1.0 - g) * h_c
    assert torch.allclose(h_f, expected_hf, atol=1e-6), "Gate convex combination mismatch"

    print("AdaptiveGate test PASSED. Gate values strictly in (0, 1) and convex fusion verified.")


def test_bounded_fusion():
    torch.manual_seed(42)
    fixed = AdaptiveContextSASRec(20, variant="fixed").eval()
    torch.manual_seed(42)
    bounded = AdaptiveContextSASRec(20, variant="bounded").eval()
    inputs = [torch.tensor([[0, 1, 2]])] * 5
    h, aux = bounded(*inputs)
    assert aux["variant"] == "bounded"
    assert (aux["gate"] == 0.5).all()
    torch.testing.assert_close(h, fixed(*inputs)[0])
    h.square().sum().backward()
    grad = bounded.gate.projection.weight.grad
    assert torch.isfinite(grad).all() and grad.abs().sum() > 0
    with torch.no_grad():
        bounded.gate.projection.bias[::2] = -100
        bounded.gate.projection.bias[1::2] = 100
        h, aux = bounded(*inputs)
        g = aux["gate"]
        assert g.min() == 0.25 and g.max() == 0.75
        torch.testing.assert_close(h, g * aux["h_s"] + (1 - g) * aux["h_c"])


def test_end_to_end_adaptive_model():
    print("\nTesting AdaptiveContextSASRec end-to-end model...")
    model = AdaptiveContextSASRec(
        num_items=NUM_ITEMS,
        max_seq_len=MAX_SEQ_LEN,
        embedding_dim=EMBEDDING_DIM,
        fusion_mode="adaptive"
    )

    item_seq = torch.randint(0, 1000, (BATCH_SIZE, MAX_SEQ_LEN))
    hour_seq = torch.randint(0, 25, (BATCH_SIZE, MAX_SEQ_LEN))
    weekday_seq = torch.randint(0, 8, (BATCH_SIZE, MAX_SEQ_LEN))
    weekend_seq = torch.randint(0, 3, (BATCH_SIZE, MAX_SEQ_LEN))
    event_seq = torch.randint(0, 4, (BATCH_SIZE, MAX_SEQ_LEN))

    # 1. Forward Pass
    h_f, aux = model(item_seq, hour_seq, weekday_seq, weekend_seq, event_seq)
    assert h_f.shape == (BATCH_SIZE, EMBEDDING_DIM), f"Unexpected h_f shape: {h_f.shape}"
    assert aux["gate"] is not None
    assert aux["h_s"] is not None
    assert aux["h_c"] is not None

    # 2. Catalogue Scoring
    full_scores = model.calculate_scores(h_f)
    assert full_scores.shape == (BATCH_SIZE, NUM_ITEMS), f"Unexpected full scores shape: {full_scores.shape}"

    # 3. Candidate Scoring
    pos_items = torch.randint(1, NUM_ITEMS, (BATCH_SIZE,))
    neg_items = torch.randint(1, NUM_ITEMS, (BATCH_SIZE,))
    pos_scores = model.calculate_scores(h_f, pos_items)
    neg_scores = model.calculate_scores(h_f, neg_items)
    assert pos_scores.shape == (BATCH_SIZE,)
    assert neg_scores.shape == (BATCH_SIZE,)

    # 4. Backward Pass & Gradient Flow
    loss = F.softplus(neg_scores - pos_scores).mean()
    loss.backward()

    # Check gradients in SASRec branch
    assert model.sasrec.item_embedding.weight.grad is not None, "Missing grad on SASRec item embedding"
    # Check gradients in Context branch
    assert model.context_encoder.hour_embedding.weight.grad is not None, "Missing grad on Context hour embedding"
    assert model.context_encoder.event_embedding.weight.grad is not None, "Missing grad on Context event embedding"
    # Check gradients in Adaptive Gate
    assert model.gate.gate_linear.weight.grad is not None, "Missing grad on Adaptive Gate weights"

    print("End-to-end model forward & backward passes PASSED.")
    print(f"Gradient flow confirmed across SASRec, ContextEncoder, and AdaptiveGate.")


def test_ablation_modes():
    print("\nTesting ablation modes...")
    modes = ["popularity", "sequential_only", "context_only", "fixed", "concat", "adaptive", "bounded"]
    for mode in modes:
        model = AdaptiveContextSASRec(
            num_items=NUM_ITEMS,
            max_seq_len=MAX_SEQ_LEN,
            embedding_dim=EMBEDDING_DIM,
            variant=mode
        )
        item_seq = torch.randint(0, 1000, (2, MAX_SEQ_LEN))
        hour_seq = torch.randint(0, 25, (2, MAX_SEQ_LEN))
        weekday_seq = torch.randint(0, 8, (2, MAX_SEQ_LEN))
        weekend_seq = torch.randint(0, 3, (2, MAX_SEQ_LEN))
        event_seq = torch.randint(0, 4, (2, MAX_SEQ_LEN))

        h, aux = model(item_seq, hour_seq, weekday_seq, weekend_seq, event_seq)
        assert h.shape == (2, EMBEDDING_DIM), f"Ablation mode {mode} failed with shape {h.shape}"
        scores = model.calculate_scores(h)
        assert scores.shape == (2, NUM_ITEMS), f"Ablation mode {mode} scoring failed with shape {scores.shape}"
        print(f"  - Mode '{mode}': PASSED (repr: {list(h.shape)}, scores: {list(scores.shape)})")


def main():
    print("=" * 60)
    print("RUNNING ADAPTIVE CONTEXT FUSION TEST SUITE")
    print("=" * 60)
    test_context_encoder()
    test_adaptive_gate()
    test_bounded_fusion()
    test_end_to_end_adaptive_model()
    test_ablation_modes()
    # Run dataset test last as it loads sequences from disk
    test_dataset_context()
    print("\n" + "=" * 60)
    print("ALL TESTS PASSED SUCCESSFULLY!")
    print("=" * 60)


if __name__ == "__main__":
    main()
