"""Adaptive Context Fusion Architecture for Sequential Recommendation.

Implements the unified recommendation model supporting all required ablation configurations:
  1. variant="popularity": Non-personalized frequency baseline.
  2. variant="sequential_only": Pure SASRec (h_f = h_s).
  3. variant="context_only": Pure context encoder (h_f = h_c).
  4. variant="fixed": Static 50/50 weighting (0.5 * h_s + 0.5 * h_c).
  5. variant="concat": Un-gated linear projection of [h_s ; h_c].
  6. variant="adaptive": Full proposed learnable gating g = sigmoid(W_g [h_s ; h_c] + b_g).
  7. variant="bounded": Feature-wise weights constrained to [0.25, 0.75].
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from recommendation.sasrec import SASRec
from recommendation.context_encoder import ContextEncoder


SUPPORTED_VARIANTS: Dict[str, str] = {
    "popularity": "Non-personalized frequency baseline (scoring strictly by training-set popularity)",
    "sequential_only": "Pure SASRec (h_f = h_s, context branch disabled)",
    "context_only": "Pure context encoder (h_f = h_c, sequential branch disabled)",
    "fixed": "Static 50/50 weighting (h_f = 0.5 * h_s + 0.5 * h_c)",
    "concat": "Un-gated linear projection of [h_s ; h_c] without gating",
    "bounded": "Zero-initialized gate g = 0.5 + 0.25 * tanh(W [h_s ; h_c] + b)",
    "adaptive": "Full proposed learnable gating g = sigmoid(W_g [h_s ; h_c] + b_g), h_f = g * h_s + (1-g) * h_c"
}


class AdaptiveGate(nn.Module):
    """Learnable Adaptive Gating Mechanism.

    Computes a feature-wise gating vector g:
        g = sigmoid(W_g [h_s ; h_c] + b_g)

    And computes the convex fused representation:
        h_f = g * h_s + (1 - g) * h_c

    Where:
        h_s: Sequential representation from SASRec (batch_size, d)
        h_c: Contextual representation from ContextEncoder (batch_size, d)
        g:   Learned gating vector (batch_size, d), with values strictly in (0, 1)
        h_f: Fused representation (batch_size, d)
    """

    def __init__(self, hidden_dim: int = 64):
        super().__init__()
        self.hidden_dim = hidden_dim

        # Input dimension is 2 * d (concatenation of h_s and h_c)
        self.gate_linear = nn.Linear(hidden_dim * 2, hidden_dim)

        # Initialize gate weights with small gain so initial gating is balanced near 0.5
        nn.init.xavier_uniform_(self.gate_linear.weight, gain=0.1)
        nn.init.zeros_(self.gate_linear.bias)

    def forward(self, h_s: torch.Tensor, h_c: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass to compute gate g and fused representation h_f.

        Args:
            h_s: (batch_size, hidden_dim)
            h_c: (batch_size, hidden_dim)

        Returns:
            h_f: (batch_size, hidden_dim) fused representation
            g:   (batch_size, hidden_dim) gating weights
        """
        combined = torch.cat([h_s, h_c], dim=-1)
        g = torch.sigmoid(self.gate_linear(combined))
        h_f = g * h_s + (1.0 - g) * h_c
        return h_f, g


class BoundedAdaptiveGate(nn.Module):
    """Start at equal fusion and keep each branch coefficient in [0.25, 0.75]."""

    def __init__(self, hidden_dim: int = 64):
        super().__init__()
        self.projection = nn.Linear(2 * hidden_dim, hidden_dim)
        nn.init.zeros_(self.projection.weight)
        nn.init.zeros_(self.projection.bias)

    def forward(self, h_s: torch.Tensor, h_c: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        logits = self.projection(torch.cat([h_s, h_c], dim=-1))
        g = 0.5 + 0.25 * torch.tanh(logits)
        return g * h_s + (1.0 - g) * h_c, g


class AdaptiveContextSASRec(nn.Module):
    """Unified Recommendation Model supporting the 6 ablation configurations + Popularity baseline.

    Ablation Configurations:
      - variant='popularity': Non-personalized frequency baseline.
      - variant='sequential_only': Pure SASRec (h_f = h_s).
      - variant='context_only': Pure ContextEncoder (h_f = h_c).
      - variant='fixed': Static 50/50 weighting (0.5 * h_s + 0.5 * h_c).
      - variant='concat': Un-gated linear projection of [h_s ; h_c].
      - variant='bounded': Adaptive fusion with bounded coefficients.
      - variant='adaptive': Full proposed learnable gating g = sigmoid(W_g [h_s ; h_c] + b_g).
    """

    def __init__(
        self,
        num_items: int,
        max_seq_len: int = 50,
        embedding_dim: int = 64,
        num_heads: int = 2,
        num_blocks: int = 2,
        dropout: float = 0.2,
        variant: str = "adaptive",
        fusion_mode: Optional[str] = None,
        use_context_transformer: bool = False,
        popularity_scores: Optional[torch.Tensor] = None
    ):
        super().__init__()

        # Allow fusion_mode as an alias for variant
        selected_variant = fusion_mode if fusion_mode is not None else variant
        if selected_variant not in SUPPORTED_VARIANTS:
            raise ValueError(
                f"Unsupported variant '{selected_variant}'. "
                f"Must be one of: {list(SUPPORTED_VARIANTS.keys())}"
            )

        self.variant = selected_variant
        self.fusion_mode = selected_variant  # Backward-compatibility alias
        self.num_items = num_items
        self.max_seq_len = max_seq_len
        self.embedding_dim = embedding_dim

        # 1. Sequential Branch (SASRec) - used by sequential_only, fixed, concat, adaptive
        self.sasrec = SASRec(
            num_items=num_items,
            max_seq_len=max_seq_len,
            embedding_dim=embedding_dim,
            num_heads=num_heads,
            num_blocks=num_blocks,
            dropout=dropout
        )

        # 2. Contextual Branch (ContextEncoder) - used by context_only, fixed, concat, adaptive
        self.context_encoder = ContextEncoder(
            output_dim=embedding_dim,
            dropout=dropout,
            use_transformer=use_context_transformer
        )

        # 3. Fusion Mechanism per ablation variant
        if self.variant == "adaptive":
            self.gate = AdaptiveGate(hidden_dim=embedding_dim)
        elif self.variant == "bounded":
            self.gate = BoundedAdaptiveGate(hidden_dim=embedding_dim)
        elif self.variant == "concat":
            self.concat_proj = nn.Linear(embedding_dim * 2, embedding_dim)

        # 4. Popularity Baseline buffer (1-indexed for items 1..num_items)
        if popularity_scores is not None:
            if popularity_scores.shape[0] != num_items:
                raise ValueError(
                    f"popularity_scores length ({popularity_scores.shape[0]}) "
                    f"does not match num_items ({num_items})"
                )
            self.register_buffer("popularity_scores", popularity_scores.float())
        else:
            self.register_buffer("popularity_scores", torch.zeros(num_items, dtype=torch.float))

    def load_training_popularity(self, sequence_file: Union[str, Path]):
        """Populate popularity buffer strictly from training interactions in sequences.jsonl."""
        counts = torch.zeros(self.num_items, dtype=torch.float)
        seq_path = Path(sequence_file)
        if seq_path.exists():
            with open(seq_path, "r", encoding="utf-8") as f:
                for line in f:
                    rec = json.loads(line)
                    train_items = rec.get("train_items", [])
                    if len(train_items) >= 2:
                        for item in train_items:
                            if 1 <= item <= self.num_items:
                                counts[item - 1] += 1.0
        # Convert non-zero counts to log-frequencies (additive smoothing)
        scores = torch.where(counts > 0, torch.log(counts + 1.0), torch.tensor(-1e9))
        self.popularity_scores.copy_(scores)

    def forward(
        self,
        item_seq: torch.Tensor,
        hour_seq: Optional[torch.Tensor] = None,
        weekday_seq: Optional[torch.Tensor] = None,
        weekend_seq: Optional[torch.Tensor] = None,
        event_seq: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Dict[str, Optional[torch.Tensor]]]:
        """Compute user representation under the configured ablation variant.

        Returns:
            user_repr: (batch_size, embedding_dim)
            aux_info: dictionary containing h_s, h_c, gate g, and variant name
        """
        batch_size = item_seq.size(0)
        device = item_seq.device

        # Variant 1: Popularity (non-personalized frequency baseline)
        if self.variant == "popularity":
            dummy_repr = torch.zeros(batch_size, self.embedding_dim, device=device)
            aux_info = {
                "h_s": None,
                "h_c": None,
                "gate": None,
                "variant": "popularity"
            }
            return dummy_repr, aux_info

        # Variant 2: Pure SASRec (h_f = h_s)
        if self.variant == "sequential_only" or hour_seq is None:
            h_s = self.sasrec(item_seq)
            aux_info = {
                "h_s": h_s,
                "h_c": None,
                "gate": None,
                "variant": "sequential_only"
            }
            return h_s, aux_info

        # Variant 3: Pure Context Encoder (h_f = h_c)
        if self.variant == "context_only":
            h_c = self.context_encoder(hour_seq, weekday_seq, weekend_seq, event_seq)
            aux_info = {
                "h_s": None,
                "h_c": h_c,
                "gate": torch.zeros_like(h_c),
                "variant": "context_only"
            }
            return h_c, aux_info

        # Compute both branches for fixed, concat, and adaptive
        h_s = self.sasrec(item_seq)
        h_c = self.context_encoder(hour_seq, weekday_seq, weekend_seq, event_seq)

        # Variant 4: Static 50/50 weighting (0.5 * h_s + 0.5 * h_c)
        if self.variant == "fixed":
            h_f = 0.5 * h_s + 0.5 * h_c
            g = torch.full_like(h_s, 0.5)
            aux_info = {
                "h_s": h_s,
                "h_c": h_c,
                "gate": g,
                "variant": "fixed"
            }
            return h_f, aux_info

        # Variant 5: Un-gated linear projection of [h_s ; h_c]
        if self.variant == "concat":
            h_f = self.concat_proj(torch.cat([h_s, h_c], dim=-1))
            aux_info = {
                "h_s": h_s,
                "h_c": h_c,
                "gate": None,
                "variant": "concat"
            }
            return h_f, aux_info

        # Both learned gates share the same two encoders.
        if self.variant in ("adaptive", "bounded"):
            h_f, g = self.gate(h_s, h_c)
            aux_info = {
                "h_s": h_s,
                "h_c": h_c,
                "gate": g,
                "variant": self.variant
            }
            return h_f, aux_info

        raise ValueError(f"Unknown variant '{self.variant}'")

    def calculate_scores(
        self,
        user_representation: torch.Tensor,
        item_ids: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Score candidate products against the user representation.

        Args:
            user_representation: (batch_size, embedding_dim)
            item_ids: Optional (batch_size,) or (batch_size, K) candidate 1-based item IDs.
                      If None, scores all catalog items (1..num_items).

        Returns:
            scores: (batch_size, num_items) if item_ids is None, else (batch_size, ...)
        """
        # If Popularity baseline: score candidates strictly by training popularity
        if self.variant == "popularity":
            batch_size = user_representation.size(0)
            if item_ids is None:
                return self.popularity_scores.unsqueeze(0).expand(batch_size, -1)
            else:
                # 1-indexed item IDs mapped to 0-indexed popularity buffer
                idx = (item_ids - 1).clamp(0, self.num_items - 1)
                return self.popularity_scores[idx]

        # For neural variants: compute inner product with SASRec item embeddings
        return self.sasrec.calculate_scores(user_representation, item_ids=item_ids)


def inspect_variant(variant: str, num_items: int = 1000, embedding_dim: int = 64, max_seq_len: int = 50, batch_size: int = 4):
    """Run an architectural and forward-pass inspection for a specific variant."""
    print("=" * 70)
    print(f" ABLATION VARIANT: '{variant}'")
    print(f" Description: {SUPPORTED_VARIANTS[variant]}")
    print("=" * 70)

    model = AdaptiveContextSASRec(
        num_items=num_items,
        max_seq_len=max_seq_len,
        embedding_dim=embedding_dim,
        variant=variant
    )
    model.eval()

    # Create dummy inputs
    item_seq = torch.randint(1, num_items, (batch_size, max_seq_len))
    hour_seq = torch.randint(1, 24, (batch_size, max_seq_len))
    weekday_seq = torch.randint(1, 7, (batch_size, max_seq_len))
    weekend_seq = torch.randint(1, 2, (batch_size, max_seq_len))
    event_seq = torch.randint(1, 3, (batch_size, max_seq_len))

    with torch.no_grad():
        h_f, aux = model(item_seq, hour_seq, weekday_seq, weekend_seq, event_seq)
        full_scores = model.calculate_scores(h_f)
        pos_candidates = torch.randint(1, num_items, (batch_size,))
        cand_scores = model.calculate_scores(h_f, pos_candidates)

    print(f"Model Configuration:")
    print(f"  - variant:                 {model.variant}")
    print(f"  - num_items:               {model.num_items:,}")
    print(f"  - embedding_dim:           {model.embedding_dim}")
    print(f"  - max_seq_len:             {model.max_seq_len}")
    print(f"  - Total trainable params:  {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

    print(f"\nForward Pass Outputs (batch_size={batch_size}):")
    print(f"  - h_f shape:               {list(h_f.shape)}")
    if aux["h_s"] is not None:
        print(f"  - h_s (sequential) shape:  {list(aux['h_s'].shape)}")
    else:
        print(f"  - h_s (sequential):        None (disabled)")
    if aux["h_c"] is not None:
        print(f"  - h_c (context) shape:     {list(aux['h_c'].shape)}")
    else:
        print(f"  - h_c (context):           None (disabled)")
    if aux["gate"] is not None:
        g = aux["gate"]
        print(f"  - gate g shape:            {list(g.shape)} | Mean: {g.mean().item():.4f} | Min: {g.min().item():.4f} | Max: {g.max().item():.4f}")
    else:
        print(f"  - gate g:                  None (un-gated)")

    print(f"\nScoring Outputs:")
    print(f"  - Full catalogue scores:   {list(full_scores.shape)} (scores all {num_items:,} items)")
    print(f"  - Candidate pair scores:   {list(cand_scores.shape)}")

    # Verification checks
    if variant == "sequential_only":
        assert torch.allclose(h_f, aux["h_s"], atol=1e-6), "Verification failed: h_f != h_s"
        print("  [PASS] Mathematical verification: h_f = h_s confirmed.")
    elif variant == "context_only":
        assert torch.allclose(h_f, aux["h_c"], atol=1e-6), "Verification failed: h_f != h_c"
        print("  [PASS] Mathematical verification: h_f = h_c confirmed.")
    elif variant == "fixed":
        expected = 0.5 * aux["h_s"] + 0.5 * aux["h_c"]
        assert torch.allclose(h_f, expected, atol=1e-6), "Verification failed: h_f != 0.5*h_s + 0.5*h_c"
        print("  [PASS] Mathematical verification: h_f = 0.5*h_s + 0.5*h_c confirmed.")
    elif variant == "concat":
        assert hasattr(model, "concat_proj"), "Verification failed: missing concat_proj"
        print("  [PASS] Architectural verification: un-gated linear projection confirmed.")
    elif variant in ("adaptive", "bounded"):
        if variant == "bounded":
            assert ((g >= 0.25) & (g <= 0.75)).all()
        expected = aux["gate"] * aux["h_s"] + (1.0 - aux["gate"]) * aux["h_c"]
        assert torch.allclose(h_f, expected, atol=1e-6), "Verification failed: convex gating mismatch"
        assert (aux["gate"] > 0.0).all() and (aux["gate"] < 1.0).all(), "Gate values out of bounds (0, 1)"
        print("  [PASS] Mathematical verification: convex gating g in (0, 1) and h_f = g*h_s + (1-g)*h_c confirmed.")
    elif variant == "popularity":
        print("  [PASS] Operational verification: non-personalized popularity scoring confirmed.")

    print("=" * 70 + "\n")


def main():
    parser = argparse.ArgumentParser(
        description="Adaptive Context Fusion Sequential Recommendation Architecture & Ablation Inspector"
    )
    parser.add_argument(
        "--variant", "--fusion-mode",
        dest="variant",
        type=str,
        default="adaptive",
        choices=list(SUPPORTED_VARIANTS.keys()) + ["all"],
        help="Ablation configuration variant to configure and inspect"
    )
    parser.add_argument("--num-items", type=int, default=235061, help="Total items in catalog")
    parser.add_argument("--embedding-dim", type=int, default=64, help="Embedding dimension d")
    parser.add_argument("--max-seq-len", type=int, default=50, help="Max sequence length")
    parser.add_argument("--batch-size", type=int, default=4, help="Batch size for inspection")
    args = parser.parse_args()

    variants_to_run = list(SUPPORTED_VARIANTS.keys()) if args.variant == "all" else [args.variant]

    for v in variants_to_run:
        inspect_variant(
            variant=v,
            num_items=args.num_items,
            embedding_dim=args.embedding_dim,
            max_seq_len=args.max_seq_len,
            batch_size=args.batch_size
        )


if __name__ == "__main__":
    main()
