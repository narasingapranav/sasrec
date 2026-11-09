import torch
import torch.nn as nn
import torch.nn.functional as F

from recommendation.sasrec import SASRec
from recommendation.context_encoder import ContextEncoder


class AdaptiveGate(nn.Module):
    """Learnable Adaptive Gating Mechanism.

    Computes a feature-wise gating vector g:
        g = sigmoid(W_g [h_s ; h_c] + b_g)

    And computes the fused representation:
        h_f = g * h_s + (1 - g) * h_c

    Where:
        h_s: Sequential representation from SASRec (batch_size, d)
        h_c: Contextual representation from ContextEncoder (batch_size, d)
        g:   Learned gating vector (batch_size, d), with values strictly in (0, 1)
        h_f: Fused representation (batch_size, d)
    """

    def __init__(self, hidden_dim=64):
        super().__init__()

        self.hidden_dim = hidden_dim

        # Input dimension is 2 * d (concatenation of h_s and h_c)
        self.gate_linear = nn.Linear(hidden_dim * 2, hidden_dim)

        # Initialize gate weights with small values so initial gating is balanced (near 0.5)
        nn.init.xavier_uniform_(self.gate_linear.weight, gain=0.1)
        nn.init.zeros_(self.gate_linear.bias)

    def forward(self, h_s, h_c):
        """Forward pass to compute gate g and fused representation h_f.

        Args:
            h_s: (batch_size, hidden_dim)
            h_c: (batch_size, hidden_dim)

        Returns:
            h_f: (batch_size, hidden_dim) fused representation
            g:   (batch_size, hidden_dim) gating weights
        """
        # Concatenate sequential and contextual representations
        combined = torch.cat([h_s, h_c], dim=-1)

        # Compute gating vector g in (0, 1)^d
        g = torch.sigmoid(self.gate_linear(combined))

        # Convex combination of representations per feature dimension
        h_f = g * h_s + (1.0 - g) * h_c

        return h_f, g


class AdaptiveContextSASRec(nn.Module):
    """Complete Adaptive Context-Fusion Sequential Recommendation Model.

    Integrates:
      1. SASRec for sequential interaction modeling -> h_s
      2. ContextEncoder for temporal and behavioural signals -> h_c
      3. AdaptiveGate for learnable dynamic representation fusion -> h_f
      4. Full-catalogue or candidate-pair scoring using shared item embeddings.

    Supports ablation modes:
      - 'adaptive': Full proposed learnable adaptive gating
      - 'sequential_only': SASRec baseline (h_f = h_s)
      - 'context_only': Pure contextual model (h_f = h_c)
      - 'fixed': Fixed 50/50 fusion (h_f = 0.5 * h_s + 0.5 * h_c)
      - 'concat': Linear projection of [h_s ; h_c] without gating
    """

    def __init__(
        self,
        num_items,
        max_seq_len=50,
        embedding_dim=64,
        num_heads=2,
        num_blocks=2,
        dropout=0.2,
        fusion_mode="adaptive",
        use_context_transformer=False
    ):
        super().__init__()

        self.num_items = num_items
        self.max_seq_len = max_seq_len
        self.embedding_dim = embedding_dim
        self.fusion_mode = fusion_mode

        # 1. Sequential Branch (SASRec)
        self.sasrec = SASRec(
            num_items=num_items,
            max_seq_len=max_seq_len,
            embedding_dim=embedding_dim,
            num_heads=num_heads,
            num_blocks=num_blocks,
            dropout=dropout
        )

        # 2. Contextual Branch (ContextEncoder)
        self.context_encoder = ContextEncoder(
            output_dim=embedding_dim,
            dropout=dropout,
            use_transformer=use_context_transformer
        )

        # 3. Fusion Mechanism
        if fusion_mode == "adaptive":
            self.gate = AdaptiveGate(hidden_dim=embedding_dim)
        elif fusion_mode == "concat":
            self.concat_proj = nn.Linear(embedding_dim * 2, embedding_dim)

    def forward(self, item_seq, hour_seq=None, weekday_seq=None, weekend_seq=None, event_seq=None):
        """Compute user representation under the configured fusion mode.

        Returns:
            user_repr: (batch_size, embedding_dim)
            aux_info: dictionary containing h_s, h_c, and gating vector g
        """
        # Sequential representation from SASRec
        h_s = self.sasrec(item_seq)

        if self.fusion_mode == "sequential_only" or hour_seq is None:
            return h_s, {"h_s": h_s, "h_c": None, "gate": None}

        # Contextual representation from ContextEncoder
        h_c = self.context_encoder(hour_seq, weekday_seq, weekend_seq, event_seq)

        # Representation fusion
        if self.fusion_mode == "adaptive":
            h_f, g = self.gate(h_s, h_c)
        elif self.fusion_mode == "fixed":
            h_f = 0.5 * h_s + 0.5 * h_c
            g = torch.full_like(h_s, 0.5)
        elif self.fusion_mode == "concat":
            h_f = self.concat_proj(torch.cat([h_s, h_c], dim=-1))
            g = None
        elif self.fusion_mode == "context_only":
            h_f = h_c
            g = torch.zeros_like(h_s)
        else:
            raise ValueError(f"Unknown fusion mode: {self.fusion_mode}")

        aux_info = {
            "h_s": h_s,
            "h_c": h_c,
            "gate": g
        }

        return h_f, aux_info

    def calculate_scores(self, user_representation, item_ids=None):
        """Score candidate products against the user representation.

        If item_ids is None, scores all catalog items (1..num_items).
        If item_ids is provided, scores the specific candidate items.
        """
        return self.sasrec.calculate_scores(user_representation, item_ids=item_ids)
