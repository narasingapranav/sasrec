import torch
import torch.nn as nn
import torch.nn.functional as F


class ContextEncoder(nn.Module):
    """Context Encoder for temporal and behavioural signals.

    Encodes:
      1. Hour of interaction (0..23, with 0 reserved for padding -> 25 tokens)
      2. Day of week (0..6, with 0 reserved for padding -> 8 tokens)
      3. Weekend indicator (1=weekday, 2=weekend, 0=padding -> 3 tokens)
      4. Event type (1=view, 2=addtocart, 3=transaction, 0=padding -> 4 tokens)

    Projects the combined contextual embeddings into a d-dimensional representation (h_c)
    matching the SASRec sequential hidden dimension.
    """

    def __init__(
        self,
        output_dim=64,
        hour_dim=16,
        weekday_dim=8,
        weekend_dim=8,
        event_dim=16,
        dropout=0.2,
        use_transformer=False,
        num_blocks=1,
        num_heads=2
    ):
        super().__init__()

        self.output_dim = output_dim
        self.use_transformer = use_transformer

        # Embeddings with padding_idx=0
        self.hour_embedding = nn.Embedding(25, hour_dim, padding_idx=0)
        self.weekday_embedding = nn.Embedding(8, weekday_dim, padding_idx=0)
        self.weekend_embedding = nn.Embedding(3, weekend_dim, padding_idx=0)
        self.event_embedding = nn.Embedding(4, event_dim, padding_idx=0)

        total_input_dim = hour_dim + weekday_dim + weekend_dim + event_dim

        # Non-linear projection to match SASRec's hidden dimension d
        self.projection = nn.Sequential(
            nn.Linear(total_input_dim, output_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(output_dim, output_dim)
        )

        self.layer_norm = nn.LayerNorm(output_dim)
        self.dropout = nn.Dropout(dropout)

        # Optional lightweight Transformer block for deep context trajectory
        if use_transformer:
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=output_dim,
                nhead=num_heads,
                dim_feedforward=output_dim * 4,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True
            )
            self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_blocks)

        self.apply(self._initialize_weights)

    def _initialize_weights(self, module):
        if isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, hour_seq, weekday_seq, weekend_seq, event_seq):
        """Forward pass to compute contextual representation h_c.

        Args:
            hour_seq: (batch_size, seq_len)
            weekday_seq: (batch_size, seq_len)
            weekend_seq: (batch_size, seq_len)
            event_seq: (batch_size, seq_len)

        Returns:
            h_c: (batch_size, output_dim) contextual representation
        """
        batch_size, seq_len = hour_seq.shape

        h_emb = self.hour_embedding(hour_seq)
        w_emb = self.weekday_embedding(weekday_seq)
        wk_emb = self.weekend_embedding(weekend_seq)
        e_emb = self.event_embedding(event_seq)

        # Concatenate all context features at each timestep: (batch, seq_len, total_input_dim)
        context_concat = torch.cat([h_emb, w_emb, wk_emb, e_emb], dim=-1)

        # Project to target dimension d: (batch, seq_len, output_dim)
        c = self.projection(context_concat)
        c = self.layer_norm(c)
        c = self.dropout(c)

        if self.use_transformer:
            padding_mask = event_seq.eq(0)
            causal_mask = torch.triu(
                torch.ones(seq_len, seq_len, dtype=torch.bool, device=hour_seq.device),
                diagonal=1
            )
            c = self.transformer(c, mask=causal_mask, src_key_padding_mask=padding_mask)
            c = self.layer_norm(c)

        # Extract context representation at the most recent interaction position
        h_c = c[:, -1, :]

        return h_c
