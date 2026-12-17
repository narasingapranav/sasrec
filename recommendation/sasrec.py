
import torch
import torch.nn as nn


class SASRec(nn.Module):

    def __init__(
        self,
        num_items,
        max_seq_len=50,
        embedding_dim=64,
        num_heads=2,
        num_blocks=2,
        dropout=0.2
    ):
        super().__init__()

        self.num_heads = num_heads
        self.num_items = num_items
        self.max_seq_len = max_seq_len

        self.item_embedding = nn.Embedding(
            num_items + 1,
            embedding_dim,
            padding_idx=0
        )

        self.position_embedding = nn.Embedding(
            max_seq_len,
            embedding_dim
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=num_heads,
            dim_feedforward=embedding_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_blocks
        )

        self.layer_norm = nn.LayerNorm(embedding_dim)
        self.dropout = nn.Dropout(dropout)

        self.apply(self._initialize_weights)
        with torch.no_grad():
            self.item_embedding.weight[0].zero_()

    def _initialize_weights(self, module):
        if isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)

            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, sequences):
        batch_size, seq_len = sequences.shape

        positions = torch.arange(
            seq_len,
            device=sequences.device
        ).unsqueeze(0).expand(batch_size, -1)

        item_vectors = self.item_embedding(sequences)
        position_vectors = self.position_embedding(positions)

        x = self.dropout(item_vectors + position_vectors)

        # True entries prevent attention to future positions.
        causal_mask = torch.triu(
            torch.ones(
                seq_len,
                seq_len,
                dtype=torch.bool,
                device=sequences.device
            ),
            diagonal=1
        )

        # Real queries cannot read padding. A padded query can attend to
        # itself so even the first row has a finite softmax in every layer.
        blocked = causal_mask | sequences.eq(0).unsqueeze(1)
        blocked.diagonal(dim1=1, dim2=2).fill_(False)
        mask = blocked.repeat_interleave(self.num_heads, dim=0)
        x = self.transformer(x, mask=mask)

        x = self.layer_norm(x)

        # The most recent item is at the final position.
        user_representation = x[:, -1, :]

        return user_representation

    def calculate_scores(self, user_representation, item_ids=None):
        if item_ids is None:
            return (
                user_representation
                @ self.item_embedding.weight[1:].T
            )

        item_vectors = self.item_embedding(item_ids)

        return (
            user_representation * item_vectors
        ).sum(dim=-1)
