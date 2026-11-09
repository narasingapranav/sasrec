import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch

from recommendation.dataset import SASRecDataset
from recommendation.sasrec import SASRec


SEQUENCE_FILE = "data/processed/sequences.jsonl"

MAX_SEQ_LEN = 50
EMBEDDING_DIM = 64


def main():
    dataset = SASRecDataset(
        SEQUENCE_FILE,
        num_items=235061,
        max_seq_len=MAX_SEQ_LEN
    )

    print("\nDataset size:", len(dataset))

    sequences, positive, negative = dataset[0]

    print("Sequence shape:", sequences.shape)
    print("Positive item:", positive.item())
    print("Negative item:", negative.item())

    model = SASRec(
        num_items=235061,
        max_seq_len=MAX_SEQ_LEN,
        embedding_dim=EMBEDDING_DIM
    )

    batch = torch.stack([
        dataset[i][0] for i in range(4)
    ])

    output = model(batch)

    print("\nModel output shape:", output.shape)

    scores = model.calculate_scores(output)

    print("Catalog score shape:", scores.shape)

    assert output.shape == (4, EMBEDDING_DIM)
    assert scores.shape == (4, 235061)

    print("\nSASRec smoke test PASSED")


if __name__ == "__main__":
    main()
