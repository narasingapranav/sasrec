
import json
import random
from bisect import bisect_right

import torch
from torch.utils.data import Dataset


MAX_SEQ_LEN = 50


class SASRecDataset(Dataset):

    def __init__(
        self,
        sequence_file,
        num_items,
        max_seq_len=MAX_SEQ_LEN,
        seed=42
    ):
        self.num_items = num_items
        self.max_seq_len = max_seq_len
        self.rng = random.Random(seed)

        self.users = []
        self.user_histories = []
        self.cumulative_sizes = []

        total = 0

        with open(sequence_file, "r", encoding="utf-8") as file:
            for line in file:
                record = json.loads(line)
                items = record["train_items"]

                if len(items) < 2:
                    continue

                self.users.append(items)
                self.user_histories.append(set(items))

                total += len(items) - 1
                self.cumulative_sizes.append(total)

        self.total_examples = total

        print(f"Training users: {len(self.users):,}")
        print(f"Training examples: {self.total_examples:,}")

    def __len__(self):
        return self.total_examples

    def __getitem__(self, index):
        user_idx = bisect_right(
            self.cumulative_sizes, index
        )

        previous_total = (
            self.cumulative_sizes[user_idx - 1]
            if user_idx > 0 else 0
        )

        target_position = index - previous_total + 1

        items = self.users[user_idx]
        history = self.user_histories[user_idx]

        prefix = items[:target_position]
        positive_item = items[target_position]

        prefix = prefix[-self.max_seq_len:]

        sequence = (
            [0] * (self.max_seq_len - len(prefix))
            + prefix
        )

        negative_item = self.rng.randint(
            1, self.num_items
        )

        while negative_item in history:
            negative_item = self.rng.randint(
                1, self.num_items
            )

        return (
            torch.tensor(sequence, dtype=torch.long),
            torch.tensor(positive_item, dtype=torch.long),
            torch.tensor(negative_item, dtype=torch.long)
        )
