import json
import random
from bisect import bisect_right
from pathlib import Path

import torch
from torch.utils.data import Dataset

MAX_SEQ_LEN = 50

EVENT_MAP = {
    "view": 1,
    "addtocart": 2,
    "transaction": 3
}


class SASRecDataset(Dataset):
    """Sequential dataset for SASRec and Adaptive Context Fusion.

    Extracts user-item interaction histories along with temporal
    (hour, weekday, weekend) and behavioural (event type) context.

    Supports:
      1. Legacy / Baseline mode: returns (item_seq, pos_item, neg_item)
      2. Context mode: returns a comprehensive dictionary with all context sequences.
    """

    def __init__(
        self,
        sequence_file,
        num_items,
        max_seq_len=MAX_SEQ_LEN,
        return_context=False,
        seed=42
    ):
        self.num_items = num_items
        self.max_seq_len = max_seq_len
        self.return_context = return_context
        self.rng = random.Random(seed)

        self.users_items = []
        self.users_hours = []
        self.users_weekdays = []
        self.users_events = []
        self.user_histories = []
        self.cumulative_sizes = []

        total = 0

        with open(sequence_file, "r", encoding="utf-8") as file:
            for line in file:
                record = json.loads(line)
                items = record["train_items"]

                if len(items) < 2:
                    continue

                self.users_items.append(items)
                self.users_hours.append(record.get("train_hours", [0] * len(items)))
                self.users_weekdays.append(record.get("train_weekdays", [0] * len(items)))

                # Map event strings to integer IDs: view=1, addtocart=2, transaction=3
                events = [
                    EVENT_MAP.get(e, 1) if isinstance(e, str) else int(e)
                    for e in record.get("train_events", ["view"] * len(items))
                ]
                self.users_events.append(events)

                self.user_histories.append(set(items))

                total += len(items) - 1
                self.cumulative_sizes.append(total)

        self.total_examples = total

        print(f"Loaded {len(self.users_items):,} training users, {self.total_examples:,} prefix-target examples.")

    def __len__(self):
        return self.total_examples

    def __getitem__(self, index):
        user_idx = bisect_right(self.cumulative_sizes, index)
        previous_total = self.cumulative_sizes[user_idx - 1] if user_idx > 0 else 0
        target_position = index - previous_total + 1

        items = self.users_items[user_idx]
        history = self.user_histories[user_idx]

        prefix_items = items[:target_position][-self.max_seq_len:]
        positive_item = items[target_position]

        pad_len = self.max_seq_len - len(prefix_items)
        item_sequence = [0] * pad_len + prefix_items

        # Negative sampling (avoiding items in user's full training history)
        negative_item = self.rng.randint(1, self.num_items)
        attempts = 0
        while negative_item in history and attempts < 100:
            negative_item = self.rng.randint(1, self.num_items)
            attempts += 1

        item_tensor = torch.tensor(item_sequence, dtype=torch.long)
        pos_tensor = torch.tensor(positive_item, dtype=torch.long)
        neg_tensor = torch.tensor(negative_item, dtype=torch.long)

        if not self.return_context:
            return item_tensor, pos_tensor, neg_tensor

        # Context features extraction
        hours = self.users_hours[user_idx][:target_position][-self.max_seq_len:]
        weekdays = self.users_weekdays[user_idx][:target_position][-self.max_seq_len:]
        events = self.users_events[user_idx][:target_position][-self.max_seq_len:]

        # 0 is padding, 1..24 is hour (1-based so 0 is reserved for padding)
        # Hour: raw 0..23 -> map to 1..24, padding = 0
        hour_sequence = [0] * pad_len + [h + 1 for h in hours]

        # Weekday: raw 0..6 -> map to 1..7, padding = 0
        weekday_sequence = [0] * pad_len + [w + 1 for w in weekdays]

        # Weekend indicator: 1 if raw weekday is 5 or 6 (Sat/Sun), 0 otherwise. Padding = 0 (or pad token)
        weekend_sequence = [0] * pad_len + [2 if w in (5, 6) else 1 for w in weekdays]

        # Event: 1=view, 2=addtocart, 3=transaction, padding = 0
        event_sequence = [0] * pad_len + events

        return {
            "item_seq": item_tensor,
            "hour_seq": torch.tensor(hour_sequence, dtype=torch.long),
            "weekday_seq": torch.tensor(weekday_sequence, dtype=torch.long),
            "weekend_seq": torch.tensor(weekend_sequence, dtype=torch.long),
            "event_seq": torch.tensor(event_sequence, dtype=torch.long),
            "positive_item": pos_tensor,
            "negative_item": neg_tensor
        }
