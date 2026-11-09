import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILE = ROOT / "data/processed/sequences.jsonl"

total = 0
repeated = 0
repeated_train = 0

with open(FILE, encoding="utf-8") as f:
    for line in f:
        r = json.loads(line)

        if len(r["train_items"]) < 2:
            continue

        total += 1

        train = set(r["train_items"])
        history = train | {r["validation_item"]}
        target = r["test_item"]

        if target in history:
            repeated += 1

        if target in train:
            repeated_train += 1

print("Evaluation users:", total)
print("Repeated test targets:", repeated)
print("Already in training:", repeated_train)
print("Repeated target percentage:", round(repeated / total * 100, 2), "%")