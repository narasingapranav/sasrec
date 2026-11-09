import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILE = ROOT / "data/processed/sequences.jsonl"

total = 0
novel = 0

with open(FILE, encoding="utf-8") as f:
    for line in f:
        r = json.loads(line)

        if len(r["train_items"]) < 2:
            continue

        history = set(
            r["train_items"] + [r["validation_item"]]
        )

        if r["test_item"] not in history:
            novel += 1

        total += 1

print("Total evaluation users:", total)
print("Novel-item targets:", novel)
print("Novel-item percentage:", round(novel / total * 100, 2), "%")