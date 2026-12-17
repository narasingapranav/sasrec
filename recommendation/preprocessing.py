import csv
import json
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
EVENTS_FILE = RAW_DIR / "events.csv"

CONTEXT_ZONE = timezone(timedelta(hours=5, minutes=30))
MIN_USER_EVENTS = 3
VALID_EVENTS = {"view", "addtocart", "transaction"}


def run_preprocessing():
    print("=" * 60)
    print("STEP 1: PREPROCESSING RETAILROCKET DATASET (STDLIB ENGINE)")
    print("=" * 60)
    print(f"Loading raw interactions from {EVENTS_FILE}...")

    # First pass: collect events per user and collect unique items
    # user_id -> list of (timestamp_ms, item_id, event, hour, day_of_week)
    user_events = defaultdict(list)
    unique_items = set()
    total_raw_rows = invalid = unsupported = duplicates = 0

    with open(EVENTS_FILE, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            total_raw_rows += 1
            evt = (row.get("event") or "").strip().lower()
            if evt not in VALID_EVENTS:
                unsupported += 1
                continue

            try:
                ts_ms = int(row["timestamp"])
                visitor_id = int(row["visitorid"])
                item_id = int(row["itemid"])
                if min(ts_ms, visitor_id, item_id) < 0:
                    raise ValueError
                dt = datetime.fromtimestamp(ts_ms / 1000.0, CONTEXT_ZONE)
            except (ValueError, TypeError, KeyError, OverflowError, OSError):
                invalid += 1
                continue

            user_events[visitor_id].append((ts_ms, item_id, evt, dt.hour, dt.weekday(), row.get("transactionid")))
            unique_items.add(item_id)

    print(f"Total raw records parsed: {total_raw_rows:,}")
    print(f"Total unique items: {len(unique_items):,}")
    print(f"Total unique users: {len(user_events):,}")

    # Build contiguous item mapping (1 to N, 0 reserved for padding)
    sorted_items = sorted(unique_items)
    item_to_idx = {int(item): idx + 1 for idx, item in enumerate(sorted_items)}

    # Filter users with >= MIN_USER_EVENTS and build chronological sequences
    records = []
    print(f"\nFiltering users with at least {MIN_USER_EVENTS} interactions and generating chronological sequences...")

    for visitor_id, events in user_events.items():
        if len(events) == 1:
            continue
        # Drop identical rows only. Preserve revisits and distinct transaction IDs.
        distinct = list(dict.fromkeys(events))
        duplicates += len(events) - len(distinct)
        events = distinct
        if len(events) < MIN_USER_EVENTS:
            continue
        # Stable sort retains CSV order for tied timestamps.
        events.sort(key=lambda x: x[0])

        items_mapped = [item_to_idx[e[1]] for e in events]
        hours = [e[3] for e in events]
        weekdays = [e[4] for e in events]
        event_types = [e[2] for e in events]

        # Chronological split: all except last 2 -> train, second last -> val, last -> test
        train_items = items_mapped[:-2]
        train_hours = hours[:-2]
        train_weekdays = weekdays[:-2]
        train_events = event_types[:-2]

        val_item = items_mapped[-2]
        test_item = items_mapped[-1]
        val_event = event_types[-2]
        test_event = event_types[-1]

        records.append({
            "visitorid": visitor_id,
            "train_items": train_items,
            "train_hours": train_hours,
            "train_weekdays": train_weekdays,
            "train_events": train_events,
            "validation_item": val_item,
            "test_item": test_item,
            "validation_hour": hours[-2],
            "validation_weekday": weekdays[-2],
            "test_hour": hours[-1],
            "test_weekday": weekdays[-1],
            "validation_event": val_event,
            "test_event": test_event
        })

    print(f"Eligible sequential users (>= {MIN_USER_EVENTS} events): {len(records):,}")

    if not records:
        raise ValueError("No eligible sequences. Check the events file before replacing processed data.")
    # Save processed outputs
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    sequences_file = PROCESSED_DIR / "sequences.jsonl"
    mapping_file = PROCESSED_DIR / "item_mapping.json"
    metadata_file = PROCESSED_DIR / "metadata.json"

    print("\nWriting sequences to data/processed/sequences.jsonl...")
    with open(sequences_file, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")

    print("Writing item mapping to data/processed/item_mapping.json...")
    with open(mapping_file, "w", encoding="utf-8") as f:
        json.dump(item_to_idx, f)

    train_lengths = [len(r["train_items"]) for r in records]
    metadata = {
        "schema_version": 2,
        "context_timezone": "UTC+05:30",
        "raw_rows": total_raw_rows,
        "invalid_rows": invalid,
        "unsupported_events": unsupported,
        "duplicates_removed": duplicates,
        "clean_rows": total_raw_rows - invalid - unsupported - duplicates,
        "unique_visitors": len(user_events),
        "training_users": sum(n >= 2 for n in train_lengths),
        "prefix_examples": sum(n - 1 for n in train_lengths),
        "total_eligible_users": len(records),
        "total_items": len(item_to_idx),
        "min_user_events": MIN_USER_EVENTS,
        "average_train_sequence_length": sum(train_lengths) / len(train_lengths) if train_lengths else 0,
        "max_train_sequence_length": max(train_lengths) if train_lengths else 0,
        "train_interactions": sum(train_lengths),
    }

    with open(metadata_file, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4)

    print("=" * 60)
    print("PREPROCESSING COMPLETED SUCCESSFULLY")
    print(f"Eligible users: {len(records):,}")
    print(f"Total unique items indexed: {len(item_to_idx):,}")
    print(f"Total training interactions: {sum(train_lengths):,}")
    print("=" * 60)


if __name__ == "__main__":
    run_preprocessing()
