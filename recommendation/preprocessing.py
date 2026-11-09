
import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"

EVENTS_FILE = RAW_DIR / "events.csv"

MIN_USER_EVENTS = 3

EVENT_WEIGHTS = {
    "view": 1,
    "addtocart": 2,
    "transaction": 3,
}


def load_events():
    print("Loading events dataset...")

    df = pd.read_csv(EVENTS_FILE)

    required_columns = {
        "timestamp",
        "visitorid",
        "event",
        "itemid",
    }

    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        unit="ms",
        errors="coerce"
    )

    df = df.dropna(
        subset=["timestamp", "visitorid", "event", "itemid"]
    )

    df["event"] = df["event"].str.lower().str.strip()

    df = df[df["event"].isin(EVENT_WEIGHTS)]

    df["hour"] = df["timestamp"].dt.hour
    df["day_of_week"] = df["timestamp"].dt.day_of_week
    df["is_weekend"] = (
        df["day_of_week"] >= 5
    ).astype(int)

    df["event_weight"] = df["event"].map(EVENT_WEIGHTS)

    print(f"Loaded interactions: {len(df):,}")

    return df


def analyze_events(df):
    print("\n========== DATASET ANALYSIS ==========")

    print(f"Total interactions: {len(df):,}")
    print(f"Unique users: {df['visitorid'].nunique():,}")
    print(f"Unique items: {df['itemid'].nunique():,}")

    print("\nEvent distribution:")
    print(df["event"].value_counts())

    user_lengths = df.groupby("visitorid").size()

    print("\nUser interaction distribution:")
    print(user_lengths.describe(percentiles=[0.25, 0.5, 0.75, 0.9, 0.95]))

    print("\nUsers by interaction count:")
    print(f"1 interaction: {(user_lengths == 1).sum():,}")
    print(f"2 interactions: {(user_lengths == 2).sum():,}")
    print(
        f"3+ interactions: "
        f"{(user_lengths >= MIN_USER_EVENTS).sum():,}"
    )


def create_sequences(df):
    print("\nCreating chronological sequences...")

    df = df.sort_values(
        ["visitorid", "timestamp"],
        kind="mergesort"
    )

    item_ids = sorted(df["itemid"].unique())

    item_to_idx = {
        int(item_id): idx + 1
        for idx, item_id in enumerate(item_ids)
    }

    df["item_idx"] = df["itemid"].map(item_to_idx)

    grouped = df.groupby("visitorid", sort=False)

    records = []

    for visitor_id, group in grouped:
        if len(group) < MIN_USER_EVENTS:
            continue

        records.append({
            "visitorid": int(visitor_id),

            "train_items": group["item_idx"].iloc[:-2].tolist(),

            "train_hours": group["hour"].iloc[:-2].tolist(),

            "train_weekdays": (
                group["day_of_week"].iloc[:-2].tolist()
            ),

            "train_events": (
                group["event"].iloc[:-2].tolist()
            ),

            "validation_item": int(
                group["item_idx"].iloc[-2]
            ),

            "test_item": int(
                group["item_idx"].iloc[-1]
            ),

            "validation_event": group["event"].iloc[-2],

            "test_event": group["event"].iloc[-1],
        })

    print(f"Eligible users: {len(records):,}")

    return records, item_to_idx


def save_outputs(records, item_to_idx):
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    print("\nSaving processed data...")

    output_file = PROCESSED_DIR / "sequences.jsonl"

    with output_file.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record) + "\n")

    mapping_file = PROCESSED_DIR / "item_mapping.json"

    with mapping_file.open("w", encoding="utf-8") as file:
        json.dump(item_to_idx, file)

    lengths = [
        len(record["train_items"])
        for record in records
    ]

    metadata = {
        "total_eligible_users": len(records),
        "total_items": len(item_to_idx),
        "min_user_events": MIN_USER_EVENTS,
        "average_train_sequence_length": (
            sum(lengths) / len(lengths) if lengths else 0
        ),
        "max_train_sequence_length": (
            max(lengths) if lengths else 0
        ),
        "train_interactions": sum(lengths),
    }

    metadata_file = PROCESSED_DIR / "metadata.json"

    with metadata_file.open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4)

    print("\n========== PREPROCESSING COMPLETE ==========")
    print(json.dumps(metadata, indent=4))

    print(f"\nSaved: {output_file}")
    print(f"Saved: {mapping_file}")
    print(f"Saved: {metadata_file}")


def main():
    df = load_events()

    analyze_events(df)

    records, item_to_idx = create_sequences(df)

    save_outputs(records, item_to_idx)


if __name__ == "__main__":
    main()
