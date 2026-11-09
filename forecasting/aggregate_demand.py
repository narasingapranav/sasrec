import csv
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVENTS_FILE = ROOT / "data" / "raw" / "events.csv"
OUT_DIR = ROOT / "data" / "processed"


def aggregate_daily_demand():
    print(f"Aggregating daily demand from {EVENTS_FILE}...")
    # Map: date_str -> item_id -> {"views": count, "carts": count, "txs": count}
    daily_item_stats = defaultdict(lambda: defaultdict(lambda: {"views": 0, "carts": 0, "txs": 0}))
    total_events = 0

    with open(EVENTS_FILE, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            total_events += 1
            # timestamp in ms
            ts = int(row["timestamp"]) / 1000.0
            dt = datetime.fromtimestamp(ts).strftime("%Y-%m-%d")
            item_id = int(row["itemid"])
            event = row["event"]

            if event == "view":
                daily_item_stats[dt][item_id]["views"] += 1
            elif event == "addtocart":
                daily_item_stats[dt][item_id]["carts"] += 1
            elif event == "transaction":
                daily_item_stats[dt][item_id]["txs"] += 1

    sorted_dates = sorted(daily_item_stats.keys())
    print(f"Processed {total_events:,} events across {len(sorted_dates)} distinct dates: {sorted_dates[0]} to {sorted_dates[-1]}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = OUT_DIR / "daily_item_demand.csv"

    records_written = 0
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["date", "item_id", "views", "carts", "transactions", "total_interactions"])
        for d in sorted_dates:
            for item_id, counts in daily_item_stats[d].items():
                total = counts["views"] + counts["carts"] + counts["txs"]
                writer.writerow([d, item_id, counts["views"], counts["carts"], counts["txs"], total])
                records_written += 1

    print(f"Daily demand table generated with {records_written:,} item-date records at {out_csv}")


if __name__ == "__main__":
    aggregate_daily_demand()
