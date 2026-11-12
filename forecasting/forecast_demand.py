"""Demand Forecasting Engine.

Takes daily interaction records from daily_item_demand.csv and computes:
  1. Intent-weighted daily demand (views*0.1 + carts*1.0 + transactions*3.0).
  2. Exponential Moving Average (EMA) and 7-day rolling statistics (mean, std).
  3. Forecasted demand for the upcoming 7-day horizon.
  4. Identifies top velocity items for predictive caching and inventory alerts.
"""

import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
DAILY_DEMAND_FILE = ROOT / "data" / "processed" / "daily_item_demand.csv"
OUT_FORECAST_FILE = ROOT / "data" / "processed" / "item_demand_forecast.json"

# Weights reflecting conversion intent
WEIGHT_VIEW = 0.1
WEIGHT_CART = 1.0
WEIGHT_TX = 3.0


def compute_demand_forecasts(min_interactions: int = 5) -> Dict:
    print(f"Reading daily demand from {DAILY_DEMAND_FILE}...")

    # item_id -> date -> daily_weighted_score
    item_daily_demand = defaultdict(dict)
    item_totals = defaultdict(int)

    with open(DAILY_DEMAND_FILE, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            item_id = int(row["item_id"])
            date = row["date"]
            views = int(row["views"])
            carts = int(row["carts"])
            txs = int(row["transactions"])

            weighted_demand = (views * WEIGHT_VIEW) + (carts * WEIGHT_CART) + (txs * WEIGHT_TX)
            item_daily_demand[item_id][date] = weighted_demand
            item_totals[item_id] += views + carts + txs

    print(f"Loaded demand records for {len(item_daily_demand):,} unique products.")

    # Sort dates globally
    all_dates = sorted({d for dates in item_daily_demand.values() for d in dates})
    print(f"Date range: {all_dates[0]} to {all_dates[-1]} ({len(all_dates)} days)")

    forecasts = {}
    alpha = 0.3  # EMA smoothing factor

    for item_id, date_map in item_daily_demand.items():
        if item_totals[item_id] < min_interactions:
            continue

        # Extract chronological daily series
        daily_values = [date_map.get(d, 0.0) for d in all_dates[-30:]]  # Last 30 days
        if not daily_values or sum(daily_values) == 0:
            continue

        # EMA forecast
        ema = daily_values[0]
        for val in daily_values[1:]:
            ema = alpha * val + (1.0 - alpha) * ema

        avg_daily = sum(daily_values) / len(daily_values)
        variance = sum((x - avg_daily) ** 2 for x in daily_values) / len(daily_values)
        std_daily = math.sqrt(variance)

        # 7-day ahead forecast
        forecast_7d = round(ema * 7.0, 2)

        forecasts[item_id] = {
            "item_id": item_id,
            "total_interactions_all_time": item_totals[item_id],
            "recent_30d_interactions": round(sum(daily_values), 2),
            "average_daily_demand": round(avg_daily, 3),
            "std_daily_demand": round(std_daily, 3),
            "ema_current_velocity": round(ema, 3),
            "forecasted_demand_7d": forecast_7d,
        }

    sorted_by_demand = sorted(
        forecasts.values(),
        key=lambda x: x["forecasted_demand_7d"],
        reverse=True
    )

    print(f"Generated forecasts for {len(forecasts):,} active products.")
    print("Top 5 highest demand products (7-day forecast):")
    for rank, p in enumerate(sorted_by_demand[:5], 1):
        print(f"  {rank}. Item {p['item_id']}: {p['forecasted_demand_7d']} units (Avg Daily: {p['average_daily_demand']}, Std: {p['std_daily_demand']})")

    output_payload = {
        "metadata": {
            "total_forecasted_products": len(forecasts),
            "historical_window_days": 30,
            "forecast_horizon_days": 7,
            "weights": {"view": WEIGHT_VIEW, "cart": WEIGHT_CART, "transaction": WEIGHT_TX}
        },
        "top_demand_items": [p["item_id"] for p in sorted_by_demand[:1000]],
        "forecasts": {str(k): v for k, v in forecasts.items()}
    }

    OUT_FORECAST_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_FORECAST_FILE, "w", encoding="utf-8") as f:
        json.dump(output_payload, f, indent=2)

    print(f"Forecasts saved to {OUT_FORECAST_FILE}")
    return output_payload


if __name__ == "__main__":
    compute_demand_forecasts()

