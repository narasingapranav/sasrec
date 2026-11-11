"""Predictive Caching Benchmark Runner.

Evaluates Redis cache simulation on real interaction streams:
  Compares reactive LRU vs. Demand-Preloaded Predictive Caching
  across multiple cache capacity constraints (500, 1000, 2000, 5000 items).
"""

import json
import sys
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from caching.cache_simulator import PredictiveCacheSimulator

SEQUENCE_FILE = ROOT / "data" / "processed" / "sequences.jsonl"
FORECAST_FILE = ROOT / "data" / "processed" / "item_demand_forecast.json"
OUT_RESULTS_FILE = ROOT / "results" / "cache_benchmark_results.json"


def load_test_request_stream(max_requests: int = 50000) -> List[int]:
    """Extract a chronological test stream of item requests from validation & test items."""
    stream = []
    with open(SEQUENCE_FILE, "r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            # Add validation and test item interactions
            val_item = rec.get("validation_item")
            test_item = rec.get("test_item")
            if val_item:
                stream.append(val_item)
            if test_item:
                stream.append(test_item)
            if len(stream) >= max_requests:
                break
    return stream


def run_caching_experiments(capacities: List[int] = [200, 500, 1000, 2000]) -> Dict:
    print(f"Loading interaction request stream from {SEQUENCE_FILE}...")
    request_stream = load_test_request_stream(max_requests=50000)
    print(f"Loaded {len(request_stream):,} chronological user interaction requests.")
    print(f"Unique products requested in stream: {len(set(request_stream)):,}")

    print(f"Loading preloading candidate keys from {FORECAST_FILE}...")
    with open(FORECAST_FILE, "r", encoding="utf-8") as f:
        forecast_data = json.load(f)

    with open(ROOT / "data" / "processed" / "item_mapping.json", "r", encoding="utf-8") as f:
        item_mapping = json.load(f)

    # Map raw product IDs to internal contiguous 1-indexed item IDs
    raw_top_items = forecast_data.get("top_demand_items", [])
    top_demand_items = [
        item_mapping[str(raw_id)]
        for raw_id in raw_top_items
        if str(raw_id) in item_mapping
    ]
    print(f"Available preloaded keys from demand forecaster (mapped): {len(top_demand_items):,}")

    results = []

    print("\n" + "=" * 75)
    print(" CACHE POLICY PERFORMANCE COMPARISON: STANDARD LRU vs PREDICTIVE PRELOAD")
    print("=" * 75)
    print(f"{'Capacity':<10} | {'LRU Hit Rate':<14} | {'Predictive Hit Rate':<20} | {'Absolute Gain':<14} | {'Relative Gain':<14}")
    print("-" * 75)

    for cap in capacities:
        sim = PredictiveCacheSimulator(capacity=cap)

        lru_res = sim.simulate_lru(request_stream)
        pred_res = sim.simulate_predictive_cache(request_stream, preloaded_items=top_demand_items)

        lru_hit = lru_res["hit_ratio"]
        pred_hit = pred_res["hit_ratio"]
        abs_gain = pred_hit - lru_hit
        rel_gain = (abs_gain / lru_hit * 100.0) if lru_hit > 0 else 0.0

        print(
            f"{cap:<10} | "
            f"{lru_hit * 100.0:>6.2f}% ({lru_res['hits']:>5}) | "
            f"{pred_hit * 100.0:>8.2f}% ({pred_res['hits']:>5})   | "
            f"+{abs_gain * 100.0:>5.2f}%        | "
            f"+{rel_gain:>5.1f}%"
        )

        results.append({
            "capacity": cap,
            "total_requests": len(request_stream),
            "lru": lru_res,
            "predictive": pred_res,
            "absolute_hit_rate_gain": round(abs_gain, 4),
            "relative_gain_percent": round(rel_gain, 2)
        })

    print("=" * 75)

    payload = {
        "metadata": {
            "total_requests_stream": len(request_stream),
            "unique_items_stream": len(set(request_stream)),
            "capacities_tested": capacities,
        },
        "benchmarks": results
    }

    OUT_RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_RESULTS_FILE, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(f"\nSaved caching benchmark results to {OUT_RESULTS_FILE}")
    return payload


if __name__ == "__main__":
    run_caching_experiments()
