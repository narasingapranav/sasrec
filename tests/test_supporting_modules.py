import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from inventory.inventory_manager import assess_stockout_risk
from caching.cache_simulator import PredictiveCacheSimulator


def test_inventory_logic():
    print("Testing inventory manager calculations...")
    # Item with avg demand = 10 units/day, std = 3 units/day, current stock = 15 units
    report = assess_stockout_risk(current_stock=15, avg_daily_demand=10.0, std_daily_demand=3.0)
    assert report["safety_stock"] > 0
    assert report["reorder_point"] > report["safety_stock"]
    assert report["needs_reorder"] is True
    assert report["suggested_replenishment_qty"] > 0
    print(f"Inventory assessment check passed: {report}")


def test_predictive_cache():
    print("Testing predictive caching simulator...")
    sim = PredictiveCacheSimulator(capacity=3)
    traffic = [101, 102, 103, 101, 104, 102, 105]

    # Standard cold LRU
    res_lru = sim.simulate_lru(traffic)
    # Predictive cache preloading 101, 102, 103
    res_pred = sim.simulate_predictive_cache(traffic, preloaded_items=[101, 102, 103])

    assert res_pred["hit_ratio"] >= res_lru["hit_ratio"]
    print(f"LRU Hit Ratio: {res_lru['hit_ratio']:.2f} | Predictive Hit Ratio: {res_pred['hit_ratio']:.2f}")
    print("Predictive caching check passed.")


if __name__ == "__main__":
    test_inventory_logic()
    test_predictive_cache()
    print("ALL MODULE TESTS PASSED!")
