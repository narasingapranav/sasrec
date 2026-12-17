import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.app import (
    app,
    startup_event,
    get_recommendations,
    RecommendRequest,
    get_inventory_alerts,
    get_demand_forecasts,
    get_cache_stats,
    search_catalog,
    serve_dashboard
)


def test_backend_services():
    print("Initializing backend services for testing...")
    startup_event()

    print("1. Testing recommendation endpoint...")
    req = RecommendRequest(item_ids=[1042, 8593, 22104, 5501], k=5)
    rec_res = get_recommendations(req)
    assert len(rec_res.recommendations) == 5
    for rec in rec_res.recommendations:
        assert rec.name == search_catalog(str(rec.raw_item_id), 1, 1)["results"][0]["name"]
        assert rec.price_usd is None and rec.brand is None
    item = search_catalog("3", 1, 1)["results"][0]
    assert item["demo_department"] == "Audio"
    assert item["icon"] == "🎧"
    assert search_catalog("5501", 1, 1)["results"][0]["icon"] == "📦"
    assert "Wireless Headphones" in item["name"]
    assert search_catalog("headphones", 1, 1)["results"][0] == item
    assert search_catalog("4", 1, 1)["results"][0]["demo_department"] == "Audio"
    assert search_catalog("5501", 1, 1)["results"][0]["name"] == "Item 5501"
    assert item["category"] == "Category 1171"
    assert item["dataset_root_category_id"] == 1532
    assert search_catalog("cat:1171", 1, 1)["results"][0] == item
    assert search_catalog("root:1532", 1, 1)["results"][0] == item
    assert search_catalog("5501", 1, 1)["results"][0]["category"] == "Category unknown"
    assert search_catalog("Nike", 1, 1)["total"] == 0
    assert rec_res.gating_vector_mean > 0.0
    assert rec_res.sequential_weight > 0.0
    assert rec_res.contextual_weight > 0.0
    print(f"  [PASS] Top-5 recs generated (latency: {rec_res.latency_ms}ms, seq: {rec_res.sequential_weight}, ctx: {rec_res.contextual_weight})")

    print("2. Testing inventory alerts endpoint...")
    inv_res = get_inventory_alerts(limit=5)
    assert "summary" in inv_res
    assert len(inv_res["critical_queue"]) > 0
    print(f"  [PASS] Inventory alerts returned ({inv_res['summary']['high_risk_count']:,} high risk items)")

    print("3. Testing demand forecasts endpoint...")
    dem_res = get_demand_forecasts(limit=5)
    assert len(dem_res["top_items"]) == 5
    print(f"  [PASS] Demand forecasts returned (top item: {dem_res['top_items'][0]['item_id']})")

    print("4. Testing caching stats endpoint...")
    cache_res = get_cache_stats()
    assert "benchmarks" in cache_res
    print(f"  [PASS] Cache benchmarks returned ({len(cache_res['benchmarks'])} capacity tiers)")

    print("5. Testing interactive dashboard HTML rendering...")
    dash_res = serve_dashboard()
    assert dash_res.status_code == 200
    assert "Adaptive AI E-commerce" in dash_res.body.decode()
    print("  [PASS] Interactive HTML dashboard rendered successfully.")

    print("\nALL BACKEND API TESTS PASSED SUCCESSFULLY!")


if __name__ == "__main__":
    test_backend_services()

