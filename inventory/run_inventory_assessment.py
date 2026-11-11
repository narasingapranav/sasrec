"""Inventory Stockout Risk & Replenishment Intelligence Service.

Loads product demand statistics from item_demand_forecast.json,
simulates warehouse stock levels (with explicit SIMULATED label),
and computes Safety Stock (SS), Reorder Point (ROP), and Stockout Risks.
"""

import json
import random
import sys
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

FORECAST_FILE = ROOT / "data" / "processed" / "item_demand_forecast.json"
OUT_REPORT_FILE = ROOT / "results" / "inventory_assessment_report.json"

from inventory.inventory_manager import assess_stockout_risk, InventoryPolicy


def run_inventory_audit(lead_time_days: int = 7, service_level_z: float = 1.645, seed: int = 42) -> Dict:
    random.seed(seed)
    print(f"Loading demand forecasts from {FORECAST_FILE}...")

    with open(FORECAST_FILE, "r", encoding="utf-8") as f:
        data = json.load(f)

    forecasts = data["forecasts"]
    policy = InventoryPolicy(lead_time_days=lead_time_days, service_level_z=service_level_z, min_order_quantity=20)

    print(f"Auditing inventory policies across {len(forecasts):,} active products...")
    print(f"Policy: Lead Time={lead_time_days} days | Service Level Z={service_level_z} (95%)")

    high_risk_items = []
    medium_risk_items = []
    low_risk_items = []
    total_reorder_units_needed = 0

    all_audited = []

    for item_str, stat in forecasts.items():
        item_id = int(item_str)
        avg_d = stat["average_daily_demand"]
        std_d = stat["std_daily_demand"]

        # RetailRocket does not provide physical warehouse stock counts.
        # As per project guidelines, stock levels are generated with explicit SIMULATED annotation.
        # Normal operating stock is around 1 to 3 times the expected demand during lead time.
        simulated_stock = max(0, int(random.gauss(avg_d * lead_time_days * 1.2, std_d * 2.0)))

        assessment = assess_stockout_risk(
            current_stock=simulated_stock,
            avg_daily_demand=avg_d,
            std_daily_demand=std_d,
            policy=policy
        )

        item_report = {
            "item_id": item_id,
            "data_label": "SIMULATED_STOCK_LEVEL",
            "average_daily_demand": avg_d,
            "std_daily_demand": std_d,
            "forecasted_7d_demand": stat["forecasted_demand_7d"],
            **assessment
        }

        all_audited.append(item_report)

        if assessment["stockout_risk_level"] == "HIGH":
            high_risk_items.append(item_report)
            total_reorder_units_needed += assessment["suggested_replenishment_qty"]
        elif assessment["stockout_risk_level"] == "MEDIUM":
            medium_risk_items.append(item_report)
            total_reorder_units_needed += assessment["suggested_replenishment_qty"]
        else:
            low_risk_items.append(item_report)

    # Sort high-risk items by forecasted demand descending
    high_risk_items.sort(key=lambda x: x["forecasted_7d_demand"], reverse=True)
    medium_risk_items.sort(key=lambda x: x["forecasted_7d_demand"], reverse=True)

    print("\n========== INVENTORY RISK AUDIT SUMMARY ==========")
    print(f"Total Products Audited:    {len(all_audited):,}")
    print(f"High Stockout Risk Items:  {len(high_risk_items):,} (URGENT REORDER REQUIRED)")
    print(f"Medium Risk Items:         {len(medium_risk_items):,} (REORDER POINT REACHED)")
    print(f"Low Risk Items:            {len(low_risk_items):,} (HEALTHY BUFFER)")
    print(f"Total Units to Replenish:  {total_reorder_units_needed:,} units")
    print("==================================================")

    print("\nTop 5 Critical High-Risk Products Needing Urgent Replenishment:")
    for rank, item in enumerate(high_risk_items[:5], 1):
        print(f"  {rank}. Item {item['item_id']}: Current Stock={item['current_stock']} | Safety Stock={item['safety_stock']} | ROP={item['reorder_point']} | Suggested Order={item['suggested_replenishment_qty']} units")

    report_payload = {
        "audit_metadata": {
            "lead_time_days": lead_time_days,
            "service_level_z": service_level_z,
            "total_audited_products": len(all_audited),
            "stock_data_source": "SIMULATED (RetailRocket provides implicit interactions only)"
        },
        "summary": {
            "high_risk_count": len(high_risk_items),
            "medium_risk_count": len(medium_risk_items),
            "low_risk_count": len(low_risk_items),
            "total_units_to_replenish": total_reorder_units_needed
        },
        "critical_replenishment_queue": high_risk_items[:100],
        "medium_risk_queue": medium_risk_items[:100]
    }

    OUT_REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_REPORT_FILE, "w", encoding="utf-8") as f:
        json.dump(report_payload, f, indent=2)

    print(f"\nInventory risk assessment report saved to {OUT_REPORT_FILE}")
    return report_payload


if __name__ == "__main__":
    run_inventory_audit()
