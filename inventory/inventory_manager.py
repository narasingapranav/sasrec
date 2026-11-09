import math
from dataclasses import dataclass
from typing import List, Dict, Optional


@dataclass
class InventoryPolicy:
    lead_time_days: int = 3
    service_level_z: float = 1.65  # 95% service level
    min_order_quantity: int = 10


def calculate_safety_stock(std_daily_demand: float, lead_time_days: int, z_score: float = 1.65) -> int:
    """Safety Stock = Z * sqrt(Lead Time) * StdDev(Daily Demand)."""
    ss = z_score * math.sqrt(lead_time_days) * std_daily_demand
    return max(1, math.ceil(ss))


def calculate_reorder_point(avg_daily_demand: float, lead_time_days: int, safety_stock: int) -> int:
    """Reorder Point (ROP) = (Avg Daily Demand * Lead Time) + Safety Stock."""
    rop = (avg_daily_demand * lead_time_days) + safety_stock
    return math.ceil(rop)


def assess_stockout_risk(
    current_stock: int,
    avg_daily_demand: float,
    std_daily_demand: float,
    policy: Optional[InventoryPolicy] = None
) -> Dict:
    """Assess stockout risk, compute safety stock, reorder point, and replenishment recommendations."""
    if policy is None:
        policy = InventoryPolicy()

    safety_stock = calculate_safety_stock(std_daily_demand, policy.lead_time_days, policy.service_level_z)
    rop = calculate_reorder_point(avg_daily_demand, policy.lead_time_days, safety_stock)

    days_of_supply = current_stock / avg_daily_demand if avg_daily_demand > 0 else float("inf")
    needs_reorder = current_stock <= rop
    is_stockout_risk = current_stock < safety_stock

    if needs_reorder:
        # Target stock = ROP + Safety Stock buffer (or batch order)
        suggested_qty = max(policy.min_order_quantity, math.ceil(rop + safety_stock - current_stock))
    else:
        suggested_qty = 0

    risk_level = "HIGH" if current_stock == 0 or current_stock < safety_stock else ("MEDIUM" if needs_reorder else "LOW")

    return {
        "current_stock": current_stock,
        "days_of_supply": round(days_of_supply, 2) if days_of_supply != float("inf") else 999.0,
        "safety_stock": safety_stock,
        "reorder_point": rop,
        "needs_reorder": needs_reorder,
        "stockout_risk_level": risk_level,
        "suggested_replenishment_qty": suggested_qty,
    }
