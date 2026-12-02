"""CLI Demo Utility to show Product Recommendations with Real Product Names.

Allows the user or reviewer to test any sequence of item IDs and view real
names, categories, prices, icons, and adaptive gating weights.
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.app import startup_event, get_recommendations, RecommendRequest
from data.product_catalog import get_product_details


def main():
    parser = argparse.ArgumentParser(description="Inspect Real Product Names and Recommendations")
    parser.add_argument("--items", nargs="+", type=int, default=[57602, 13071, 142765, 5501],
                        help="List of raw item IDs in the user's browsing history")
    parser.add_argument("--k", type=int, default=5, help="Number of recommendations to return")
    parser.add_argument("--hour", type=int, default=20, help="Hour of interaction (0-23)")
    parser.add_argument("--weekday", type=int, default=5, help="Weekday of interaction (0-6)")
    parser.add_argument("--event", type=str, default="view", choices=["view", "addtocart", "transaction"])
    args = parser.parse_args()

    startup_event()

    print("\n" + "=" * 85)
    print(" 🛒 E-COMMERCE ADAPTIVE RECOMMENDATION ENGINE — PRODUCT CATALOG DEMO")
    print("=" * 85)

    print("\n📦 User's Recent Browsing History:")
    for idx, iid in enumerate(args.items, 1):
        p = get_product_details(iid)
        print(f"  [{idx}] {p['icon']} {p['name']:<42} | Category: {p['category']:<26} | Price: ${p['price_usd']:>7.2f}  (ID: {iid})")

    print(f"\n⏰ Contextual Signals: Hour = {args.hour}:00 | Day = Weekday #{args.weekday} | Event = '{args.event}'")

    req = RecommendRequest(
        item_ids=args.items,
        hours=[args.hour] * len(args.items),
        weekdays=[args.weekday] * len(args.items),
        events=[args.event] * len(args.items),
        k=args.k
    )

    data = get_recommendations(req)
    seq_w = round(data.sequential_weight * 100, 1)
    ctx_w = round(data.contextual_weight * 100, 1)

    print("\n⚖️  Adaptive Gating Balance:")
    print(f"  Sequential Behavioral Intent: {seq_w}% | Contextual Temporal Bias: {ctx_w}%")
    print(f"  Inference Latency: {data.latency_ms} ms")

    print(f"\n🎯 Top-{args.k} Next-Item Recommendations:")
    print("-" * 85)
    for r in data.recommendations:
        vel_str = f" | 7d Vel: {r.demand_velocity_7d}" if r.demand_velocity_7d else ""
        print(f"  #{r.rank:<2} {r.icon} {r.name:<40} | {r.category:<25} | ${r.price_usd:>7.2f} | Score: {r.score:>6.3f} [{r.recommendation_type}]{vel_str}")
    print("-" * 85 + "\n")


if __name__ == "__main__":
    main()
