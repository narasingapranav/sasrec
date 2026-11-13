"""Publication-Grade Architecture Diagram Generator for Project Documentation.

Generates:
  - docs/system_architecture.png (High-Res 300 DPI for Word/PowerPoint prints)
  - docs/system_architecture.svg (Scalable vector graphic for web and thesis reports)
"""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ["MPLCONFIGDIR"] = str(ROOT / "data" / "processed")

import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, ArrowStyle


def draw_architecture_diagram():
    fig = plt.figure(figsize=(16, 11), dpi=300)
    ax = fig.add_subplot(111)
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 11)
    ax.axis("off")

    # Color Palette (Academic / Corporate Blue & Teal Palette)
    c_tier_bg = ["#F0F4F8", "#EBF3FB", "#F5F3FF", "#F0FDF4"]
    c_tier_border = ["#94A3B8", "#3B82F6", "#8B5CF6", "#10B981"]
    
    # Layer Titles & Boundaries
    layers = [
        {"y": 8.4, "h": 2.2, "title": "LAYER 1: RAW INGESTION & DATA PREPROCESSING", "bg": "#F8FAFC", "border": "#64748B"},
        {"y": 4.5, "h": 3.6, "title": "LAYER 2: DEEP LEARNING ADAPTIVE CONTEXT FUSION CORE", "bg": "#EFF6FF", "border": "#2563EB"},
        {"y": 2.1, "h": 2.1, "title": "LAYER 3: DOWNSTREAM OPERATIONAL INTELLIGENCE", "bg": "#FAF5FF", "border": "#7C3AED"},
        {"y": 0.2, "h": 1.6, "title": "LAYER 4: SERVING GATEWAY & USER INTERFACES", "bg": "#ECFDF5", "border": "#059669"}
    ]

    for layer in layers:
        rect = FancyBboxPatch(
            (0.4, layer["y"]), 15.2, layer["h"],
            boxstyle="round,pad=0.1,rounding_size=0.15",
            facecolor=layer["bg"], edgecolor=layer["border"],
            linewidth=1.8, linestyle="--", alpha=0.9, zorder=1
        )
        ax.add_patch(rect)
        ax.text(
            0.6, layer["y"] + layer["h"] - 0.25, layer["title"],
            fontsize=10.5, fontweight="bold", color=layer["border"],
            family="sans-serif", zorder=3
        )

    # Helper function for drawing modern component cards
    def draw_card(x, y, w, h, title, subtitle="", color="#FFFFFF", border="#CBD5E1", title_col="#0F172A"):
        card = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.08,rounding_size=0.12",
            facecolor=color, edgecolor=border, linewidth=1.5, zorder=3
        )
        ax.add_patch(card)
        if subtitle:
            ax.text(x + w/2, y + h*0.62, title, fontsize=9.5, fontweight="bold",
                    color=title_col, ha="center", va="center", zorder=4)
            ax.text(x + w/2, y + h*0.28, subtitle, fontsize=7.5, fontweight="normal",
                    color="#475569", ha="center", va="center", zorder=4)
        else:
            ax.text(x + w/2, y + h*0.5, title, fontsize=9.5, fontweight="bold",
                    color=title_col, ha="center", va="center", zorder=4)

    # Helper for drawing clean connecting arrows
    def draw_arrow(x1, y1, x2, y2, label="", color="#475569", rad=0.0):
        connectionstyle = f"arc3,rad={rad}"
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(
                arrowstyle="-|>", color=color, lw=1.8, mutation_scale=14,
                shrinkA=3, shrinkB=3, connectionstyle=connectionstyle
            ),
            zorder=5
        )
        if label:
            mx, my = (x1 + x2)/2, (y1 + y2)/2
            ax.text(mx, my + 0.12, label, fontsize=7.5, fontweight="bold",
                    color=color, ha="center", va="center",
                    bbox=dict(boxstyle="round,pad=0.15", facecolor="#FFFFFF", edgecolor="none", alpha=0.85),
                    zorder=6)

    # ==========================================
    # LAYER 1: DATA INGESTION & PREPROCESSING
    # ==========================================
    draw_card(0.8, 8.7, 3.2, 1.2, "RetailRocket Events Log", "2,756,101 Raw Records\n(View, Cart, Tx)", "#FFFFFF", "#94A3B8")
    draw_card(4.6, 8.7, 3.4, 1.2, "Chronological Sorter", "Group by Visitor ID\nSort by Timestamp ms", "#FFFFFF", "#94A3B8")
    draw_card(8.6, 8.7, 3.2, 1.2, "User History Filter", "Eligible Users (>=3 events)\n200,028 Users (742k pairs)", "#FFFFFF", "#94A3B8")
    draw_card(12.4, 8.7, 2.8, 1.2, "Processed Datasets", "sequences.jsonl\nitem_mapping.json (235k)", "#F1F5F9", "#64748B")

    draw_arrow(4.0, 9.3, 4.6, 9.3)
    draw_arrow(8.0, 9.3, 8.6, 9.3)
    draw_arrow(11.8, 9.3, 12.4, 9.3)

    # Flow down from Layer 1 to Layer 2
    draw_arrow(13.8, 8.7, 13.8, 7.8, rad=0.0)
    draw_arrow(13.8, 7.8, 8.0, 7.6, label="Prefix History & Context Metadata", color="#2563EB", rad=-0.08)

    # ==========================================
    # LAYER 2: DEEP LEARNING RECOMMENDATION CORE
    # ==========================================
    # Branch A: Sequential SASRec
    draw_card(0.8, 6.2, 4.8, 1.2, "Sequential Branch: SASRec", "Causal Multi-Head Self-Attention\n(2 Blocks, 2 Heads, d=64, Causal Mask)", "#DBEAFE", "#2563EB", "#1D4ED8")
    draw_card(6.0, 6.4, 1.8, 0.8, "h_s in R^64", "Sequential Vector", "#EFF6FF", "#3B82F6", "#1E40AF")

    # Branch B: ContextEncoder
    draw_card(0.8, 4.8, 4.8, 1.2, "Context Branch: ContextEncoder", "Embeddings: Hour(16d) + Day(8d)\n+ Weekend(4d) + EventType(8d) -> MLP", "#EDE9FE", "#7C3AED", "#6D28D9")
    draw_card(6.0, 5.0, 1.8, 0.8, "h_c in R^64", "Context Vector", "#F5F3FF", "#8B5CF6", "#5B21B6")

    # Adaptive Gating Box
    draw_card(8.3, 5.2, 3.2, 1.8, "Learnable Adaptive Gate", "g = sigma(W_g [h_s ; h_c] + b_g)\nh_f = g * h_s + (1 - g) * h_c\nConvex Feature Fusion", "#FEF3C7", "#D97706", "#B45309")

    # Catalogue Scoring & Ranking
    draw_card(12.0, 5.2, 3.2, 1.8, "Scoring & Top-K Ranking", "Inner Product: s = h_f @ M^T\nTop-10 Candidates\n(Full Catalog: 235,061 items)", "#FEE2E2", "#DC2626", "#991B1B")

    draw_arrow(5.6, 6.8, 6.0, 6.8)
    draw_arrow(5.6, 5.4, 6.0, 5.4)
    draw_arrow(7.8, 6.8, 8.3, 6.5)
    draw_arrow(7.8, 5.4, 8.3, 5.7)
    draw_arrow(11.5, 6.1, 12.0, 6.1, label="h_f in R^64", color="#D97706")

    # ==========================================
    # LAYER 3: DOWNSTREAM OPERATIONS
    # ==========================================
    draw_card(0.8, 2.3, 4.5, 1.4, "Daily Demand Forecaster", "forecast_demand.py\nWeighted Velocity: 0.1*V + 1*C + 3*T\n7-Day Rolling EMA (68,529 SKUs)", "#FFFFFF", "#7C3AED")
    draw_card(5.8, 2.3, 4.8, 1.4, "Inventory Intelligence Auditor", "inventory_manager.py\nSafety Stock = z * sigma * sqrt(L)\nReorder Point: ROP = mu * L + SS", "#FFFFFF", "#7C3AED")
    draw_card(11.1, 2.3, 4.1, 1.4, "Predictive Caching Simulator", "cache_simulator.py\nPreload Top 1,000 Hot Keys in Redis\n64.8% Hit Rate (+16.6% vs LRU)", "#FFFFFF", "#7C3AED")

    # Connect Layer 2 to Layer 3
    draw_arrow(13.6, 5.2, 13.6, 4.1)
    draw_arrow(13.6, 4.1, 3.0, 3.9, label="Product Relevance & Velocity Signals", color="#7C3AED", rad=0.06)
    draw_arrow(3.0, 3.9, 3.0, 3.7)
    draw_arrow(5.3, 3.0, 5.8, 3.0, label="Demand mu, sigma", color="#7C3AED")
    draw_arrow(3.0, 2.3, 3.0, 1.9, rad=0.0)
    draw_arrow(3.0, 1.9, 13.1, 1.9, label="Top Velocity Product IDs", color="#7C3AED")
    draw_arrow(13.1, 1.9, 13.1, 2.3)

    # ==========================================
    # LAYER 4: SERVING GATEWAY & UI
    # ==========================================
    draw_card(0.8, 0.4, 4.2, 1.0, "FastAPI Serving Gateway", "backend/app.py | Latency: 12.98 ms\nREST Endpoints (/recommend, /inventory)", "#FFFFFF", "#059669")
    draw_card(5.5, 0.4, 4.5, 1.0, "Shopper Experience UI", "Personalized Top-K Carousel\nRepeat vs Novel Discovery Badges", "#FFFFFF", "#059669")
    draw_card(10.5, 0.4, 4.7, 1.0, "Warehouse Admin Dashboard", "Critical Reorder Queue (ROP Alerts)\nReal-time Cache Hit Rate Telemetry", "#FFFFFF", "#059669")

    # Connections into Layer 4
    draw_arrow(2.9, 2.3, 2.9, 1.4, color="#059669")
    draw_arrow(8.2, 2.3, 8.2, 1.4, color="#059669")
    draw_arrow(5.0, 0.9, 5.5, 0.9, color="#059669")
    draw_arrow(10.0, 0.9, 10.5, 0.9, color="#059669")

    # Global Title Banner on Canvas
    ax.text(
        8.0, 10.75,
        "ADAPTIVE AI-DRIVEN E-COMMERCE SYSTEM ARCHITECTURE",
        fontsize=14, fontweight="bold", color="#0F172A",
        ha="center", va="center", family="sans-serif"
    )
    ax.text(
        8.0, 10.45,
        "End-to-End Multi-Tier Pipeline: Context-Aware Recommendation, Demand Forecasting, Inventory Management & Predictive Caching",
        fontsize=8.5, color="#64748B", ha="center", va="center", family="sans-serif"
    )

    out_png = ROOT / "docs" / "system_architecture.png"
    out_svg = ROOT / "docs" / "system_architecture.svg"
    plt.tight_layout()
    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.savefig(out_svg, format="svg", bbox_inches="tight")
    plt.close()

    print(f"High-resolution architecture diagram generated at:")
    print(f"  - PNG: {out_png}")
    print(f"  - SVG: {out_svg}")


if __name__ == "__main__":
    draw_architecture_diagram()

