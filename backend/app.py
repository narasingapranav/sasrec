"""FastAPI Serving Gateway & Interactive Dashboard for Adaptive Recommendation.

Provides RESTful endpoints for:
  - Live Next-Item Sequential Recommendation with Gating Insights
  - Inventory Intelligence & Stockout Risk Alerts
  - Product-Level Demand Forecasts
  - Predictive vs LRU Cache Simulation
  - Interactive Web Dashboard for Live Demonstrations
"""

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import torch
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from recommendation.adaptive_fusion import AdaptiveContextSASRec
from recommendation.evaluate_adaptive import prepare_sequences
from inventory.inventory_manager import assess_stockout_risk, InventoryPolicy
from caching.cache_simulator import PredictiveCacheSimulator
from data.product_catalog import get_product_details

# Paths
CHECKPOINT_PATH = ROOT / "models" / "adaptive_sasrec_adaptive.pt"
MAPPING_FILE = ROOT / "data" / "processed" / "item_mapping.json"
FORECAST_FILE = ROOT / "data" / "processed" / "item_demand_forecast.json"
INVENTORY_REPORT_FILE = ROOT / "results" / "inventory_assessment_report.json"
CACHE_REPORT_FILE = ROOT / "results" / "cache_benchmark_results.json"
SEQUENCE_FILE = ROOT / "data" / "processed" / "sequences.jsonl"

app = FastAPI(
    title="Adaptive Context Recommendation & E-commerce Operations API",
    description="Adaptive Context Fusion SASRec with Demand Forecasting, Inventory ROP, and Predictive Caching.",
    version="2.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global in-memory application state
state = {
    "model": None,
    "item_to_idx": {},
    "idx_to_item": {},
    "num_items": 0,
    "forecasts": {},
    "inventory_report": {},
    "cache_report": {},
    "sample_users": []
}


@app.on_event("startup")
def startup_event():
    if state["model"] is not None:
        return
    print("Initializing Adaptive E-commerce Intelligence Services...")
    device = torch.device("cpu")
    torch.set_num_threads(8)

    # 1. Load Item Mappings
    if MAPPING_FILE.exists():
        with open(MAPPING_FILE, "r", encoding="utf-8") as f:
            item_to_idx = json.load(f)
            state["item_to_idx"] = item_to_idx
            state["idx_to_item"] = {v: int(k) for k, v in item_to_idx.items()}
            state["num_items"] = len(item_to_idx)
            print(f"Loaded item mapping: {state['num_items']:,} products.")

    # 2. Load Recommendation Model
    if CHECKPOINT_PATH.exists() and state["num_items"] > 0:
        ckpt = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=False)
        fusion_mode = ckpt.get("variant", ckpt.get("fusion_mode", "adaptive"))
        model = AdaptiveContextSASRec(
            num_items=state["num_items"],
            max_seq_len=50,
            embedding_dim=64,
            variant=fusion_mode
        ).to(device)

        if "model_state_dict" in ckpt:
            model.load_state_dict(ckpt["model_state_dict"], strict=False)
        else:
            model.load_state_dict(ckpt, strict=False)
        model.eval()
        state["model"] = model
        print(f"Loaded recommendation checkpoint from {CHECKPOINT_PATH} (variant: {fusion_mode})")

    # 3. Load Demand Forecasts
    if FORECAST_FILE.exists():
        with open(FORECAST_FILE, "r", encoding="utf-8") as f:
            state["forecasts"] = json.load(f)
            print("Loaded demand forecasts.")

    # 4. Load Inventory Report
    if INVENTORY_REPORT_FILE.exists():
        with open(INVENTORY_REPORT_FILE, "r", encoding="utf-8") as f:
            state["inventory_report"] = json.load(f)
            print("Loaded inventory audit report.")

    # 5. Load Cache Report
    if CACHE_REPORT_FILE.exists():
        with open(CACHE_REPORT_FILE, "r", encoding="utf-8") as f:
            state["cache_report"] = json.load(f)
            print("Loaded caching benchmark report.")

    # 6. Load Sample Users for Demo
    if SEQUENCE_FILE.exists():
        samples = []
        with open(SEQUENCE_FILE, "r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                rec = json.loads(line)
                if len(rec.get("train_items", [])) >= 4:
                    samples.append(rec)
                if len(samples) >= 20:
                    break
        state["sample_users"] = samples
        print(f"Loaded {len(samples)} sample user sessions for live demo.")


# Request & Response Models
class RecommendRequest(BaseModel):
    user_id: Optional[int] = Field(None, description="Visitor / User ID")
    item_ids: List[int] = Field(..., description="Chronological sequence of interacted product IDs")
    hours: Optional[List[int]] = Field(None, description="Hour of interaction (0-23)")
    weekdays: Optional[List[int]] = Field(None, description="Day of week (0-6)")
    events: Optional[List[str]] = Field(None, description="Event types ('view', 'addtocart', 'transaction')")
    k: int = Field(10, ge=1, le=50, description="Top-K recommendations to return")


class RecommendItem(BaseModel):
    rank: int
    raw_item_id: int
    internal_idx: int
    name: str
    category: str
    brand: str
    icon: str
    price_usd: float
    score: float
    recommendation_type: str  # 'Repeat Interactivity' or 'Novel Discovery'
    demand_velocity_7d: Optional[float] = None
    stockout_risk: Optional[str] = None


class RecommendResponse(BaseModel):
    user_id: Optional[int]
    k: int
    gating_vector_mean: float
    sequential_weight: float
    contextual_weight: float
    recommendations: List[RecommendItem]
    latency_ms: float


@app.get("/api/health")
def health_check():
    return {
        "status": "healthy",
        "service": "Adaptive Context Recommendation & E-commerce System",
        "model_loaded": state["model"] is not None,
        "variant": getattr(state["model"], "variant", None) if state["model"] else None,
        "total_catalog_items": state["num_items"],
        "device": "cpu"
    }


@app.get("/api/sample-users")
def get_sample_users():
    results = []
    for u in state["sample_users"]:
        raw_items = u["train_items"][-5:]
        item_objs = [get_product_details(i) for i in raw_items]
        summary_name = " ➔ ".join([f"{p['icon']} {p['brand']} {p['name'].split()[-1]}" for p in item_objs[-3:]])
        results.append({
            "visitorid": u["visitorid"],
            "sequence_length": len(u["train_items"]),
            "items": raw_items,
            "item_details": item_objs,
            "preview_summary": summary_name,
            "target_validation": u.get("validation_item"),
            "target_test": u.get("test_item")
        })
    return results


@app.post("/api/recommend", response_model=RecommendResponse)
def get_recommendations(req: RecommendRequest):
    if state["model"] is None:
        raise HTTPException(status_code=503, detail="Recommendation model not loaded.")

    t0 = time.time()
    model = state["model"]

    # Convert raw items to 1-indexed internal IDs if needed
    internal_items = []
    for raw_id in req.item_ids:
        idx = state["item_to_idx"].get(str(raw_id), raw_id if 1 <= raw_id <= state["num_items"] else 1)
        internal_items.append(idx)

    L = len(internal_items)
    hours = req.hours if req.hours and len(req.hours) == L else [12] * L
    weekdays = req.weekdays if req.weekdays and len(req.weekdays) == L else [2] * L
    events = req.events if req.events and len(req.events) == L else ["view"] * L

    # Prepare padded tensors
    s_i, s_h, s_w, s_wk, s_e = prepare_sequences(
        internal_items[-50:], hours[-50:], weekdays[-50:], events[-50:]
    )

    t_i = torch.tensor([s_i], dtype=torch.long)
    t_h = torch.tensor([s_h], dtype=torch.long)
    t_w = torch.tensor([s_w], dtype=torch.long)
    t_wk = torch.tensor([s_wk], dtype=torch.long)
    t_e = torch.tensor([s_e], dtype=torch.long)

    with torch.no_grad():
        user_repr, aux = model(t_i, t_h, t_w, t_wk, t_e)
        scores = model.calculate_scores(user_repr)

        top_scores, top_indices = torch.topk(scores[0], k=req.k, dim=-1)
        top_items_1indexed = (top_indices + 1).tolist()
        top_scores_list = top_scores.tolist()

    history_set = set(internal_items)
    g = aux.get("gate")
    gate_mean = float(g.mean().item()) if g is not None else 0.5
    seq_weight = round(gate_mean, 4)
    ctx_weight = round(1.0 - gate_mean, 4)

    forecast_dict = state["forecasts"].get("forecasts", {})

    recs = []
    for rank, (idx, score) in enumerate(zip(top_items_1indexed, top_scores_list), 1):
        raw_id = state["idx_to_item"].get(idx, idx)
        is_repeat = idx in history_set
        rec_type = "Repeat Interactivity" if is_repeat else "Novel Discovery"

        # Check demand velocity & stockout
        p_fc = forecast_dict.get(str(raw_id), {})
        velocity = p_fc.get("forecasted_demand_7d", None)
        prod = get_product_details(raw_id)

        recs.append(RecommendItem(
            rank=rank,
            raw_item_id=raw_id,
            internal_idx=idx,
            name=prod["name"],
            category=prod["category"],
            brand=prod["brand"],
            icon=prod["icon"],
            price_usd=prod["price_usd"],
            score=round(score, 4),
            recommendation_type=rec_type,
            demand_velocity_7d=velocity,
            stockout_risk=None
        ))

    latency_ms = round((time.time() - t0) * 1000.0, 2)

    return RecommendResponse(
        user_id=req.user_id,
        k=req.k,
        gating_vector_mean=seq_weight,
        sequential_weight=seq_weight,
        contextual_weight=ctx_weight,
        recommendations=recs,
        latency_ms=latency_ms
    )


@app.get("/api/inventory")
def get_inventory_alerts(limit: int = 50):
    report = state.get("inventory_report", {})
    if not report:
        return {"status": "no_report_available"}
    crit = []
    for item in report.get("critical_replenishment_queue", [])[:limit]:
        p = get_product_details(item["item_id"])
        item_copy = dict(item)
        item_copy["name"] = p["name"]
        item_copy["icon"] = p["icon"]
        item_copy["category"] = p["category"]
        crit.append(item_copy)
    return {
        "summary": report.get("summary", {}),
        "critical_queue": crit,
        "medium_queue": report.get("medium_risk_queue", [])[:limit]
    }


@app.get("/api/demand")
def get_demand_forecasts(limit: int = 50):
    fc = state.get("forecasts", {})
    if not fc:
        return {"status": "no_forecasts_available"}
    top_items = fc.get("top_demand_items", [])[:limit]
    forecast_map = fc.get("forecasts", {})
    return {
        "metadata": fc.get("metadata", {}),
        "top_items": [forecast_map.get(str(i)) for i in top_items if str(i) in forecast_map]
    }


@app.get("/api/caching")
def get_cache_stats():
    return state.get("cache_report", {"status": "no_cache_report_available"})


# Product Catalog Lookup
@app.get("/api/catalog")
def search_catalog(
    q: str = Query("", description="Search by item ID or product name"),
    page: int = Query(1, ge=1, description="Page number"),
    per_page: int = Query(25, ge=1, le=100, description="Results per page"),
):
    """Search or browse the product catalog.  Accepts a numeric ID for exact
    lookup, or a text query for name/category/brand substring search."""
    results = []
    item_to_idx = state.get("item_to_idx", {})

    if q.strip().isdigit():
        # Exact ID lookup — get_product_details works for any integer
        raw_id = int(q.strip())
        details = get_product_details(raw_id)
        details["in_dataset"] = str(raw_id) in item_to_idx
        results.append(details)
        return {"query": q, "page": 1, "per_page": per_page,
                "total": 1, "results": results}

    # Text search (or empty = browse all)
    query_lower = q.strip().lower()
    all_ids = sorted(item_to_idx.keys(), key=lambda k: int(k))
    matched_ids = []

    if query_lower == "":
        matched_ids = all_ids
    else:
        for item_str in all_ids:
            p = get_product_details(int(item_str))
            if (query_lower in p["name"].lower()
                    or query_lower in p["category"].lower()
                    or query_lower in p["brand"].lower()):
                matched_ids.append(item_str)

    total = len(matched_ids)
    start = (page - 1) * per_page
    page_ids = matched_ids[start : start + per_page]
    results = [get_product_details(int(iid)) for iid in page_ids]

    return {"query": q, "page": page, "per_page": per_page,
            "total": total, "results": results}


# Interactive Web Dashboard
DASHBOARD_HTML_FILE = Path(__file__).resolve().parent / "dashboard.html"

@app.get("/", response_class=HTMLResponse)
@app.get("/dashboard", response_class=HTMLResponse)
def serve_dashboard():
    html_content = DASHBOARD_HTML_FILE.read_text(encoding="utf-8")
    return HTMLResponse(content=html_content)


if __name__ == "__main__":
    import uvicorn
    print("Starting Adaptive Recommendation & Operations Server on http://127.0.0.1:8000...")
    uvicorn.run(app, host="127.0.0.1", port=8000)
