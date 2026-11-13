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


# Interactive Web Dashboard
@app.get("/", response_class=HTMLResponse)
@app.get("/dashboard", response_class=HTMLResponse)
def serve_dashboard():
    html_content = """
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Adaptive Context RecSys & E-commerce Operations Suite</title>
        <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
        <style>
            body { background-color: #f4f6f9; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }
            .header-banner { background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%); color: white; padding: 25px 0; margin-bottom: 25px; box-shadow: 0 4px 6px rgba(0,0,0,0.1); }
            .card { border: none; border-radius: 10px; box-shadow: 0 2px 10px rgba(0,0,0,0.05); margin-bottom: 20px; }
            .card-header { background-color: white; border-bottom: 2px solid #eef2f5; font-weight: 600; font-size: 1.1rem; }
            .badge-repeat { background-color: #e3f2fd; color: #1565c0; font-weight: 600; padding: 6px 10px; border-radius: 6px; }
            .badge-novel { background-color: #e8f5e9; color: #2e7d32; font-weight: 600; padding: 6px 10px; border-radius: 6px; }
            .gate-meter { height: 18px; border-radius: 9px; overflow: hidden; display: flex; margin: 10px 0; }
            .gate-seq { background-color: #1976d2; }
            .gate-ctx { background-color: #ff9800; }
            .risk-high { background-color: #ffebee; color: #c62828; font-weight: bold; }
            .risk-medium { background-color: #fff8e1; color: #f57f17; font-weight: bold; }
            .risk-low { background-color: #e8f5e9; color: #2e7d32; font-weight: bold; }
        </style>
    </head>
    <body>
        <div class="header-banner">
            <div class="container">
                <h2 class="mb-1">Adaptive AI E-commerce Operations & Recommendation Suite</h2>
                <p class="mb-0 text-light opacity-75">Adaptive Context Fusion Sequential Recommendation, Demand Forecasting, Safety Stock (ROP) & Predictive Caching</p>
            </div>
        </div>

        <div class="container pb-5">
            <div class="row">
                <!-- Left Column: Live Recommendation Engine -->
                <div class="col-lg-6">
                    <div class="card">
                        <div class="card-header d-flex justify-content-between align-items-center">
                            <span>Interactive Next-Item Recommendation</span>
                            <span class="badge bg-primary">Model: AdaptiveContextSASRec</span>
                        </div>
                        <div class="card-body">
                            <div class="mb-3">
                                <label class="form-label fw-bold">Select Sample User Interaction Session:</label>
                                <select id="sampleUserSelect" class="form-select" onchange="loadSelectedUser()">
                                    <option value="">Loading users...</option>
                                </select>
                            </div>

                            <div class="mb-3">
                                <label class="form-label fw-bold">Recent Product IDs in Sequence (comma separated):</label>
                                <input type="text" id="seqInput" class="form-control" value="1042, 8593, 22104, 5501">
                            </div>

                            <div class="row mb-3">
                                <div class="col-4">
                                    <label class="form-label fw-semibold">Current Hour:</label>
                                    <input type="number" id="hourInput" class="form-control" value="15" min="0" max="23">
                                </div>
                                <div class="col-4">
                                    <label class="form-label fw-semibold">Day of Week:</label>
                                    <select id="weekdayInput" class="form-select">
                                        <option value="0">Monday</option>
                                        <option value="1">Tuesday</option>
                                        <option value="2" selected>Wednesday</option>
                                        <option value="3">Thursday</option>
                                        <option value="4">Friday</option>
                                        <option value="5">Saturday</option>
                                        <option value="6">Sunday</option>
                                    </select>
                                </div>
                                <div class="col-4">
                                    <label class="form-label fw-semibold">Last Action:</label>
                                    <select id="eventInput" class="form-select">
                                        <option value="view">View</option>
                                        <option value="addtocart" selected>AddToCart</option>
                                        <option value="transaction">Purchase</option>
                                    </select>
                                </div>
                            </div>

                            <button class="btn btn-primary w-100 fw-bold" onclick="runInference()">Generate Top-10 Recommendations</button>

                            <!-- Dynamic Gating Visualization -->
                            <div id="gateVisual" class="mt-4 p-3 border rounded bg-light" style="display:none;">
                                <div class="d-flex justify-content-between small fw-bold">
                                    <span class="text-primary">Sequential History (<span id="seqPct">50%</span>)</span>
                                    <span class="text-warning">Contextual Features (<span id="ctxPct">50%</span>)</span>
                                </div>
                                <div class="gate-meter">
                                    <div id="meterSeq" class="gate-seq" style="width: 50%;"></div>
                                    <div id="meterCtx" class="gate-ctx" style="width: 50%;"></div>
                                </div>
                                <small class="text-muted d-block text-center mt-1">Convex Adaptive Gate Weight: <i>h_f = g &odot; h_s + (1 - g) &odot; h_c</i> (Latency: <span id="latVal">0</span> ms)</small>
                            </div>

                            <div id="recsContainer" class="mt-3"></div>
                        </div>
                    </div>
                </div>

                <!-- Right Column: Operations (Inventory & Caching) -->
                <div class="col-lg-6">
                    <!-- Inventory Management Card -->
                    <div class="card">
                        <div class="card-header d-flex justify-content-between align-items-center">
                            <span>Warehouse Inventory Intelligence</span>
                            <span class="badge bg-danger">Service: ROP & Safety Stock</span>
                        </div>
                        <div class="card-body">
                            <div id="invSummary" class="row text-center mb-3">
                                <div class="col-4 p-2 border-end"><h5 id="highRiskCount" class="text-danger mb-0">...</h5><small class="text-muted">High Risk</small></div>
                                <div class="col-4 p-2 border-end"><h5 id="medRiskCount" class="text-warning mb-0">...</h5><small class="text-muted">Medium Risk</small></div>
                                <div class="col-4 p-2"><h5 id="unitsCount" class="text-primary mb-0">...</h5><small class="text-muted">Units to Order</small></div>
                            </div>
                            <h6 class="fw-bold mt-3">Critical Reorder Queue (Top Demand Products at Risk):</h6>
                            <div class="table-responsive" style="max-height: 250px; overflow-y: auto;">
                                <table class="table table-sm table-hover align-middle">
                                    <thead class="table-light">
                                        <tr>
                                            <th>Item ID</th>
                                            <th>Stock</th>
                                            <th>Safety Stock</th>
                                            <th>ROP</th>
                                            <th>Replenish</th>
                                        </tr>
                                    </thead>
                                    <tbody id="invTableBody">
                                        <tr><td colspan="5" class="text-center text-muted">Loading inventory audit...</td></tr>
                                    </tbody>
                                </table>
                            </div>
                        </div>
                    </div>

                    <!-- Predictive Caching Card -->
                    <div class="card">
                        <div class="card-header d-flex justify-content-between align-items-center">
                            <span>Redis Predictive Caching Simulator</span>
                            <span class="badge bg-success">Strategy: Demand Preload vs LRU</span>
                        </div>
                        <div class="card-body">
                            <div class="table-responsive">
                                <table class="table table-bordered text-center align-middle mb-0">
                                    <thead class="table-light">
                                        <tr>
                                            <th>Cache Capacity</th>
                                            <th>Standard LRU</th>
                                            <th>Predictive + LRU</th>
                                            <th>Hit Gain</th>
                                        </tr>
                                    </thead>
                                    <tbody id="cacheTableBody">
                                        <tr><td colspan="4" class="text-muted">Loading caching benchmarks...</td></tr>
                                    </tbody>
                                </table>
                            </div>
                        </div>
                    </div>
                </div>
            </div>
        </div>

        <script>
            let sampleUsers = [];

            window.onload = function() {
                loadSamples();
                loadInventory();
                loadCaching();
            };

            function loadSamples() {
                fetch('/api/sample-users')
                    .then(res => res.json())
                    .then(data => {
                        sampleUsers = data;
                        const sel = document.getElementById('sampleUserSelect');
                        sel.innerHTML = '<option value="">-- Choose User Profile --</option>';
                        data.forEach((u, idx) => {
                            const preview = u.preview_summary ? ` | ${u.preview_summary}` : '';
                            sel.innerHTML += `<option value="${idx}">User #${u.visitorid} (${u.sequence_length} items)${preview}</option>`;
                        });
                    });
            }

            function loadSelectedUser() {
                const idx = document.getElementById('sampleUserSelect').value;
                if (idx === "") return;
                const u = sampleUsers[idx];
                document.getElementById('seqInput').value = u.items.join(', ');
                runInference();
            }

            function runInference() {
                const rawSeq = document.getElementById('seqInput').value.split(',').map(s => parseInt(s.trim())).filter(n => !isNaN(n));
                const hour = parseInt(document.getElementById('hourInput').value) || 12;
                const weekday = parseInt(document.getElementById('weekdayInput').value) || 2;
                const event = document.getElementById('eventInput').value || 'view';

                const payload = {
                    item_ids: rawSeq,
                    hours: new Array(rawSeq.length).fill(hour),
                    weekdays: new Array(rawSeq.length).fill(weekday),
                    events: new Array(rawSeq.length).fill(event),
                    k: 10
                };

                fetch('/api/recommend', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify(payload)
                })
                .then(res => res.json())
                .then(data => {
                    // Update Gating visual
                    document.getElementById('gateVisual').style.display = 'block';
                    const seqP = Math.round(data.sequential_weight * 100);
                    const ctxP = 100 - seqP;
                    document.getElementById('seqPct').innerText = seqP + '%';
                    document.getElementById('ctxPct').innerText = ctxP + '%';
                    document.getElementById('meterSeq').style.width = seqP + '%';
                    document.getElementById('meterCtx').style.width = ctxP + '%';
                    document.getElementById('latVal').innerText = data.latency_ms;

                    // Render recommendations
                    let html = '<div class="list-group">';
                    data.recommendations.forEach(r => {
                        const badgeClass = r.recommendation_type.includes('Repeat') ? 'badge-repeat' : 'badge-novel';
                        const velText = r.demand_velocity_7d ? `<span class="badge bg-secondary ms-1">7d Vel: ${r.demand_velocity_7d}</span>` : '';
                        html += `
                            <div class="list-group-item d-flex justify-content-between align-items-center py-2">
                                <div>
                                    <span class="fs-5 me-2">${r.icon || '📦'}</span>
                                    <span class="fw-bold me-1">#${r.rank}</span>
                                    <span class="fw-bold text-dark">${r.name || ('Item ' + r.raw_item_id)}</span>
                                    <span class="badge bg-light text-dark border ms-2">${r.category || 'General'}</span>
                                    <span class="text-success fw-bold ms-2">$${r.price_usd ? r.price_usd.toFixed(2) : '--'}</span>
                                    <small class="text-muted ms-2">(ID: ${r.raw_item_id})</small>
                                    ${velText}
                                </div>
                                <div class="text-end">
                                    <span class="badge ${badgeClass} me-2">${r.recommendation_type}</span>
                                    <small class="text-muted fw-bold">Score: ${r.score}</small>
                                </div>
                            </div>
                        `;
                    });
                    html += '</div>';
                    document.getElementById('recsContainer').innerHTML = html;
                });
            }

            function loadInventory() {
                fetch('/api/inventory?limit=10')
                    .then(res => res.json())
                    .then(data => {
                        if (!data.summary) return;
                        document.getElementById('highRiskCount').innerText = data.summary.high_risk_count.toLocaleString();
                        document.getElementById('medRiskCount').innerText = data.summary.medium_risk_count.toLocaleString();
                        document.getElementById('unitsCount').innerText = data.summary.total_units_to_replenish.toLocaleString();

                        let rows = '';
                        data.critical_queue.forEach(item => {
                            const nameText = item.name ? `${item.icon || '📦'} <b>${item.name}</b> <small class="text-muted">(${item.item_id})</small>` : item.item_id;
                            rows += `
                                <tr>
                                    <td>${nameText}</td>
                                    <td class="text-danger fw-bold">${item.current_stock}</td>
                                    <td>${item.safety_stock}</td>
                                    <td>${item.reorder_point}</td>
                                    <td><span class="badge bg-danger">+${item.suggested_replenishment_qty}</span></td>
                                </tr>
                            `;
                        });
                        document.getElementById('invTableBody').innerHTML = rows;
                    });
            }

            function loadCaching() {
                fetch('/api/caching')
                    .then(res => res.json())
                    .then(data => {
                        if (!data.benchmarks) return;
                        let rows = '';
                        data.benchmarks.forEach(b => {
                            const lruPct = (b.lru.hit_ratio * 100).toFixed(2);
                            const predPct = (b.predictive.hit_ratio * 100).toFixed(2);
                            const gain = (b.absolute_hit_rate_gain * 100).toFixed(2);
                            rows += `
                                <tr>
                                    <td class="fw-bold">${b.capacity} keys</td>
                                    <td class="text-muted">${lruPct}%</td>
                                    <td class="text-success fw-bold">${predPct}%</td>
                                    <td><span class="badge bg-success">+${gain}%</span></td>
                                </tr>
                            `;
                        });
                        document.getElementById('cacheTableBody').innerHTML = rows;
                    });
            }
        </script>
    </body>
    </html>
    """
    return HTMLResponse(content=html_content)


if __name__ == "__main__":
    import uvicorn
    print("Starting Adaptive Recommendation & Operations Server on http://127.0.0.1:8000...")
    uvicorn.run(app, host="127.0.0.1", port=8000)
