"""Separate operations routes for the shopping application."""
import json
import os
import secrets
from functools import lru_cache

from fastapi import APIRouter, Depends, Header, HTTPException, Query
from pydantic import BaseModel, Field
from redis import RedisError

from caching.redis_products import fetch, preload, TTL
from data.product_catalog import load_catalog_cache
from forecasting.operations import SNAPSHOT
from inventory.inventory_manager import assess_stockout_risk, InventoryPolicy
from inventory.ledger import stock

router = APIRouter(prefix="/api/operations", tags=["Operations"])


def staff(x_operations_key: str = Header(default="")):
    secret = os.getenv("OPERATIONS_KEY")
    if not secret or not secrets.compare_digest(secret.encode(), x_operations_key.encode()):
        raise HTTPException(403, "Staff key required")


@lru_cache(maxsize=1)
def read_snapshot(modified):
    return json.loads(SNAPSHOT.read_text())


def snapshot():
    if not SNAPSHOT.exists():
        raise HTTPException(503, "Run python -m forecasting.operations first")
    return read_snapshot(SNAPSHOT.stat().st_mtime_ns)


def check_item(item):
    if str(item) not in load_catalog_cache():
        raise HTTPException(404, "Unknown raw product ID")


@router.get("/forecast")
def forecast(limit: int = Query(10, ge=1, le=100)):
    report = snapshot()
    items = report["items"]
    top = sorted(items, key=lambda k: (-items[k].get("views", 0), int(k)))[:limit]
    return {**{k: v for k, v in report.items() if k != "items"},
            "methods": {"transactions": "previous week", "views": "30-day mean x 7"},
            "top_by_views": [{"item": int(k), **items[k]} for k in top]}


@router.get("/products/{item}")
def product(item: int):
    try:
        details, cache = fetch(item, load_catalog_cache)
    except KeyError:
        raise HTTPException(404, "Unknown raw product ID")
    return {"product": details, "cache": cache, "stock": stock(item)}


@router.get("/inventory/{item}", dependencies=[Depends(staff)])
def inventory(item: int):
    check_item(item)
    report = snapshot()
    row = report["items"].get(str(item), {})
    balance = stock(item)
    assessment = None
    if balance is not None and row.get("transactions", 0) > 0:
        assessment = assess_stockout_risk(balance, row["transactions"] / 7, row["daily_std"],
                                          InventoryPolicy(7, 1.645, 20))
    return {"item": item, "stock": balance, "through_ist": report["through_ist"],
            "forecast_transactions_7d": row.get("transactions"),
            "forecast_views_7d": row.get("views"), "assessment": assessment}


class Movement(BaseModel):
    reference: str = Field(min_length=1, max_length=100, pattern=r"\S")
    delta: int = Field(strict=True, ge=-1000000, le=1000000)


@router.post("/inventory/{item}", dependencies=[Depends(staff)])
def move(item: int, change: Movement):
    check_item(item)
    if not change.delta:
        raise HTTPException(422, "Quantity must be nonzero")
    try:
        return {"item": item, "stock": stock(item, (change.reference, change.delta))}
    except ValueError as exc:
        raise HTTPException(409, str(exc))


@router.post("/preload", dependencies=[Depends(staff)])
def warm(limit: int = Query(1000, ge=1, le=2000)):
    try:
        return {"preloaded": preload(snapshot()["items"], load_catalog_cache(), limit),
                "ttl_seconds": TTL}
    except RedisError:
        raise HTTPException(503, "Redis unavailable")
