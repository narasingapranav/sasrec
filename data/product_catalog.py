"""RetailRocket catalog. Demo names are display-only."""

import csv
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

if __package__:
    from .demo_names import demo_label
else:
    from demo_names import demo_label

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
MAPPING_FILE = ROOT / "data" / "processed" / "item_mapping.json"
CATEGORY_TREE_FILE = RAW_DIR / "category_tree.csv"
ITEM_PROPS_FILES = [
    RAW_DIR / "item_properties_part1.csv",
    RAW_DIR / "item_properties_part2.csv",
]
CATALOG_OUT = ROOT / "data" / "processed" / "product_catalog.json"

_CATALOG_CACHE: Optional[Dict[str, Dict]] = None
_SORTED_CATALOG_LIST: Optional[List[Dict]] = None


def _load_category_roots() -> Dict[int, int]:
    """Build category_id -> root_category_id mapping from category_tree.csv."""
    parent_of: Dict[int, Optional[int]] = {}
    with open(CATEGORY_TREE_FILE, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            cid = int(row["categoryid"])
            pid_str = row["parentid"].strip()
            parent_of[cid] = int(pid_str) if pid_str else None

    root_of: Dict[int, int] = {}
    for cid in parent_of:
        cur = cid
        seen = set()
        while parent_of.get(cur) is not None and cur not in seen:
            seen.add(cur)
            cur = parent_of[cur]  # type: ignore[assignment]
        root_of[cid] = cur
    return root_of


def _load_item_categories(valid_ids: set) -> Dict[int, int]:
    """Extract the latest RetailRocket categoryid for each mapped item_id."""
    latest_cat: Dict[int, Tuple[int, int]] = {}  # item_id -> (timestamp, categoryid)
    for prop_file in ITEM_PROPS_FILES:
        with open(prop_file, "r", encoding="utf-8") as f:
            reader = csv.reader(f)
            next(reader, None)  # skip header
            for row in reader:
                if len(row) < 4 or row[2] != "categoryid":
                    continue
                try:
                    iid = int(row[1])
                except ValueError:
                    continue
                if iid not in valid_ids:
                    continue
                try:
                    ts = int(row[0])
                    cid = int(row[3].strip().split()[0])
                except (ValueError, IndexError):
                    continue
                prev = latest_cat.get(iid)
                if prev is None or ts >= prev[0]:
                    latest_cat[iid] = (ts, cid)
    return {iid: cid for iid, (_, cid) in latest_cat.items()}


def _generate_entry(
    raw_item_id: int,
    internal_idx: Optional[int] = None,
    dataset_category_id: Optional[int] = None,
    dataset_root_category_id: Optional[int] = None,
    in_dataset: bool = True,
) -> Dict:
    name, department, icon = demo_label(raw_item_id, dataset_category_id, dataset_root_category_id)
    return {
        "raw_item_id": raw_item_id,
        "internal_idx": internal_idx,
        "dataset_category_id": dataset_category_id,
        "dataset_root_category_id": dataset_root_category_id,
        "in_dataset": in_dataset,
        "name": name,
        "demo_department": department,
        "category": (f"Category {dataset_category_id}"
                     if dataset_category_id is not None else "Category unknown"),
        "brand": None,
        "price_usd": None,
        "color": None,
        "icon": icon,
    }


def _add_activity(catalog):
    """Raw log counts for display only. These are never ranking features."""
    with (RAW_DIR / "events.csv").open(encoding="utf-8", newline="") as f:
        rows = csv.reader(f)
        next(rows)
        for _, _, event, item, _ in rows:
            if item in catalog:
                counts = catalog[item]["activity"]
                counts[event] += 1


def load_catalog_cache(force_reload: bool = False) -> Dict[str, Dict]:
    """Load pre-built product_catalog.json into memory for O(1) lookups."""
    global _CATALOG_CACHE, _SORTED_CATALOG_LIST
    if _CATALOG_CACHE is not None and not force_reload:
        return _CATALOG_CACHE

    if CATALOG_OUT.exists():
        with open(CATALOG_OUT, "r", encoding="utf-8") as f:
            data = json.load(f)
        # Reconstruct safe labels even when an older generated cache is installed.
        for key, row in data.items():
            row.update(_generate_entry(int(key), row.get("internal_idx"),
                                       row.get("dataset_category_id"),
                                       row.get("dataset_root_category_id")))
        _CATALOG_CACHE = data
        _SORTED_CATALOG_LIST = [data[k] for k in sorted(data.keys(), key=int)]
        return _CATALOG_CACHE

    _CATALOG_CACHE = {}
    _SORTED_CATALOG_LIST = []
    return _CATALOG_CACHE


def get_sorted_catalog_items() -> List[Dict]:
    """Return all catalog entries sorted by raw_item_id ascending."""
    load_catalog_cache()
    return _SORTED_CATALOG_LIST or []


def get_product_details(raw_item_id: int) -> Dict:
    """Look up product details for any raw_item_id.

    Uses the pre-built full-dataset catalog cache when available (covering all
    235,061 dataset items), and cleanly marks out-of-dataset IDs.
    """
    cache = load_catalog_cache()
    key = str(int(raw_item_id))
    if key in cache:
        return cache[key]
    return _generate_entry(int(raw_item_id), internal_idx=None, in_dataset=False)


def build_catalog_cache(limit: Optional[int] = None) -> Dict[str, Dict]:
    """Build and save complete product catalog metadata for all dataset items."""
    global _CATALOG_CACHE, _SORTED_CATALOG_LIST
    if not MAPPING_FILE.exists():
        print(f"Error: {MAPPING_FILE} not found.")
        return {}

    with open(MAPPING_FILE, "r", encoding="utf-8") as f:
        item_to_idx: Dict[str, int] = json.load(f)

    sorted_keys = sorted(item_to_idx.keys(), key=int)
    if limit is not None:
        sorted_keys = sorted_keys[:limit]

    valid_ids = {int(k) for k in sorted_keys}
    print(f"Loading category tree from {CATEGORY_TREE_FILE}...")
    cat_roots = _load_category_roots()
    print(f"Loaded {len(cat_roots):,} category tree nodes.")

    print("Scanning item_properties CSVs for real dataset category IDs...")
    item_cats = _load_item_categories(valid_ids)
    print(f"Matched real RetailRocket categoryid for {len(item_cats):,} / {len(valid_ids):,} dataset items.")

    catalog: Dict[str, Dict] = {}
    print(f"Building anonymized product catalog for {len(sorted_keys):,} items...")
    for item_str in sorted_keys:
        raw_id = int(item_str)
        internal_idx = item_to_idx[item_str]
        ds_cat = item_cats.get(raw_id)
        ds_root = cat_roots.get(ds_cat) if ds_cat is not None else None
        catalog[item_str] = _generate_entry(
            raw_item_id=raw_id,
            internal_idx=internal_idx,
            dataset_category_id=ds_cat,
            dataset_root_category_id=ds_root,
            in_dataset=True,
        )

        catalog[item_str]["activity"] = {"view": 0, "addtocart": 0, "transaction": 0}

    _add_activity(catalog)
    if limit is not None:
        return catalog
    CATALOG_OUT.parent.mkdir(parents=True, exist_ok=True)
    tmp = CATALOG_OUT.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(catalog, f, separators=(",", ":"))

    tmp.replace(CATALOG_OUT)
    _CATALOG_CACHE = catalog
    _SORTED_CATALOG_LIST = [catalog[k] for k in sorted_keys]
    print(f"Saved complete product catalog to {CATALOG_OUT} ({len(catalog):,} products).")
    return catalog


if __name__ == "__main__":
    build_catalog_cache(limit=None)
