"""Product Catalog Metadata Generator.

Maps all 235,061 RetailRocket dataset item IDs (from `item_mapping.json`)
to realistic e-commerce product names, brands, categories, prices, and icons
deterministically, aligned with the item's true RetailRocket `categoryid` and
root category from `item_properties_part1.csv`, `item_properties_part2.csv`,
and `category_tree.csv`.
"""

import csv
import json
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
MAPPING_FILE = ROOT / "data" / "processed" / "item_mapping.json"
CATEGORY_TREE_FILE = RAW_DIR / "category_tree.csv"
ITEM_PROPS_FILES = [
    RAW_DIR / "item_properties_part1.csv",
    RAW_DIR / "item_properties_part2.csv",
]
CATALOG_OUT = ROOT / "data" / "processed" / "product_catalog.json"

CATEGORIES = [
    {
        "category": "Smartphones & Mobile",
        "icon": "📱",
        "brands": {
            "Apple": ["iPhone 15 Pro Max 256GB", "iPhone 15 128GB", "iPhone 14 Plus", "iPhone 13 Mini"],
            "Samsung": ["Galaxy S24 Ultra 512GB", "Galaxy S24+ 256GB", "Galaxy Z Fold 5", "Galaxy A54 5G"],
            "Google": ["Pixel 8 Pro 128GB (Bay Blue)", "Pixel 8 128GB (Obsidian)", "Pixel 7a (Charcoal)"],
            "OnePlus": ["OnePlus 12 512GB (Emerald)", "OnePlus 12R 256GB", "OnePlus Open Foldable"],
        },
        "price_range": (399.0, 1299.0),
    },
    {
        "category": "Laptops & Computers",
        "icon": "💻",
        "brands": {
            "Apple": ["MacBook Air 13\" M2 (8GB/256GB)", "MacBook Pro 14\" M3 Pro (18GB/512GB)", "Mac Mini M2"],
            "Dell": ["XPS 15 OLED Touch (i7/16GB/1TB)", "XPS 13 Plus (i7/16GB)", "Inspiron 16 Laptop"],
            "Lenovo": ["ThinkPad X1 Carbon Gen 11", "Yoga 9i 2-in-1 4K", "Legion Pro 5i Gaming Laptop"],
            "ASUS": ["ROG Zephyrus G14 OLED Gaming", "Zenbook 14 OLED Ultra", "TUF Gaming A15"],
        },
        "price_range": (699.0, 1999.0),
    },
    {
        "category": "Audio & Headphones",
        "icon": "🎧",
        "brands": {
            "Sony": ["WH-1000XM5 Wireless ANC Headphones", "WF-1000XM5 True Wireless Earbuds", "LinkBuds S"],
            "Bose": ["QuietComfort 45 Noise-Cancelling", "QuietComfort Ultra Earbuds", "SoundLink Flex Bluetooth Speaker"],
            "Apple": ["AirPods Pro (2nd Gen, USB-C)", "AirPods Max Over-Ear (Space Gray)", "AirPods (3rd Gen)"],
            "Sennheiser": ["Momentum 4 Wireless Over-Ear", "HD 560S Audiophile Reference", "CX Plus True Wireless"],
        },
        "price_range": (99.0, 479.0),
    },
    {
        "category": "Smartwatches & Wearables",
        "icon": "⌚",
        "brands": {
            "Apple": ["Apple Watch Series 9 GPS 45mm", "Apple Watch Ultra 2 (Titanium)", "Apple Watch SE (2nd Gen)"],
            "Samsung": ["Galaxy Watch 6 Classic 47mm", "Galaxy Watch 6 Bluetooth 40mm", "Galaxy Watch 5 Pro"],
            "Garmin": ["Forerunner 265 Running Smartwatch", "Fenix 7 Pro Solar Multisport", "Venu 3 GPS Smartwatch"],
        },
        "price_range": (149.0, 799.0),
    },
    {
        "category": "Gaming & Peripherals",
        "icon": "🎮",
        "brands": {
            "Sony PlayStation": ["DualSense Wireless Controller (Midnight Black)", "PlayStation VR2 Headset", "Pulse 3D Wireless Headset"],
            "Microsoft Xbox": ["Xbox Wireless Controller (Robot White)", "Xbox Elite Wireless Controller Series 2"],
            "Logitech G": ["G PRO X SUPERLIGHT 2 Gaming Mouse", "G915 TKL Wireless Mechanical Keyboard", "G502 HERO High Performance"],
            "Razer": ["DeathAdder V3 Pro Wireless Gaming Mouse", "BlackWidow V4 Pro Mechanical Keyboard", "Kraken V3 HyperSense Headset"],
        },
        "price_range": (49.0, 549.0),
    },
    {
        "category": "Footwear & Running Shoes",
        "icon": "👟",
        "brands": {
            "Nike": ["Air Zoom Pegasus 40 Running Shoes", "Air Force 1 '07 Classic Low", "Invincible 3 Cushioned Running", "Dunk Low Retro"],
            "Adidas": ["Ultraboost Light Performance Running", "Samba Classic Indoor", "Adizero Boston 12", "Gazelle Shoes"],
            "New Balance": ["Fresh Foam X 1080v13", "990v6 Made in USA", "574 Core Classic Sneakers"],
            "Asics": ["Gel-Kayano 30 Stability Running", "Novablast 4 Performance", "Gel-Nimbus 26 Max Cushion"],
        },
        "price_range": (75.0, 210.0),
    },
    {
        "category": "Apparel & Activewear",
        "icon": "👕",
        "brands": {
            "Nike": ["Sportswear Club Fleece Hoodie", "Dri-FIT Moisture-Wicking Training Tee", "Therma-FIT Winter Joggers"],
            "Under Armour": ["Tech 2.0 Short-Sleeve Athletic Tee", "HeatGear Armour Compression Leggings", "Storm Armour Fleece"],
            "Lululemon": ["Metal Vent Tech Long-Sleeve Shirt", "Pace Breaker 7\" Linerless Athletic Shorts", "Surge Warm Half-Zip"],
            "The North Face": ["Thermoball Eco Insulated Jacket", "Half Dome Pullover Hoodie", "Resolve 2 Waterproof Jacket"],
        },
        "price_range": (35.0, 199.0),
    },
    {
        "category": "Home & Kitchen Tech",
        "icon": "☕",
        "brands": {
            "Dyson": ["V15 Detect Cordless Vacuum", "Supersonic Hair Dryer", "Purifier Hot+Cool Air Purifying Fan"],
            "Breville": ["Barista Express Espresso Machine", "Smart Oven Air Fryer Pro", "Juice Fountain Plus"],
            "Nespresso": ["VertuoPlus Coffee and Espresso Maker", "Essenza Mini Compact Espresso", "Aeroccino4 Milk Frother"],
            "Philips": ["Airfryer XXL with Rapid Air", "Sonicare DiamondClean 9000 Toothbrush", "Hue White & Color Smart Bulb Kit"],
        },
        "price_range": (69.0, 749.0),
    },
    {
        "category": "Mobile Accessories & Charging",
        "icon": "⚡",
        "brands": {
            "Anker": ["737 Power Bank (PowerCore 24K 140W)", "Nano II 65W GaN Fast Wall Charger", "MagGo Magnetic Wireless Power Bank"],
            "Belkin": ["BoostCharge Pro 3-in-1 MagSafe Charger Stand", "USB-C to Lightning Braided Cable (2m)", "SoundForm Mini Earbuds"],
            "Apple": ["20W USB-C Power Adapter", "MagSafe Charger (1m)", "Smart Battery Case"],
        },
        "price_range": (19.0, 149.0),
    },
]

_COLORS = ["Black", "Space Gray", "Silver", "Midnight Blue", "Forest Green", "Titanium", "White", "Graphite"]

# In-memory cache populated on first load from product_catalog.json
_CATALOG_CACHE: Optional[Dict[str, Dict]] = None
_SORTED_CATALOG_LIST: Optional[List[Dict]] = None


def _load_category_roots() -> Dict[int, int]:
    """Build category_id -> root_category_id mapping from category_tree.csv."""
    if not CATEGORY_TREE_FILE.exists():
        return {}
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
        if not prop_file.exists():
            continue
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
    """Deterministically generate a product entry.

    When `dataset_root_category_id` (or `dataset_category_id`) is known, items
    in the same RetailRocket category map into the same e-commerce category.
    """
    rng = random.Random(int(raw_item_id))

    if dataset_root_category_id is not None:
        cat_idx = random.Random(int(dataset_root_category_id)).randint(0, len(CATEGORIES) - 1)
    elif dataset_category_id is not None:
        cat_idx = random.Random(int(dataset_category_id)).randint(0, len(CATEGORIES) - 1)
    else:
        cat_idx = rng.randint(0, len(CATEGORIES) - 1)

    cat_info = CATEGORIES[cat_idx]
    brand = rng.choice(list(cat_info["brands"].keys()))
    model_name = rng.choice(cat_info["brands"][brand])
    p_min, p_max = cat_info["price_range"]
    price = round(rng.uniform(p_min, p_max), 2)
    color = rng.choice(_COLORS)

    return {
        "raw_item_id": int(raw_item_id),
        "internal_idx": int(internal_idx) if internal_idx is not None else None,
        "dataset_category_id": int(dataset_category_id) if dataset_category_id is not None else None,
        "dataset_root_category_id": int(dataset_root_category_id) if dataset_root_category_id is not None else None,
        "in_dataset": in_dataset,
        "name": f"{brand} {model_name}",
        "brand": brand,
        "category": cat_info["category"],
        "icon": cat_info["icon"],
        "price_usd": price,
        "color": color,
    }


def load_catalog_cache(force_reload: bool = False) -> Dict[str, Dict]:
    """Load pre-built product_catalog.json into memory for O(1) lookups."""
    global _CATALOG_CACHE, _SORTED_CATALOG_LIST
    if _CATALOG_CACHE is not None and not force_reload:
        return _CATALOG_CACHE

    if CATALOG_OUT.exists():
        with open(CATALOG_OUT, "r", encoding="utf-8") as f:
            data = json.load(f)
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
    print(f"Building deterministic product catalog for {len(sorted_keys):,} items...")
    for item_str in sorted_keys:
        raw_id = int(item_str)
        internal_idx = item_to_idx[item_str]
        ds_cat = item_cats.get(raw_id)
        ds_root = cat_roots.get(ds_cat, ds_cat) if ds_cat is not None else None
        catalog[item_str] = _generate_entry(
            raw_item_id=raw_id,
            internal_idx=internal_idx,
            dataset_category_id=ds_cat,
            dataset_root_category_id=ds_root,
            in_dataset=True,
        )

    CATALOG_OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(CATALOG_OUT, "w", encoding="utf-8") as f:
        json.dump(catalog, f, separators=(",", ":"))

    _CATALOG_CACHE = catalog
    _SORTED_CATALOG_LIST = [catalog[k] for k in sorted_keys]
    print(f"Saved complete product catalog to {CATALOG_OUT} ({len(catalog):,} products).")
    return catalog


if __name__ == "__main__":
    build_catalog_cache(limit=None)
    print("\nSample Dataset Product Mappings:")
    for sid in [57602, 13071, 142765, 5501, 4616]:
        p = get_product_details(sid)
        print(
            f"  ID {sid:<7} (Idx #{p['internal_idx']:<6} | CatID {str(p['dataset_category_id']):<5}) "
            f"-> {p['icon']} {p['name']} [{p['category']}] ${p['price_usd']}"
        )
