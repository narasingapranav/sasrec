"""Product Catalog Metadata Generator.

Maps anonymized RetailRocket integer item IDs to realistic e-commerce product
names, brands, categories, prices, and icons using a deterministic seed.
This bridges raw academic dataset IDs to a realistic, production e-commerce catalog.
"""

import hashlib
import json
import random
from pathlib import Path
from typing import Dict, Optional

ROOT = Path(__file__).resolve().parents[1]
MAPPING_FILE = ROOT / "data" / "processed" / "item_mapping.json"
CATALOG_OUT = ROOT / "data" / "processed" / "product_catalog.json"

CATEGORIES = [
    {
        "category": "Smartphones & Mobile",
        "icon": "📱",
        "brands": {
            "Apple": ["iPhone 15 Pro Max 256GB", "iPhone 15 128GB", "iPhone 14 Plus", "iPhone 13 Mini"],
            "Samsung": ["Galaxy S24 Ultra 512GB", "Galaxy S24+ 256GB", "Galaxy Z Fold 5", "Galaxy A54 5G"],
            "Google": ["Pixel 8 Pro 128GB (Bay Blue)", "Pixel 8 128GB (Obsidian)", "Pixel 7a (Charcoal)"],
            "OnePlus": ["OnePlus 12 512GB (Emerald)", "OnePlus 12R 256GB", "OnePlus Open Foldable"]
        },
        "price_range": (399.0, 1299.0)
    },
    {
        "category": "Laptops & Computers",
        "icon": "💻",
        "brands": {
            "Apple": ["MacBook Air 13\" M2 (8GB/256GB)", "MacBook Pro 14\" M3 Pro (18GB/512GB)", "Mac Mini M2"],
            "Dell": ["XPS 15 OLED Touch (i7/16GB/1TB)", "XPS 13 Plus (i7/16GB)", "Inspiron 16 Laptop"],
            "Lenovo": ["ThinkPad X1 Carbon Gen 11", "Yoga 9i 2-in-1 4K", "Legion Pro 5i Gaming Laptop"],
            "ASUS": ["ROG Zephyrus G14 OLED Gaming", "Zenbook 14 OLED Ultra", "TUF Gaming A15"]
        },
        "price_range": (699.0, 1999.0)
    },
    {
        "category": "Audio & Headphones",
        "icon": "🎧",
        "brands": {
            "Sony": ["WH-1000XM5 Wireless ANC Headphones", "WF-1000XM5 True Wireless Earbuds", "LinkBuds S"],
            "Bose": ["QuietComfort 45 Noise-Cancelling", "QuietComfort Ultra Earbuds", "SoundLink Flex Bluetooth Speaker"],
            "Apple": ["AirPods Pro (2nd Gen, USB-C)", "AirPods Max Over-Ear (Space Gray)", "AirPods (3rd Gen)"],
            "Sennheiser": ["Momentum 4 Wireless Over-Ear", "HD 560S Audiophile Reference", "CX Plus True Wireless"]
        },
        "price_range": (99.0, 479.0)
    },
    {
        "category": "Smartwatches & Wearables",
        "icon": "⌚",
        "brands": {
            "Apple": ["Apple Watch Series 9 GPS 45mm", "Apple Watch Ultra 2 (Titanium)", "Apple Watch SE (2nd Gen)"],
            "Samsung": ["Galaxy Watch 6 Classic 47mm", "Galaxy Watch 6 Bluetooth 40mm", "Galaxy Watch 5 Pro"],
            "Garmin": ["Forerunner 265 Running Smartwatch", "Fenix 7 Pro Solar Multisport", "Venu 3 GPS Smartwatch"]
        },
        "price_range": (149.0, 799.0)
    },
    {
        "category": "Gaming & Peripherals",
        "icon": "🎮",
        "brands": {
            "Sony PlayStation": ["DualSense Wireless Controller (Midnight Black)", "PlayStation VR2 Headset", "Pulse 3D Wireless Headset"],
            "Microsoft Xbox": ["Xbox Wireless Controller (Robot White)", "Xbox Elite Wireless Controller Series 2"],
            "Logitech G": ["G PRO X SUPERLIGHT 2 Gaming Mouse", "G915 TKL Wireless Mechanical Keyboard", "G502 HERO High Performance"],
            "Razer": ["DeathAdder V3 Pro Wireless Gaming Mouse", "BlackWidow V4 Pro Mechanical Keyboard", "Kraken V3 HyperSense Headset"]
        },
        "price_range": (49.0, 549.0)
    },
    {
        "category": "Footwear & Running Shoes",
        "icon": "👟",
        "brands": {
            "Nike": ["Air Zoom Pegasus 40 Running Shoes", "Air Force 1 '07 Classic Low", "Invincible 3 Cushioned Running", "Dunk Low Retro"],
            "Adidas": ["Ultraboost Light Performance Running", "Samba Classic Indoor", "Adizero Boston 12", "Gazelle Shoes"],
            "New Balance": ["Fresh Foam X 1080v13", "990v6 Made in USA", "574 Core Classic Sneakers"],
            "Asics": ["Gel-Kayano 30 Stability Running", "Novablast 4 Performance", "Gel-Nimbus 26 Max Cushion"]
        },
        "price_range": (75.0, 210.0)
    },
    {
        "category": "Apparel & Activewear",
        "icon": "👕",
        "brands": {
            "Nike": ["Sportswear Club Fleece Hoodie", "Dri-FIT Moisture-Wicking Training Tee", "Therma-FIT Winter Joggers"],
            "Under Armour": ["Tech 2.0 Short-Sleeve Athletic Tee", "HeatGear Armour Compression Leggings", "Storm Armour Fleece"],
            "Lululemon": ["Metal Vent Tech Long-Sleeve Shirt", "Pace Breaker 7\" Linerless Athletic Shorts", "Surge Warm Half-Zip"],
            "The North Face": ["Thermoball Eco Insulated Jacket", "Half Dome Pullover Hoodie", "Resolve 2 Waterproof Jacket"]
        },
        "price_range": (35.0, 199.0)
    },
    {
        "category": "Home & Kitchen Tech",
        "icon": "☕",
        "brands": {
            "Dyson": ["V15 Detect Cordless Vacuum", "Supersonic Hair Dryer", "Purifier Hot+Cool Air Purifying Fan"],
            "Breville": ["Barista Express Espresso Machine", "Smart Oven Air Fryer Pro", "Juice Fountain Plus"],
            "Nespresso": ["VertuoPlus Coffee and Espresso Maker", "Essenza Mini Compact Espresso", "Aeroccino4 Milk Frother"],
            "Philips": ["Airfryer XXL with Rapid Air", "Sonicare DiamondClean 9000 Toothbrush", "Hue White & Color Smart Bulb Kit"]
        },
        "price_range": (69.0, 749.0)
    },
    {
        "category": "Mobile Accessories & Charging",
        "icon": "⚡",
        "brands": {
            "Anker": ["737 Power Bank (PowerCore 24K 140W)", "Nano II 65W GaN Fast Wall Charger", "MagGo Magnetic Wireless Power Bank"],
            "Belkin": ["BoostCharge Pro 3-in-1 MagSafe Charger Stand", "USB-C to Lightning Braided Cable (2m)", "SoundForm Mini Earbuds"],
            "Apple": ["20W USB-C Power Adapter", "MagSafe Charger (1m)", "Smart Battery Case"]
        },
        "price_range": (19.0, 149.0)
    }
]


def get_product_details(raw_item_id: int) -> Dict:
    """Deterministically map any integer raw_item_id to a realistic product catalog entry."""
    # Seed deterministic PRNG from item id
    seed = int(raw_item_id)
    rng = random.Random(seed)

    # 1. Select category
    cat_idx = rng.randint(0, len(CATEGORIES) - 1)
    cat_info = CATEGORIES[cat_idx]

    # 2. Select brand
    brand_names = list(cat_info["brands"].keys())
    brand = rng.choice(brand_names)

    # 3. Select base model title
    models = cat_info["brands"][brand]
    model_name = rng.choice(models)

    # 4. Generate price
    p_min, p_max = cat_info["price_range"]
    price = round(rng.uniform(p_min, p_max), 2)

    # 5. Optional color/spec suffix
    colors = ["Black", "Space Gray", "Silver", "Midnight Blue", "Forest Green", "Titanium", "White", "Graphite"]
    color = rng.choice(colors)

    full_name = f"{brand} {model_name}"

    return {
        "raw_item_id": int(raw_item_id),
        "name": full_name,
        "brand": brand,
        "category": cat_info["category"],
        "icon": cat_info["icon"],
        "price_usd": price,
        "color": color
    }


def build_catalog_cache(limit: Optional[int] = None) -> Dict:
    """Pre-build and save product catalog metadata for all mapped items."""
    if not MAPPING_FILE.exists():
        print(f"Error: {MAPPING_FILE} not found.")
        return {}

    with open(MAPPING_FILE, "r", encoding="utf-8") as f:
        item_to_idx = json.load(f)

    catalog = {}
    items = list(item_to_idx.keys())
    if limit is not None:
        items = items[:limit]

    print(f"Generating product metadata for {len(items):,} items...")
    for item_str in items:
        raw_id = int(item_str)
        catalog[item_str] = get_product_details(raw_id)

    CATALOG_OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(CATALOG_OUT, "w", encoding="utf-8") as f:
        json.dump(catalog, f, indent=2)

    print(f"Saved product catalog to {CATALOG_OUT} ({len(catalog):,} products).")
    return catalog


if __name__ == "__main__":
    build_catalog_cache(limit=10000)
    # Test a few sample IDs
    print("\nSample Product Mappings:")
    for sid in [4616, 1239, 4829, 285026, 460429]:
        p = get_product_details(sid)
        print(f"  ID {sid:<7} -> {p['icon']} {p['name']} | Cat: {p['category']} | Price: ${p['price_usd']}")

