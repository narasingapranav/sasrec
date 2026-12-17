"""Illustrative names for the anonymized RetailRocket hierarchy. Display only."""

import csv
from functools import lru_cache
from pathlib import Path

# Each root has a demo department. Product types follow its direct children
# in ascending ID order. Deeper categories identify a series within each type.
DEPARTMENTS = {
    1532: ("Audio", "🎧 Wireless Earbuds|🔊 Soundbar|🎧 Studio Headphones|🔊 Portable Speaker|🎧 Wireless Headphones|🎙️ USB Microphone"),
    140: ("Computing", "💻 Laptop|⌨️ Mechanical Keyboard|🖥️ Monitor|🖱️ Wireless Mouse|🔌 USB Hub|📱 Tablet|📷 Webcam|💾 External SSD|💻 Laptop Stand"),
    1482: ("Kitchen", "☕ Coffee Maker|🥤 Blender|🍞 Toaster|🔪 Chef Knife|🥘 Saucepan|🥣 Mixing Bowl|🫖 Kettle|🍳 Frying Pan|🥣 Food Processor|🍪 Baking Tray|🍚 Rice Cooker|🧂 Spice Rack|🪵 Cutting Board"),
    1600: ("Outdoor Gear", "🎒 Hiking Backpack|⛺ Camping Tent|🛌 Sleeping Bag|🥾 Trail Shoes|🧥 Rain Jacket|🧴 Travel Flask|🏮 Camping Lantern|🥾 Trekking Poles|🪑 Camp Chair|🎒 Daypack"),
    395: ("Home Office", "💡 Desk Lamp|🪑 Office Chair|📝 Writing Desk|📚 Bookcase|🗂️ Desk Organizer|🪑 Footrest|🗄️ Drawer Unit|🗄️ File Cabinet|🖱️ Desk Mat"),
    791: ("Footwear", "👟 Running Shoes|👟 Walking Shoes|👟 Sneakers|👡 Sandals|🥾 Ankle Boots"),
    653: ("Mobile Accessories", "📱 Phone Case|🔋 Power Bank|🔌 Charging Cable|🚗 Car Mount|🔌 Wall Charger|📱 Phone Stand|🛡️ Screen Protector|⚡ Wireless Charger|🤳 Selfie Stick|🔌 Travel Adapter"),
    1224: ("Fitness", "🧘 Yoga Mat|🏋️ Resistance Bands|🏋️ Dumbbells|🪢 Jump Rope|🎒 Gym Bag|🧘 Foam Roller|🚴 Exercise Bike|💧 Water Bottle|🏋️ Kettlebell|🧤 Training Gloves|🏄 Balance Board"),
    1490: ("Photography", "📷 Camera Body|🔍 Portrait Lens|📸 Tripod|🎒 Camera Bag|⚡ Flash Unit|💾 Memory Card|🔍 Lens Filter|📷 Camera Strap|💡 Ring Light|📹 Action Camera"),
    679: ("Travel", "🧳 Cabin Suitcase|🛏️ Travel Pillow|👜 Duffel Bag|🧳 Packing Cubes|🛂 Passport Holder|🏷️ Luggage Tag|🎒 Travel Backpack|👝 Toiletry Bag"),
    378: ("Lighting", "💡 Floor Lamp|💡 Pendant Light|📖 Reading Lamp|💡 Wall Light|🌙 Night Light|🌈 LED Strip|💡 Table Lamp|💡 Smart Bulb|💡 Ceiling Light"),
    250: ("Stationery", "📓 Notebook|📔 Journal|📒 Sketchbook|📅 Planner|🖊️ Ballpoint Pen|🖋️ Fountain Pen|🖊️ Gel Pen|✏️ Pencil|🖍️ Marker|🖍️ Highlighter|✏️ Eraser|📏 Ruler|👝 Pencil Case|📒 Binder|📁 Folder|📎 Stapler|🧻 Tape Dispenser|📎 Paper Clips|🗒️ Sticky Notes|🗂️ Index Cards|✉️ Envelope Set|📝 Writing Pad|✏️ Sharpener|✂️ Scissors|🧴 Glue Stick|📋 Clipboard|📆 Calendar|🖊️ Pen Holder|📂 Document Wallet|🖋️ Stamp Pad|🏷️ Label Roll"),
    431: ("Watches", "⌚ Sports Watch|⌚ Dress Watch|⌚ Smartwatch"),
    1698: ("Garden", "🪴 Plant Pot|💧 Watering Can|🚿 Garden Hose|✂️ Pruning Shears|🧤 Garden Gloves|🌱 Hand Trowel|🌷 Planter Box"),
    1579: ("Home Textiles", "🛋️ Cushion Cover|🛁 Bath Towel|🛏️ Bed Sheet|🛋️ Throw Blanket|🪟 Curtain Set|🛏️ Pillowcase|🛏️ Duvet Cover|🍽️ Table Runner|🏠 Area Rug|🛁 Bath Mat"),
    1394: ("Cycling", "🚴 Bike Helmet"),
    859: ("Pet Supplies", "🐾 Pet Bed|🥣 Pet Bowl|🐕 Pet Carrier"),
    755: ("Toys", "🧱 Building Blocks|🧩 Jigsaw Puzzle|🚂 Toy Train|🧸 Plush Bear|🚗 Toy Car|🎲 Board Game|🎨 Craft Kit|🏠 Dollhouse"),
    1452: ("Personal Care", "💨 Hair Dryer|🪒 Trimmer"),
    803: ("Gaming", "🎮 Game Controller|🎧 Gaming Headset"),
    659: ("Musical Instruments", "🎸 Acoustic Guitar"),
    1057: ("Art Supplies", "🎨 Paint Set|🖌️ Brush Set"),
    1692: ("Automotive", "🚗 Car Vacuum|📹 Dash Camera|🛞 Tire Inflator"),
}
SERIES = "Aero Aria Atlas Cove Drift Echo Ember Halo Iris Luna Nova Orion Peak Ridge Sage Slate Tide Vale Vista Wave".split()


@lru_cache(maxsize=1)
def category_labels():
    tree = Path(__file__).parent / "raw" / "category_tree.csv"
    if not tree.exists():
        return {}
    children = {}
    with tree.open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            if row["parentid"]:
                children.setdefault(int(row["parentid"]), []).append(int(row["categoryid"]))
    labels = {}
    for root, (department, types) in DEPARTMENTS.items():
        branches = sorted(children.get(root, []))
        names = types.split("|")
        if len(branches) != len(names):
            continue  # An unfamiliar hierarchy must not silently shift demo labels.
        labels[root] = (root, department, department + " Item", names[0].split()[0])
        for branch, entry in zip(branches, names):
            icon, product = entry.split(" ", 1)
            pending = [branch]
            while pending:
                category = pending.pop()
                if category in labels:
                    continue
                labels[category] = (root, department, product, icon)
                pending.extend(children.get(category, []))
    return labels


def demo_label(item, category, root):
    label = category_labels().get(category)
    if not label or label[0] != root:
        return f"Item {item}", None, "📦"
    _, department, product, icon = label
    series = SERIES[category % len(SERIES)]
    return f"{series} {product} {item}", department, icon
