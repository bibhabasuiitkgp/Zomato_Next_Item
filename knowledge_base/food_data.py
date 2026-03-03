"""
Curated Food Knowledge Base for Zomathon Synthetic Data Pipeline.

Contains realistic Indian food delivery data organized by:
- Cuisine-wise menu items with prices and veg/non-veg classification
- City-specific popular items and specialties
- Meal-time appropriate items
- Add-on pairing chains (the core recommendation sequences)
- Beverages and desserts catalog
- Cold-start fallback items
"""

# ──────────────────────────────────────────────────────────────────────
# CUISINE-WISE MENU ITEMS
# Format: {"name": str, "price": (min, max), "veg": bool, "meal": [applicable meals]}
# ──────────────────────────────────────────────────────────────────────

NORTH_INDIAN = {
    "cuisine": "North Indian",
    "items": [
        {"name": "Butter Chicken", "price": (220, 350), "veg": False, "meal": ["Lunch", "Dinner"]},
        {"name": "Chicken Tikka Masala", "price": (240, 380), "veg": False, "meal": ["Lunch", "Dinner"]},
        {"name": "Dal Makhani", "price": (180, 280), "veg": True, "meal": ["Lunch", "Dinner"]},
        {"name": "Paneer Butter Masala", "price": (200, 320), "veg": True, "meal": ["Lunch", "Dinner"]},
        {"name": "Paneer Tikka", "price": (220, 340), "veg": True, "meal": ["Lunch", "Dinner", "Late Night"]},
        {"name": "Kadai Paneer", "price": (200, 300), "veg": True, "meal": ["Lunch", "Dinner"]},
        {"name": "Shahi Paneer", "price": (210, 320), "veg": True, "meal": ["Lunch", "Dinner"]},
        {"name": "Malai Kofta", "price": (200, 310), "veg": True, "meal": ["Lunch", "Dinner"]},
        {"name": "Chole Bhature", "price": (120, 200), "veg": True, "meal": ["Breakfast", "Lunch"]},
        {"name": "Aloo Paratha", "price": (80, 150), "veg": True, "meal": ["Breakfast", "Lunch"]},
        {"name": "Gobi Paratha", "price": (80, 150), "veg": True, "meal": ["Breakfast", "Lunch"]},
        {"name": "Tandoori Roti", "price": (25, 50), "veg": True, "meal": ["Lunch", "Dinner"]},
        {"name": "Butter Naan", "price": (40, 80), "veg": True, "meal": ["Lunch", "Dinner"]},
        {"name": "Garlic Naan", "price": (50, 90), "veg": True, "meal": ["Lunch", "Dinner"]},
        {"name": "Laccha Paratha", "price": (45, 80), "veg": True, "meal": ["Lunch", "Dinner"]},
        {"name": "Mixed Veg Curry", "price": (160, 250), "veg": True, "meal": ["Lunch", "Dinner"]},
        {"name": "Rajma Chawal", "price": (140, 220), "veg": True, "meal": ["Lunch", "Dinner"]},
        {"name": "Jeera Rice", "price": (100, 180), "veg": True, "meal": ["Lunch", "Dinner"]},
        {"name": "Steamed Rice", "price": (80, 140), "veg": True, "meal": ["Lunch", "Dinner"]},
        {"name": "Chicken Curry", "price": (200, 320), "veg": False, "meal": ["Lunch", "Dinner"]},
        {"name": "Mutton Rogan Josh", "price": (320, 500), "veg": False, "meal": ["Lunch", "Dinner"]},
        {"name": "Egg Curry", "price": (140, 220), "veg": False, "meal": ["Lunch", "Dinner"]},
        {"name": "Tandoori Chicken", "price": (250, 400), "veg": False, "meal": ["Dinner", "Late Night"]},
        {"name": "Chicken Seekh Kebab", "price": (200, 320), "veg": False, "meal": ["Dinner", "Late Night"]},
        {"name": "Fish Tikka", "price": (280, 420), "veg": False, "meal": ["Dinner", "Late Night"]},
    ]
}

SOUTH_INDIAN = {
    "cuisine": "South Indian",
    "items": [
        {"name": "Masala Dosa", "price": (80, 160), "veg": True, "meal": ["Breakfast", "Lunch", "Dinner"]},
        {"name": "Plain Dosa", "price": (60, 120), "veg": True, "meal": ["Breakfast", "Lunch", "Dinner"]},
        {"name": "Rava Dosa", "price": (90, 170), "veg": True, "meal": ["Breakfast", "Lunch"]},
        {"name": "Onion Dosa", "price": (80, 150), "veg": True, "meal": ["Breakfast", "Lunch"]},
        {"name": "Mysore Masala Dosa", "price": (100, 180), "veg": True, "meal": ["Breakfast", "Lunch"]},
        {"name": "Idli (2 pcs)", "price": (50, 100), "veg": True, "meal": ["Breakfast"]},
        {"name": "Medu Vada (2 pcs)", "price": (60, 120), "veg": True, "meal": ["Breakfast"]},
        {"name": "Idli Vada Combo", "price": (90, 160), "veg": True, "meal": ["Breakfast"]},
        {"name": "Uttapam", "price": (90, 160), "veg": True, "meal": ["Breakfast", "Lunch"]},
        {"name": "Pongal", "price": (80, 140), "veg": True, "meal": ["Breakfast"]},
        {"name": "Upma", "price": (70, 120), "veg": True, "meal": ["Breakfast"]},
        {"name": "Filter Coffee", "price": (40, 80), "veg": True, "meal": ["Breakfast", "Lunch", "Dinner"]},
        {"name": "Sambar Rice", "price": (100, 180), "veg": True, "meal": ["Lunch", "Dinner"]},
        {"name": "Curd Rice", "price": (80, 150), "veg": True, "meal": ["Lunch", "Dinner"]},
        {"name": "Lemon Rice", "price": (90, 160), "veg": True, "meal": ["Lunch", "Dinner"]},
        {"name": "Rasam Rice", "price": (90, 150), "veg": True, "meal": ["Lunch", "Dinner"]},
        {"name": "South Indian Thali", "price": (180, 300), "veg": True, "meal": ["Lunch", "Dinner"]},
        {"name": "Chicken Chettinad", "price": (240, 380), "veg": False, "meal": ["Lunch", "Dinner"]},
        {"name": "Fish Fry", "price": (200, 320), "veg": False, "meal": ["Lunch", "Dinner"]},
        {"name": "Egg Dosa", "price": (100, 170), "veg": False, "meal": ["Breakfast", "Lunch"]},
    ]
}

BIRYANI = {
    "cuisine": "Biryani",
    "items": [
        {"name": "Chicken Biryani", "price": (200, 350), "veg": False, "meal": ["Lunch", "Dinner"]},
        {"name": "Mutton Biryani", "price": (300, 500), "veg": False, "meal": ["Lunch", "Dinner"]},
        {"name": "Hyderabadi Chicken Biryani", "price": (250, 400), "veg": False, "meal": ["Lunch", "Dinner"]},
        {"name": "Hyderabadi Mutton Biryani", "price": (350, 550), "veg": False, "meal": ["Lunch", "Dinner"]},
        {"name": "Lucknowi Chicken Biryani", "price": (240, 380), "veg": False, "meal": ["Lunch", "Dinner"]},
        {"name": "Egg Biryani", "price": (160, 280), "veg": False, "meal": ["Lunch", "Dinner"]},
        {"name": "Veg Biryani", "price": (160, 280), "veg": True, "meal": ["Lunch", "Dinner"]},
        {"name": "Paneer Biryani", "price": (200, 320), "veg": True, "meal": ["Lunch", "Dinner"]},
        {"name": "Mushroom Biryani", "price": (180, 300), "veg": True, "meal": ["Lunch", "Dinner"]},
        {"name": "Chicken Dum Biryani", "price": (260, 400), "veg": False, "meal": ["Lunch", "Dinner"]},
        {"name": "Prawns Biryani", "price": (320, 500), "veg": False, "meal": ["Lunch", "Dinner"]},
    ]
}

CHINESE = {
    "cuisine": "Chinese",
    "items": [
        {"name": "Chicken Fried Rice", "price": (160, 260), "veg": False, "meal": ["Lunch", "Dinner", "Late Night"]},
        {"name": "Veg Fried Rice", "price": (140, 220), "veg": True, "meal": ["Lunch", "Dinner", "Late Night"]},
        {"name": "Egg Fried Rice", "price": (140, 230), "veg": False, "meal": ["Lunch", "Dinner", "Late Night"]},
        {"name": "Schezwan Fried Rice", "price": (160, 260), "veg": True, "meal": ["Lunch", "Dinner", "Late Night"]},
        {"name": "Chicken Noodles", "price": (160, 260), "veg": False, "meal": ["Lunch", "Dinner", "Late Night"]},
        {"name": "Veg Hakka Noodles", "price": (140, 220), "veg": True, "meal": ["Lunch", "Dinner", "Late Night"]},
        {"name": "Schezwan Noodles", "price": (160, 250), "veg": True, "meal": ["Lunch", "Dinner", "Late Night"]},
        {"name": "Chilli Chicken", "price": (200, 320), "veg": False, "meal": ["Lunch", "Dinner", "Late Night"]},
        {"name": "Chicken Manchurian", "price": (200, 320), "veg": False, "meal": ["Lunch", "Dinner", "Late Night"]},
        {"name": "Gobi Manchurian", "price": (160, 260), "veg": True, "meal": ["Lunch", "Dinner", "Late Night"]},
        {"name": "Paneer Chilli", "price": (200, 300), "veg": True, "meal": ["Lunch", "Dinner", "Late Night"]},
        {"name": "Veg Manchurian", "price": (160, 250), "veg": True, "meal": ["Lunch", "Dinner"]},
        {"name": "Spring Roll (4 pcs)", "price": (120, 200), "veg": True, "meal": ["Lunch", "Dinner", "Late Night"]},
        {"name": "Chicken Spring Roll (4 pcs)", "price": (150, 240), "veg": False, "meal": ["Lunch", "Dinner", "Late Night"]},
        {"name": "Sweet Corn Soup", "price": (100, 180), "veg": True, "meal": ["Lunch", "Dinner"]},
        {"name": "Hot and Sour Soup", "price": (100, 180), "veg": True, "meal": ["Lunch", "Dinner"]},
        {"name": "Manchow Soup", "price": (110, 190), "veg": True, "meal": ["Lunch", "Dinner"]},
        {"name": "Dragon Chicken", "price": (220, 340), "veg": False, "meal": ["Dinner", "Late Night"]},
        {"name": "Crispy Honey Chilli Potato", "price": (180, 280), "veg": True, "meal": ["Lunch", "Dinner", "Late Night"]},
    ]
}

MUGHLAI = {
    "cuisine": "Mughlai",
    "items": [
        {"name": "Chicken Korma", "price": (240, 380), "veg": False, "meal": ["Lunch", "Dinner"]},
        {"name": "Mutton Korma", "price": (320, 500), "veg": False, "meal": ["Lunch", "Dinner"]},
        {"name": "Chicken Nihari", "price": (280, 420), "veg": False, "meal": ["Lunch", "Dinner"]},
        {"name": "Mutton Nihari", "price": (350, 520), "veg": False, "meal": ["Dinner"]},
        {"name": "Galouti Kebab", "price": (280, 420), "veg": False, "meal": ["Dinner", "Late Night"]},
        {"name": "Shami Kebab", "price": (200, 320), "veg": False, "meal": ["Dinner", "Late Night"]},
        {"name": "Mughlai Paratha", "price": (120, 200), "veg": False, "meal": ["Lunch", "Dinner"]},
        {"name": "Chicken Changezi", "price": (260, 400), "veg": False, "meal": ["Dinner"]},
        {"name": "Rumali Roti", "price": (30, 60), "veg": True, "meal": ["Lunch", "Dinner"]},
    ]
}

STREET_FOOD = {
    "cuisine": "Street Food",
    "items": [
        {"name": "Pav Bhaji", "price": (100, 180), "veg": True, "meal": ["Lunch", "Dinner", "Late Night"]},
        {"name": "Vada Pav", "price": (30, 70), "veg": True, "meal": ["Breakfast", "Lunch", "Late Night"]},
        {"name": "Samosa (2 pcs)", "price": (40, 80), "veg": True, "meal": ["Breakfast", "Lunch", "Late Night"]},
        {"name": "Pani Puri", "price": (60, 120), "veg": True, "meal": ["Late Night", "Dinner"]},
        {"name": "Bhel Puri", "price": (60, 100), "veg": True, "meal": ["Late Night", "Dinner"]},
        {"name": "Sev Puri", "price": (70, 120), "veg": True, "meal": ["Late Night", "Dinner"]},
        {"name": "Dahi Puri", "price": (80, 130), "veg": True, "meal": ["Late Night", "Dinner"]},
        {"name": "Aloo Tikki", "price": (50, 100), "veg": True, "meal": ["Breakfast", "Late Night"]},
        {"name": "Kathi Roll Chicken", "price": (120, 200), "veg": False, "meal": ["Lunch", "Dinner", "Late Night"]},
        {"name": "Kathi Roll Paneer", "price": (110, 180), "veg": True, "meal": ["Lunch", "Dinner", "Late Night"]},
        {"name": "Egg Roll", "price": (80, 140), "veg": False, "meal": ["Lunch", "Dinner", "Late Night"]},
        {"name": "Momos Steamed Chicken (6 pcs)", "price": (100, 180), "veg": False, "meal": ["Lunch", "Dinner", "Late Night"]},
        {"name": "Momos Steamed Veg (6 pcs)", "price": (80, 150), "veg": True, "meal": ["Lunch", "Dinner", "Late Night"]},
        {"name": "Momos Fried Chicken (6 pcs)", "price": (120, 200), "veg": False, "meal": ["Lunch", "Dinner", "Late Night"]},
        {"name": "Chicken Shawarma", "price": (100, 180), "veg": False, "meal": ["Lunch", "Dinner", "Late Night"]},
        {"name": "Frankie Chicken", "price": (100, 170), "veg": False, "meal": ["Lunch", "Dinner", "Late Night"]},
    ]
}

CONTINENTAL = {
    "cuisine": "Continental",
    "items": [
        {"name": "Margherita Pizza", "price": (200, 350), "veg": True, "meal": ["Lunch", "Dinner", "Late Night"]},
        {"name": "Pepperoni Pizza", "price": (280, 420), "veg": False, "meal": ["Lunch", "Dinner", "Late Night"]},
        {"name": "Farmhouse Pizza", "price": (250, 400), "veg": True, "meal": ["Lunch", "Dinner", "Late Night"]},
        {"name": "Chicken Burger", "price": (120, 220), "veg": False, "meal": ["Lunch", "Dinner", "Late Night"]},
        {"name": "Veg Burger", "price": (100, 180), "veg": True, "meal": ["Lunch", "Dinner", "Late Night"]},
        {"name": "Classic Veg Wrap", "price": (130, 200), "veg": True, "meal": ["Lunch", "Dinner"]},
        {"name": "Chicken Wrap", "price": (150, 240), "veg": False, "meal": ["Lunch", "Dinner"]},
        {"name": "Caesar Salad", "price": (180, 300), "veg": True, "meal": ["Lunch", "Dinner"]},
        {"name": "Pasta Alfredo", "price": (200, 320), "veg": True, "meal": ["Lunch", "Dinner"]},
        {"name": "Chicken Pasta Arabiata", "price": (220, 350), "veg": False, "meal": ["Lunch", "Dinner"]},
        {"name": "French Fries", "price": (100, 180), "veg": True, "meal": ["Lunch", "Dinner", "Late Night"]},
        {"name": "Garlic Bread", "price": (80, 150), "veg": True, "meal": ["Lunch", "Dinner", "Late Night"]},
        {"name": "Chicken Wings (6 pcs)", "price": (200, 320), "veg": False, "meal": ["Dinner", "Late Night"]},
        {"name": "Paneer Tikka Pizza", "price": (250, 380), "veg": True, "meal": ["Lunch", "Dinner", "Late Night"]},
    ]
}

BENGALI = {
    "cuisine": "Bengali",
    "items": [
        {"name": "Fish Curry (Macher Jhol)", "price": (180, 300), "veg": False, "meal": ["Lunch", "Dinner"]},
        {"name": "Kosha Mangsho", "price": (300, 480), "veg": False, "meal": ["Lunch", "Dinner"]},
        {"name": "Luchi Aloor Dum", "price": (100, 180), "veg": True, "meal": ["Breakfast", "Lunch"]},
        {"name": "Mishti Doi", "price": (50, 100), "veg": True, "meal": ["Lunch", "Dinner"]},
        {"name": "Rosogolla (2 pcs)", "price": (50, 100), "veg": True, "meal": ["Lunch", "Dinner"]},
        {"name": "Fish Fry (Bengali)", "price": (160, 280), "veg": False, "meal": ["Lunch", "Dinner"]},
        {"name": "Chingri Malai Curry", "price": (320, 500), "veg": False, "meal": ["Lunch", "Dinner"]},
        {"name": "Bengali Thali", "price": (200, 350), "veg": False, "meal": ["Lunch", "Dinner"]},
    ]
}

RAJASTHANI = {
    "cuisine": "Rajasthani",
    "items": [
        {"name": "Dal Baati Churma", "price": (180, 300), "veg": True, "meal": ["Lunch", "Dinner"]},
        {"name": "Laal Maas", "price": (300, 480), "veg": False, "meal": ["Lunch", "Dinner"]},
        {"name": "Gatte ki Sabzi", "price": (160, 260), "veg": True, "meal": ["Lunch", "Dinner"]},
        {"name": "Ker Sangri", "price": (160, 260), "veg": True, "meal": ["Lunch", "Dinner"]},
        {"name": "Pyaaz Kachori", "price": (50, 100), "veg": True, "meal": ["Breakfast", "Lunch"]},
        {"name": "Mirchi Vada", "price": (40, 80), "veg": True, "meal": ["Breakfast", "Lunch"]},
    ]
}

MAHARASHTRIAN = {
    "cuisine": "Maharashtrian",
    "items": [
        {"name": "Misal Pav", "price": (80, 160), "veg": True, "meal": ["Breakfast", "Lunch"]},
        {"name": "Thalipeeth", "price": (80, 140), "veg": True, "meal": ["Breakfast"]},
        {"name": "Puran Poli", "price": (60, 120), "veg": True, "meal": ["Lunch", "Dinner"]},
        {"name": "Sabudana Khichdi", "price": (80, 140), "veg": True, "meal": ["Breakfast"]},
        {"name": "Poha", "price": (50, 100), "veg": True, "meal": ["Breakfast"]},
        {"name": "Kolhapuri Chicken", "price": (240, 380), "veg": False, "meal": ["Lunch", "Dinner"]},
        {"name": "Zunka Bhakar", "price": (100, 180), "veg": True, "meal": ["Lunch", "Dinner"]},
    ]
}

AWADHI = {
    "cuisine": "Awadhi",
    "items": [
        {"name": "Lucknowi Biryani", "price": (240, 380), "veg": False, "meal": ["Lunch", "Dinner"]},
        {"name": "Tunday Kebab", "price": (200, 340), "veg": False, "meal": ["Dinner", "Late Night"]},
        {"name": "Kakori Kebab", "price": (220, 360), "veg": False, "meal": ["Dinner", "Late Night"]},
        {"name": "Sheermal", "price": (40, 80), "veg": True, "meal": ["Lunch", "Dinner"]},
        {"name": "Basket Chaat", "price": (80, 140), "veg": True, "meal": ["Late Night"]},
    ]
}

CHETTINAD = {
    "cuisine": "Chettinad",
    "items": [
        {"name": "Chettinad Chicken", "price": (240, 380), "veg": False, "meal": ["Lunch", "Dinner"]},
        {"name": "Chettinad Fish Curry", "price": (260, 400), "veg": False, "meal": ["Lunch", "Dinner"]},
        {"name": "Chettinad Egg Curry", "price": (160, 260), "veg": False, "meal": ["Lunch", "Dinner"]},
        {"name": "Chettinad Veg Curry", "price": (180, 280), "veg": True, "meal": ["Lunch", "Dinner"]},
    ]
}

COASTAL = {
    "cuisine": "Coastal",
    "items": [
        {"name": "Fish Thali", "price": (220, 380), "veg": False, "meal": ["Lunch", "Dinner"]},
        {"name": "Prawn Curry Rice", "price": (260, 420), "veg": False, "meal": ["Lunch", "Dinner"]},
        {"name": "Bombil Fry", "price": (200, 340), "veg": False, "meal": ["Lunch", "Dinner"]},
        {"name": "Sol Kadhi", "price": (60, 120), "veg": True, "meal": ["Lunch", "Dinner"]},
        {"name": "Fish Curry Rice", "price": (200, 340), "veg": False, "meal": ["Lunch", "Dinner"]},
    ]
}


# ──────────────────────────────────────────────────────────────────────
# ALL CUISINES REGISTRY
# ──────────────────────────────────────────────────────────────────────
ALL_CUISINES = {
    "North Indian": NORTH_INDIAN,
    "South Indian": SOUTH_INDIAN,
    "Biryani": BIRYANI,
    "Chinese": CHINESE,
    "Mughlai": MUGHLAI,
    "Street Food": STREET_FOOD,
    "Continental": CONTINENTAL,
    "Bengali": BENGALI,
    "Rajasthani": RAJASTHANI,
    "Maharashtrian": MAHARASHTRIAN,
    "Awadhi": AWADHI,
    "Chettinad": CHETTINAD,
    "Coastal": COASTAL,
}


# ──────────────────────────────────────────────────────────────────────
# BEVERAGES (Cross-cuisine, can be added-on to any meal)
# ──────────────────────────────────────────────────────────────────────
BEVERAGES = [
    {"name": "Coke", "price": (40, 60), "veg": True, "meal": ["Lunch", "Dinner", "Late Night"]},
    {"name": "Pepsi", "price": (40, 60), "veg": True, "meal": ["Lunch", "Dinner", "Late Night"]},
    {"name": "Sprite", "price": (40, 60), "veg": True, "meal": ["Lunch", "Dinner", "Late Night"]},
    {"name": "Thumbs Up", "price": (40, 60), "veg": True, "meal": ["Lunch", "Dinner", "Late Night"]},
    {"name": "Fanta", "price": (40, 60), "veg": True, "meal": ["Lunch", "Dinner", "Late Night"]},
    {"name": "Limca", "price": (40, 60), "veg": True, "meal": ["Lunch", "Dinner", "Late Night"]},
    {"name": "Masala Chaas", "price": (40, 70), "veg": True, "meal": ["Lunch", "Dinner"]},
    {"name": "Lassi Sweet", "price": (60, 120), "veg": True, "meal": ["Lunch", "Dinner"]},
    {"name": "Lassi Salted", "price": (60, 120), "veg": True, "meal": ["Lunch", "Dinner"]},
    {"name": "Mango Lassi", "price": (80, 140), "veg": True, "meal": ["Lunch", "Dinner"]},
    {"name": "Fresh Lime Soda", "price": (60, 100), "veg": True, "meal": ["Lunch", "Dinner"]},
    {"name": "Mineral Water Bottle", "price": (20, 30), "veg": True, "meal": ["Breakfast", "Lunch", "Dinner", "Late Night"]},
    {"name": "Iced Tea", "price": (80, 140), "veg": True, "meal": ["Lunch", "Dinner"]},
    {"name": "Cold Coffee", "price": (100, 180), "veg": True, "meal": ["Breakfast", "Lunch", "Dinner"]},
    {"name": "Hot Chai", "price": (30, 60), "veg": True, "meal": ["Breakfast", "Late Night"]},
    {"name": "Filter Coffee", "price": (40, 80), "veg": True, "meal": ["Breakfast", "Lunch", "Dinner"]},
]


# ──────────────────────────────────────────────────────────────────────
# DESSERTS (Cross-cuisine, typical add-on at end)
# ──────────────────────────────────────────────────────────────────────
DESSERTS = [
    {"name": "Gulab Jamun (2 pcs)", "price": (50, 100), "veg": True, "meal": ["Lunch", "Dinner"]},
    {"name": "Rasgulla (2 pcs)", "price": (50, 100), "veg": True, "meal": ["Lunch", "Dinner"]},
    {"name": "Rasmalai (2 pcs)", "price": (70, 130), "veg": True, "meal": ["Lunch", "Dinner"]},
    {"name": "Brownie", "price": (80, 150), "veg": True, "meal": ["Lunch", "Dinner", "Late Night"]},
    {"name": "Chocolate Pastry", "price": (80, 150), "veg": True, "meal": ["Lunch", "Dinner", "Late Night"]},
    {"name": "Ice Cream Scoop", "price": (60, 120), "veg": True, "meal": ["Lunch", "Dinner", "Late Night"]},
    {"name": "Kulfi", "price": (50, 100), "veg": True, "meal": ["Lunch", "Dinner", "Late Night"]},
    {"name": "Gajar Ka Halwa", "price": (80, 150), "veg": True, "meal": ["Lunch", "Dinner"]},
    {"name": "Moong Dal Halwa", "price": (80, 150), "veg": True, "meal": ["Dinner"]},
    {"name": "Phirni", "price": (60, 110), "veg": True, "meal": ["Lunch", "Dinner"]},
    {"name": "Jalebi", "price": (60, 120), "veg": True, "meal": ["Breakfast", "Late Night"]},
]


# ──────────────────────────────────────────────────────────────────────
# SIDES / ACCOMPANIMENTS (commonly recommended add-ons)
# ──────────────────────────────────────────────────────────────────────
SIDES = [
    {"name": "Veg Raita", "price": (40, 80), "veg": True, "meal": ["Lunch", "Dinner"], "pairs_with": ["Biryani", "North Indian", "Mughlai"]},
    {"name": "Boondi Raita", "price": (40, 80), "veg": True, "meal": ["Lunch", "Dinner"], "pairs_with": ["Biryani", "North Indian", "Mughlai"]},
    {"name": "Onion Raita", "price": (40, 80), "veg": True, "meal": ["Lunch", "Dinner"], "pairs_with": ["Biryani", "North Indian", "Mughlai"]},
    {"name": "Green Salad", "price": (40, 70), "veg": True, "meal": ["Lunch", "Dinner"], "pairs_with": ["North Indian", "Mughlai", "Chinese"]},
    {"name": "Papad (2 pcs)", "price": (20, 40), "veg": True, "meal": ["Lunch", "Dinner"], "pairs_with": ["North Indian", "South Indian", "Biryani"]},
    {"name": "Pickle", "price": (20, 40), "veg": True, "meal": ["Lunch", "Dinner"], "pairs_with": ["North Indian", "South Indian", "Biryani"]},
    {"name": "Salan", "price": (40, 70), "veg": True, "meal": ["Lunch", "Dinner"], "pairs_with": ["Biryani"]},
    {"name": "Mirchi Ka Salan", "price": (50, 90), "veg": True, "meal": ["Lunch", "Dinner"], "pairs_with": ["Biryani"]},
    {"name": "Onion Rings", "price": (80, 140), "veg": True, "meal": ["Lunch", "Dinner", "Late Night"], "pairs_with": ["Continental", "Chinese"]},
    {"name": "Coleslaw", "price": (60, 100), "veg": True, "meal": ["Lunch", "Dinner"], "pairs_with": ["Continental"]},
    {"name": "Coconut Chutney", "price": (20, 40), "veg": True, "meal": ["Breakfast", "Lunch", "Dinner"], "pairs_with": ["South Indian"]},
    {"name": "Extra Sambar", "price": (30, 60), "veg": True, "meal": ["Breakfast", "Lunch", "Dinner"], "pairs_with": ["South Indian"]},
]


# ──────────────────────────────────────────────────────────────────────
# ADD-ON / PAIRING CHAINS
# These define realistic "next-item" recommendation sequences.
# Format: {"anchor_cuisine": str, "chains": [[item1, item2, ...], ...]}
# Each chain represents a typical add-on sequence in a food delivery order.
# ──────────────────────────────────────────────────────────────────────

PAIRING_CHAINS = {
    "Biryani": {
        "veg": [
            ["Veg Biryani", "Veg Raita", "Gulab Jamun (2 pcs)", "Coke"],
            ["Paneer Biryani", "Boondi Raita", "Mirchi Ka Salan", "Lassi Sweet"],
            ["Mushroom Biryani", "Onion Raita", "Papad (2 pcs)", "Sprite"],
            ["Veg Biryani", "Salan", "Rasmalai (2 pcs)", "Masala Chaas"],
            ["Paneer Biryani", "Green Salad", "Gulab Jamun (2 pcs)", "Mineral Water Bottle"],
        ],
        "non_veg": [
            ["Chicken Biryani", "Veg Raita", "Gulab Jamun (2 pcs)", "Coke"],
            ["Hyderabadi Chicken Biryani", "Mirchi Ka Salan", "Boondi Raita", "Thumbs Up"],
            ["Mutton Biryani", "Onion Raita", "Salan", "Pepsi"],
            ["Chicken Dum Biryani", "Veg Raita", "Rasmalai (2 pcs)", "Lassi Sweet"],
            ["Hyderabadi Mutton Biryani", "Salan", "Papad (2 pcs)", "Rasgulla (2 pcs)", "Sprite"],
            ["Egg Biryani", "Boondi Raita", "Gulab Jamun (2 pcs)", "Masala Chaas"],
            ["Chicken Biryani", "Mirchi Ka Salan", "Chicken Seekh Kebab", "Coke"],
            ["Lucknowi Chicken Biryani", "Veg Raita", "Shami Kebab", "Phirni"],
            ["Prawns Biryani", "Onion Raita", "Kulfi", "Fresh Lime Soda"],
        ]
    },
    "North Indian": {
        "veg": [
            ["Paneer Butter Masala", "Butter Naan", "Dal Makhani", "Jeera Rice", "Lassi Sweet"],
            ["Kadai Paneer", "Garlic Naan", "Green Salad", "Gulab Jamun (2 pcs)"],
            ["Chole Bhature", "Lassi Sweet", "Onion Raita"],
            ["Shahi Paneer", "Tandoori Roti", "Mixed Veg Curry", "Steamed Rice", "Papad (2 pcs)"],
            ["Malai Kofta", "Butter Naan", "Jeera Rice", "Rasmalai (2 pcs)", "Masala Chaas"],
            ["Rajma Chawal", "Green Salad", "Papad (2 pcs)", "Coke"],
            ["Aloo Paratha", "Veg Raita", "Pickle", "Hot Chai"],
            ["Gobi Paratha", "Boondi Raita", "Lassi Salted"],
            ["Dal Makhani", "Laccha Paratha", "Paneer Tikka", "Gajar Ka Halwa"],
        ],
        "non_veg": [
            ["Butter Chicken", "Butter Naan", "Jeera Rice", "Gulab Jamun (2 pcs)", "Coke"],
            ["Chicken Tikka Masala", "Garlic Naan", "Onion Raita", "Thumbs Up"],
            ["Tandoori Chicken", "Rumali Roti", "Green Salad", "Lassi Sweet"],
            ["Mutton Rogan Josh", "Butter Naan", "Steamed Rice", "Rasmalai (2 pcs)"],
            ["Chicken Curry", "Tandoori Roti", "Dal Makhani", "Jeera Rice", "Pepsi"],
            ["Egg Curry", "Steamed Rice", "Papad (2 pcs)", "Masala Chaas"],
            ["Chicken Seekh Kebab", "Rumali Roti", "Green Salad", "Sprite"],
            ["Fish Tikka", "Garlic Naan", "Boondi Raita", "Fresh Lime Soda"],
        ]
    },
    "Chinese": {
        "veg": [
            ["Veg Fried Rice", "Gobi Manchurian", "Sweet Corn Soup", "Sprite"],
            ["Veg Hakka Noodles", "Paneer Chilli", "Spring Roll (4 pcs)", "Coke"],
            ["Schezwan Fried Rice", "Veg Manchurian", "Hot and Sour Soup", "Pepsi"],
            ["Veg Fried Rice", "Crispy Honey Chilli Potato", "Manchow Soup", "Iced Tea"],
            ["Schezwan Noodles", "Gobi Manchurian", "Spring Roll (4 pcs)", "Thumbs Up"],
        ],
        "non_veg": [
            ["Chicken Fried Rice", "Chilli Chicken", "Hot and Sour Soup", "Coke"],
            ["Chicken Noodles", "Chicken Manchurian", "Spring Roll (4 pcs)", "Pepsi"],
            ["Egg Fried Rice", "Dragon Chicken", "Manchow Soup", "Sprite"],
            ["Chicken Fried Rice", "Chicken Spring Roll (4 pcs)", "Sweet Corn Soup", "Thumbs Up"],
            ["Schezwan Fried Rice", "Chilli Chicken", "Chicken Wings (6 pcs)", "Coke"],
        ]
    },
    "South Indian": {
        "veg": [
            ["Masala Dosa", "Filter Coffee", "Medu Vada (2 pcs)"],
            ["Idli Vada Combo", "Coconut Chutney", "Extra Sambar", "Filter Coffee"],
            ["Rava Dosa", "Hot Chai", "Samosa (2 pcs)"],
            ["South Indian Thali", "Curd Rice", "Papad (2 pcs)", "Rasam Rice"],
            ["Uttapam", "Filter Coffee", "Sambar Rice"],
            ["Pongal", "Coconut Chutney", "Medu Vada (2 pcs)", "Filter Coffee"],
            ["Mysore Masala Dosa", "Extra Sambar", "Lassi Sweet"],
        ],
        "non_veg": [
            ["Chicken Chettinad", "Steamed Rice", "Rasam Rice", "Papad (2 pcs)", "Coke"],
            ["Egg Dosa", "Filter Coffee", "Medu Vada (2 pcs)"],
            ["Fish Fry", "Sambar Rice", "Curd Rice", "Papad (2 pcs)"],
        ]
    },
    "Continental": {
        "veg": [
            ["Margherita Pizza", "Garlic Bread", "French Fries", "Coke"],
            ["Farmhouse Pizza", "Caesar Salad", "Coleslaw", "Sprite"],
            ["Pasta Alfredo", "Garlic Bread", "Brownie", "Iced Tea"],
            ["Veg Burger", "French Fries", "Coke", "Brownie"],
            ["Paneer Tikka Pizza", "Onion Rings", "Cold Coffee"],
        ],
        "non_veg": [
            ["Pepperoni Pizza", "Garlic Bread", "Chicken Wings (6 pcs)", "Coke"],
            ["Chicken Burger", "French Fries", "Coleslaw", "Pepsi"],
            ["Chicken Pasta Arabiata", "Garlic Bread", "Caesar Salad", "Iced Tea"],
            ["Chicken Wrap", "French Fries", "Brownie", "Sprite"],
        ]
    },
    "Street Food": {
        "veg": [
            ["Pav Bhaji", "Masala Chaas", "Jalebi"],
            ["Vada Pav", "Samosa (2 pcs)", "Hot Chai"],
            ["Momos Steamed Veg (6 pcs)", "Spring Roll (4 pcs)", "Sprite"],
            ["Kathi Roll Paneer", "Bhel Puri", "Coke"],
            ["Pani Puri", "Sev Puri", "Dahi Puri", "Masala Chaas"],
            ["Aloo Tikki", "Samosa (2 pcs)", "Hot Chai"],
        ],
        "non_veg": [
            ["Momos Steamed Chicken (6 pcs)", "Momos Fried Chicken (6 pcs)", "Coke"],
            ["Chicken Shawarma", "French Fries", "Pepsi"],
            ["Kathi Roll Chicken", "Egg Roll", "Thumbs Up"],
            ["Frankie Chicken", "Samosa (2 pcs)", "Sprite"],
        ]
    },
    "Mughlai": {
        "non_veg": [
            ["Chicken Korma", "Butter Naan", "Shami Kebab", "Phirni"],
            ["Mutton Korma", "Rumali Roti", "Green Salad", "Lassi Sweet"],
            ["Chicken Nihari", "Rumali Roti", "Galouti Kebab", "Kulfi"],
            ["Mutton Nihari", "Mughlai Paratha", "Phirni", "Masala Chaas"],
            ["Chicken Changezi", "Butter Naan", "Shami Kebab", "Pepsi"],
            ["Galouti Kebab", "Rumali Roti", "Kakori Kebab", "Gulab Jamun (2 pcs)"],
        ]
    },
    "Bengali": {
        "veg": [
            ["Luchi Aloor Dum", "Mishti Doi", "Rosogolla (2 pcs)"],
        ],
        "non_veg": [
            ["Fish Curry (Macher Jhol)", "Steamed Rice", "Papad (2 pcs)", "Mishti Doi"],
            ["Kosha Mangsho", "Steamed Rice", "Green Salad", "Rosogolla (2 pcs)"],
            ["Bengali Thali", "Mishti Doi", "Rosogolla (2 pcs)"],
            ["Chingri Malai Curry", "Steamed Rice", "Fish Fry (Bengali)", "Rasmalai (2 pcs)"],
        ]
    },
    "Rajasthani": {
        "veg": [
            ["Dal Baati Churma", "Gatte ki Sabzi", "Masala Chaas"],
            ["Pyaaz Kachori", "Mirchi Vada", "Hot Chai"],
            ["Ker Sangri", "Dal Baati Churma", "Lassi Sweet"],
        ],
        "non_veg": [
            ["Laal Maas", "Steamed Rice", "Onion Raita", "Lassi Salted"],
        ]
    },
}


# ──────────────────────────────────────────────────────────────────────
# CITY-SPECIFIC SPECIALTIES (boost probability for these in specific cities)
# ──────────────────────────────────────────────────────────────────────

CITY_SPECIALTIES = {
    "Mumbai": ["Pav Bhaji", "Vada Pav", "Chicken Shawarma", "Bombil Fry", "Misal Pav"],
    "Delhi": ["Chole Bhature", "Butter Chicken", "Momos Steamed Chicken (6 pcs)", "Aloo Paratha", "Kathi Roll Chicken"],
    "Bangalore": ["Masala Dosa", "Idli Vada Combo", "Filter Coffee", "Chicken Biryani"],
    "Hyderabad": ["Hyderabadi Chicken Biryani", "Hyderabadi Mutton Biryani", "Mirchi Ka Salan"],
    "Chennai": ["Masala Dosa", "Idli (2 pcs)", "Filter Coffee", "Chettinad Chicken", "Pongal"],
    "Kolkata": ["Fish Curry (Macher Jhol)", "Kosha Mangsho", "Rosogolla (2 pcs)", "Mishti Doi"],
    "Pune": ["Misal Pav", "Poha", "Kolhapuri Chicken", "Vada Pav"],
    "Jaipur": ["Dal Baati Churma", "Laal Maas", "Pyaaz Kachori", "Gatte ki Sabzi"],
    "Lucknow": ["Lucknowi Chicken Biryani", "Tunday Kebab", "Kakori Kebab", "Chicken Nihari"],
}


# ──────────────────────────────────────────────────────────────────────
# COLD START FALLBACK ITEMS (universally popular, safe recommendations)
# ──────────────────────────────────────────────────────────────────────

COLD_START_ITEMS = {
    "veg": [
        "Paneer Butter Masala", "Butter Naan", "Veg Biryani", "Masala Dosa",
        "Margherita Pizza", "Veg Fried Rice", "Chole Bhature", "Pav Bhaji",
        "Gobi Manchurian", "Dal Makhani",
    ],
    "non_veg": [
        "Chicken Biryani", "Butter Chicken", "Chicken Fried Rice",
        "Chicken Burger", "Tandoori Chicken", "Chilli Chicken",
        "Momos Steamed Chicken (6 pcs)", "Pepperoni Pizza",
    ],
    "universal_addons": [
        "Coke", "Pepsi", "Sprite", "Gulab Jamun (2 pcs)", "French Fries",
        "Garlic Bread", "Veg Raita", "Masala Chaas",
    ]
}


# ──────────────────────────────────────────────────────────────────────
# RESTAURANT NAME TEMPLATES (for realistic restaurant_id generation)
# ──────────────────────────────────────────────────────────────────────

RESTAURANT_PREFIXES = [
    "Royal", "Paradise", "Spice", "Golden", "Saffron", "Green", "Blue",
    "Om", "Annapurna", "Taj", "Mirchi", "Curry", "Tandoor", "Biryani",
    "Kebab", "Dosa", "Noodle", "Wok", "Pizza", "Burger", "Cafe",
    "Hotel", "Dhaba", "Kitchen", "Express", "Corner", "House", "Palace",
    "Garden", "Nest", "Bowl", "Plate", "Bites", "Flavors", "Aroma",
]

RESTAURANT_SUFFIXES = [
    "Kitchen", "House", "Palace", "Express", "Corner", "Junction",
    "Hub", "Point", "Zone", "Box", "Bowl", "Cafe", "Dhaba",
    "Garden", "Grill", "Lounge", "Den", "Bites", "Co.", "Hut",
]
