"""
Session Builder Agent for Zomathon Synthetic Data Pipeline.

Takes a generated session (user profile + item sequence) and expands it
into multiple training rows in the "next-item prediction" format.

Session: [Item1, Item2, Item3, Item4]
  → Row 1: items="Item1",                    next_recommendation="Item2"
  → Row 2: items="Item1,Item2",              next_recommendation="Item3"
  → Row 3: items="Item1,Item2,Item3",        next_recommendation="Item4"
"""

import uuid
import random
import hashlib
import logging

import config
from knowledge_base import food_data

logger = logging.getLogger(__name__)


class SessionBuilderAgent:
    """
    Agent that expands a session into training rows with all
    required features for the next-bucket recommender model.
    """

    def __init__(self):
        self._veg_item_lookup = self._build_veg_lookup()
        logger.info("[SessionBuilderAgent] Initialized")

    def _build_veg_lookup(self) -> dict:
        """Build item name -> veg/non-veg lookup."""
        lookup = {}
        for cuisine_data in food_data.ALL_CUISINES.values():
            for item in cuisine_data["items"]:
                lookup[item["name"]] = item["veg"]
        for item in food_data.BEVERAGES:
            lookup[item["name"]] = item["veg"]
        for item in food_data.DESSERTS:
            lookup[item["name"]] = item["veg"]
        for item in food_data.SIDES:
            lookup[item["name"]] = item["veg"]
        return lookup

    def _generate_session_id(self) -> str:
        """Generate unique session ID."""
        return f"sess_{uuid.uuid4().hex[:12]}"

    def _generate_user_id(self, city: str, index: int) -> str:
        """Generate deterministic-looking user ID."""
        seed = f"{city}_{index}_{random.randint(1000, 9999)}"
        return f"user_{hashlib.md5(seed.encode()).hexdigest()[:10]}"

    def _generate_restaurant_id(self, restaurant_name: str) -> str:
        """Generate restaurant ID from name."""
        return f"rest_{hashlib.md5(restaurant_name.encode()).hexdigest()[:8]}"

    def _compute_cart_value(self, prices: list) -> float:
        """Compute cumulative cart value."""
        return round(sum(prices), 2)

    def _determine_dominant_cuisine(self, items: list) -> str:
        """Determine the dominant cuisine from items in cart."""
        cuisine_counts = {}
        for item_name in items:
            for cuisine_key, cuisine_data in food_data.ALL_CUISINES.items():
                for food_item in cuisine_data["items"]:
                    if food_item["name"] == item_name:
                        cuisine_counts[cuisine_key] = cuisine_counts.get(cuisine_key, 0) + 1

        if cuisine_counts:
            return max(cuisine_counts, key=cuisine_counts.get)
        return "North Indian"  # default fallback

    def _generate_delivery_time(self, city: str) -> int:
        """Generate realistic delivery time for a city."""
        city_config = config.CITIES.get(city, {})
        time_range = city_config.get("avg_delivery_time", (25, 45))
        return random.randint(time_range[0], time_range[1])

    def _generate_restaurant_rating(self) -> float:
        """Generate realistic restaurant rating (skewed higher)."""
        # Most restaurants on Zomato are rated 3.5-4.5
        rating = random.triangular(3.0, 5.0, 4.0)
        return round(rating, 1)

    def build_training_rows(self, session: dict) -> list[dict]:
        """
        Expand a single session into multiple training rows.

        Args:
            session: dict with keys: profile, items, item_prices, restaurant_name

        Returns:
            List of training row dicts, one per item transition.
        """
        profile = session["profile"]
        items = session["items"]
        prices = session["item_prices"]
        restaurant_name = session["restaurant_name"]

        if len(items) < 2:
            logger.warning("[SessionBuilderAgent] Session has < 2 items, skipping")
            return []

        session_id = self._generate_session_id()
        user_id = self._generate_user_id(profile["user_city"], random.randint(1, 100000))
        restaurant_id = self._generate_restaurant_id(restaurant_name)
        restaurant_rating = self._generate_restaurant_rating()
        delivery_time = self._generate_delivery_time(profile["user_city"])
        discount_active = 1 if random.random() < 0.3 else 0  # 30% chance of discount

        rows = []
        for i in range(len(items) - 1):
            # Items accumulated so far (1-indexed: first item, then first two, etc.)
            current_items = items[:i + 1]
            current_prices = prices[:i + 1]
            next_item = items[i + 1]

            row = {
                # Session & User identifiers
                "session_id": session_id,
                "user_id": user_id,

                # User features
                "user_city": profile["user_city"],
                "user_avg_aov": profile["user_avg_aov"],
                "user_total_orders": profile["user_total_orders"],
                "is_cold_user": profile["is_cold_user"],
                "user_preference": profile["user_preference"],

                # Temporal features
                "time_of_day": profile["time_of_day"],
                "is_weekend": profile["is_weekend"],

                # Cart features (dynamic, changes per row)
                "cart_size": len(current_items),
                "cart_value": self._compute_cart_value(current_prices),
                "cart_main_cuisine": self._determine_dominant_cuisine(current_items),

                # Item sequence (the key feature)
                "items": ",".join(current_items),
                "item_prices": ",".join(str(p) for p in current_prices),

                # Target
                "next_recommendation": next_item,

                # Additional context features
                "restaurant_id": restaurant_id,
                "restaurant_rating": restaurant_rating,
                "discount_active": discount_active,
                "delivery_time_mins": delivery_time,

                # Evaluation placeholder
                "eval_score": None,
            }
            rows.append(row)

        logger.debug(f"[SessionBuilderAgent] Built {len(rows)} rows from {len(items)} items")
        return rows
