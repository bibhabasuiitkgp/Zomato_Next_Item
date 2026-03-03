"""
Feature Engineering Pipeline for Zomathon LSTM Model.

Reads the synthetic CSV data and engineers 18+ derived features
with business-grounded formulas for AOV optimization, user behavior
modeling, and contextual recommendation scoring.

Usage:
    from feature_engineering import FeatureEngineer
    fe = FeatureEngineer("output/synthetic_data.csv")
    df = fe.run()
"""

import math
import logging
import pandas as pd
import numpy as np
from typing import Optional

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────────────
# Known item categories for feature derivation
# ──────────────────────────────────────────────────────────────────────

BEVERAGE_KEYWORDS = [
    "coke", "pepsi", "sprite", "thumbs up", "fanta", "limca",
    "chaas", "lassi", "soda", "water", "tea", "coffee", "iced tea",
    "fresh lime", "mineral water",
]

DESSERT_KEYWORDS = [
    "gulab jamun", "rasgulla", "rasmalai", "brownie", "pastry",
    "ice cream", "kulfi", "halwa", "phirni", "jalebi", "mishti doi",
    "rosogolla", "kheer",
]

SIDE_KEYWORDS = [
    "raita", "salad", "papad", "pickle", "salan", "onion rings",
    "coleslaw", "chutney", "sambar",
]

VEG_ITEM_KEYWORDS = [
    "paneer", "veg", "gobi", "aloo", "dal", "chole", "rajma",
    "mushroom", "mixed veg", "idli", "dosa", "uttapam", "pongal",
    "upma", "samosa", "pav bhaji", "bhel", "pani puri", "sev puri",
    "margherita", "farmhouse", "jalebi", "gulab jamun", "rasgulla",
    "rasmalai", "brownie", "pastry", "ice cream", "kulfi", "halwa",
    "lassi", "chaas", "sprite", "coke", "pepsi", "fanta", "limca",
    "thumbs up", "water", "tea", "coffee", "soda", "fresh lime",
    "iced tea", "raita", "salad", "papad", "pickle", "chutney",
    "poha", "sabudana", "misal pav", "thalipeeth", "puran poli",
]

# City tier mapping
CITY_TIERS = {
    "Mumbai": 1, "Delhi": 1, "Bangalore": 1, "Hyderabad": 1,
    "Chennai": 1, "Kolkata": 1, "Pune": 2, "Jaipur": 2, "Lucknow": 2,
}

# Time of day to approximate hour mapping (midpoint)
TIME_TO_HOUR = {
    "Breakfast": 8.5,
    "Lunch": 13.0,
    "Dinner": 20.0,
    "Late Night": 23.5,
}

# Cuisine code mapping for embedding
CUISINE_CODES = {
    "North Indian": 0, "South Indian": 1, "Chinese": 2, "Biryani": 3,
    "Mughlai": 4, "Street Food": 5, "Continental": 6, "Bengali": 7,
    "Rajasthani": 8, "Maharashtrian": 9, "Awadhi": 10, "Chettinad": 11,
    "Coastal": 12,
}


def _contains_keyword(text: str, keywords: list) -> bool:
    """Check if text contains any of the keywords (case insensitive)."""
    text_lower = text.lower()
    return any(kw in text_lower for kw in keywords)


class FeatureEngineer:
    """
    Feature engineering pipeline that transforms raw CSV data into
    model-ready features with 18+ derived business features.
    """

    def __init__(self, csv_path: str):
        self.csv_path = csv_path
        self.df: Optional[pd.DataFrame] = None
        self.engineered_df: Optional[pd.DataFrame] = None
        logger.info(f"[FeatureEngineer] Initialized with: {csv_path}")

    def load_data(self) -> pd.DataFrame:
        """Load and type-cast the CSV data."""
        self.df = pd.read_csv(self.csv_path, encoding="utf-8")

        # Type casting
        self.df["user_avg_aov"] = self.df["user_avg_aov"].astype(float)
        self.df["user_total_orders"] = self.df["user_total_orders"].astype(int)
        self.df["is_cold_user"] = self.df["is_cold_user"].astype(int)
        self.df["is_weekend"] = self.df["is_weekend"].astype(int)
        self.df["cart_size"] = self.df["cart_size"].astype(int)
        self.df["cart_value"] = self.df["cart_value"].astype(float)
        self.df["restaurant_rating"] = self.df["restaurant_rating"].astype(float)
        self.df["discount_active"] = self.df["discount_active"].astype(int)
        self.df["delivery_time_mins"] = self.df["delivery_time_mins"].astype(int)

        logger.info(f"[FeatureEngineer] Loaded {len(self.df)} rows, {len(self.df.columns)} columns")
        return self.df

    # ──────────────────────────────────────────────────────────────
    # FEATURE 1: AOV Deviation Ratio
    # How much current cart deviates from user's historical norm
    # Positive = spending more than usual (upsell worked)
    # Negative = spending less (more upsell headroom)
    # ──────────────────────────────────────────────────────────────
    def _fe_aov_deviation_ratio(self) -> pd.Series:
        return (self.df["cart_value"] - self.df["user_avg_aov"]) / (self.df["user_avg_aov"] + 1e-6)

    # ──────────────────────────────────────────────────────────────
    # FEATURE 2: Spend Momentum (avg spend per item so far)
    # High momentum = user is buying expensive items
    # Low momentum = user is price-sensitive
    # ──────────────────────────────────────────────────────────────
    def _fe_spend_momentum(self) -> pd.Series:
        return self.df["cart_value"] / (self.df["cart_size"] + 1e-6)

    # ──────────────────────────────────────────────────────────────
    # FEATURE 3: Cart Fill Ratio
    # How "full" the cart is relative to typical max in that city
    # Near 1.0 = cart almost complete, suggest quick add-ons only
    # ──────────────────────────────────────────────────────────────
    def _fe_cart_fill_ratio(self) -> pd.Series:
        max_cart_per_city = self.df.groupby("user_city")["cart_size"].transform("max")
        return self.df["cart_size"] / (max_cart_per_city + 1e-6)

    # ──────────────────────────────────────────────────────────────
    # FEATURE 4: Order Maturity Score (log-scaled experience)
    # Uses logarithmic scaling for diminishing returns on experience
    # Formula: log(1 + orders) / log(1 + max_orders)
    # ──────────────────────────────────────────────────────────────
    def _fe_order_maturity_score(self) -> pd.Series:
        max_orders = self.df["user_total_orders"].max()
        return np.log1p(self.df["user_total_orders"]) / (np.log1p(max_orders) + 1e-6)

    # ──────────────────────────────────────────────────────────────
    # FEATURE 5: Price Elasticity Proxy
    # Per-item spend relative to user's historical AOV
    # > 1 means user is spending more per item than their average
    # < 1 means bargain hunting behavior
    # ──────────────────────────────────────────────────────────────
    def _fe_price_elasticity_proxy(self) -> pd.Series:
        per_item = self.df["cart_value"] / (self.df["cart_size"] + 1e-6)
        return per_item / (self.df["user_avg_aov"] + 1e-6)

    # ──────────────────────────────────────────────────────────────
    # FEATURE 6: Session Value Density
    # cart_value / (cart_size + 1)^2
    # Models diminishing marginal value — as cart grows, each new
    # item adds less proportional value
    # ──────────────────────────────────────────────────────────────
    def _fe_session_value_density(self) -> pd.Series:
        return self.df["cart_value"] / ((self.df["cart_size"] + 1) ** 2)

    # ──────────────────────────────────────────────────────────────
    # FEATURE 7: Cold Start Confidence
    # Exponential confidence: 1 - e^(-0.5 * orders)
    # 0 for brand new users, saturates to ~1 after ~10 orders
    # ──────────────────────────────────────────────────────────────
    def _fe_cold_start_confidence(self) -> pd.Series:
        return 1 - np.exp(-0.5 * self.df["user_total_orders"])

    # ──────────────────────────────────────────────────────────────
    # FEATURE 8: Budget Headroom
    # Estimated remaining budget: max(0, AOV * 1.3 - cart_value)
    # High headroom = can suggest premium items
    # Low/zero = suggest cheap add-ons only
    # ──────────────────────────────────────────────────────────────
    def _fe_budget_headroom(self) -> pd.Series:
        return np.maximum(0, self.df["user_avg_aov"] * 1.3 - self.df["cart_value"])

    # ──────────────────────────────────────────────────────────────
    # FEATURE 9-10: Cyclical Meal Time Encoding
    # sin/cos encoding preserves cyclic proximity
    # (23:00 is close to 01:00, not far away)
    # ──────────────────────────────────────────────────────────────
    def _fe_meal_time_sin(self) -> pd.Series:
        hours = self.df["time_of_day"].map(TIME_TO_HOUR).fillna(13.0)
        return np.sin(2 * np.pi * hours / 24.0)

    def _fe_meal_time_cos(self) -> pd.Series:
        hours = self.df["time_of_day"].map(TIME_TO_HOUR).fillna(13.0)
        return np.cos(2 * np.pi * hours / 24.0)

    # ──────────────────────────────────────────────────────────────
    # FEATURE 11: Weekend × Dinner Interaction
    # Weekend dinners are peak spend occasions
    # ──────────────────────────────────────────────────────────────
    def _fe_weekend_dinner_boost(self) -> pd.Series:
        is_dinner = (self.df["time_of_day"] == "Dinner").astype(int)
        return self.df["is_weekend"] * is_dinner

    # ──────────────────────────────────────────────────────────────
    # FEATURE 12: Veg Ratio in Cart
    # Fraction of items in cart that are vegetarian
    # Even non-veg users might have veg-heavy carts sometimes
    # ──────────────────────────────────────────────────────────────
    def _fe_veg_ratio_in_cart(self) -> pd.Series:
        def compute_veg_ratio(items_str):
            items = items_str.split(",")
            veg_count = sum(1 for item in items if _contains_keyword(item, VEG_ITEM_KEYWORDS))
            return veg_count / max(len(items), 1)
        return self.df["items"].apply(compute_veg_ratio)

    # ──────────────────────────────────────────────────────────────
    # FEATURE 13: Is Beverage Present
    # If a drink is already in cart, skip drink recommendations
    # ──────────────────────────────────────────────────────────────
    def _fe_is_beverage_present(self) -> pd.Series:
        return self.df["items"].apply(
            lambda x: int(_contains_keyword(x, BEVERAGE_KEYWORDS))
        )

    # ──────────────────────────────────────────────────────────────
    # FEATURE 14: Is Dessert Present
    # If dessert already in cart, skip dessert recommendations
    # ──────────────────────────────────────────────────────────────
    def _fe_is_dessert_present(self) -> pd.Series:
        return self.df["items"].apply(
            lambda x: int(_contains_keyword(x, DESSERT_KEYWORDS))
        )

    # ──────────────────────────────────────────────────────────────
    # FEATURE 15: Cart Stage
    # Categorical stage of the cart building process
    # Different stages warrant different recommendation strategies
    # ──────────────────────────────────────────────────────────────
    def _fe_cart_stage(self) -> pd.Series:
        def stage(size):
            if size <= 1:
                return 0  # initial
            elif size == 2:
                return 1  # building
            elif size <= 4:
                return 2  # completing
            else:
                return 3  # full
        return self.df["cart_size"].apply(stage)

    # ──────────────────────────────────────────────────────────────
    # FEATURE 16: City Tier Encoded
    # Tier-1 cities have higher spend, different food preferences
    # ──────────────────────────────────────────────────────────────
    def _fe_city_tier(self) -> pd.Series:
        return self.df["user_city"].map(CITY_TIERS).fillna(2).astype(int)

    # ──────────────────────────────────────────────────────────────
    # FEATURE 17: Discount × Value Interaction
    # Impact of discount scales with cart value
    # Large carts with discounts have higher conversion potential
    # ──────────────────────────────────────────────────────────────
    def _fe_discount_value_interaction(self) -> pd.Series:
        return self.df["discount_active"] * self.df["cart_value"]

    # ──────────────────────────────────────────────────────────────
    # FEATURE 18: Item Count Log
    # Logarithmic cart size to reduce dominance of large carts
    # ──────────────────────────────────────────────────────────────
    def _fe_item_count_log(self) -> pd.Series:
        return np.log1p(self.df["cart_size"])

    # ──────────────────────────────────────────────────────────────
    # FEATURE 19: Restaurant Quality Score
    # Combined signal: rating × log(1 + delivery_speed_inv)
    # Good restaurants with fast delivery should weight recs differently
    # ──────────────────────────────────────────────────────────────
    def _fe_restaurant_quality_score(self) -> pd.Series:
        delivery_speed_inv = 1.0 / (self.df["delivery_time_mins"] + 1e-6)
        return self.df["restaurant_rating"] * np.log1p(delivery_speed_inv * 100)

    # ──────────────────────────────────────────────────────────────
    # FEATURE 20: AOV Percentile Rank (within city)
    # Where this user's AOV falls relative to city peers
    # ──────────────────────────────────────────────────────────────
    def _fe_aov_city_percentile(self) -> pd.Series:
        return self.df.groupby("user_city")["user_avg_aov"].rank(pct=True)

    # ──────────────────────────────────────────────────────────────
    # FEATURE 21: Cuisine Code (integer-encoded)
    # ──────────────────────────────────────────────────────────────
    def _fe_cuisine_code(self) -> pd.Series:
        return self.df["cart_main_cuisine"].map(CUISINE_CODES).fillna(0).astype(int)

    # ──────────────────────────────────────────────────────────────
    # FEATURE 22: User Preference Encoded
    # ──────────────────────────────────────────────────────────────
    def _fe_user_preference_encoded(self) -> pd.Series:
        return (self.df["user_preference"] == "Veg").astype(int)

    def run(self) -> pd.DataFrame:
        """Execute the full feature engineering pipeline."""
        if self.df is None:
            self.load_data()

        logger.info("[FeatureEngineer] Computing derived features...")

        self.df["aov_deviation_ratio"] = self._fe_aov_deviation_ratio()
        self.df["spend_momentum"] = self._fe_spend_momentum()
        self.df["cart_fill_ratio"] = self._fe_cart_fill_ratio()
        self.df["order_maturity_score"] = self._fe_order_maturity_score()
        self.df["price_elasticity_proxy"] = self._fe_price_elasticity_proxy()
        self.df["session_value_density"] = self._fe_session_value_density()
        self.df["cold_start_confidence"] = self._fe_cold_start_confidence()
        self.df["budget_headroom"] = self._fe_budget_headroom()
        self.df["meal_time_sin"] = self._fe_meal_time_sin()
        self.df["meal_time_cos"] = self._fe_meal_time_cos()
        self.df["weekend_dinner_boost"] = self._fe_weekend_dinner_boost()
        self.df["veg_ratio_in_cart"] = self._fe_veg_ratio_in_cart()
        self.df["is_beverage_present"] = self._fe_is_beverage_present()
        self.df["is_dessert_present"] = self._fe_is_dessert_present()
        self.df["cart_stage"] = self._fe_cart_stage()
        self.df["city_tier"] = self._fe_city_tier()
        self.df["discount_value_interaction"] = self._fe_discount_value_interaction()
        self.df["item_count_log"] = self._fe_item_count_log()
        self.df["restaurant_quality_score"] = self._fe_restaurant_quality_score()
        self.df["aov_city_percentile"] = self._fe_aov_city_percentile()
        self.df["cuisine_code"] = self._fe_cuisine_code()
        self.df["user_preference_encoded"] = self._fe_user_preference_encoded()

        self.engineered_df = self.df
        logger.info(f"[FeatureEngineer] Done — {len(self.df)} rows, {len(self.df.columns)} columns total")

        return self.df

    def get_contextual_feature_columns(self) -> list[str]:
        """Return the list of numeric contextual feature column names for the model."""
        return [
            "cart_value",
            "cart_size",
            "user_avg_aov",
            "user_total_orders",
            "is_cold_user",
            "is_weekend",
            "discount_active",
            "restaurant_rating",
            "delivery_time_mins",
            # Engineered features
            "aov_deviation_ratio",
            "spend_momentum",
            "cart_fill_ratio",
            "order_maturity_score",
            "price_elasticity_proxy",
            "session_value_density",
            "cold_start_confidence",
            "budget_headroom",
            "meal_time_sin",
            "meal_time_cos",
            "weekend_dinner_boost",
            "veg_ratio_in_cart",
            "is_beverage_present",
            "is_dessert_present",
            "cart_stage",
            "city_tier",
            "discount_value_interaction",
            "item_count_log",
            "restaurant_quality_score",
            "aov_city_percentile",
            "cuisine_code",
            "user_preference_encoded",
        ]


# ──────────────────────────────────────────────────────────────────────
# Standalone test
# ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    fe = FeatureEngineer("output/synthetic_data.csv")
    df = fe.run()
    print(f"\nDataset shape: {df.shape}")
    print(f"\nEngineered feature columns:")
    for col in fe.get_contextual_feature_columns():
        print(f"  {col}: min={df[col].min():.3f}, max={df[col].max():.3f}, mean={df[col].mean():.3f}")
    print(f"\nSample row (engineered features):")
    sample = df.iloc[0]
    for col in fe.get_contextual_feature_columns():
        print(f"  {col} = {sample[col]}")
