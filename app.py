"""
Zomathon: Interactive Cart Recommendation Demo (Streamlit)

Loads the trained LSTM model and provides a real-time interface where
users can build a cart and get next-item recommendations after each addition.

Usage:
    streamlit run app.py
"""

import os
import math
import numpy as np
import torch
import streamlit as st
from sklearn.preprocessing import StandardScaler

from model import ItemVocabulary, NextItemLSTM
from feature_engineering import (
    _contains_keyword,
    VEG_ITEM_KEYWORDS,
    BEVERAGE_KEYWORDS,
    DESSERT_KEYWORDS,
)
from knowledge_base.food_data import ALL_CUISINES, BEVERAGES, DESSERTS, SIDES

# ──────────────────────────────────────────────────────────────────────
# Page Config
# ──────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Zomathon — Next Bucket Recommender",
    page_icon="🍽️",
    layout="wide",
)

# ──────────────────────────────────────────────────────────────────────
# Custom CSS
# ──────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [class*="st-"] {
    font-family: 'Inter', sans-serif;
}

.main-header {
    background: linear-gradient(135deg, #e23744 0%, #ff6b6b 50%, #ff8e53 100%);
    padding: 1.5rem 2rem;
    border-radius: 16px;
    margin-bottom: 1.5rem;
    color: white;
    text-align: center;
}
.main-header h1 {
    margin: 0; font-size: 2rem; font-weight: 700;
}
.main-header p {
    margin: 0.3rem 0 0; opacity: 0.9; font-size: 0.95rem;
}

.cart-item {
    background: linear-gradient(135deg, #1a1a2e, #16213e);
    border: 1px solid #0f3460;
    border-radius: 12px;
    padding: 0.8rem 1rem;
    margin: 0.4rem 0;
    display: flex;
    justify-content: space-between;
    align-items: center;
    color: #e0e0e0;
}
.cart-item .item-name {
    font-weight: 500;
    font-size: 0.95rem;
}
.cart-item .item-price {
    color: #4ecca3;
    font-weight: 600;
}

.rec-card {
    background: linear-gradient(135deg, #0f3460, #1a1a2e);
    border: 1px solid #e23744;
    border-radius: 12px;
    padding: 1rem;
    margin: 0.5rem 0;
    transition: all 0.2s ease;
}
.rec-card:hover {
    border-color: #ff6b6b;
    box-shadow: 0 4px 15px rgba(226, 55, 68, 0.3);
}
.rec-card .rec-rank {
    color: #e23744;
    font-weight: 700;
    font-size: 1.1rem;
}
.rec-card .rec-name {
    font-weight: 600;
    font-size: 1rem;
    color: #ffffff;
}
.rec-card .rec-prob {
    color: #4ecca3;
    font-size: 0.85rem;
}

.metric-card {
    background: linear-gradient(135deg, #1a1a2e, #16213e);
    border: 1px solid #0f3460;
    border-radius: 12px;
    padding: 1rem;
    text-align: center;
}
.metric-card .value {
    font-size: 1.5rem;
    font-weight: 700;
    color: #4ecca3;
}
.metric-card .label {
    font-size: 0.8rem;
    color: #8d99ae;
    margin-top: 0.2rem;
}

.prob-bar {
    background: #1a1a2e;
    border-radius: 8px;
    height: 8px;
    overflow: hidden;
    margin-top: 4px;
}
.prob-bar-fill {
    height: 100%;
    border-radius: 8px;
    background: linear-gradient(90deg, #e23744, #ff6b6b);
}
</style>
""", unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────────────────
# Model Loading (cached)
# ──────────────────────────────────────────────────────────────────────

@st.cache_resource
def load_model(model_path: str = "output/lstm_model.pt"):
    """Load the trained LSTM model, vocabulary, and scaler."""
    if not os.path.exists(model_path):
        return None, None, None, None

    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)

    # Rebuild vocabulary
    vocab = ItemVocabulary()
    vocab.item2idx = checkpoint["vocab_item2idx"]
    vocab.idx2item = {int(k): v for k, v in checkpoint["vocab_idx2item"].items()}

    # Rebuild scaler
    scaler = StandardScaler()
    scaler.mean_ = np.array(checkpoint["scaler_mean"])
    scaler.scale_ = np.array(checkpoint["scaler_scale"])
    scaler.var_ = scaler.scale_ ** 2
    scaler.n_features_in_ = len(scaler.mean_)

    # Rebuild model
    context_columns = checkpoint["context_columns"]
    model = NextItemLSTM(
        vocab_size=vocab.size,
        embed_dim=checkpoint.get("embed_dim", 64),
        lstm_hidden=checkpoint.get("lstm_hidden", 128),
        lstm_layers=2,
        context_dim=len(context_columns),
        dropout=0.0,  # No dropout at inference
    )
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    return model, vocab, scaler, context_columns


def build_context(
    cart_items: list[str],
    cart_prices: list[float],
    city: str,
    preference: str,
    time_of_day: str,
    is_weekend: bool,
    user_avg_aov: float,
    user_total_orders: int,
    is_cold_user: bool,
    restaurant_rating: float,
    delivery_time_mins: int,
    discount_active: bool,
) -> dict:
    """Build the full context dict with all engineered features."""
    cart_value = sum(cart_prices)
    cart_size = max(len(cart_items), 1)

    time_hours = {"Breakfast": 8.5, "Lunch": 13.0, "Dinner": 20.0, "Late Night": 23.5}
    hour = time_hours.get(time_of_day, 13.0)

    city_tiers = {
        "Mumbai": 1, "Delhi": 1, "Bangalore": 1, "Hyderabad": 1,
        "Chennai": 1, "Kolkata": 1, "Pune": 2, "Jaipur": 2, "Lucknow": 2,
    }
    cuisine_codes = {
        "North Indian": 0, "South Indian": 1, "Chinese": 2, "Biryani": 3,
        "Mughlai": 4, "Street Food": 5, "Continental": 6, "Bengali": 7,
        "Rajasthani": 8, "Maharashtrian": 9, "Awadhi": 10, "Chettinad": 11,
        "Coastal": 12,
    }

    # Determine dominant cuisine
    cart_main_cuisine = "North Indian"
    for item_name in cart_items:
        for cuisine_key, cuisine_data in ALL_CUISINES.items():
            for food_item in cuisine_data["items"]:
                if food_item["name"] == item_name:
                    cart_main_cuisine = cuisine_key
                    break

    items_str = ",".join(cart_items)
    veg_count = sum(1 for item in cart_items if _contains_keyword(item, VEG_ITEM_KEYWORDS))

    ctx = {
        "cart_value": cart_value,
        "cart_size": cart_size,
        "user_avg_aov": user_avg_aov,
        "user_total_orders": user_total_orders,
        "is_cold_user": int(is_cold_user),
        "is_weekend": int(is_weekend),
        "discount_active": int(discount_active),
        "restaurant_rating": restaurant_rating,
        "delivery_time_mins": delivery_time_mins,
        # Engineered features
        "aov_deviation_ratio": (cart_value - user_avg_aov) / (user_avg_aov + 1e-6),
        "spend_momentum": cart_value / (cart_size + 1e-6),
        "cart_fill_ratio": cart_size / 6.0,
        "order_maturity_score": math.log1p(user_total_orders) / (math.log1p(200) + 1e-6),
        "price_elasticity_proxy": (cart_value / (cart_size + 1e-6)) / (user_avg_aov + 1e-6),
        "session_value_density": cart_value / ((cart_size + 1) ** 2),
        "cold_start_confidence": 1 - math.exp(-0.5 * user_total_orders),
        "budget_headroom": max(0, user_avg_aov * 1.3 - cart_value),
        "meal_time_sin": math.sin(2 * math.pi * hour / 24.0),
        "meal_time_cos": math.cos(2 * math.pi * hour / 24.0),
        "weekend_dinner_boost": int(is_weekend) * (1 if time_of_day == "Dinner" else 0),
        "veg_ratio_in_cart": veg_count / max(len(cart_items), 1),
        "is_beverage_present": int(_contains_keyword(items_str, BEVERAGE_KEYWORDS)),
        "is_dessert_present": int(_contains_keyword(items_str, DESSERT_KEYWORDS)),
        "cart_stage": 0 if cart_size <= 1 else (1 if cart_size == 2 else (2 if cart_size <= 4 else 3)),
        "city_tier": city_tiers.get(city, 2),
        "discount_value_interaction": int(discount_active) * cart_value,
        "item_count_log": math.log1p(cart_size),
        "restaurant_quality_score": restaurant_rating * math.log1p((1.0 / (delivery_time_mins + 1e-6)) * 100),
        "aov_city_percentile": 0.5,
        "cuisine_code": cuisine_codes.get(cart_main_cuisine, 0),
        "user_preference_encoded": 1 if preference == "Veg" else 0,
    }
    return ctx


def get_predictions(model, vocab, scaler, context_columns, cart_items, context_dict, k=8):
    """Run inference and return top-K predictions."""
    seq = torch.tensor(
        [vocab.encode(item) for item in cart_items], dtype=torch.long
    ).unsqueeze(0)
    seq_len = torch.tensor([len(cart_items)], dtype=torch.long)

    ctx_values = [float(context_dict.get(col, 0)) for col in context_columns]
    ctx = np.array([ctx_values])
    ctx = scaler.transform(ctx)
    ctx = torch.tensor(ctx, dtype=torch.float32)

    top_k_indices, top_k_probs = model.predict_top_k(seq, seq_len, ctx, k=k)
    top_k_indices = top_k_indices.cpu().numpy()[0]
    top_k_probs = top_k_probs.cpu().numpy()[0]

    results = []
    for idx, prob in zip(top_k_indices, top_k_probs):
        item_name = vocab.decode(int(idx))
        if item_name not in cart_items:  # Don't recommend items already in cart
            results.append({"item": item_name, "probability": float(prob)})
    return results


def get_item_price(item_name: str) -> float:
    """Look up a rough price for an item from the knowledge base."""
    for cuisine_data in ALL_CUISINES.values():
        for item in cuisine_data["items"]:
            if item["name"] == item_name:
                return float(sum(item["price"]) / 2)
    for item in BEVERAGES + DESSERTS + SIDES:
        if item["name"] == item_name:
            return float(sum(item["price"]) / 2)
    return 150.0  # default


def get_all_items(preference: str) -> list[str]:
    """Get all item names from knowledge base, filtered by preference."""
    items = set()
    for cuisine_data in ALL_CUISINES.values():
        for item in cuisine_data["items"]:
            if preference == "Veg" and not item["veg"]:
                continue
            items.add(item["name"])
    for item in BEVERAGES + DESSERTS + SIDES:
        if preference == "Veg" and not item["veg"]:
            continue
        items.add(item["name"])
    return sorted(items)


# ──────────────────────────────────────────────────────────────────────
# SESSION STATE INITIALIZATION
# ──────────────────────────────────────────────────────────────────────

if "cart_items" not in st.session_state:
    st.session_state.cart_items = []
if "cart_prices" not in st.session_state:
    st.session_state.cart_prices = []


# ──────────────────────────────────────────────────────────────────────
# LOAD MODEL
# ──────────────────────────────────────────────────────────────────────

model, vocab, scaler, context_columns = load_model()

if model is None:
    st.error("❌ Model not found! Run `python train.py` first to train the model.")
    st.stop()


# ──────────────────────────────────────────────────────────────────────
# HEADER
# ──────────────────────────────────────────────────────────────────────

st.markdown("""
<div class="main-header">
    <h1>🍽️ Zomathon — Next Bucket Recommender</h1>
    <p>Add items to your cart and get real-time AI-powered recommendations</p>
</div>
""", unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────────────────
# SIDEBAR — User Context
# ──────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("### 👤 User Profile")

    city = st.selectbox("City", [
        "Mumbai", "Delhi", "Bangalore", "Hyderabad", "Chennai",
        "Kolkata", "Pune", "Jaipur", "Lucknow",
    ], index=1)

    preference = st.radio("Food Preference", ["Non-Veg", "Veg"], horizontal=True)

    time_of_day = st.selectbox("Time of Day", [
        "Breakfast", "Lunch", "Dinner", "Late Night",
    ], index=1)

    is_weekend = st.checkbox("Weekend?", value=False)

    st.markdown("---")
    st.markdown("### 📊 User History")

    user_avg_aov = st.slider("Avg Order Value (₹)", 100, 1000, 400, step=50)
    user_total_orders = st.slider("Total Past Orders", 0, 200, 30)
    is_cold_user = user_total_orders <= 3

    if is_cold_user:
        st.info("🆕 **New User** — Will get popular/safe recommendations")

    st.markdown("---")
    st.markdown("### 🏪 Restaurant")

    restaurant_rating = st.slider("Restaurant Rating", 2.0, 5.0, 4.0, step=0.1)
    delivery_time = st.slider("Delivery Time (mins)", 15, 60, 30)
    discount_active = st.checkbox("Discount Active?", value=False)


# ──────────────────────────────────────────────────────────────────────
# MAIN AREA — Two columns: Cart + Recommendations
# ──────────────────────────────────────────────────────────────────────

col_cart, col_recs = st.columns([1, 1], gap="large")

# ── LEFT COLUMN: Cart ──
with col_cart:
    st.markdown("### 🛒 Your Cart")

    # Add item picker
    all_items = get_all_items(preference)
    selected_item = st.selectbox(
        "Search & add an item to cart",
        options=[""] + all_items,
        index=0,
        key="item_picker",
        placeholder="Type to search items...",
    )

    if selected_item and st.button("➕ Add to Cart", type="primary", use_container_width=True):
        price = get_item_price(selected_item)
        st.session_state.cart_items.append(selected_item)
        st.session_state.cart_prices.append(price)
        st.rerun()

    # Display cart
    if st.session_state.cart_items:
        total_value = sum(st.session_state.cart_prices)

        # Cart metrics
        m1, m2, m3 = st.columns(3)
        with m1:
            st.markdown(f"""<div class="metric-card">
                <div class="value">{len(st.session_state.cart_items)}</div>
                <div class="label">Items</div>
            </div>""", unsafe_allow_html=True)
        with m2:
            st.markdown(f"""<div class="metric-card">
                <div class="value">₹{total_value:.0f}</div>
                <div class="label">Cart Value</div>
            </div>""", unsafe_allow_html=True)
        with m3:
            avg_item = total_value / len(st.session_state.cart_items)
            st.markdown(f"""<div class="metric-card">
                <div class="value">₹{avg_item:.0f}</div>
                <div class="label">Avg/Item</div>
            </div>""", unsafe_allow_html=True)

        st.markdown("")

        # Cart items list
        for i, (item, price) in enumerate(zip(
            st.session_state.cart_items, st.session_state.cart_prices
        )):
            c1, c2, c3 = st.columns([5, 2, 1])
            with c1:
                st.markdown(f"**{i+1}. {item}**")
            with c2:
                st.markdown(f"₹{price:.0f}")
            with c3:
                if st.button("🗑️", key=f"del_{i}", help="Remove item"):
                    st.session_state.cart_items.pop(i)
                    st.session_state.cart_prices.pop(i)
                    st.rerun()

        st.markdown("---")
        if st.button("🗑️ Clear Cart", use_container_width=True):
            st.session_state.cart_items = []
            st.session_state.cart_prices = []
            st.rerun()
    else:
        st.markdown("*Your cart is empty. Add an item to get recommendations!*")


# ── RIGHT COLUMN: Recommendations ──
with col_recs:
    st.markdown("### 🔮 AI Recommendations")

    if st.session_state.cart_items:
        # Build context and get predictions
        context = build_context(
            cart_items=st.session_state.cart_items,
            cart_prices=st.session_state.cart_prices,
            city=city,
            preference=preference,
            time_of_day=time_of_day,
            is_weekend=is_weekend,
            user_avg_aov=user_avg_aov,
            user_total_orders=user_total_orders,
            is_cold_user=is_cold_user,
            restaurant_rating=restaurant_rating,
            delivery_time_mins=delivery_time,
            discount_active=discount_active,
        )

        predictions = get_predictions(
            model, vocab, scaler, context_columns,
            st.session_state.cart_items, context, k=12,
        )

        if predictions:
            st.markdown(f"*Based on your cart in **{city}** during **{time_of_day}**:*")

            for i, pred in enumerate(predictions[:8]):
                prob_pct = pred["probability"] * 100
                price = get_item_price(pred["item"])
                bar_width = min(prob_pct * 2, 100)

                c1, c2 = st.columns([4, 1])
                with c1:
                    st.markdown(f"""
                    <div class="rec-card">
                        <div style="display:flex; justify-content:space-between; align-items:center;">
                            <div>
                                <span class="rec-rank">#{i+1}</span>&nbsp;
                                <span class="rec-name">{pred["item"]}</span>
                            </div>
                            <span class="rec-prob">{prob_pct:.1f}% match</span>
                        </div>
                        <div class="prob-bar">
                            <div class="prob-bar-fill" style="width:{bar_width}%"></div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
                with c2:
                    if st.button(
                        f"Add ₹{price:.0f}",
                        key=f"rec_{i}",
                        use_container_width=True,
                    ):
                        st.session_state.cart_items.append(pred["item"])
                        st.session_state.cart_prices.append(price)
                        st.rerun()
        else:
            st.info("No recommendations available for this configuration.")
    else:
        st.markdown("""
        <div style="text-align:center; padding:3rem 1rem; color:#8d99ae;">
            <p style="font-size:3rem;">🛒</p>
            <p style="font-size:1.1rem;">Add an item to your cart to see<br/>AI-powered recommendations</p>
        </div>
        """, unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────────────────
# FOOTER — Model info
# ──────────────────────────────────────────────────────────────────────

st.markdown("---")
with st.expander("ℹ️ Model Details"):
    st.markdown(f"""
    - **Architecture**: Bidirectional LSTM (2 layers, 128 units) + context MLP
    - **Embeddings**: FastText-style (SVD on co-occurrence), dim=64
    - **Context Features**: {len(context_columns)} engineered features
    - **Vocabulary**: {vocab.size} items
    - **Device**: CPU (inference)
    """)

    if os.path.exists("output/evaluation_metrics.json"):
        import json
        with open("output/evaluation_metrics.json") as f:
            metrics = json.load(f)
        st.markdown("**Test Set Metrics:**")
        mc = st.columns(4)
        for i, (k, v) in enumerate(list(metrics.items())[:4]):
            with mc[i]:
                st.metric(k, f"{v:.3f}")
