"""
Session Generator Agent for Zomathon Synthetic Data Pipeline.

Uses Gemini LLM to generate realistic food delivery sessions with
city-aware, time-aware, and user-preference-aware item sequences.
"""

import json
import time
import random
import logging
from typing import Optional

import google.generativeai as genai
from tenacity import retry, stop_after_attempt, wait_exponential

import config
from knowledge_base import food_data

logger = logging.getLogger(__name__)


class SessionGeneratorAgent:
    """
    Agent that uses Gemini to generate realistic food delivery sessions.
    Combines curated knowledge base data with LLM creativity for realistic output.
    """

    def __init__(self, enrichment_data: dict = None):
        genai.configure(api_key=config.GEMINI_API_KEY)
        self.model = genai.GenerativeModel(config.GEMINI_MODEL)
        self.enrichment_data = enrichment_data or {}
        self._item_price_cache = self._build_price_lookup()
        logger.info("[SessionGeneratorAgent] Initialized")

    def _build_price_lookup(self) -> dict:
        """Build a name -> price range lookup from the knowledge base."""
        lookup = {}
        for cuisine_data in food_data.ALL_CUISINES.values():
            for item in cuisine_data["items"]:
                lookup[item["name"]] = item["price"]
        for item in food_data.BEVERAGES:
            lookup[item["name"]] = item["price"]
        for item in food_data.DESSERTS:
            lookup[item["name"]] = item["price"]
        for item in food_data.SIDES:
            lookup[item["name"]] = item["price"]
        return lookup

    def _get_item_price(self, item_name: str, city: str) -> float:
        """Get a realistic price for an item, adjusted by city price multiplier."""
        multiplier = config.CITIES.get(city, {}).get("price_multiplier", 1.0)

        if item_name in self._item_price_cache:
            price_range = self._item_price_cache[item_name]
            base_price = random.randint(price_range[0], price_range[1])
        else:
            # Estimate price for unknown items
            base_price = random.randint(100, 300)

        return round(base_price * multiplier)

    def _sample_user_profile(self) -> dict:
        """Generate a random user profile with realistic distributions."""
        cities = list(config.CITIES.keys())
        weights = [config.CITIES[c]["weight"] for c in cities]
        city = random.choices(cities, weights=weights, k=1)[0]

        is_cold_user = random.random() < config.COLD_USER_PROBABILITY
        is_weekend = random.random() < config.WEEKEND_PROBABILITY

        # Veg/Non-veg preference
        user_preference = "Veg" if random.random() < config.VEG_PROBABILITY else "Non-Veg"

        # Time of day
        time_slots = list(config.TIME_OF_DAY.keys())
        time_weights = [config.TIME_OF_DAY[t]["weight"] for t in time_slots]
        time_of_day = random.choices(time_slots, weights=time_weights, k=1)[0]

        # AOV and order history
        if is_cold_user:
            user_total_orders = random.randint(0, config.COLD_USER_MAX_ORDERS)
            user_avg_aov = round(random.uniform(config.AOV_RANGE[0], config.AOV_RANGE[0] + 200), 2)
        else:
            user_total_orders = random.randint(config.COLD_USER_MAX_ORDERS + 1, config.TOTAL_ORDERS_RANGE[1])
            user_avg_aov = round(random.uniform(*config.AOV_RANGE), 2)

        # Cuisine preference based on city
        city_cuisines = config.CITIES[city]["popular_cuisines"]
        cart_main_cuisine = random.choice(city_cuisines)

        return {
            "user_city": city,
            "user_avg_aov": user_avg_aov,
            "user_total_orders": user_total_orders,
            "is_cold_user": 1 if is_cold_user else 0,
            "user_preference": user_preference,
            "time_of_day": time_of_day,
            "is_weekend": 1 if is_weekend else 0,
            "cart_main_cuisine": cart_main_cuisine,
        }

    def _get_knowledge_base_context(self, profile: dict) -> str:
        """Build context string from the knowledge base for the LLM prompt."""
        city = profile["user_city"]
        cuisine = profile["cart_main_cuisine"]
        pref = profile["user_preference"].lower()
        time_of_day = profile["time_of_day"]
        is_cold = profile["is_cold_user"]

        # Get relevant pairing chains
        relevant_chains = []
        if cuisine in food_data.PAIRING_CHAINS:
            chain_data = food_data.PAIRING_CHAINS[cuisine]
            if pref == "veg" and "veg" in chain_data:
                relevant_chains = chain_data["veg"][:3]
            elif pref == "non-veg" and "non_veg" in chain_data:
                relevant_chains = chain_data["non_veg"][:3]
            elif "non_veg" in chain_data:
                relevant_chains = chain_data["non_veg"][:3]
            elif "veg" in chain_data:
                relevant_chains = chain_data["veg"][:3]

        # Get city specialties
        specialties = food_data.CITY_SPECIALTIES.get(city, [])

        # Get cuisine items filtered by meal time
        cuisine_items = []
        if cuisine in food_data.ALL_CUISINES:
            for item in food_data.ALL_CUISINES[cuisine]["items"]:
                if time_of_day in item["meal"]:
                    if pref == "veg" and not item["veg"]:
                        continue
                    cuisine_items.append(item["name"])

        # Cold start items
        cold_items = []
        if is_cold:
            cold_key = "veg" if pref == "veg" else "non_veg"
            cold_items = food_data.COLD_START_ITEMS.get(cold_key, [])

        context = f"""Available {cuisine} items for {time_of_day}: {', '.join(cuisine_items[:15])}
City specialties for {city}: {', '.join(specialties[:5])}
Example ordering sequences: {json.dumps(relevant_chains[:3])}
Common beverages: {', '.join([b['name'] for b in food_data.BEVERAGES[:8]])}
Common desserts: {', '.join([d['name'] for d in food_data.DESSERTS[:6]])}
Common sides: {', '.join([s['name'] for s in food_data.SIDES[:6]])}"""

        if cold_items:
            context += f"\nPopular items for new users: {', '.join(cold_items[:6])}"

        # Add enrichment data if available
        if city in self.enrichment_data.get("city_items", {}):
            enriched = self.enrichment_data["city_items"][city]
            enriched_names = [i["name"] for i in enriched[:5]]
            context += f"\nTrending items in {city}: {', '.join(enriched_names)}"

        return context

    @retry(stop=stop_after_attempt(config.MAX_RETRIES), wait=wait_exponential(min=2, max=10))
    def generate_session(self, profile: dict = None) -> Optional[dict]:
        """
        Generate a single realistic food delivery session.

        Returns a dict with:
        - profile: user profile data
        - items: ordered list of item names (the cart sequence)
        - item_prices: corresponding prices
        """
        if profile is None:
            profile = self._sample_user_profile()

        city = profile["user_city"]
        cuisine = profile["cart_main_cuisine"]
        pref = profile["user_preference"]
        time_of_day = profile["time_of_day"]
        is_cold = profile["is_cold_user"]
        is_weekend = profile["is_weekend"]

        if is_cold:
            num_items = random.randint(*config.COLD_USER_CART_ITEMS_RANGE)
        else:
            num_items = random.randint(*config.CART_ITEMS_RANGE)

        kb_context = self._get_knowledge_base_context(profile)

        prompt = f"""You are a food ordering simulation agent for Zomato (India's food delivery platform). Generate a realistic sequence of items that a user would add to their cart, one by one.

USER PROFILE:
- City: {city}
- Food preference: {pref}
- Time of day: {time_of_day}
- Weekend: {"Yes" if is_weekend else "No"}
- {"New user (cold start) — stick to popular/safe items" if is_cold else f"Regular user — AOV ₹{profile['user_avg_aov']}, {profile['user_total_orders']} past orders"}
- Primary cuisine: {cuisine}

KNOWLEDGE BASE:
{kb_context}

INSTRUCTIONS:
Generate exactly {num_items} items in the ORDER the user would add them to cart.
- Start with the main dish(es)
- Then sides/accompaniments that go well with the main
- End with beverages or desserts
- Items should make culinary sense together
- Prices should be realistic for {city} (adjust for city tier)
- {"Stick to well-known, popular items only" if is_cold else "Can include city-specific or cuisine-specific items"}
- Items MUST match the user's {pref} preference strictly
- Items should be appropriate for {time_of_day}

OUTPUT FORMAT (respond with ONLY valid JSON, no markdown):
{{
    "items": [
        {{"name": "Item Name", "price": 250}},
        {{"name": "Item Name 2", "price": 80}}
    ],
    "restaurant_name": "Example Restaurant Name"
}}"""

        try:
            response = self.model.generate_content(
                prompt,
                generation_config=genai.types.GenerationConfig(
                    temperature=config.GENERATION_TEMPERATURE,
                    max_output_tokens=1000,
                ),
            )
            time.sleep(config.API_DELAY_SECONDS)

            text = response.text.strip()
            # Clean markdown formatting if present
            if text.startswith("```"):
                text = text.split("\n", 1)[1] if "\n" in text else text
                if text.endswith("```"):
                    text = text[:-3]
                text = text.strip()

            session_data = json.loads(text)

            items = session_data.get("items", [])
            restaurant_name = session_data.get("restaurant_name", "Unknown Restaurant")

            if not items or len(items) < 2:
                logger.warning("[SessionGeneratorAgent] Too few items generated, retrying")
                raise ValueError("Too few items")

            # Extract item names and prices
            item_names = [i["name"] for i in items]
            item_prices = []
            for i in items:
                price = i.get("price")
                if price is None or price <= 0:
                    price = self._get_item_price(i["name"], city)
                item_prices.append(price)

            return {
                "profile": profile,
                "items": item_names,
                "item_prices": item_prices,
                "restaurant_name": restaurant_name,
            }

        except (json.JSONDecodeError, KeyError, ValueError) as e:
            logger.warning(f"[SessionGeneratorAgent] Generation failed: {e}")
            raise
        except Exception as e:
            logger.error(f"[SessionGeneratorAgent] Unexpected error: {e}")
            raise

    def generate_session_fallback(self, profile: dict = None) -> dict:
        """
        Fallback session generation using only the knowledge base
        (no LLM call). Used when API calls fail or for speed.
        """
        if profile is None:
            profile = self._sample_user_profile()

        city = profile["user_city"]
        cuisine = profile["cart_main_cuisine"]
        pref = profile["user_preference"].lower()
        is_cold = profile["is_cold_user"]

        # Pick from pairing chains
        chains = food_data.PAIRING_CHAINS.get(cuisine, {})
        chain_key = "veg" if pref == "veg" else "non_veg"

        if chain_key in chains and chains[chain_key]:
            selected_chain = random.choice(chains[chain_key])
        elif "veg" in chains and chains["veg"]:
            selected_chain = random.choice(chains["veg"])
        else:
            # Pick from any available chain
            all_chains = []
            for c_data in food_data.PAIRING_CHAINS.values():
                if chain_key in c_data:
                    all_chains.extend(c_data[chain_key])
                elif "veg" in c_data:
                    all_chains.extend(c_data["veg"])
            selected_chain = random.choice(all_chains) if all_chains else ["Veg Biryani", "Coke"]

        # Potentially truncate for cold users
        if is_cold:
            max_items = random.randint(*config.COLD_USER_CART_ITEMS_RANGE)
            selected_chain = selected_chain[:max_items]

        item_prices = [self._get_item_price(item, city) for item in selected_chain]

        restaurant_prefix = random.choice(food_data.RESTAURANT_PREFIXES)
        restaurant_suffix = random.choice(food_data.RESTAURANT_SUFFIXES)
        restaurant_name = f"{restaurant_prefix} {restaurant_suffix}"

        return {
            "profile": profile,
            "items": selected_chain,
            "item_prices": item_prices,
            "restaurant_name": restaurant_name,
        }
