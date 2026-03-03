"""
Web Research Agent for Zomathon Synthetic Data Pipeline.

Uses Serper API to search for real food/restaurant data from the web,
and Gemini to parse and structure the results. Enriches the knowledge base
with additional realistic food items, prices, and pairing data.
"""

import json
import time
import logging
import requests
from typing import Optional

import google.generativeai as genai
from tenacity import retry, stop_after_attempt, wait_exponential

import config

logger = logging.getLogger(__name__)


class WebResearchAgent:
    """
    Agent that researches real food delivery data via Serper API
    and uses Gemini to parse/structure the results.
    """

    def __init__(self):
        self.serper_api_key = config.SERPER_API_KEY
        self.serper_url = "https://google.serper.dev/search"

        # Initialize Gemini
        genai.configure(api_key=config.GEMINI_API_KEY)
        self.model = genai.GenerativeModel(config.GEMINI_MODEL)

        # Cache to avoid redundant searches
        self._search_cache = {}
        self._enriched_items = []

        logger.info("[WebResearchAgent] Initialized with Serper + Gemini")

    @retry(stop=stop_after_attempt(config.MAX_RETRIES), wait=wait_exponential(min=2, max=10))
    def _serper_search(self, query: str) -> Optional[dict]:
        """Execute a Serper API search and return results."""
        if query in self._search_cache:
            logger.debug(f"[WebResearchAgent] Cache hit for: {query}")
            return self._search_cache[query]

        headers = {
            "X-API-KEY": self.serper_api_key,
            "Content-Type": "application/json",
        }
        payload = {"q": query, "num": 10}

        try:
            response = requests.post(self.serper_url, headers=headers, json=payload, timeout=15)
            response.raise_for_status()
            result = response.json()
            self._search_cache[query] = result
            time.sleep(config.SERPER_DELAY_SECONDS)
            return result
        except requests.RequestException as e:
            logger.warning(f"[WebResearchAgent] Serper search failed for '{query}': {e}")
            raise

    @retry(stop=stop_after_attempt(config.MAX_RETRIES), wait=wait_exponential(min=2, max=10))
    def _gemini_parse(self, prompt: str) -> str:
        """Use Gemini to parse/structure web research data."""
        try:
            response = self.model.generate_content(
                prompt,
                generation_config=genai.types.GenerationConfig(
                    temperature=0.3,
                    max_output_tokens=2000,
                ),
            )
            time.sleep(config.API_DELAY_SECONDS)
            return response.text
        except Exception as e:
            logger.warning(f"[WebResearchAgent] Gemini parse failed: {e}")
            raise

    def research_city_food(self, city: str) -> list[dict]:
        """
        Research popular food items for a specific city via Serper,
        then use Gemini to extract structured food data.
        """
        queries = [
            f"most popular food delivery items in {city} India Zomato Swiggy 2024",
            f"best restaurants in {city} popular dishes menu",
            f"trending food orders {city} 2024",
        ]

        all_snippets = []
        for query in queries:
            try:
                result = self._serper_search(query)
                if result and "organic" in result:
                    for item in result["organic"][:5]:
                        snippet = item.get("snippet", "")
                        title = item.get("title", "")
                        all_snippets.append(f"{title}: {snippet}")
                if result and "knowledgeGraph" in result:
                    kg = result["knowledgeGraph"]
                    if "description" in kg:
                        all_snippets.append(kg["description"])
            except Exception as e:
                logger.warning(f"[WebResearchAgent] Search failed for '{query}': {e}")
                continue

        if not all_snippets:
            logger.info(f"[WebResearchAgent] No web data found for {city}, using knowledge base only")
            return []

        # Use Gemini to extract structured food items from snippets
        parse_prompt = f"""You are a food data extraction agent. From the following web search snippets about popular food in {city}, India, extract real food items that would be ordered on Zomato.

Web search snippets:
{chr(10).join(all_snippets[:15])}

Extract food items in this exact JSON format (output ONLY valid JSON array, no markdown):
[
    {{"name": "Item Name", "price_min": 100, "price_max": 250, "veg": true, "cuisine": "North Indian", "meal": ["Lunch", "Dinner"]}}
]

Rules:
- Only include food items that can be ordered on a food delivery app
- Prices should be realistic for {city} in INR
- Include cuisine category from: North Indian, South Indian, Chinese, Biryani, Mughlai, Continental, Street Food, Bengali, Rajasthani, Maharashtrian, Awadhi, Chettinad, Coastal
- Meal timing from: Breakfast, Lunch, Dinner, Late Night
- Mark veg as true/false correctly
- Extract 5-15 unique items
- Do NOT include restaurant names as food items"""

        try:
            parsed_text = self._gemini_parse(parse_prompt)
            # Clean up potential markdown formatting
            parsed_text = parsed_text.strip()
            if parsed_text.startswith("```"):
                parsed_text = parsed_text.split("\n", 1)[1] if "\n" in parsed_text else parsed_text
                if parsed_text.endswith("```"):
                    parsed_text = parsed_text[:-3]
                parsed_text = parsed_text.strip()

            items = json.loads(parsed_text)
            logger.info(f"[WebResearchAgent] Extracted {len(items)} items for {city}")
            return items
        except (json.JSONDecodeError, Exception) as e:
            logger.warning(f"[WebResearchAgent] Failed to parse Gemini output for {city}: {e}")
            return []

    def research_food_pairings(self, cuisine: str) -> list[list[str]]:
        """
        Research common food pairing chains for a given cuisine
        using Serper + Gemini.
        """
        query = f"popular {cuisine} food combos order together India Zomato what to order with"
        try:
            result = self._serper_search(query)
            snippets = []
            if result and "organic" in result:
                for item in result["organic"][:5]:
                    snippets.append(item.get("snippet", ""))

            if not snippets:
                return []

            parse_prompt = f"""You are a food pairing expert. From these web snippets about {cuisine} food combos in India, extract realistic food ordering sequences (what people order together on Zomato/Swiggy).

Snippets:
{chr(10).join(snippets)}

Output ONLY a valid JSON array of arrays, where each inner array is an ordering sequence (main item first, then add-ons):
[
    ["Main Item 1", "Side/Add-on 1", "Drink/Dessert"],
    ["Main Item 2", "Side 2", "Drink"]
]

Rules:
- Each sequence should have 3-5 items
- Start with the main dish, then sides, then drinks/desserts
- Use real Indian food item names
- 3-5 sequences total"""

            parsed_text = self._gemini_parse(parse_prompt)
            parsed_text = parsed_text.strip()
            if parsed_text.startswith("```"):
                parsed_text = parsed_text.split("\n", 1)[1] if "\n" in parsed_text else parsed_text
                if parsed_text.endswith("```"):
                    parsed_text = parsed_text[:-3]
                parsed_text = parsed_text.strip()

            chains = json.loads(parsed_text)
            logger.info(f"[WebResearchAgent] Found {len(chains)} pairing chains for {cuisine}")
            return chains
        except Exception as e:
            logger.warning(f"[WebResearchAgent] Pairing research failed for {cuisine}: {e}")
            return []

    def enrich_knowledge_base(self, cities: list[str] = None, cuisines: list[str] = None) -> dict:
        """
        Main method: Run web research for specified cities and cuisines,
        return enrichment data to be merged into the knowledge base.
        """
        if cities is None:
            cities = list(config.CITIES.keys())[:4]   # Top 4 cities by default
        if cuisines is None:
            cuisines = ["North Indian", "Biryani", "Chinese", "South Indian"]

        enrichment = {
            "city_items": {},
            "pairing_chains": {},
        }

        logger.info(f"[WebResearchAgent] Starting web research for {len(cities)} cities & {len(cuisines)} cuisines")

        for city in cities:
            items = self.research_city_food(city)
            if items:
                enrichment["city_items"][city] = items

        for cuisine in cuisines:
            chains = self.research_food_pairings(cuisine)
            if chains:
                enrichment["pairing_chains"][cuisine] = chains

        total_items = sum(len(v) for v in enrichment["city_items"].values())
        total_chains = sum(len(v) for v in enrichment["pairing_chains"].values())
        logger.info(f"[WebResearchAgent] Enrichment complete: {total_items} items, {total_chains} pairing chains")

        return enrichment
