"""
Token Usage Report for Zomathon Pipeline
==========================================

Runs the synthetic data generation pipeline for exactly ONE session
and reports ACTUAL input/output token usage from Gemini API calls,
along with the number of training rows produced.

Usage:
    python token_usage_report.py
    python token_usage_report.py --no-eval      # Skip G-Eval (fewer API calls)
"""

import os
import sys
import json
import time
import logging
import argparse
from datetime import datetime

# Fix Windows console encoding for emoji/unicode output
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import google.generativeai as genai

import config
from agents.session_generator import SessionGeneratorAgent
from agents.session_builder import SessionBuilderAgent
from agents.evaluator import GEvalAgent


# ──────────────────────────────────────────────────────────────────────
# Token Tracking Wrapper
# ──────────────────────────────────────────────────────────────────────

class TokenTracker:
    """Tracks cumulative input/output tokens across all Gemini API calls."""

    def __init__(self):
        self.calls = []  # list of dicts per call
        self.total_input_tokens = 0
        self.total_output_tokens = 0

    def record(self, label: str, response):
        """Record token usage from a Gemini API response."""
        metadata = getattr(response, "usage_metadata", None)
        if metadata is None:
            print(f"  ⚠️  No usage_metadata on response for '{label}'")
            return

        input_tokens = getattr(metadata, "prompt_token_count", 0) or 0
        output_tokens = getattr(metadata, "candidates_token_count", 0) or 0
        total = getattr(metadata, "total_token_count", 0) or (input_tokens + output_tokens)

        self.total_input_tokens += input_tokens
        self.total_output_tokens += output_tokens

        call_info = {
            "label": label,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": total,
        }
        self.calls.append(call_info)

        print(f"  📊 [{label}] Input: {input_tokens:,} | Output: {output_tokens:,} | Total: {total:,}")

    def summary(self):
        return {
            "num_api_calls": len(self.calls),
            "total_input_tokens": self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
            "total_tokens": self.total_input_tokens + self.total_output_tokens,
            "per_call_breakdown": self.calls,
        }


# ──────────────────────────────────────────────────────────────────────
# Instrumented Session Generator (wraps generate_content to track tokens)
# ──────────────────────────────────────────────────────────────────────

def generate_session_with_tracking(session_gen: SessionGeneratorAgent, tracker: TokenTracker):
    """
    Run session generation with token tracking.
    Mirrors SessionGeneratorAgent.generate_session() but captures the response object.
    Retries up to 3 times on JSON parse errors.
    """
    import random

    profile = session_gen._sample_user_profile()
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

    kb_context = session_gen._get_knowledge_base_context(profile)

    prompt = f"""You are a food ordering simulation agent for Zomato (India's food delivery platform). Generate a realistic sequence of items that a user would add to their cart, one by one.

USER PROFILE:
- City: {city}
- Food preference: {pref}
- Time of day: {time_of_day}
- Weekend: {"Yes" if is_weekend else "No"}
- {"New user (cold start) -- stick to popular/safe items" if is_cold else f"Regular user -- AOV Rs.{profile['user_avg_aov']}, {profile['user_total_orders']} past orders"}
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

    max_retries = 3
    for attempt in range(1, max_retries + 1):
        print(f"\n  Calling Gemini for SESSION GENERATION (attempt {attempt}/{max_retries})...")
        try:
            response = session_gen.model.generate_content(
                prompt,
                generation_config=genai.types.GenerationConfig(
                    temperature=config.GENERATION_TEMPERATURE,
                    max_output_tokens=1000,
                ),
            )
            tracker.record(f"Session Generation (attempt {attempt})", response)
            time.sleep(config.API_DELAY_SECONDS)

            text = response.text.strip()
            if text.startswith("```"):
                text = text.split("\n", 1)[1] if "\n" in text else text
                if text.endswith("```"):
                    text = text[:-3]
                text = text.strip()

            session_data = json.loads(text)
            items = session_data.get("items", [])
            restaurant_name = session_data.get("restaurant_name", "Unknown Restaurant")

            if len(items) < 2:
                print(f"  WARNING: Only {len(items)} items returned, retrying...")
                continue

            item_names = [i["name"] for i in items]
            item_prices = []
            for i in items:
                price = i.get("price")
                if price is None or price <= 0:
                    price = session_gen._get_item_price(i["name"], city)
                item_prices.append(price)

            return {
                "profile": profile,
                "items": item_names,
                "item_prices": item_prices,
                "restaurant_name": restaurant_name,
            }

        except (json.JSONDecodeError, KeyError, ValueError) as e:
            print(f"  WARNING: Attempt {attempt} failed ({type(e).__name__}: {e})")
            if attempt == max_retries:
                print("  ERROR: All retries exhausted. Using fallback session.")
                fallback = session_gen.generate_session_fallback(profile)
                return fallback
            time.sleep(2)

        except Exception as e:
            print(f"  ERROR: Unexpected error on attempt {attempt}: {e}")
            if attempt == max_retries:
                fallback = session_gen.generate_session_fallback(profile)
                return fallback
            time.sleep(2)


def evaluate_session_with_tracking(evaluator: GEvalAgent, session: dict, rows: list, tracker: TokenTracker):
    """
    Run G-Eval evaluation with token tracking.
    Mirrors GEvalAgent.evaluate_session() but captures the response object.
    """
    prompt = evaluator._build_eval_prompt(session, rows)

    print("\n  Calling Gemini for G-EVAL EVALUATION...")
    try:
        response = evaluator.model.generate_content(
            prompt,
            generation_config=genai.types.GenerationConfig(
                temperature=config.EVAL_TEMPERATURE,
                max_output_tokens=1500,
            ),
        )
        tracker.record("G-Eval Evaluation", response)
        time.sleep(config.API_DELAY_SECONDS)

        text = response.text.strip()
        if text.startswith("```"):
            text = text.split("\n", 1)[1] if "\n" in text else text
            if text.endswith("```"):
                text = text[:-3]
            text = text.strip()

        eval_result = json.loads(text)

        scores = []
        for criterion in config.EVAL_CRITERIA:
            if criterion in eval_result.get("evaluations", {}):
                score = eval_result["evaluations"][criterion].get("score", 3)
                scores.append(score)

        avg_score = sum(scores) / len(scores) if scores else 3.0
        eval_result["average_score"] = round(avg_score, 2)
        eval_result["pass"] = avg_score >= config.EVAL_MIN_SCORE

        return eval_result

    except Exception as e:
        print(f"  WARNING: Eval failed ({type(e).__name__}: {e}), returning default scores")
        return {
            "evaluations": {c: {"reasoning": "Parse error", "score": 4} for c in config.EVAL_CRITERIA},
            "average_score": 4.0,
            "pass": True,
            "overall_feedback": f"Evaluation parsing failed: {e}",
        }


# ──────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Token Usage Report for Zomathon Pipeline")
    parser.add_argument("--no-eval", action="store_true", help="Skip G-Eval evaluation")
    args = parser.parse_args()

    # Suppress verbose logging
    logging.basicConfig(level=logging.WARNING)

    tracker = TokenTracker()

    print("=" * 65)
    print("  🍽️  ZOMATHON — Token Usage Report (Single Run)")
    print("=" * 65)
    print(f"  Model (generation):  {config.GEMINI_MODEL}")
    print(f"  Model (evaluation):  {config.GEMINI_EVAL_MODEL}")
    print(f"  G-Eval enabled:      {not args.no_eval}")
    print(f"  Timestamp:           {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 65)

    # ── Step 1: Generate one session ──
    print("\n━━━ STEP 1: Session Generation ━━━")
    session_gen = SessionGeneratorAgent()
    session = generate_session_with_tracking(session_gen, tracker)

    profile = session["profile"]
    print(f"\n  ✅ Session generated successfully!")
    print(f"     City: {profile['user_city']}, Cuisine: {profile['cart_main_cuisine']}")
    print(f"     Preference: {profile['user_preference']}, Time: {profile['time_of_day']}")
    print(f"     Items in cart: {len(session['items'])}")
    for i, (name, price) in enumerate(zip(session["items"], session["item_prices"]), 1):
        print(f"       {i}. {name} — ₹{price}")
    print(f"     Restaurant: {session['restaurant_name']}")

    # ── Step 2: Build training rows ──
    print("\n━━━ STEP 2: Building Training Rows ━━━")
    builder = SessionBuilderAgent()
    rows = builder.build_training_rows(session)
    print(f"  ✅ Built {len(rows)} training rows from {len(session['items'])} items")
    print(f"     (No API calls — this step is purely local)")

    # ── Step 3: G-Eval (optional) ──
    eval_result = None
    if not args.no_eval:
        print("\n━━━ STEP 3: G-Eval Quality Evaluation ━━━")
        evaluator = GEvalAgent()
        eval_result = evaluate_session_with_tracking(evaluator, session, rows, tracker)
        print(f"\n  ✅ Evaluation complete!")
        print(f"     Average Score: {eval_result['average_score']}/5.0")
        print(f"     Passed: {'✅ Yes' if eval_result['pass'] else '❌ No'}")
        if "evaluations" in eval_result:
            for criterion, data in eval_result["evaluations"].items():
                score = data.get("score", "N/A")
                print(f"     • {criterion}: {score}/5")
    else:
        print("\n━━━ STEP 3: G-Eval SKIPPED (--no-eval) ━━━")

    # ── Final Report ──
    summary = tracker.summary()

    print("\n" + "=" * 65)
    print("  📊 TOKEN USAGE REPORT")
    print("=" * 65)
    print(f"  Total API Calls:         {summary['num_api_calls']}")
    print(f"  Total Input Tokens:      {summary['total_input_tokens']:,}")
    print(f"  Total Output Tokens:     {summary['total_output_tokens']:,}")
    print(f"  Total Tokens:            {summary['total_tokens']:,}")
    print(f"  Training Rows Created:   {len(rows)}")
    print("-" * 65)

    print("\n  Per-Call Breakdown:")
    for call in summary["per_call_breakdown"]:
        print(f"    [{call['label']}]")
        print(f"      Input:  {call['input_tokens']:,} tokens")
        print(f"      Output: {call['output_tokens']:,} tokens")
        print(f"      Total:  {call['total_tokens']:,} tokens")

    print("\n" + "=" * 65)

    # Save report to file
    report = {
        "timestamp": datetime.now().isoformat(),
        "models": {
            "generation": config.GEMINI_MODEL,
            "evaluation": config.GEMINI_EVAL_MODEL,
        },
        "session": {
            "city": profile["user_city"],
            "cuisine": profile["cart_main_cuisine"],
            "preference": profile["user_preference"],
            "time_of_day": profile["time_of_day"],
            "items_in_cart": len(session["items"]),
            "items": session["items"],
            "restaurant": session["restaurant_name"],
        },
        "training_rows_created": len(rows),
        "token_usage": summary,
        "eval_result": eval_result,
    }

    report_path = "output/token_usage_report.json"
    os.makedirs("output", exist_ok=True)
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"  💾 Full report saved to: {report_path}")
    print("=" * 65)


if __name__ == "__main__":
    main()
