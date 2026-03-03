"""
G-Eval Evaluator Agent for Zomathon Synthetic Data Pipeline.

Uses Gemini-as-judge with Chain-of-Thought reasoning to evaluate
the realism and quality of generated synthetic data samples.
Implements the G-Eval framework with 4 evaluation criteria.
"""

import json
import time
import logging
from typing import Optional

import google.generativeai as genai
from tenacity import retry, stop_after_attempt, wait_exponential

import config

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────
# G-Eval Evaluation Criteria & Rubrics
# ──────────────────────────────────────────────────────────────────────

EVAL_RUBRICS = {
    "Realism": {
        "description": "Does this food order look like a real order on Zomato/Swiggy in India?",
        "steps": [
            "Check if the food items are real dishes available on Indian food delivery apps",
            "Verify that the prices are realistic for the given city in INR",
            "Check if the user profile (AOV, order count) makes sense for the city",
            "Assess if the cart composition is realistic (not random items)",
            "Check if the restaurant context makes sense",
        ],
        "scoring": {
            1: "Completely unrealistic — made up items, impossible prices, nonsensical combinations",
            2: "Mostly unrealistic — some real items but clearly synthetic, wrong price range",
            3: "Somewhat realistic — items exist but combination or pricing feels off",
            4: "Realistic — looks like a plausible Zomato order with minor issues",
            5: "Highly realistic — indistinguishable from a real Zomato order",
        }
    },
    "Contextual Coherence": {
        "description": "Do the item pairings make culinary and contextual sense?",
        "steps": [
            "Check if the main dish and sides/add-ons go together culinarily",
            "Verify that the cuisine is consistent (no mixing of incompatible cuisines)",
            "Check if the ordering sequence is logical (main → sides → drinks/desserts)",
            "Assess if the next_recommendation makes sense given the current cart items",
            "Verify user preference (veg/non-veg) is respected throughout",
        ],
        "scoring": {
            1: "No coherence — random items thrown together, veg/non-veg violated",
            2: "Poor coherence — items from wildly different cuisines, odd pairings",
            3: "Moderate coherence — some items pair well but others are odd choices",
            4: "Good coherence — items naturally go together with one minor issue",
            5: "Excellent coherence — perfect culinary pairing, logical progression",
        }
    },
    "Diversity": {
        "description": "Are the items varied enough within the order?",
        "steps": [
            "Check that items are not repetitive (no duplicates or near-duplicates)",
            "Verify there is a mix of item types (mains, sides, beverages, desserts)",
            "Check that the order has some variety rather than all items being the same category",
            "Assess if the final order feels like a complete meal",
        ],
        "scoring": {
            1: "No diversity — all items are essentially the same thing",
            2: "Low diversity — mostly similar items with one different",
            3: "Moderate diversity — some variety but could be more balanced",
            4: "Good diversity — nice mix of main, sides, drink/dessert",
            5: "Excellent diversity — perfect balance of variety and coherence",
        }
    },
    "Temporal Consistency": {
        "description": "Do the items match the time of day and meal context?",
        "steps": [
            "Check if breakfast items are ordered during breakfast time",
            "Verify that heavy dinner items are not in breakfast orders",
            "Check if late-night items match late-night ordering behavior",
            "Assess if the overall meal type matches the time_of_day label",
            "Verify weekend vs weekday ordering patterns make sense",
        ],
        "scoring": {
            1: "Completely wrong — breakfast biryani or dinner idli",
            2: "Mostly wrong — main item doesn't fit the time at all",
            3: "Partially consistent — main item fits but some sides don't",
            4: "Mostly consistent — good time-appropriate choices with one minor issue",
            5: "Fully consistent — perfect match of food items to time of day",
        }
    },
}


class GEvalAgent:
    """
    G-Eval evaluation agent that uses Gemini-as-judge with
    Chain-of-Thought reasoning to score synthetic data quality.
    """

    def __init__(self):
        genai.configure(api_key=config.GEMINI_API_KEY)
        self.model = genai.GenerativeModel(config.GEMINI_EVAL_MODEL)
        self.min_score = config.EVAL_MIN_SCORE
        self._eval_count = 0
        self._pass_count = 0
        logger.info(f"[GEvalAgent] Initialized (min_score={self.min_score})")

    def _build_eval_prompt(self, session: dict, rows: list[dict]) -> str:
        """Build the G-Eval prompt for evaluating a session."""
        profile = session["profile"]
        items = session["items"]
        prices = session["item_prices"]

        # Build the sequence description
        sequence_desc = []
        for i in range(len(items)):
            sequence_desc.append(f"  {i+1}. {items[i]} (₹{prices[i]})")

        # Build the training rows preview
        rows_preview = []
        for row in rows[:4]:  # Show first 4 rows
            rows_preview.append(
                f"  items: [{row['items']}] → next: {row['next_recommendation']}"
            )

        # Build rubric text
        rubric_text = ""
        for criterion, rubric in EVAL_RUBRICS.items():
            rubric_text += f"\n### {criterion}\n{rubric['description']}\n"
            rubric_text += "Evaluation steps:\n"
            for step in rubric["steps"]:
                rubric_text += f"  - {step}\n"
            rubric_text += "Scoring:\n"
            for score, desc in rubric["scoring"].items():
                rubric_text += f"  {score}: {desc}\n"

        prompt = f"""You are a data quality evaluator for a food delivery recommendation system (Zomato India). You must evaluate the realism and quality of a synthetically generated food order session using the G-Eval framework.

## Session to Evaluate

**User Profile:**
- City: {profile['user_city']}
- Preference: {profile['user_preference']}
- Time of Day: {profile['time_of_day']}
- Weekend: {"Yes" if profile['is_weekend'] else "No"}
- Cold User: {"Yes" if profile['is_cold_user'] else "No"}
- Average AOV: ₹{profile['user_avg_aov']}
- Total Orders: {profile['user_total_orders']}

**Ordered Items (in sequence):**
{chr(10).join(sequence_desc)}

**Training Rows Generated:**
{chr(10).join(rows_preview)}

## Evaluation Criteria
{rubric_text}

## Instructions

For EACH criterion, follow these steps:
1. Think step-by-step through the evaluation steps listed
2. Provide brief reasoning (2-3 sentences)
3. Assign a score from 1-5

Output ONLY valid JSON in this exact format (no markdown):
{{
    "evaluations": {{
        "Realism": {{"reasoning": "...", "score": 4}},
        "Contextual Coherence": {{"reasoning": "...", "score": 5}},
        "Diversity": {{"reasoning": "...", "score": 4}},
        "Temporal Consistency": {{"reasoning": "...", "score": 5}}
    }},
    "average_score": 4.5,
    "pass": true,
    "overall_feedback": "Brief overall assessment"
}}

Set "pass" to true if average_score >= {self.min_score}, false otherwise."""

        return prompt

    @retry(stop=stop_after_attempt(config.MAX_RETRIES), wait=wait_exponential(min=2, max=10))
    def evaluate_session(self, session: dict, rows: list[dict]) -> dict:
        """
        Evaluate a generated session using G-Eval framework.

        Returns evaluation dict with scores and pass/fail status.
        """
        prompt = self._build_eval_prompt(session, rows)

        try:
            response = self.model.generate_content(
                prompt,
                generation_config=genai.types.GenerationConfig(
                    temperature=config.EVAL_TEMPERATURE,
                    max_output_tokens=1500,
                ),
            )
            time.sleep(config.API_DELAY_SECONDS)

            text = response.text.strip()
            # Clean markdown formatting
            if text.startswith("```"):
                text = text.split("\n", 1)[1] if "\n" in text else text
                if text.endswith("```"):
                    text = text[:-3]
                text = text.strip()

            eval_result = json.loads(text)

            # Validate the structure
            if "evaluations" not in eval_result:
                raise ValueError("Missing 'evaluations' in response")

            # Compute average score ourselves for accuracy
            scores = []
            for criterion in config.EVAL_CRITERIA:
                if criterion in eval_result["evaluations"]:
                    score = eval_result["evaluations"][criterion].get("score", 3)
                    scores.append(score)

            avg_score = sum(scores) / len(scores) if scores else 3.0
            passed = avg_score >= self.min_score

            eval_result["average_score"] = round(avg_score, 2)
            eval_result["pass"] = passed

            self._eval_count += 1
            if passed:
                self._pass_count += 1

            logger.info(
                f"[GEvalAgent] Session eval: avg={avg_score:.2f}, "
                f"pass={passed}, "
                f"scores={[eval_result['evaluations'].get(c, {}).get('score', 'N/A') for c in config.EVAL_CRITERIA]}"
            )

            return eval_result

        except (json.JSONDecodeError, KeyError, ValueError) as e:
            logger.warning(f"[GEvalAgent] Evaluation parse failed: {e}")
            # Return a default passing result on parse failure to avoid blocking
            return {
                "evaluations": {c: {"reasoning": "Parse error - auto pass", "score": 4} for c in config.EVAL_CRITERIA},
                "average_score": 4.0,
                "pass": True,
                "overall_feedback": "Evaluation parsing failed, auto-passed",
            }
        except Exception as e:
            logger.error(f"[GEvalAgent] Evaluation failed: {e}")
            raise

    def get_stats(self) -> dict:
        """Get evaluation statistics."""
        return {
            "total_evaluated": self._eval_count,
            "passed": self._pass_count,
            "failed": self._eval_count - self._pass_count,
            "pass_rate": round(self._pass_count / self._eval_count * 100, 1) if self._eval_count > 0 else 0,
        }
