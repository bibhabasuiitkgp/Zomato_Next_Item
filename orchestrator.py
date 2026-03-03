"""
Pipeline Orchestrator for Zomathon Synthetic Data Pipeline.

Coordinates all agents (Web Research, Session Generator, Session Builder, G-Eval)
in the main generation loop. Manages retry logic, output appending, and progress tracking.
"""

import os
import json
import time
import logging
from typing import Optional

from tqdm import tqdm

import config
from agents.web_research_agent import WebResearchAgent
from agents.session_generator import SessionGeneratorAgent
from agents.session_builder import SessionBuilderAgent
from agents.evaluator import GEvalAgent

logger = logging.getLogger(__name__)


class PipelineOrchestrator:
    """
    Main orchestrator that coordinates all agents to generate
    synthetic training data for the Next Bucket recommender.
    """

    def __init__(self, eval_enabled: bool = True, enrich_kb: bool = False):
        self.eval_enabled = eval_enabled
        self.enrich_kb = enrich_kb

        # Initialize agents
        self.web_agent = None
        self.enrichment_data = {}

        if self.enrich_kb:
            logger.info("[Orchestrator] Initializing Web Research Agent...")
            self.web_agent = WebResearchAgent()

        self.session_builder = SessionBuilderAgent()

        if self.eval_enabled:
            logger.info("[Orchestrator] Initializing G-Eval Agent...")
            self.evaluator = GEvalAgent()
        else:
            self.evaluator = None

        # Stats
        self.stats = {
            "total_sessions_attempted": 0,
            "total_sessions_passed": 0,
            "total_sessions_failed": 0,
            "total_rows_generated": 0,
            "fallback_used": 0,
            "eval_retries": 0,
        }

        logger.info(
            f"[Orchestrator] Initialized | eval={'ON' if eval_enabled else 'OFF'} | "
            f"enrich={'ON' if enrich_kb else 'OFF'}"
        )

    def _run_web_research(self):
        """Phase 1: Enrich knowledge base via web research."""
        if not self.web_agent:
            return

        logger.info("[Orchestrator] === Phase 1: Web Research ===")
        print("\n🔍 Phase 1: Enriching knowledge base via web research...")

        try:
            self.enrichment_data = self.web_agent.enrich_knowledge_base()
            city_count = len(self.enrichment_data.get("city_items", {}))
            chain_count = len(self.enrichment_data.get("pairing_chains", {}))
            print(f"   ✅ Enriched with data from {city_count} cities and {chain_count} cuisine chains")
        except Exception as e:
            logger.warning(f"[Orchestrator] Web research failed, continuing with base KB: {e}")
            print(f"   ⚠️  Web research failed ({e}), continuing with curated knowledge base")

    def _generate_single_session(self, session_generator: SessionGeneratorAgent) -> Optional[dict]:
        """Generate a single session, with fallback on failure."""
        try:
            session = session_generator.generate_session()
            return session
        except Exception as e:
            logger.warning(f"[Orchestrator] LLM generation failed, using fallback: {e}")
            self.stats["fallback_used"] += 1
            try:
                return session_generator.generate_session_fallback()
            except Exception as e2:
                logger.error(f"[Orchestrator] Fallback also failed: {e2}")
                return None

    def _evaluate_and_decide(self, session: dict, rows: list[dict]) -> tuple[bool, Optional[dict]]:
        """Evaluate a session and return (passed, eval_result)."""
        if not self.eval_enabled or not self.evaluator:
            return True, None

        try:
            eval_result = self.evaluator.evaluate_session(session, rows)
            return eval_result.get("pass", True), eval_result
        except Exception as e:
            logger.warning(f"[Orchestrator] Evaluation failed, auto-passing: {e}")
            return True, None

    def _append_to_output(self, rows: list[dict], output_path: str, eval_result: Optional[dict] = None):
        """Append rows to the output JSON file."""
        # Set eval score on rows if available
        if eval_result:
            avg_score = eval_result.get("average_score", None)
            for row in rows:
                row["eval_score"] = avg_score

        # Read existing data
        existing_data = []
        if os.path.exists(output_path):
            try:
                with open(output_path, "r", encoding="utf-8") as f:
                    existing_data = json.load(f)
            except (json.JSONDecodeError, IOError):
                existing_data = []

        # Append new rows
        existing_data.extend(rows)

        # Write back
        os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(existing_data, f, indent=2, ensure_ascii=False)

    def run(self, num_samples: int, output_path: str = None) -> dict:
        """
        Main pipeline execution.

        Args:
            num_samples: Number of sessions to generate (each produces 2-6 rows)
            output_path: Path to output JSON file

        Returns:
            Pipeline statistics dict
        """
        if output_path is None:
            output_path = config.DEFAULT_OUTPUT_PATH

        # Clear output file for fresh run
        os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump([], f)

        print("\n" + "=" * 70)
        print("  🍽️  ZOMATHON — Synthetic Data Generation Pipeline")
        print("=" * 70)
        print(f"  Sessions to generate : {num_samples}")
        print(f"  G-Eval evaluation    : {'✅ ON' if self.eval_enabled else '❌ OFF'}")
        print(f"  Web Research enrich  : {'✅ ON' if self.enrich_kb else '❌ OFF'}")
        print(f"  Output path          : {output_path}")
        print("=" * 70)

        # Phase 1: Web Research (optional)
        if self.enrich_kb:
            self._run_web_research()

        # Initialize session generator with enrichment data
        logger.info("[Orchestrator] Initializing Session Generator Agent...")
        session_generator = SessionGeneratorAgent(enrichment_data=self.enrichment_data)

        # Phase 2: Main Generation Loop
        print(f"\n🚀 Phase 2: Generating {num_samples} sessions...")
        if self.eval_enabled:
            print(f"   (with G-Eval quality gate, min score: {config.EVAL_MIN_SCORE}/5)")

        progress_bar = tqdm(
            total=num_samples,
            desc="Generating sessions",
            unit="session",
            bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]",
        )

        sessions_completed = 0
        consecutive_failures = 0
        max_consecutive_failures = 10

        while sessions_completed < num_samples:
            self.stats["total_sessions_attempted"] += 1

            # Generate session
            session = self._generate_single_session(session_generator)
            if session is None:
                consecutive_failures += 1
                if consecutive_failures >= max_consecutive_failures:
                    logger.error("[Orchestrator] Too many consecutive failures, stopping")
                    print(f"\n❌ Too many consecutive failures ({max_consecutive_failures}), stopping early")
                    break
                continue

            consecutive_failures = 0

            # Build training rows
            rows = self.session_builder.build_training_rows(session)
            if not rows:
                continue

            # Evaluate (if enabled)
            retries = 0
            passed = False
            eval_result = None

            while retries <= config.EVAL_MAX_RETRIES:
                passed, eval_result = self._evaluate_and_decide(session, rows)

                if passed:
                    break

                # Failed evaluation — regenerate
                retries += 1
                self.stats["eval_retries"] += 1
                logger.info(f"[Orchestrator] Session failed eval (attempt {retries}/{config.EVAL_MAX_RETRIES}), regenerating")

                session = self._generate_single_session(session_generator)
                if session is None:
                    break
                rows = self.session_builder.build_training_rows(session)
                if not rows:
                    break

            if passed and rows:
                # Append to output
                self._append_to_output(rows, output_path, eval_result)
                self.stats["total_sessions_passed"] += 1
                self.stats["total_rows_generated"] += len(rows)
                sessions_completed += 1
                progress_bar.update(1)

                # Update description with running stats
                avg_rows = self.stats["total_rows_generated"] / sessions_completed
                progress_bar.set_postfix({
                    "rows": self.stats["total_rows_generated"],
                    "avg_rows/sess": f"{avg_rows:.1f}",
                })
            else:
                self.stats["total_sessions_failed"] += 1

        progress_bar.close()

        # Phase 3: Summary
        self._print_summary(output_path)

        return self.stats

    def _print_summary(self, output_path: str):
        """Print final pipeline summary."""
        print("\n" + "=" * 70)
        print("  📊 Pipeline Summary")
        print("=" * 70)
        print(f"  Sessions attempted   : {self.stats['total_sessions_attempted']}")
        print(f"  Sessions passed      : {self.stats['total_sessions_passed']}")
        print(f"  Sessions failed      : {self.stats['total_sessions_failed']}")
        print(f"  Fallback used        : {self.stats['fallback_used']} times")
        print(f"  Total training rows  : {self.stats['total_rows_generated']}")
        if self.stats['total_sessions_passed'] > 0:
            avg = self.stats['total_rows_generated'] / self.stats['total_sessions_passed']
            print(f"  Avg rows per session : {avg:.1f}")

        if self.eval_enabled and self.evaluator:
            eval_stats = self.evaluator.get_stats()
            print(f"\n  📋 G-Eval Statistics:")
            print(f"  Total evaluated      : {eval_stats['total_evaluated']}")
            print(f"  Passed               : {eval_stats['passed']}")
            print(f"  Failed               : {eval_stats['failed']}")
            print(f"  Pass rate            : {eval_stats['pass_rate']}%")
            print(f"  Eval retries         : {self.stats['eval_retries']}")

        print(f"\n  📁 Output saved to: {output_path}")

        # Also read and show data stats
        try:
            with open(output_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if data:
                cities = set(r.get("user_city", "") for r in data)
                cuisines = set(r.get("cart_main_cuisine", "") for r in data)
                cold_users = sum(1 for r in data if r.get("is_cold_user") == 1)
                veg_users = sum(1 for r in data if r.get("user_preference") == "Veg")

                print(f"\n  📈 Data Statistics:")
                print(f"  Unique cities        : {len(cities)} — {', '.join(sorted(cities))}")
                print(f"  Unique cuisines      : {len(cuisines)}")
                print(f"  Cold user rows       : {cold_users} ({cold_users/len(data)*100:.1f}%)")
                print(f"  Veg preference rows  : {veg_users} ({veg_users/len(data)*100:.1f}%)")

                # Time of day distribution
                tod_dist = {}
                for r in data:
                    tod = r.get("time_of_day", "Unknown")
                    tod_dist[tod] = tod_dist.get(tod, 0) + 1
                print(f"  Time-of-day dist     : {json.dumps(tod_dist)}")
        except Exception:
            pass

        print("=" * 70)
