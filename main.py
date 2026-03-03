"""
Zomathon: Multi-Agent Synthetic Data Generation Pipeline
=========================================================

CLI entry point for generating synthetic training data for
Zomato's Next Bucket Recommender System.

Usage:
    python main.py --num_samples 100                     # 100 sessions, eval ON
    python main.py --num_samples 50 --no-eval            # 50 sessions, eval OFF (faster)
    python main.py --num_samples 200 --enrich-kb         # 200 sessions with web research
    python main.py --num_samples 10 --output data.json   # Custom output path
"""

import os
import sys
import json
import argparse
import logging
from datetime import datetime

from orchestrator import PipelineOrchestrator


def setup_logging(verbose: bool = False):
    """Configure logging for the pipeline."""
    log_level = logging.DEBUG if verbose else logging.INFO
    log_format = "%(asctime)s [%(name)s] %(levelname)s: %(message)s"

    # Create logs directory
    os.makedirs("logs", exist_ok=True)

    # File handler
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    file_handler = logging.FileHandler(f"logs/pipeline_{timestamp}.log", encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(logging.Formatter(log_format))

    # Console handler (less verbose)
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.WARNING)  # Only warnings and errors on console
    console_handler.setFormatter(logging.Formatter("%(levelname)s: %(message)s"))

    # Root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.DEBUG)
    root_logger.addHandler(file_handler)
    root_logger.addHandler(console_handler)


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Zomathon: Multi-Agent Synthetic Data Generation Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --num_samples 100                  Generate 100 sessions with G-Eval
  python main.py --num_samples 50 --no-eval         Generate 50 sessions without evaluation
  python main.py --num_samples 200 --enrich-kb      Enrich KB via web research first
  python main.py --num_samples 10 --verbose         Verbose logging for debugging
        """,
    )

    parser.add_argument(
        "--num_samples",
        type=int,
        required=True,
        help="Number of sessions to generate (each session produces 2-6 training rows)",
    )

    parser.add_argument(
        "--eval",
        action="store_true",
        default=True,
        dest="eval_enabled",
        help="Enable G-Eval quality evaluation (default: enabled)",
    )

    parser.add_argument(
        "--no-eval",
        action="store_false",
        dest="eval_enabled",
        help="Disable G-Eval evaluation for faster generation",
    )

    parser.add_argument(
        "--output",
        type=str,
        default="output/synthetic_data.json",
        help="Output JSON file path (default: output/synthetic_data.json)",
    )

    parser.add_argument(
        "--enrich-kb",
        action="store_true",
        default=False,
        help="Run web research agent to enrich knowledge base before generation",
    )

    parser.add_argument(
        "--verbose",
        action="store_true",
        default=False,
        help="Enable verbose logging",
    )

    return parser.parse_args()


def main():
    """Main entry point."""
    args = parse_args()

    # Setup logging
    setup_logging(verbose=args.verbose)

    # Validate arguments
    if args.num_samples <= 0:
        print("❌ Error: --num_samples must be a positive integer")
        sys.exit(1)

    # Initialize and run pipeline
    try:
        orchestrator = PipelineOrchestrator(
            eval_enabled=args.eval_enabled,
            enrich_kb=args.enrich_kb,
        )

        stats = orchestrator.run(
            num_samples=args.num_samples,
            output_path=args.output,
        )

        # Exit code based on success
        if stats["total_rows_generated"] > 0:
            print(f"\n✅ Pipeline completed successfully! Generated {stats['total_rows_generated']} training rows.")
            sys.exit(0)
        else:
            print("\n❌ Pipeline completed but generated no data. Check logs for details.")
            sys.exit(1)

    except KeyboardInterrupt:
        print("\n\n⚠️  Pipeline interrupted by user. Partial data may have been saved.")
        sys.exit(130)
    except Exception as e:
        print(f"\n❌ Pipeline failed with error: {e}")
        logging.exception("Pipeline failed")
        sys.exit(1)


if __name__ == "__main__":
    main()
