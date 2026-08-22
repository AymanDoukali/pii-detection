"""Generates the TIER3/PII-free training batch (1,500 pure + 1,500 mixed +
1,500 PII-free examples by default) across the Eden AI models listed in
configs/eden_ai_models.yaml, concurrently and rate-limited.

Writes successful examples to data/generated/tier3_raw/tier3_examples.jsonl
as they complete, and any failed rounds to
data/generated/tier3_raw/failures.jsonl -- see scripts/fix_failed_tier3_rounds.py
to retry those without rerunning the whole batch, and
scripts/postprocess_tier3_batch.py for the offset-computation +
SIRET/IBAN-checksum-substitution step that comes after generation.

Requires EDEN_AI_API_KEY set in the environment or in a .env file at the
repo root.

Run:
    python scripts/generate_tier3_batch.py
    python scripts/generate_tier3_batch.py --config configs/eden_ai_models.yaml --models openai/gpt-5.6  # override
"""

import argparse
import asyncio
import os

import yaml
from dotenv import load_dotenv

from pii_gateway.generators.eden_ai.orchestrator import run_batch
from pii_gateway.generators.eden_ai.round_planner import build_round_plan
from pii_gateway.paths import CONFIGS_DIR, DATA_GENERATED_DIR


def parse_args() -> argparse.Namespace:
    """Command-line arguments for this script."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=str, default=str(CONFIGS_DIR / "eden_ai_models.yaml"),
        help="Path to the YAML file listing models (see configs/eden_ai_models.yaml).",
    )
    parser.add_argument(
        "--models", nargs="+", default=None,
        help="Override the config file's model list for this run, e.g. --models openai/gpt-5.6",
    )
    parser.add_argument("--pure-target", type=int, default=1500, help="Target TIER3-only example count.")
    parser.add_argument("--mixed-target", type=int, default=1500, help="Target TIER3-plus-other example count.")
    parser.add_argument("--pii-free-target", type=int, default=1500, help="Target zero-entity example count.")
    parser.add_argument("--examples-per-round", type=int, default=20, help="Examples requested per API call.")
    parser.add_argument(
        "--max-concurrency", type=int, default=5,
        help="Max in-flight requests -- keep this conservative relative to Eden AI's 10 req/s account-wide cap.",
    )
    return parser.parse_args()


def load_models(config_path: str) -> list[str]:
    """Load the model list from a YAML config file (see configs/eden_ai_models.yaml).

    Raises:
        SystemExit: if the file is missing or the list is empty -- there's
            nothing useful this script can do without at least one model,
            so fail immediately with a clear message rather than building
            an empty round plan.
    """
    with open(config_path, encoding="utf-8") as f:
        config = yaml.safe_load(f) or {}

    models = config.get("models") or []
    if not models:
        raise SystemExit(
            f"No models listed in {config_path}. Add at least one 'provider/model' "
            "entry under 'models:', or pass --models directly."
        )
    return models


async def main() -> None:
    """Build the round plan and run it end to end."""
    # load_dotenv() reads a .env file at the repo root (if present) into
    # the process environment -- lets EDEN_AI_API_KEY live in a gitignored
    # .env file locally instead of needing to be exported in every shell.
    load_dotenv()
    api_key = os.environ.get("EDEN_AI_API_KEY")
    if not api_key:
        raise SystemExit("EDEN_AI_API_KEY is not set (add it to .env or export it).")

    args = parse_args()
    models = args.models if args.models else load_models(args.config)

    output_dir = DATA_GENERATED_DIR / "tier3_raw"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "tier3_examples.jsonl"
    failures_path = output_dir / "failures.jsonl"

    round_specs = build_round_plan(
        models=models,
        pure_target=args.pure_target,
        mixed_target=args.mixed_target,
        pii_free_target=args.pii_free_target,
        examples_per_round=args.examples_per_round,
    )
    print(f"Planned {len(round_specs)} rounds across {len(models)} model(s): {', '.join(models)}")
    print(f"Output: {output_path}")
    print(f"Failure diagnosis: {failures_path}\n")

    summary = await run_batch(
        round_specs, api_key, output_path, failures_path, max_concurrency=args.max_concurrency
    )
    summary.print_report()

    if summary.failed:
        print(f"{summary.failed} round(s) failed -- see {failures_path}")
        print("Run scripts/fix_failed_tier3_rounds.py to retry them.")
    print("Next: python scripts/postprocess_tier3_batch.py")


if __name__ == "__main__":
    asyncio.run(main())
