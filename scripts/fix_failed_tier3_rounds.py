"""Retries every round recorded in failures.jsonl -- the diagnosis file
scripts/generate_tier3_batch.py writes for anything that didn't succeed
(API errors after their one retry, or malformed/invalid generated JSON).

Newly successful examples are appended to the same output file the
original run used. failures.jsonl is rewritten to contain only whatever
still fails, so this script is safe to rerun as many times as needed --
each pass should shrink (or empty) the diagnosis file.

Requires EDEN_AI_API_KEY set in the environment or in a .env file at the
repo root.

Run:
    python scripts/fix_failed_tier3_rounds.py
"""

import argparse
import asyncio
import json
import os
from pathlib import Path

from dotenv import load_dotenv

from pii_gateway.generators.eden_ai.orchestrator import RoundSpec, run_batch
from pii_gateway.paths import DATA_GENERATED_DIR


def parse_args() -> argparse.Namespace:
    """Command-line arguments for this script."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--max-concurrency", type=int, default=5,
        help="Max in-flight requests -- keep this conservative relative to Eden AI's 10 req/s account-wide cap.",
    )
    return parser.parse_args()


def _load_failed_round_specs(failures_path: Path) -> list[RoundSpec]:
    """Reconstruct the RoundSpecs recorded in the diagnosis file.

    Each line was written by eden_ai.orchestrator._append_failure() as
    {"round_spec": {...}, "error_type": ..., "error_message": ...} --
    only the round_spec is needed here, since it's everything required to
    regenerate that round from scratch.
    """
    if not failures_path.exists():
        return []

    specs = []
    with open(failures_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            specs.append(RoundSpec.from_dict(record["round_spec"]))
    return specs


async def main() -> None:
    """Reload the failed rounds, retry them, and report what's still broken."""
    load_dotenv()
    api_key = os.environ.get("EDEN_AI_API_KEY")
    if not api_key:
        raise SystemExit("EDEN_AI_API_KEY is not set (add it to .env or export it).")

    args = parse_args()

    output_dir = DATA_GENERATED_DIR / "tier3_raw"
    output_path = output_dir / "tier3_examples.jsonl"
    failures_path = output_dir / "failures.jsonl"

    round_specs = _load_failed_round_specs(failures_path)
    if not round_specs:
        print(f"No failed rounds found in {failures_path} -- nothing to fix.")
        return

    print(f"Retrying {len(round_specs)} previously failed round(s)...")

    # Start failures.jsonl fresh: run_batch appends to it as rounds fail
    # again, so anything that succeeds this time around simply doesn't
    # reappear in the rewritten file.
    failures_path.unlink()

    summary = await run_batch(
        round_specs, api_key, output_path, failures_path, max_concurrency=args.max_concurrency
    )
    summary.print_report()

    if summary.failed:
        print(f"{summary.failed} round(s) still failing -- see {failures_path}.")
        print("Rerun this script to retry again.")
    else:
        print("All previously failed rounds succeeded.")


if __name__ == "__main__":
    asyncio.run(main())
