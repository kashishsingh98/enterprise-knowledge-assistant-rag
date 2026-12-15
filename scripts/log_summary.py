"""Summarise logs/queries.jsonl: volume, status mix, latency, tokens, API calls per question, estimated cost.

  python scripts/log_summary.py [path/to/queries.jsonl]
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import settings  # noqa: E402
from src.telemetry import read_records, summarize  # noqa: E402


def main() -> int:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else settings.logs_dir / "queries.jsonl"
    records = read_records(path)
    if not records:
        print(f"No log records found at {path}")
        return 1
    s = summarize(records)
    print(f"{path}\n{s['questions']} questions: " + ", ".join(f"{k}={v}" for k, v in sorted(s["by_status"].items())))
    lat = s["latency_ms"]
    print(f"Latency (ms): mean {lat['mean']:.0f} | p50 {lat['p50']:.0f} | p95 {lat['p95']:.0f}")
    print(f"API calls per question: mean {s['api_calls']['mean']:.2f}  distribution {s['api_calls']['distribution']}")
    print(f"Estimated cost: total ${s['cost_usd']['total']:.4f} | mean ${s['cost_usd']['mean_per_question']:.5f} per question")
    print(f"Repair rate {s['repair_rate']:.0%} | limited answers {s['limited_rate']:.0%} | injection guard fired {s['sanitized_rate']:.0%}")
    print(f"\n{'stage':<10}{'mean ms':>9}{'mean tokens':>13}")
    for name in s["stage_mean_ms"]:
        print(f"{name:<10}{s['stage_mean_ms'][name]:>9.0f}{s['stage_mean_tokens'][name]:>13.0f}")
    if s["unpriced_models"]:
        print(f"\nnote: no price known for {s['unpriced_models']}; their cost counts as 0 (edit PRICES_PER_M in src/telemetry.py)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
