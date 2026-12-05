"""One-command Phase 1 pipeline (uses cached raw data when present).

  .venv/bin/python -m src.data.run_phase1            # cached raw data, rebuild everything
  .venv/bin/python -m src.data.run_phase1 --refresh  # re-download raw metadata first

Steps: fetch_harbor_tb2 (raw + parse) -> join_cost -> fetch_monkey_business
       -> graph_audit (trials_tb2, cells_tb2, audit summary, Figure 1).
"""
from __future__ import annotations

import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true", help="re-download raw Harbor metadata")
    args = ap.parse_args(argv)
    from src.data import fetch_harbor_tb2, fetch_monkey_business, graph_audit, join_cost, parse_harbor

    fetch_harbor_tb2.stage_raw(refresh=args.refresh)
    parse_harbor.main()
    join_cost.main()
    if args.refresh or not (ROOT / "data" / "processed" / "monkey_business_counts.parquet").exists():
        fetch_monkey_business.main()
    graph_audit.main()


if __name__ == "__main__":
    main()
