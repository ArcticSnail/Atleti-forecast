"""Command line entry point:  python -m atleti_forecast [--force] [--dry-run] [--demo]"""
from __future__ import annotations

import argparse
import sys

from .config import ROOT, Settings
from .pipeline import run


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="atleti_forecast",
                                description="Win/draw/loss forecast for Atlético Madrid's next matches.")
    p.add_argument("--force", action="store_true", help="re-forecast even if no new match has finished")
    p.add_argument("--dry-run", action="store_true", help="print the forecast without writing any files")
    p.add_argument("--demo", action="store_true", help="run on synthetic data (no API key needed)")
    p.add_argument("-n", "--fixtures", type=int, help="number of upcoming matches (default 3)")
    args = p.parse_args(argv)

    settings = Settings()
    if args.fixtures:
        settings.n_fixtures = args.fixtures
    source = None
    if args.demo:
        from .demo import DemoSource
        source = DemoSource()
        out = ROOT / "demo_output"
        settings.state_file, settings.history_csv = out / "state.json", out / "history.csv"
        settings.latest_json, settings.latest_md, settings.readme = out / "latest.json", out / "latest.md", out / "none"
        args.force = True
    try:
        run(settings, source=source, force=args.force, dry_run=args.dry_run)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
