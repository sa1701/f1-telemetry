"""Command-line entry point for a reproducible qualifying comparison."""

import argparse
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from .alignment import DEFAULT_MAX_GAP_S, align_laps
from .data import load_pair
from .report import render_report, save_chart


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session-key", type=int, default=9468, help="OpenF1 qualifying session key")
    parser.add_argument("--reference", default="VER", help="Reference driver code")
    parser.add_argument("--reference-lap", type=int, default=16)
    parser.add_argument("--comparison", default="LEC", help="Comparison driver code")
    parser.add_argument("--comparison-lap", type=int, default=18)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--cache", type=Path, default=Path(".cache"))
    parser.add_argument(
        "--max-gap", type=float, default=DEFAULT_MAX_GAP_S,
        help="Maximum gap between aligned samples in seconds. Lap edges have a separate 0.8 s limit.",
    )
    args = parser.parse_args(argv)
    args.reference = args.reference.strip().upper()
    args.comparison = args.comparison.strip().upper()
    if args.reference == args.comparison:
        parser.error("Choose two different drivers.")
    if not all(code.isascii() and code.isalpha() and len(code) == 3
               for code in (args.reference, args.comparison)):
        parser.error("Use three-letter driver codes.")
    if min(args.session_key, args.reference_lap, args.comparison_lap) < 1:
        parser.error("Session key and lap numbers must be positive.")
    if not math.isfinite(args.max_gap) or args.max_gap <= 0:
        parser.error("The gap limit must be a positive, finite number of seconds.")
    if args.output is None:
        pair = f"{args.reference}{args.reference_lap}-{args.comparison}{args.comparison_lap}"
        args.output = Path("results") / f"{args.session_key}-{pair.lower()}"
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        session, reference, comparison = load_pair(
            args.session_key, args.reference, args.comparison,
            args.reference_lap, args.comparison_lap, args.cache,
        )
        aligned = align_laps(reference.telemetry, comparison.telemetry, max_gap_s=args.max_gap)
        title = f"{session} · {reference.driver} vs {comparison.driver}"
        _save_outputs(args.output, title, reference, comparison, aligned, args.max_gap)
    except (ValueError, OSError, ImportError, KeyError) as error:
        raise SystemExit(f"Could not compare the laps: {error}") from None
    print(f"Saved compare outputs to {args.output.resolve()}")
    return 0


def _save_outputs(output, title, reference, comparison, aligned, max_gap):
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as directory:
        staging = Path(directory)
        aligned.to_csv(staging / "aligned.csv", index=False, float_format="%.6f")
        summary = render_report(title, reference, comparison, aligned, max_gap)
        (staging / "analysis.md").write_text(summary, encoding="utf-8")
        save_chart(staging / "comparison.png", title, reference, comparison, aligned)
        output.mkdir(exist_ok=True)
        for file in staging.iterdir():
            file.replace(output / file.name)


if __name__ == "__main__":
    raise SystemExit(main())
