"""Summarize local time swings and plot the underlying telemetry."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .data import MAX_EDGE_GAP_S, RecordedLap


WINDOW_COUNT = 20
MIN_WINDOW_CHANGE_S = 0.001
REFERENCE_COLOR = "#1557A5"
COMPARISON_COLOR = "#A92621"
DELTA_COLOR = "#50507A"


@dataclass(frozen=True)
class ProgressWindow:
    start_pct: float
    end_pct: float
    change_s: float


def find_largest_changes(
    aligned: pd.DataFrame,
) -> tuple[ProgressWindow | None, ProgressWindow | None]:
    """Return the comparison driver's largest gain and loss over covered windows."""
    windows = [window for window, gapped in _windows(aligned) if not gapped]
    gains = (w for w in windows if w.change_s < -MIN_WINDOW_CHANGE_S)
    losses = (w for w in windows if w.change_s > MIN_WINDOW_CHANGE_S)
    return min(gains, key=lambda w: w.change_s, default=None), max(
        losses, key=lambda w: w.change_s, default=None
    )


def find_gap_swings(
    aligned: pd.DataFrame, gain: ProgressWindow | None, loss: ProgressWindow | None,
) -> list[ProgressWindow]:
    """Return windows skipped for missing samples whose swing exceeds the reported one."""
    swings = []
    for window, gapped in _windows(aligned):
        reported = gain if window.change_s < 0 else loss
        if gapped and abs(window.change_s) > max(
            MIN_WINDOW_CHANGE_S, abs(reported.change_s) if reported else 0
        ):
            swings.append(window)
    return sorted(swings, key=lambda w: -abs(w.change_s))


def _windows(aligned: pd.DataFrame) -> list[tuple[ProgressWindow, bool]]:
    """Split the grid into windows, measuring change between the first and last valid deltas.

    A window with fewer than two valid deltas uses the nearest ones outside it.
    """
    before, after = aligned["delta_s"].ffill(), aligned["delta_s"].bfill()
    count = min(WINDOW_COUNT, len(aligned) - 1)
    edges = np.linspace(0, len(aligned) - 1, count + 1, dtype=int)
    windows = []
    for start, end in zip(edges[:-1], edges[1:]):
        interval = aligned.iloc[start:end + 1]
        valid = interval["delta_s"].dropna()
        if len(valid) < 2:
            change = after.iloc[end] - before.iloc[start]
            if pd.isna(change):
                continue
        else:
            change = valid.iloc[-1] - valid.iloc[0]
        window = ProgressWindow(
            interval["progress_pct"].iloc[0], interval["progress_pct"].iloc[-1], change
        )
        windows.append((window, len(valid) < len(interval)))
    return windows


def format_lap_time(seconds: float) -> str:
    minutes, millis = divmod(round(seconds * 1000), 60_000)
    return f"{minutes}:{millis / 1000:06.3f}"


def render_report(
    title: str, reference: RecordedLap, comparison: RecordedLap,
    aligned: pd.DataFrame, max_gap_s: float,
) -> str:
    official = comparison.lap_time_s - reference.lap_time_s
    finish = aligned["delta_s"].iloc[-1]
    raw_delta = comparison.raw_span_s - reference.raw_span_s

    coverage = aligned["delta_s"].notna().mean()
    gain, loss = find_largest_changes(aligned)
    lines = [
        f"# {title}",
        "",
        f"- {reference.driver} lap {reference.lap_number}, {format_lap_time(reference.lap_time_s)}. "
        f"{comparison.driver} lap {comparison.lap_number}, {format_lap_time(comparison.lap_time_s)}.",
        f"- Timing-data finish delta {official:+.3f} s for {comparison.driver} minus {reference.driver}.",
        f"- Unadjusted telemetry sample spans {reference.raw_span_s:.3f} s and "
        f"{comparison.raw_span_s:.3f} s, a difference of {raw_delta:+.3f} s.",
        f"- Aligned finish delta {finish:+.3f} s after anchoring to recorded lap timing. "
        "This agreement is expected by construction.",
        f"- Largest sample intervals bracketing the lap edges were {reference.edge_gap_s:.3f} s "
        f"for {reference.driver} and {comparison.edge_gap_s:.3f} s for {comparison.driver}. "
        f"Edge support limit {MAX_EDGE_GAP_S:g} s.",
        f"- Delta available at {coverage:.1%} of grid points. Gap limit {max_gap_s:g} s.",
        "",
        "## Largest local time swings",
        "",
        _describe_window("Gain", gain, aligned),
        _describe_window("Loss", loss, aligned),
        *_describe_gap_swings(find_gap_swings(aligned, gain, loss), gain, loss),
        "",
        "A positive delta means the comparison driver is behind at that point. A local gain makes "
        "the delta smaller even if the driver is still behind overall.",
        "",
        "The comparison matches the same percentage of each lap's speed-integrated distance. "
        "The archive's lap start times are approximate. Different racing lines and distance "
        "integration across sample gaps can shift the alignment. Speed and brake traces show "
        "what was recorded. They do not establish what caused a time difference.",
    ]
    return "\n".join(lines) + "\n"


def _describe_window(
    label: str, window: ProgressWindow | None, aligned: pd.DataFrame,
) -> str:
    if window is None:
        return f"- {label}. No covered window had a time change in this direction above 0.001 s."
    result = (f"- {label} from {window.start_pct:g}% to {window.end_pct:g}% of the lap "
              f"with a {window.change_s:+.3f} s change in delta.")
    samples = aligned.loc[aligned["progress_pct"].between(window.start_pct, window.end_pct)]
    speed_a, speed_b = samples["reference_speed_kph"], samples["comparison_speed_kph"]
    brake_a, brake_b = samples["reference_brake"], samples["comparison_brake"]
    speed = (speed_b - speed_a).mean()
    brake = (brake_b - brake_a).mean() * 100
    if pd.notna(speed) and pd.notna(brake):
        result += (f" Across matched grid points, comparison minus reference averaged "
                   f"{speed:+.1f} km/h and {brake:+.0f} percentage points of brake-on samples.")
    return result


def _describe_gap_swings(
    swings: list[ProgressWindow], gain: ProgressWindow | None, loss: ProgressWindow | None,
) -> list[str]:
    def compared(change: float) -> str:
        name, reported = ("gain", gain) if change < 0 else ("loss", loss)
        return f"more than the {name} above" if reported else f"and no covered window had a {name}"

    return [
        f"- Gap note. From {w.start_pct:g}% to {w.end_pct:g}% the delta changed by "
        f"{w.change_s:+.3f} s between its first and last available points, "
        f"{compared(w.change_s)}. The window has missing samples, so it "
        "is left out of the ranking. Read it as less reliable, not as a smaller swing."
        for w in swings
    ]


def save_chart(
    path: Path, title: str, reference: RecordedLap, comparison: RecordedLap,
    aligned: pd.DataFrame,
) -> None:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(11, 8), layout="constrained")
    FigureCanvasAgg(figure)
    delta, speed, brake = figure.subplots(3, 1, sharex=True, gridspec_kw={"height_ratios": [1.3, 1, .7]})
    x = aligned["progress_pct"]
    direction = f"Positive delta means {comparison.driver} is behind {reference.driver}"
    figure.suptitle(f"{title}\n{direction}", x=.06, ha="left", fontweight="bold")
    delta.axhline(0, color="#4D5868", linewidth=.9, linestyle="--")
    delta.plot(x, aligned["delta_s"], color=DELTA_COLOR, linewidth=2)
    delta.set_ylabel("Time delta (s)")
    gain, loss = find_largest_changes(aligned)
    for window, color, label in (
        (gain, COMPARISON_COLOR, f"{comparison.driver} gained most"),
        (loss, REFERENCE_COLOR, f"{comparison.driver} lost most"),
    ):
        if window:
            delta.axvspan(window.start_pct, window.end_pct, color=color, alpha=.15, label=label)
    if gain or loss:
        delta.legend(frameon=False)

    for label, lap, color in (
        ("reference", reference, REFERENCE_COLOR), ("comparison", comparison, COMPARISON_COLOR),
    ):
        speed.plot(x, aligned[f"{label}_speed_kph"], color=color, label=lap.driver, linewidth=1.5)
        brake.step(x, aligned[f"{label}_brake"], where="post", color=color, alpha=.75, linewidth=1.4)
    speed.set_ylabel("Speed (km/h)")
    speed.legend(frameon=False, ncols=2)
    brake.set_ylabel("Brake")
    brake.set_yticks([0, 1], labels=["Off", "On"])
    brake.set_xlabel("Estimated lap progress (%)")
    brake.set_xlim(0, 100)
    for axis in (delta, speed, brake):
        axis.grid(alpha=.19)
        axis.spines[["top", "right"]].set_visible(False)
    figure.savefig(path, dpi=160)
