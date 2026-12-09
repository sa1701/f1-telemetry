"""Align elapsed time and car channels by lap progress."""

import numpy as np
import pandas as pd


REQUIRED_COLUMNS = ("distance_m", "time_s", "speed_kph", "brake")
DEFAULT_GRID_POINTS = 501
DEFAULT_MAX_GAP_S = 0.8


def align_laps(
    reference: pd.DataFrame,
    comparison: pd.DataFrame,
    *,
    grid_points: int = DEFAULT_GRID_POINTS,
    max_gap_s: float = DEFAULT_MAX_GAP_S,
) -> pd.DataFrame:
    """Return comparison minus reference elapsed time at equal lap progress."""
    if grid_points < 2 or not np.isfinite(max_gap_s) or max_gap_s <= 0:
        raise ValueError("Use at least two grid points and a positive, finite gap limit.")

    progress = np.linspace(0.0, 100.0, grid_points)
    aligned = pd.DataFrame({"progress_pct": progress})
    for label, lap in (("reference", reference), ("comparison", comparison)):
        for channel, values in _resample_lap(lap, progress, max_gap_s).items():
            aligned[f"{label}_{channel}"] = values
    aligned["delta_s"] = aligned["comparison_time_s"] - aligned["reference_time_s"]
    return aligned


def _resample_lap(
    lap: pd.DataFrame, progress: np.ndarray, max_gap_s: float
) -> dict[str, np.ndarray]:
    missing = set(REQUIRED_COLUMNS).difference(lap.columns)
    if missing:
        raise ValueError(f"Missing telemetry columns: {', '.join(sorted(missing))}.")
    if len(lap) < 2:
        raise ValueError("Each lap needs at least two telemetry samples.")

    values = lap.loc[:, list(REQUIRED_COLUMNS)].to_numpy(dtype=float, na_value=np.nan)
    distance, time, speed, brake = values.T
    if not np.isfinite(values[:, :2]).all():
        raise ValueError("Distance and time samples must be finite.")
    if (np.diff(distance) <= 0).any() or (np.diff(time) <= 0).any():
        raise ValueError("Distance and time samples must be strictly increasing.")
    if np.isinf(speed).any():
        raise ValueError("Speed samples must be finite or missing.")
    if not (np.isin(brake, [0, 1]) | np.isnan(brake)).all():
        raise ValueError("Brake samples must be off, on or missing.")

    progress_samples = 100.0 * (distance - distance[0]) / (distance[-1] - distance[0])
    time = time - time[0]
    right = np.clip(np.searchsorted(progress_samples, progress, side="left"), 1, len(lap) - 1)
    left = right - 1
    at_left = np.isclose(progress, progress_samples[left], atol=1e-9, rtol=0)
    at_right = np.isclose(progress, progress_samples[right], atol=1e-9, rtol=0)
    gap = (time[right] - time[left] > max_gap_s + 1e-9) & ~(at_left | at_right)
    sample_at = np.where(at_right, right, left)

    result = {
        "time_s": np.interp(progress, progress_samples, time),
        "speed_kph": np.interp(progress, progress_samples, speed),
        "brake": brake[sample_at].copy(),
    }
    result["speed_kph"][at_left | at_right] = speed[sample_at[at_left | at_right]]
    for channel in result.values():
        channel[gap] = np.nan
    return result
