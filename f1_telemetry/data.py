"""Read archived OpenF1 telemetry for two explicitly selected laps."""

from dataclasses import dataclass
from datetime import datetime, timedelta
from hashlib import sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, BinaryIO
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import urlopen

import numpy as np
import pandas as pd


OPENF1_URL = "https://api.openf1.org/v1"
BUFFER_SECONDS = 1.0
MAX_EDGE_GAP_S = 0.8
MAX_RESPONSE_BYTES = 8 * 1024 * 1024
SECONDS_PER_HOUR = 3600
METRES_PER_KILOMETRE = 1000
# 2026 OpenF1 car data uses 104 in brake and throttle where no reading exists.
BRAKE_NO_READING = 104


@dataclass(frozen=True)
class RecordedLap:
    driver: str
    lap_number: int
    lap_time_s: float
    raw_span_s: float
    edge_gap_s: float
    telemetry: pd.DataFrame


def load_pair(
    session_key: int, reference: str, comparison: str,
    reference_lap: int, comparison_lap: int, cache_dir: Path,
) -> tuple[str, RecordedLap, RecordedLap]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    sessions = _get_rows("sessions", cache_dir, session_key=session_key)
    if len(sessions) != 1 or sessions[0].get("session_type") != "Qualifying":
        raise ValueError(f"Session {session_key} is not a uniquely identified qualifying session.")
    session = sessions[0]
    drivers = _get_rows("drivers", cache_dir, session_key=session_key)
    numbers = {driver["name_acronym"]: driver["driver_number"] for driver in drivers}
    if reference not in numbers or comparison not in numbers:
        raise ValueError("Both driver codes must appear in the selected session.")
    description = f"{session['year']} {session['country_name']} {session['session_name']}"
    return (
        description,
        _load_lap(session_key, reference, numbers[reference], reference_lap, cache_dir),
        _load_lap(session_key, comparison, numbers[comparison], comparison_lap, cache_dir),
    )


def _load_lap(
    session: int, driver: str, number: int, lap_number: int, cache_dir: Path,
) -> RecordedLap:
    params = {"session_key": session, "driver_number": number}
    rows = _get_rows("laps", cache_dir, **params, lap_number=lap_number)
    if len(rows) != 1 or not rows[0].get("lap_duration") or rows[0].get("is_pit_out_lap"):
        raise ValueError(f"{driver} lap {lap_number} was not returned as a timed, non-pit-out lap.")
    lap = rows[0]
    if not lap.get("date_start"):
        raise ValueError(f"OpenF1 has no start timestamp for {driver} lap {lap_number}.")

    start = datetime.fromisoformat(lap["date_start"])
    duration = float(lap["lap_duration"])
    padding = timedelta(seconds=BUFFER_SECONDS)
    end = start + timedelta(seconds=duration)
    samples = _get_rows(
        "car_data", cache_dir, **params, **{
            "date>": (start - padding).isoformat(),
            "date<": (end + padding).isoformat(),
        },
    )
    try:
        telemetry, raw_span, edge_gap = prepare_trace(samples, start, duration)
    except ValueError as error:
        raise ValueError(f"{driver} lap {lap_number}: {error}") from error
    return RecordedLap(driver, lap_number, duration, raw_span, edge_gap, telemetry)


def prepare_trace(
    samples: list[dict[str, Any]], start: datetime, duration: float, *,
    max_edge_gap_s: float = MAX_EDGE_GAP_S,
) -> tuple[pd.DataFrame, float, float]:
    """Clip to the timing interval, integrate speed and retain edge-quality measures."""
    if not np.isfinite(duration) or duration <= 0:
        raise ValueError("Lap duration must be positive and finite.")
    frame = pd.DataFrame(samples)
    if not {"date", "speed", "brake"}.issubset(frame.columns):
        raise ValueError("OpenF1 returned no usable car samples.")
    frame["date"] = pd.to_datetime(frame["date"], utc=True, format="ISO8601")
    frame = frame.dropna(subset=["date", "speed"]).sort_values("date")
    frame = frame.drop_duplicates(subset="date", keep="last")
    time = (frame["date"] - start).dt.total_seconds().to_numpy()
    if len(time) < 2 or time[0] > 0 or time[-1] < duration:
        raise ValueError("Car samples must bracket both lap timing edges.")

    bounds = np.array([0, duration])
    left = np.searchsorted(time, bounds, side="right") - 1
    right = np.searchsorted(time, bounds, side="left")
    edge_gap = float(np.max(time[right] - time[left]))
    if edge_gap > max_edge_gap_s:
        raise ValueError(f"A gap around a lap timing edge exceeds {max_edge_gap_s:g} s.")
    interior = time[(time > 0) & (time < duration)]
    if len(interior) < 2:
        raise ValueError("The lap has fewer than two original samples inside its timing edges.")

    speed = frame["speed"].to_numpy(dtype=float)
    if not np.isfinite(speed).all() or (speed <= 0).any():
        raise ValueError("Car speeds must be finite and above zero for distance alignment.")
    clipped = np.r_[0.0, interior, duration]
    clipped_speed = np.interp(clipped, time, speed)
    speed_ms = clipped_speed * METRES_PER_KILOMETRE / SECONDS_PER_HOUR
    distance = np.r_[0.0, np.cumsum((speed_ms[1:] + speed_ms[:-1]) * .5 * np.diff(clipped))]
    brake = frame["brake"].to_numpy(dtype=float, na_value=np.nan)
    if not (np.isin(brake, [0, 100, BRAKE_NO_READING]) | np.isnan(brake)).all():
        raise ValueError("OpenF1 brake samples must be 0, 100, 104 or missing.")
    brake = np.where(brake == BRAKE_NO_READING, np.nan, brake) / 100
    clipped_brake = brake[np.searchsorted(time, clipped, side="right") - 1]
    trace = pd.DataFrame({
        "time_s": clipped, "distance_m": distance, "speed_kph": clipped_speed,
        "brake": clipped_brake,
    })
    return trace, float(interior[-1] - interior[0]), edge_gap


def _get_rows(endpoint: str, cache_dir: Path, **params: Any) -> list[dict[str, Any]]:
    url = f"{OPENF1_URL}/{endpoint}?{urlencode(params)}"
    key = sha256(url.encode()).hexdigest()[:20]
    cached = cache_dir / f"{endpoint}-{key}.json"
    if cached.is_file():
        try:
            with cached.open("rb") as stream:
                return _read_rows(stream)
        except (FileNotFoundError, ValueError):
            # A concurrent replacement or invalid cache entry merits a fresh fetch.
            pass
    try:
        with urlopen(url, timeout=30) as response:
            rows = _read_rows(response)
    except HTTPError as error:
        if error.code == 404:       # how OpenF1 says that nothing matched
            return []
        raise ValueError(f"OpenF1 {endpoint} returned HTTP {error.code}.") from error
    except URLError as error:
        raise ValueError(f"OpenF1 {endpoint} was unreachable: {error.reason}.") from error
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=cache_dir, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        temporary.write_text(json.dumps(rows, separators=(",", ":")), encoding="utf-8")
        temporary.replace(cached)
    finally:
        temporary.unlink(missing_ok=True)
    return rows


def _read_rows(stream: BinaryIO) -> list[dict[str, Any]]:
    payload = stream.read(MAX_RESPONSE_BYTES + 1)
    if len(payload) > MAX_RESPONSE_BYTES:
        raise ValueError("OpenF1 data exceeded the maximum response size.")
    rows = json.loads(payload)
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        raise ValueError("OpenF1 data is not a list of records.")
    return rows
