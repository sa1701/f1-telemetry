import numpy as np
import pandas as pd
import pytest

from f1_telemetry.report import (
    ProgressWindow, _describe_gap_swings, find_gap_swings, find_largest_changes, format_lap_time,
)


def test_windows_rank_local_change_rather_than_cumulative_delta():
    delta = np.interp(np.linspace(0, 100, 501), [0, 5, 10, 100], [0, .3, .1, .1])
    aligned = pd.DataFrame({"progress_pct": np.linspace(0, 100, 501), "delta_s": delta})

    gain, loss = find_largest_changes(aligned)

    assert (gain.start_pct, gain.end_pct, gain.change_s) == pytest.approx((5, 10, -.2))
    assert (loss.start_pct, loss.end_pct, loss.change_s) == pytest.approx((0, 5, .3))


def test_windows_with_missing_samples_are_skipped_even_with_valid_endpoints():
    delta = np.interp(np.linspace(0, 100, 501), [0, 5, 10, 100], [0, .3, .5, .5])
    delta[10] = np.nan
    aligned = pd.DataFrame({"progress_pct": np.linspace(0, 100, 501), "delta_s": delta})

    gain, loss = find_largest_changes(aligned)

    assert gain is None
    assert (loss.start_pct, loss.end_pct, loss.change_s) == pytest.approx((5, 10, .2))


def gapped_lap(rise_before_gap):
    delta = np.interp(np.linspace(0, 100, 501), [0, 5, 10, 100], [0, rise_before_gap, .5, .5])
    delta[10] = np.nan
    return pd.DataFrame({"progress_pct": np.linspace(0, 100, 501), "delta_s": delta})


def test_gap_window_with_larger_swing_than_reported_is_flagged():
    aligned = gapped_lap(.3)
    gain, loss = find_largest_changes(aligned)

    swings = find_gap_swings(aligned, gain, loss)

    assert [(w.start_pct, w.end_pct, w.change_s) for w in swings] == [(0, 5, pytest.approx(.3))]


def test_gap_window_with_smaller_swing_is_not_flagged():
    aligned = gapped_lap(.1)
    gain, loss = find_largest_changes(aligned)

    assert find_gap_swings(aligned, gain, loss) == []


@pytest.mark.parametrize("seconds, expected", [(89.179, "1:29.179"), (59.9997, "1:00.000")])
def test_lap_time_rounding(seconds, expected):
    assert format_lap_time(seconds) == expected


def test_a_window_with_no_samples_at_all_still_gets_a_note():
    delta = np.interp(np.linspace(0, 100, 501), [0, 10, 15, 100], [0, 0, 1, 1])
    delta[50:76] = np.nan
    aligned = pd.DataFrame({"progress_pct": np.linspace(0, 100, 501), "delta_s": delta})

    swings = find_gap_swings(aligned, *find_largest_changes(aligned))

    assert (swings[0].start_pct, swings[0].end_pct) == (10, 15)
    assert swings[0].change_s == pytest.approx(1)


def test_a_gap_note_never_points_at_a_gain_or_loss_that_is_not_there():
    swing = ProgressWindow(0, 5, .3)
    assert "the loss above" in _describe_gap_swings([swing], None, ProgressWindow(5, 10, .2))[0]
    assert "above" not in _describe_gap_swings([swing], None, None)[0]
