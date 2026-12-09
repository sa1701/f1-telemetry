import pandas as pd
import pytest

from f1_telemetry.alignment import align_laps


def lap(distances, times, *, speeds=None, brakes=None):
    """Build a lap with explicit samples and simple default channels."""
    return pd.DataFrame({
        "distance_m": distances,
        "time_s": times,
        "speed_kph": [180.0] * len(distances) if speeds is None else speeds,
        "brake": [False] * len(distances) if brakes is None else brakes,
    })


@pytest.mark.parametrize("comparison_duration, expected_delta", [(2.4, 0.4), (1.6, -0.4)])
def test_delta_compares_elapsed_times_at_normalized_progress(comparison_duration, expected_delta):
    reference = lap([100, 200, 300], [10, 11, 12])
    comparison = lap(
        [20, 60, 100, 140, 180],
        [5 + comparison_duration * fraction for fraction in (0, .25, .5, .75, 1)],
    )

    aligned = align_laps(reference, comparison, grid_points=5, max_gap_s=1.1)

    assert aligned["progress_pct"].tolist() == [0, 25, 50, 75, 100]
    assert aligned["reference_time_s"].tolist() == pytest.approx([0, .5, 1, 1.5, 2])
    assert aligned["comparison_time_s"].iloc[0] == pytest.approx(0)
    assert aligned["comparison_time_s"].iloc[-1] == pytest.approx(comparison_duration)
    assert aligned["delta_s"].tolist() == pytest.approx(
        [expected_delta * fraction for fraction in (0, .25, .5, .75, 1)]
    )


def test_speed_interpolates_but_brake_uses_the_previous_sample():
    reference = lap([0, 20, 40], [0, .4, .8], speeds=[200, 160, 180], brakes=[0, 1, 0])
    comparison = lap([0, 40], [0, .8], speeds=[170, 210], brakes=[True, False])

    aligned = align_laps(reference, comparison, grid_points=5, max_gap_s=1)

    assert aligned["reference_speed_kph"].tolist() == pytest.approx([200, 180, 160, 170, 180])
    assert aligned["comparison_speed_kph"].tolist() == pytest.approx([170, 180, 190, 200, 210])
    assert aligned["reference_brake"].tolist() == [0, 0, 1, 1, 0]
    assert aligned["comparison_brake"].tolist() == [1, 1, 1, 1, 0]


def test_long_gap_masks_only_the_unsupported_lap_between_boundary_samples():
    reference = lap([0, 10, 30, 40], [0, .4, 2, 2.4])
    comparison = lap([0, 10, 20, 30, 40], [0, .4, .8, 1.2, 1.6])

    aligned = align_laps(reference, comparison, grid_points=5, max_gap_s=.8)

    missing = aligned.iloc[2]
    assert pd.isna(missing["reference_time_s"])
    assert pd.isna(missing["reference_speed_kph"])
    assert pd.isna(missing["reference_brake"])
    assert pd.isna(missing["delta_s"])
    assert missing["comparison_time_s"] == pytest.approx(.8)
    assert missing["comparison_speed_kph"] == 180
    assert missing["comparison_brake"] == 0
    boundaries = aligned.iloc[[1, 3]]
    assert boundaries["reference_time_s"].tolist() == pytest.approx([.4, 2])
    assert boundaries["delta_s"].tolist() == pytest.approx([0, -.8])


def test_missing_speed_and_brake_remain_unknown_without_masking_elapsed_time():
    reference = lap([0, 20, 40], [0, .4, .8], speeds=[200, float("nan"), 180], brakes=[0, None, 1])
    comparison = lap([0, 20, 40], [0, .4, .8])

    aligned = align_laps(reference, comparison, grid_points=5)

    assert pd.isna(aligned.loc[2, "reference_speed_kph"])
    assert pd.isna(aligned.loc[3, "reference_brake"])
    assert aligned["delta_s"].tolist() == pytest.approx([0, 0, 0, 0, 0])


@pytest.mark.parametrize(
    "invalid_reference",
    [
        pytest.param(lap([0], [0]), id="one-sample"),
        pytest.param(lap([], []), id="empty-lap"),
        pytest.param(lap([0, 0], [0, .4]), id="repeated-distance"),
        pytest.param(lap([0, 20, 10], [0, .4, .8]), id="decreasing-distance"),
        pytest.param(lap([0, 10], [.4, 0]), id="decreasing-time"),
        pytest.param(lap([0, 10], [0, 0]), id="repeated-time"),
        pytest.param(lap([0, 10], [0, .4]).drop(columns="brake"), id="missing-channel"),
    ],
)
def test_rejects_malformed_laps(invalid_reference):
    comparison = lap([0, 20], [0, .4])

    with pytest.raises(ValueError):
        align_laps(invalid_reference, comparison)


def test_alignment_does_not_change_input_frames():
    reference = lap([100, 200, 300], [10, 10.4, 10.8])
    comparison = lap([5, 15, 25], [19, 19.4, 19.8])
    expected_reference = reference.copy(deep=True)
    expected_comparison = comparison.copy(deep=True)

    align_laps(reference, comparison, grid_points=5)

    pd.testing.assert_frame_equal(reference, expected_reference)
    pd.testing.assert_frame_equal(comparison, expected_comparison)
