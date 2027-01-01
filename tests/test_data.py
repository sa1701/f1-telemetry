from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
from urllib.error import HTTPError

import pytest

from f1_telemetry.data import prepare_trace
from f1_telemetry import data


START = datetime(2024, 3, 1, 12, tzinfo=timezone.utc)


def car_samples():
    return [
        {"date": f"2024-03-01T{timestamp}+00:00", "speed": 180, "brake": brake}
        for timestamp, brake in (
            ("11:59:59.8", 0), ("12:00:00.2", 100), ("12:00:00.6", 0), ("12:00:01.2", 100)
        )
    ]


def test_trace_adds_supported_timing_edges_and_integrates_speed():
    trace, raw_span, edge_gap = prepare_trace(car_samples(), START, 1.0)

    assert trace["time_s"].tolist() == pytest.approx([0, .2, .6, 1])
    assert trace["distance_m"].tolist() == pytest.approx([0, 10, 30, 50])
    assert trace["brake"].tolist() == [0, 1, 0, 0]
    assert raw_span == pytest.approx(.4)
    assert edge_gap == pytest.approx(.6)


def test_trace_reads_brake_code_104_as_missing():
    samples = car_samples()
    samples[2]["brake"] = 104

    trace, _, _ = prepare_trace(samples, START, 1.0)

    assert trace["brake"].tolist()[:2] == [0, 1]
    assert trace["brake"].isna().tolist() == [False, False, True, True]


def test_trace_rejects_other_brake_values():
    samples = car_samples()
    samples[2]["brake"] = 50

    with pytest.raises(ValueError, match="must be 0, 100, 104 or missing"):
        prepare_trace(samples, START, 1.0)


def test_trace_rejects_end_without_bracketing_samples():
    with pytest.raises(ValueError, match="both lap timing edges"):
        prepare_trace(car_samples()[:-1], START, 1.0)


def test_trace_rejects_edge_gap_above_limit():
    with pytest.raises(ValueError, match="gap around a lap timing edge"):
        prepare_trace(car_samples(), START, 1.0, max_edge_gap_s=.5)


@pytest.mark.parametrize("corrupt", ["{", '{"rows": []}'])
def test_invalid_cache_is_refetched_and_replaced(monkeypatch, tmp_path, corrupt):
    url = f"{data.OPENF1_URL}/sessions?session_key=9468"
    key = sha256(url.encode()).hexdigest()[:20]
    cached = tmp_path / f"sessions-{key}.json"
    cached.write_text(corrupt, encoding="utf-8")
    requests = []

    def read_archive(request_url, *, timeout):
        requests.append(request_url)
        return BytesIO(b'[{"session_key":9468}]')

    monkeypatch.setattr(data, "urlopen", read_archive)
    assert data._get_rows("sessions", tmp_path, session_key=9468) == [{"session_key": 9468}]
    assert data._get_rows("sessions", tmp_path, session_key=9468) == [{"session_key": 9468}]
    assert requests == [url]


def test_oversized_response_is_rejected_without_caching(monkeypatch, tmp_path):
    monkeypatch.setattr(data, "MAX_RESPONSE_BYTES", 8)
    monkeypatch.setattr(data, "urlopen", lambda *args, **kwargs: BytesIO(b" " * 100))

    with pytest.raises(ValueError, match="exceeded the maximum response size"):
        data._get_rows("sessions", tmp_path, session_key=9468)

    assert not list(tmp_path.iterdir())


def test_a_lap_that_does_not_exist_is_named(monkeypatch, tmp_path):
    def nothing_found(url, timeout):        # OpenF1 answers an empty search with a 404
        raise HTTPError(url, 404, "Not Found", None, None)
    monkeypatch.setattr(data, "urlopen", nothing_found)
    with pytest.raises(ValueError, match="VER lap 999 was not returned"):
        data._load_lap(9468, "VER", 1, 999, tmp_path)
    assert list(tmp_path.iterdir()) == []
