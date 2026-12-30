import numpy as np
import pytest

from f1tenth_lap_timer import compute_trajectory_stats, detect_finish_line, load_tum


def _circle(laps=3, lap_time=10.0, radius=2.0, rate=100):
    t = np.arange(int(laps * lap_time * rate) + 1) / rate
    a = 2 * np.pi * t / lap_time
    return t, np.column_stack([radius * np.cos(a), radius * np.sin(a), np.zeros_like(a)])


def test_detects_known_laps():
    t, xyz = _circle()
    laps = detect_finish_line(xyz, t, xyz[0], radius=0.3)
    assert len(laps) == 3
    for lap in laps:
        assert lap["duration"] == pytest.approx(10.0, abs=0.02)
        assert lap["distance"] == pytest.approx(2 * np.pi * 2.0, rel=0.01)


def test_no_laps_when_finish_line_is_never_crossed():
    t, xyz = _circle()
    assert detect_finish_line(xyz, t, [50.0, 50.0]) == []


def test_average_speed():
    t, xyz = _circle()
    stats = compute_trajectory_stats(xyz, t)
    assert stats["avg_speed"] == pytest.approx(2 * np.pi * 2.0 / 10.0, rel=0.01)


def test_load_tum_skips_comments(tmp_path):
    f = tmp_path / "a.tum"
    f.write_text("# header\n1.0 1 2 3 0 0 0 1\n\n2.0 4 5 6 0 0 0 1\n")
    t, xyz = load_tum(f)
    assert t.tolist() == [1.0, 2.0]
    assert xyz.tolist() == [[1, 2, 3], [4, 5, 6]]
