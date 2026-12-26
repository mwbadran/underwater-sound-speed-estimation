"""Run from the repository root with: python -m pytest -q"""
import sys
import wave
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import design_check
import generate_10min_signal
import long_run as lr
import synthetic_run
import uncertainty as un
from analyze_continuous_run import delay_groups, fit_ranges

RANGES = np.array([.5, .6, .7, .8, .9])
MARKS = ROOT / "data" / "forward_20261222_marks.csv"


@pytest.fixture(scope="session")
def template(tmp_path_factory):
    path = tmp_path_factory.mktemp("tx") / "tx.wav"
    argv, sys.argv = sys.argv, ["generate", "--output", str(path)]
    try:
        generate_10min_signal.main()
    finally:
        sys.argv = argv
    return path


def recover(folder, template, ranges=RANGES, **settings):
    """Speed from the real detection, clock correction and fit on a synthetic run."""
    start = synthetic_run.write_run(folder, ranges, 1500., fs=48000, **settings)
    spans = lr.intervals(folder, "Out", start, 596)
    groups, _, _ = lr.measure(spans, template, lr.STARTS_10MIN)
    delays, ppm = delay_groups(groups, lr.STARTS_10MIN)
    medians = np.array([np.median(d) for d in delays[1:-1]])
    return fit_ranges(np.asarray(ranges), medians)["speed_m_s"], ppm


def test_generated_waveform_has_the_documented_schedule(template):
    with wave.open(str(template), "rb") as wav:
        assert wav.getnframes() == 596 * wav.getframerate()


def test_pipeline_recovers_known_speed_and_clock_rate(tmp_path, template):
    speed, ppm = recover(tmp_path, template, ppm=6.)
    assert speed == pytest.approx(1500, abs=4)
    assert ppm == pytest.approx(6, abs=.01)


def test_moved_reference_biases_speed_as_documented(tmp_path, template):
    speed, _ = recover(tmp_path, template, reference_end=.474)
    assert speed > 1650


def test_symmetric_clock_error_cancels(tmp_path, template):
    speed, _ = recover(tmp_path, template, curvature_us=30.)
    assert speed == pytest.approx(1500, abs=4)


def test_design_check_matches_full_pipeline(tmp_path, template):
    full, _ = recover(tmp_path, template, offset=.25)
    assert design_check.apparent_speed(RANGES, 1500, offset=.25) == pytest.approx(full, abs=5)


def test_published_marks_reproduce_headline_and_interval():
    r = un.fit([un.read_pass(MARKS)])
    assert r["speed"] == pytest.approx(1690.669, abs=.1)
    assert (r["low"], r["high"]) == (pytest.approx(1502.5, abs=1), pytest.approx(1932.7, abs=1))


def test_interval_has_about_95_percent_coverage():
    rng = np.random.default_rng(4)
    truth = 1e6/1500
    hits = 0
    for _ in range(2000):
        r = un.fit([(RANGES, 100 + truth*RANGES + rng.normal(0, 3, 5), np.full(5, np.nan))])
        hits += r["low"] <= 1500 <= r["high"]
    assert hits/2000 == pytest.approx(.95, abs=.02)


def test_one_direction_cannot_separate_drift_but_two_can():
    t = np.array([123., 208, 293, 378, 463])
    forward = (RANGES, 50 + 1e6/1500*RANGES + .08*(t - 293), t)
    back = (RANGES[::-1], 70 + 1e6/1500*RANGES[::-1] + .08*(t - 293), t)
    assert un.fit([forward])["speed"] < 1400
    with pytest.raises(ValueError, match="opposite direction"):
        un.fit([forward], drift=True)
    both = un.fit([forward, back], drift=True)
    assert both["speed"] == pytest.approx(1500, abs=.01)
    assert both["drift_ppm"] == pytest.approx(.08, abs=1e-6)


def test_mackenzie_published_check_value():
    assert un.seawater_speed(25, 35, 1000) == pytest.approx(1550.744, abs=.001)


def test_offset_limit_from_reference_position():
    offset, speed = un.largest_offset(un.read_pass(MARKS))
    assert offset == pytest.approx(.22, abs=.006)
    assert 1590 < speed < 1625
