"""Write a synthetic 596 s recording with a known sound speed, to test the analysis.

The WAVs have the same schedule, pulse and file naming as the 22 December run, so
analyze_continuous_run.py can process them unchanged. Every number is simulated.
The pulse is evaluated from its formula at the exact arrival time, so a timing bias
in the analysis (template resampling, peak interpolation, clock fit) would show up
as a wrong speed.

Example, from the repository root:
    python src/generate_10min_signal.py --output data/TX_3-8kHz_596s.wav
    python src/synthetic_run.py data/synthetic --speed 1500 --offset 0.35
"""
import argparse
from datetime import datetime, timedelta
from pathlib import Path
import wave

import numpy as np

from long_run import COUNTS, STARTS_10MIN

START = datetime(2026, 1, 1, 12, 0, 0)  # deliberately not the date of a real run
LEAD = 5.0      # seconds recorded before playback starts
FILE_S = 60     # length of each WAV
PULSE_S, F0, F1, RAMP_S = .010, 3000., 8000., .001


def pulse(t):
    """The transmitted 3-8 kHz chirp at any time t in seconds from its onset."""
    phase = 2*np.pi*(F0*t + .5*(F1-F0)/PULSE_S*t*t)
    edge = np.clip(np.minimum(t, PULSE_S-t)/RAMP_S, 0, 1)
    return np.sin(phase) * np.sin(edge*np.pi/2)**2


def path_lengths(ranges, offset=0.):
    """Straight paths for horizontal marks with a fixed perpendicular offset."""
    return np.hypot(np.asarray(ranges, float), offset)


def ping_schedule(ranges, reference, reference_end=None):
    """Return playback second and horizontal range for each of the 56 pings."""
    marks = [reference, *ranges, reference if reference_end is None else reference_end]
    return [(start+j, d) for start, count, d in zip(STARTS_10MIN, COUNTS, marks)
            for j in range(count)]


def write_run(folder, ranges, speed, *, reference=.4, reference_end=None, offset=0.,
              ppm=0., curvature_us=0., jitter_us=0., surface_depth=None, noise=.002,
              fs=256000, seed=1):
    """Write the WAVs.

    ppm           steady clock rate difference between player and recorder
    curvature_us  peak of a parabolic clock error that is zero at both ends of the run.
                  The two reference groups cannot detect it.
    jitter_us     one random delay per position, standard deviation
    surface_depth depth of both instruments in metres. Adds an inverted surface echo.
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    total = STARTS_10MIN[-1]
    position_error = {}
    arrivals = []
    for second, d in ping_schedule(ranges, reference, reference_end):
        key = max(s for s in STARTS_10MIN if s <= second)
        position_error.setdefault(key, rng.normal(0, jitter_us*1e-6) if jitter_us else 0.)
        u = second/total
        clock = second*ppm*1e-6 + 4*u*(1-u)*curvature_us*1e-6
        base = LEAD + second + .5 - PULSE_S/2 + clock + position_error[key]
        direct = float(path_lengths(d, offset))
        arrivals.append((base + direct/speed, .2*.5/direct))
        if surface_depth:
            echo = float(np.hypot(direct, 2*surface_depth))
            arrivals.append((base + echo/speed, -.2*.5/echo))
    n = FILE_S*fs
    for index in range(int(np.ceil((LEAD+total+COUNTS[-1]+20)/FILE_S))):
        x = rng.normal(0, noise, n).astype(np.float32)
        for time, gain in arrivals:
            first = int(np.floor((time-index*FILE_S)*fs))
            k = np.arange(max(0, first), min(n, first+int(PULSE_S*fs)+2))
            if len(k):
                t = k/fs + index*FILE_S - time
                x[k] += gain*np.where((t >= 0) & (t <= PULSE_S), pulse(t), 0)
        name = (START + timedelta(seconds=index*FILE_S)).strftime("SYNTH_%Y%m%d_%H%M%S.wav")
        with wave.open(str(folder/name), "wb") as wav:
            wav.setparams((1, 2, fs, 0, "NONE", "not compressed"))
            wav.writeframes(np.round(np.clip(x, -1, 1)*32767).astype("<i2").tobytes())
    return (START + timedelta(seconds=LEAD)).isoformat()


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--speed", type=float, default=1500., help="True speed, m/s")
    parser.add_argument("--ranges", type=float, nargs=5, default=[.5, .6, .7, .8, .9])
    parser.add_argument("--offset", type=float, default=0., help="Perpendicular offset, m")
    parser.add_argument("--ppm", type=float, default=6., help="Steady clock rate difference")
    parser.add_argument("--curvature-us", type=float, default=0., help="Hidden clock error, us")
    parser.add_argument("--reference-end", type=float, help="Final reference range if different from 0.4 m")
    parser.add_argument("--surface-depth", type=float, help="Add a surface echo for this depth, m")
    parser.add_argument("--fs", type=int, default=256000)
    a = parser.parse_args()
    if any(a.folder.glob("*.wav")) and not any(a.folder.glob("SYNTH_*.wav")):
        parser.error("That folder holds other recordings. Choose an empty folder.")
    start = write_run(a.folder, a.ranges, a.speed, offset=a.offset, ppm=a.ppm,
                      curvature_us=a.curvature_us, reference_end=a.reference_end,
                      surface_depth=a.surface_depth, fs=a.fs)
    print(f"Synthetic recording saved in {a.folder}. True speed {a.speed:g} m/s.")
    print(f"Analyze with --start {start} --ranges {' '.join(map(str, a.ranges))}")


if __name__ == "__main__":
    main()
