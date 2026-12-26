"""Predict how well a planned set of marks can measure sound speed, before going to the lab.

    python src/design_check.py --marks 0.5 0.6 0.7 0.8 0.9 --depth 0.3
    python src/design_check.py --marks 1 1.75 2.5 3.25 4 --passes 2 --depth 1.5

It reports the 95% interval expected from placement scatter, the bias from an
unmeasured perpendicular offset, and the bias from a surface echo. The echo model is
a perfect inverted reflection with 1/r spreading, sent through the same matched
filter and strongest-peak rule as the pool analysis. It leaves out walls, the floor
and transducer directivity, so treat it as a screening test.
"""
import argparse

import numpy as np
from scipy import stats

from wall_echo import matched_envelope, relative_peak


def windowed_chirp(t, f0, f1, length=.010, ramp=.001):
    phase = 2*np.pi*(f0*t + .5*(f1-f0)/length*t*t)
    edge = np.clip(np.minimum(t, length-t)/ramp, 0, 1)
    return np.sin(phase)*np.sin(edge*np.pi/2)**2


def apparent_speed(marks, speed, depth=None, offset=0., f0=3000., f1=8000., fs=256000):
    """Speed the analysis would report for noise-free recordings at these marks."""
    marks = np.asarray(marks, float)
    template = windowed_chirp(np.arange(round(.010*fs))/fs, f0, f1)
    delays = []
    for x in marks:
        direct = np.hypot(x, offset)
        t = np.arange(round((direct/speed + .025)*fs))/fs
        signal = windowed_chirp(t - .002 - direct/speed, f0, f1)
        if depth:
            echo = np.hypot(direct, 2*depth)
            signal = signal - direct/echo*windowed_chirp(t - .002 - echo/speed, f0, f1)
        envelope = matched_envelope(signal, template)
        delays.append(relative_peak(envelope, int(np.argmax(envelope)))/fs)
    slope = np.polyfit(marks, delays, 1)[0]
    return 1/slope if slope > 0 else np.nan


def half_width(marks, passes, placement_m, speed):
    """Expected 95% half-width in m/s, with one free intercept per pass."""
    marks = np.asarray(marks, float)
    dof = passes*len(marks) - passes - 1
    if dof < 1:
        raise ValueError("Use at least three marks")
    spread = passes*np.sum((marks - marks.mean())**2)
    return stats.t.ppf(.975, dof)*placement_m/np.sqrt(spread)*speed


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--marks", type=float, nargs="+", required=True, help="Distances in metres")
    parser.add_argument("--passes", type=int, default=1)
    parser.add_argument("--depth", type=float, help="Depth of both instruments, m")
    parser.add_argument("--placement-cm", type=float, default=1.1,
                        help="Placement scatter. 1.1 cm matches the 22 December fit")
    parser.add_argument("--offset-cm", type=float, default=10, help="Unmeasured offset to test")
    parser.add_argument("--speed", type=float, default=1510.)
    parser.add_argument("--band", type=float, nargs=2, default=[3000, 8000], metavar=("F0", "F1"))
    a = parser.parse_args()
    if len(set(a.marks)) < 3 or min(a.marks) <= 0 or a.passes < 1:
        parser.error("Use at least three distinct positive marks and one or more passes")
    band = dict(f0=a.band[0], f1=a.band[1])
    print(f"Marks {', '.join(f'{m:g}' for m in a.marks)} m, {a.passes} pass(es)")
    print(f"Placement scatter {a.placement_cm:g} cm   95% interval of +/- "
          f"{half_width(a.marks, a.passes, a.placement_cm/100, a.speed):.0f} m/s")
    shift = apparent_speed(a.marks, a.speed, offset=a.offset_cm/100, **band) - a.speed
    print(f"Hidden offset {a.offset_cm:g} cm       bias {shift:+.0f} m/s")
    if a.depth:
        # Depth is never known exactly, so report the worst case close to the plan.
        near = [apparent_speed(a.marks, a.speed, depth=z, **band) - a.speed
                for z in np.linspace(.9*a.depth, 1.1*a.depth, 9)]
        if np.all(np.isfinite(near)):
            print(f"Surface echo, {a.depth:g} m deep  bias up to {max(near, key=abs):+.0f} m/s within 10% of that depth")
        else:
            print(f"Surface echo, {a.depth:g} m deep  can make the delay trend unusable")


if __name__ == "__main__":
    main()
