"""Sensitivity of the five-position forward estimate, using saved ping delays."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def slope(x, y):
    return float(np.polyfit(x, y, 1)[0])


def speed(x, y):
    return 1e6 / slope(x, y)


def analyze(folder, comparison=None):
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    groups = read_rows(folder / "group_delays.csv")
    pings = read_rows(folder / "ping_delays.csv")
    if [row["mark"] for row in groups] != ["R start", *"ABCDE", "R end"]:
        raise ValueError("Expected the forward run R A B C D E R")
    x = np.array([float(row["horizontal_range_m"]) for row in groups[1:-1]])
    if not np.all(np.diff(x) > 0):
        raise ValueError("The forward ranges must increase from A to E")
    t = np.array([float(row["scheduled_s"]) for row in pings])
    delays = np.array([float(row["corrected_delay_us"]) for row in pings])
    indices = [np.flatnonzero([p["mark"] == g["mark"] for p in pings]) for g in groups]
    if [len(i) for i in indices] != [3, 10, 10, 10, 10, 10, 3]:
        raise ValueError("Expected all 56 pings")
    first, last = indices[0], indices[-1]
    inner = indices[1:-1]
    span = t[last].mean() - t[first].mean()

    def medians(values, subset=slice(None)):
        return np.array([np.median(values[i[subset]]) for i in inner])

    y = medians(delays)
    measured = speed(x, y)
    if abs(measured - summary["fit"]["speed_m_s"]) > 0.01:
        raise ValueError("Saved summary and ping fit disagree")
    profiler = summary.get("profiler_speed_m_s")
    c = float(comparison if comparison is not None else profiler or 1500)
    if not np.isfinite(c) or c <= 0:
        raise ValueError("Use a positive comparison speed")
    source = ("the independent profiler reading" if comparison is None and profiler
              else "a hypothetical comparison speed")
    interval = x[-1] - x[0]
    elapsed = t[inner[-1]].mean() - t[inner[0]].mean()
    expected = 1e6 * interval / c
    observed = y[-1] - y[0]
    scale = c / measured
    # A changed final reference range is absorbed into the estimated clock rate.
    # Add its linearly interpolated travel time back to individual ping times.
    fraction = (t - t[first].mean()) / span

    def reference_slope(delta_m):
        return slope(x, medians(delays + fraction * delta_m * 1e6 / c))

    low, high = -1., 1.
    target = 1e6 / c
    if not reference_slope(low) < target < reference_slope(high):
        raise ValueError("Comparison requires over 1 metre of reference displacement")
    for _ in range(50):
        mid = (low + high) / 2
        if reference_slope(mid) < target:
            low = mid
        else:
            high = mid
    change = (low + high) / 2
    # Recompute the reference line from just the 1st, 2nd or 3rd pair.
    pairs = []
    for i, j in zip(first, last):
        line = delays[i] + (delays[j] - delays[i]) * (t - t[i]) / (t[j] - t[i])
        pairs.append(speed(x, medians(delays - line)))
    halves = [speed(x, medians(delays, part)) for part in (slice(5), slice(5, 10))]
    omitted = [speed(np.delete(x, i), np.delete(y, i)) for i in range(len(x))]
    lines = [
        "# Pool estimate and sensitivity to measurement errors",
        "",
        f"The five horizontal distances give **{measured:,.3f} m/s**. The difference is "
        f"**{measured-c:+,.3f} m/s ({100*(measured/c-1):+.2f}%)** relative to {c:,.3f} m/s, {source}. "
        "All 56 chirps were detected. The fit uses five positions, each represented "
        "by the median of ten chirps. The two three-chirp reference groups set the clock correction.",
        "",
        "## How much distance or timing error would it take?",
        "",
        f"From A to E the nominal span was {interval*100:.1f} cm. The observed delay change was "
        f"{observed:.2f} µs versus {expected:.2f} µs at the comparison speed. "
        f"That observed delay would correspond to {observed*c/1e4:.2f} cm. "
        "This check uses only the endpoints. The speed estimate uses all five positions.",
        "",
        "| Mark | Horizontal distance | Delay after clock correction | Implied travel distance increase from A at comparison speed |",
        "|---|---:|---:|---:|",
    ]
    for mark, distance, delay in zip("ABCDE", x, y):
        lines.append(f"| {mark} | {distance*100:.1f} cm | {delay:.2f} µs | {(delay-y[0])*c/1e4:.2f} cm |")
    lines += [
        "",
        f"Using all five points, a uniform scale factor of {scale:.3f} would reconcile the slope. "
        f"That amounts to an effective {scale*10:.2f} cm per nominal 10 cm. "
        "A constant error in the distance origin leaves the slope unchanged.",
        "",
        "## What if the instruments were at different depths or off to one side?",
        "",
        "For a fixed perpendicular separation h, the straight path is √(x² + h²), where x is the "
        "horizontal mark along the line. The value of h combines vertical and sideways offsets. "
        "Each row refits the original delays using that hypothetical geometry.",
        "",
        "| Assumed offset | A–E path length change | Refit speed |",
        "|---:|---:|---:|",
    ]
    for cm in (0, 5, 10, 20, 30, 35):
        path = np.hypot(x, cm/100)
        lines.append(f"| {cm} cm | {100*(path[-1]-path[0]):.2f} cm | {speed(path,y):,.1f} m/s |")
    lines += [
        "",
        "These scenarios assume the same offset at all five stops and an accurate horizontal origin. "
        "If a support tilted or drifted differently at each stop, the effect could differ. "
        "No offset was measured independently.",
        "",
        "## What if the reference was different on return?",
        "",
        "Any fixed gap at R cancels because the distance fit has a free intercept. "
        "A changed gap shifts the estimated clock rate. "
        f"To explain the full difference through this effect alone, the final gap would have to be "
        f"{abs(change)*100:.1f} cm {'larger' if change >= 0 else 'smaller'} than the initial gap. "
        f"This calculation interpolates the change over {span:.0f} s and refits the five medians.",
        "",
        f"The marks were visited in increasing order over {elapsed:.0f} s from A to E. "
        "A residual timing trend over those minutes can imitate a distance effect. "
        "Both reference groups also had competing correlation peaks. Reflections can shift a peak even "
        "when the same measurement repeats closely.",
        "",
        "## Checks using the existing recordings",
        "",
        f"- Using the first five and last five chirps at each position gives {halves[0]:,.0f} and {halves[1]:,.0f} m/s.",
        f"- Replacing the average clock correction with each corresponding reference pair in turn gives "
        + ", ".join(f"{v:,.0f}" for v in pairs) + " m/s.",
        f"- Leaving out each of A–E in turn gives results from {min(omitted):,.0f} to {max(omitted):,.0f} m/s.",
        "",
        "These are sensitivity checks on a single run. They share the same geometry and timing assumptions. "
        "The comparison speed is used only to quantify the discrepancy and test hypothetical explanations. "
        "The data cannot identify one cause or establish a unique correction.",
    ]
    if comparison is None and profiler and summary.get("profiler_utc"):
        lines[3:3] = ["", f"The device reading was recorded at {summary['profiler_utc']}. "
                      "Its depth relative to the acoustic path is unconfirmed."]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Output directory from analyze_continuous_run.py")
    parser.add_argument("--comparison", type=float, help="Hypothetical speed in m/s, defaults to profiler if recorded or 1500")
    args = parser.parse_args()
    report = analyze(args.folder, args.comparison)
    dest = args.folder / "forward_sensitivity.md"
    dest.write_text(report, encoding="utf-8")
    print(dest)
