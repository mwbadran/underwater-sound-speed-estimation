"""Project 9. Simulate a pool experiment or fit measured delays from a CSV."""

import csv
import sys

import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import correlate, find_peaks, hilbert

from generate_signal import FS, RESULTS, make_chirp


def simulate_ping(s, distance, speed, rng):
    """The pulse starts at sample zero. The hardware adds a fixed delay."""
    depth = 1.25  # metres, same for transmitter and receiver
    offset = 48   # samples
    echo_distance = np.hypot(distance, 2 * depth)
    x = rng.normal(0, 0.04, 2400)
    # The surface reflection is deliberately stronger and phase inverted.
    for length, gain in [(distance, 0.65), (echo_distance, -1.0)]:
        k = offset + round(FS * length / speed)
        x[k:k + len(s)] += gain * s
    return x


def matched_filter(x, s):
    # With a full pulse inside x, index k is the start of a candidate copy.
    r = correlate(x, s, mode="valid")
    return np.abs(hilbert(r)) / np.sum(s**2)


def pick_peaks(envelope, noise_limit):
    # Reject weak sidelobes in this example. Real thresholds need a pool pilot.
    threshold = max(noise_limit, 0.25 * envelope.max())
    peaks, _ = find_peaks(envelope, height=threshold)
    if len(peaks) == 0:
        raise ValueError("No clear arrival. Inspect the recording.")
    first = peaks[0]
    strongest = peaks[np.argmax(envelope[peaks])]
    return first, strongest, threshold


def fit_speed(d, t):
    """Fit t = offset + slope * d in seconds and metres."""
    d, t = np.asarray(d, dtype=float), np.asarray(t, dtype=float)
    if not np.all(np.isfinite(d)) or not np.all(np.isfinite(t)) or np.any(d <= 0):
        raise ValueError("Check the measured distances and delays.")
    if len(np.unique(d)) < 3:
        raise ValueError("Use at least three distinct distances to check the fit.")
    slope, offset = np.polyfit(d, t, 1)
    if slope <= 0 or np.ptp(t) == 0:
        raise ValueError("Delay should increase with distance. Check the timing.")
    return 1 / slope, offset


def plot_fit(ax, distances, times, label, color):
    speed, offset = fit_speed(distances, times)
    print(f"{label}: {speed:.2f} m/s, offset {1000 * offset:.4f} ms")
    d = np.array([min(distances), max(distances)])
    ax.scatter(distances, 1000 * times, color=color, zorder=3)
    ax.plot(d, 1000 * (offset + d / speed), color=color,
            label=f"{label}   {speed:,.1f} m/s")
    ax.set(xlabel="Distance (m)", ylabel="Measured delay (ms)")
    ax.grid(alpha=0.2)
    ax.legend(frameon=False)
    return speed, offset


def run_simulation():
    print("Simulation only. All recordings and distances are synthetic.")
    speed = 1500.0  # known value for generating and checking the example
    s = make_chirp()
    rng = np.random.default_rng(9)
    noise = rng.normal(0, 0.04, 2400)
    noise_limit = 5 * matched_filter(noise, s).max()
    ranges = [2, 3.5, 5, 6.5, 8]
    distances, early, largest = [], [], []
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.4), layout="constrained")
    teal, orange = "#00766f", "#ba511d"

    for target in ranges + ranges[::-1]:
        # Move and remeasure the receiver, then send ten pings at this position.
        d = round(target + rng.uniform(-0.03, 0.03), 3)
        first_lags, largest_lags = [], []
        for _ in range(10):
            x = simulate_ping(s, d, speed, rng)
            envelope = matched_filter(x, s)
            first, strongest, threshold = pick_peaks(envelope, noise_limit)
            first_lags.append(first)
            largest_lags.append(strongest)

        if not distances:
            ms = 1000 * np.arange(len(envelope)) / FS
            left.plot(ms, envelope, color="#234565")
            left.axhline(threshold, color="gray", ls="--", lw=1)
            left.text(1.05, threshold + 0.025, "Threshold", color="#505563")
            for k, name, color in [(first, "First", teal), (strongest, "Largest", orange)]:
                left.scatter(ms[k], envelope[k], color=color, zorder=3)
                left.text(ms[k], envelope[k] + 0.06, name, ha="center", color=color)
            left.set(title=f"One ping at {d:.2f} m", xlabel="Lag (ms)",
                     ylabel="Matched filter envelope", xlim=(1, 3.5), ylim=(0, 1.23))
        distances.append(d)
        early.append(np.median(first_lags) / FS)
        largest.append(np.median(largest_lags) / FS)

    right.set_title("Median delay at each placement")
    estimate, _ = plot_fit(right, distances, np.array(early), "First", teal)
    plot_fit(right, distances, np.array(largest), "Largest", orange)
    fig.suptitle(f"Simulated pool experiment   /   True speed {speed:,.0f} m/s",
                 fontsize=15, fontweight="bold", color="#173650")
    fig.savefig(RESULTS / "simulation.png", dpi=160)
    print(f"First-peak error: {estimate - speed:+.2f} m/s")
    print("Saved results/simulation.png")


def check_runs(path):
    """Use one row per placement with manually checked reference-relative lags."""
    with open(path, newline="", encoding="utf-8-sig") as file:
        rows = [r for r in csv.DictReader(file) if r["use_for_fit"].strip().lower() == "yes"]
    setups = {r["setup_id"].strip() for r in rows}
    rates = {float(r["fs_hz"]) for r in rows}
    if len(setups) != 1 or "" in setups or len(rates) != 1:
        raise ValueError("Select rows marked yes from one setup and sample rate.")
    fs = rates.pop()
    if not np.isfinite(fs) or fs <= 0:
        raise ValueError("Invalid sample rate.")
    d = np.array([float(r["distance_m"]) for r in rows])
    t = np.array([float(r["median_lag_samples"]) for r in rows]) / fs
    fig, ax = plt.subplots(layout="constrained")
    ax.set_title("One-way travel time from checked lags")
    speed, offset = plot_fit(ax, d, t, "Measured", "#00766f")
    residuals = t - (offset + d / speed)
    for row, error in zip(rows, residuals):
        print(f"{row['run_id']} residual: {1e6 * error:+.1f} microseconds")
    fig.savefig(RESULTS / "fit.png", dpi=160)
    print("Saved results/fit.png")


if __name__ == "__main__":
    RESULTS.mkdir(exist_ok=True)
    if len(sys.argv) == 1:
        run_simulation()
    elif len(sys.argv) == 2:
        check_runs(sys.argv[1])
    else:
        raise SystemExit("Usage: python src/estimate_speed.py [data/runs.csv]")
