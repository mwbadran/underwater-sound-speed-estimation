"""Check one pool session recorded as simultaneous transmit and hydrophone WAV channels."""

import argparse
import csv
from datetime import datetime
from pathlib import Path

import matplotlib
import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import find_peaks

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from check_pilot import read_channels
from estimate_speed import fit_speed, matched_filter, pick_peaks


def read_table(path, required):
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if not set(required).issubset(reader.fieldnames or []):
            raise ValueError(f"Check the header and comma separators in {path.name}.")
        return [{key: (value or "").strip() for key, value in row.items() if key}
                for row in reader]


def write_table(path, rows, columns):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def reference_centres(tx, fs):
    # One envelope maximum per isolated transmit burst. Do not count carrier cycles.
    power = uniform_filter1d(tx ** 2, size=max(1, round(fs * 0.001)))
    active = 0.09 * power.max()
    peaks, _ = find_peaks(power, height=active, distance=max(1, round(fs * 0.1)))
    if not len(peaks) or np.mean(power > active) > 0.3:
        raise ValueError("No isolated Tx bursts. Check the channel order and waveform.")
    return peaks


def ping_envelope(tx, rx, centre, fs, args):
    # Take the actual transmitted pulse from this recording, including its taper.
    half = round(fs * args.pulse_ms / 1000)
    start, stop = centre - half, centre + half
    high = int(np.floor(fs * args.max_ms / 1000))
    if high < 3 or half < 2:
        raise ValueError("Check the sample rate, pulse length and lag limits.")
    if start < high or stop + high > len(tx):
        raise ValueError("Capture more silence before and after the train.")
    reference = tx[start:stop]
    # For mode='valid', index high aligns the received window with the reference.
    envelope = matched_filter(rx[start - high:stop + high], reference)
    lag_ms = np.arange(-high, high + 1) * 1000 / fs
    return lag_ms, envelope


def refine_peak(envelope, index):
    """Locate the vertex of a parabola through a local maximum and its neighbours."""
    left, peak, right = envelope[index - 1:index + 2]
    curvature = left - 2 * peak + right
    if curvature >= 0:
        return float(index)
    return index + 0.5 * (left - right) / curvature


def arrival_peaks(envelope, fs, min_ms):
    high = len(envelope) // 2
    # find_peaks skips the first point, so include one neighbour before the limit.
    # A limit of zero considers positive delays starting at one sample.
    low = max(0, int(np.ceil(fs * min_ms / 1000)) - 1)
    if high - low < 3:
        raise ValueError("Increase the delay search window.")
    # Negative lags provide a local background estimate well before the Tx peak.
    noise = envelope[:high // 2]
    gate = envelope[high + low:]
    floor = 3 * noise.max()
    if envelope[:high - low].max() > max(2 * gate.max(), 3 * np.median(noise)):
        raise ValueError("Large negative lag. Check whether Tx and Rx are swapped.")
    first, strongest, threshold = pick_peaks(gate, floor)
    return first + low, strongest + low, threshold


def analyse_recording(path, row, args, output, pings):
    fs, (tx, rx) = read_channels(path, args.tx, args.rx, reject_clipping=True)
    centres = reference_centres(tx, fs)
    run = row["run_id"]
    valid = []
    traces = []
    fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
    try:
        for i, centre in enumerate(centres, 1):
            ping = dict(run_id=run, ping_id=i, reference_index_samples=centre, fs_hz=fs)
            pings.append(ping)
            try:
                times, envelope = ping_envelope(tx, rx, centre, fs, args)
                ax.plot(times, envelope, color="#24587a", alpha=0.45, lw=1.1)
                first, largest, threshold = arrival_peaks(envelope, fs, args.min_ms)
            except ValueError as error:
                ping.update(accepted="no", rejection_reason=str(error))
                continue
            zero = len(envelope) // 2
            lag = refine_peak(envelope, zero + first) - zero
            strongest = refine_peak(envelope, zero + largest) - zero
            ping.update(accepted="yes", lag_samples=lag, strongest_lag_samples=strongest,
                        first_arrival_index_samples=centre + lag, threshold=threshold)
            valid.append((lag, strongest))
            if run in ("near", "far", "return"):
                traces.append(envelope)
            label = len(valid) == 1
            ax.scatter(times[zero + largest], envelope[zero + largest], s=75, facecolors="none",
                       edgecolors="#c45a16", label="Strongest" if label else None, zorder=3)
            ax.scatter(times[zero + first], envelope[zero + first], s=18, color="#00765b",
                       label="First candidate" if label else None, zorder=4)
        ax.axvspan(0, args.min_ms, color="gray", alpha=0.14)
        ax.set(title=f"{path.name}   /   {len(valid)} of {len(centres)} pings detected",
               xlabel="Delay from recorded transmission (ms)", ylabel="Correlation envelope",
               xlim=(-0.25, args.max_ms))
        if valid:
            ax.legend()
        fig.savefig(output / f"{path.stem}.png", dpi=135)
    finally:
        plt.close(fig)
    if not valid:
        raise ValueError(pings[-1]["rejection_reason"])
    if traces:
        row["pilot_trace"] = np.median(traces, axis=0)
    lags, strongest = np.asarray(valid).T
    row.update(fs_hz=fs, valid_pings=len(valid), total_pings=len(centres),
               median_lag_samples=np.median(lags), strongest_lag_samples=np.median(strongest),
               delay_ms=1000 * np.median(lags) / fs, spread_ms=1000 * np.ptp(lags) / fs)


def compare_profiles(folder, speed, rows):
    path = folder / "profiles.csv"
    if not path.exists():
        return ["Profiler comparison pending. Save readings at the acoustic depth."]
    profiles = read_table(path, ["phase", "depth_m", "speed_m_per_s"])
    if sorted(p["phase"] for p in profiles) != ["after", "before"]:
        return ["Select one before and one after reading at the acoustic depth in profiles.csv."]
    if not all(p["depth_m"] and p["speed_m_per_s"] for p in profiles):
        return ["Profiler comparison pending. Enter both depths and speeds in profiles.csv."]
    depths = [p["depth_m"] for p in profiles]
    depths.extend(r.get(key, "") for r in rows for key in ("tx_depth_m", "rx_depth_m"))
    if not all(depths) or len(set(map(float, depths))) != 1 or float(depths[0]) <= 0:
        return ["Check measured depths. Automatic comparison requires a common recorded depth."]
    values = np.array([float(p["speed_m_per_s"]) for p in profiles])
    if not np.all(np.isfinite(values)) or np.any(values <= 0):
        raise ValueError("Check profiler speeds in m/s.")
    reference = values.mean()
    error = speed - reference
    return [f"Profiler mean {reference:.2f} m/s, change magnitude {np.ptp(values):.2f} m/s.",
            f"Estimate minus profiler {error:+.2f} m/s. Absolute error {abs(error):.2f} m/s "
            f"({100 * abs(error) / reference:.2f}%)."]


def plot_pilot(output, by_id):
    fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
    limit = 0
    for name, color in (("near", "#00695c"), ("far", "#b44b0b"), ("return", "#6141a7")):
        if name not in by_id:
            continue
        row = by_id[name]
        trace = row["pilot_trace"]
        times = (np.arange(len(trace)) - len(trace) // 2) * 1000 / row["fs_hz"]
        delay = row["delay_ms"]
        limit = max(limit, delay + 0.45)
        ax.plot(times, trace / trace.max(), label=f"{name}   {1000 * delay:.1f} us", color=color)
        ax.axvline(delay, color=color, ls="--", lw=1)
    ax.axvline(0, color="grey", lw=1)
    ax.set(xlim=(-0.2, min(limit, times[-1])), ylim=(0, 1.28),
           title="First candidates at the pilot positions", xlabel="Delay from transmission (ms)",
           ylabel="Normalized median correlation")
    ax.legend(ncol=3, loc="upper center")
    fig.savefig(output / "pilot.png", dpi=150)
    plt.close(fig)


def summarize(folder, output, rows):
    lines = []
    by_id = {r["run_id"]: r for r in rows}
    if "near" in by_id and "far" in by_id:
        near, far = by_id["near"], by_id["far"]
        delta = far["delay_ms"] - near["delay_ms"]
        plot_pilot(output, by_id)
        lines.append(f"Far minus near {delta:+.3f} ms ({delta*1000:+.1f} us, "
                     f"{delta*near['fs_hz']/1000:+.2f} samples). Check pilot.png.")
        if delta <= 0:
            lines.append("STOP. Recheck timing, channel order, file labels and echoes.")
        elif delta <= max(near["spread_ms"], far["spread_ms"]):
            lines.append("STOP. Delay variation at one position is as large as the measured shift.")
        if near["distance_m"] and far["distance_m"]:
            span = float(far["distance_m"]) - float(near["distance_m"])
            if span > 0:
                lines.append(f"For {span:g} m extra travel, expect roughly {span / 1.5:.3f} ms "
                             "using 1500 m/s as a planning value.")
            else:
                lines.append("Check distances. Far should be farther from the source than near.")
    if "return" in by_id and "near" in by_id:
        change = by_id["return"]["delay_ms"] - by_id["near"]["delay_ms"]
        lines.append(f"Return minus near {change*1000:+.1f} us. Verify the two distances match.")
    selected = [r for r in rows if r["use_for_fit"].lower() == "yes" and r["distance_m"]]
    distances = np.array([float(r["distance_m"]) for r in selected])
    if len(np.unique(distances)) < 3:
        return lines + ["For a fit, enter at least three different measured distances for sweep runs."]
    seconds = np.array([r["delay_ms"] / 1000 for r in selected])
    speed, offset = fit_speed(distances, seconds)
    lines.append(f"Provisional first-arrival fit {speed:.2f} m/s. Fixed delay {1000*offset:.3f} ms.")
    strongest = np.array([r["strongest_lag_samples"] / r["fs_hz"] for r in selected])
    try:
        alternative, _ = fit_speed(distances, strongest)
        lines.append(f"Strongest-peak fit {alternative:.2f} m/s.")
    except ValueError:
        lines.append("Strongest peaks do not give a positive slope. Inspect the traces.")
    fig, (ax, residual) = plt.subplots(2, 1, sharex=True, figsize=(8, 6), layout="constrained")
    ends = np.array([distances.min(), distances.max()])
    ax.plot(ends, 1000 * (offset + ends / speed), color="#24587a")
    residual.axhline(0, color="gray", ls="--")
    for row, d, delay in zip(selected, distances, seconds):
        error_us = 1e6 * (delay - offset - d / speed)
        row["residual_us"] = error_us
        for axis, value in [(ax, 1000 * delay), (residual, error_us)]:
            axis.scatter(d, value, color="#00765b")
            axis.annotate(row["run_id"], (d, value), xytext=(4, 3), textcoords="offset points")
    ax.set(title=f"Provisional one-way speed   {speed:.1f} m/s", ylabel="Median delay (ms)")
    residual.set(xlabel="Measured distance (m)", ylabel="Residual (microseconds)")
    fig.savefig(output / "fit.png", dpi=135)
    plt.close(fig)
    try:
        lines.extend(compare_profiles(folder, speed, selected))
    except ValueError as error:
        lines.append(f"Check profiles.csv and depths. {error}")
    return lines


def check_run(row, lines):
    run = row["run_id"]
    expected = row.get("expected_pings") or str(row["total_pings"])
    lines.append(f"{run}  {row['valid_pings']}/{row['total_pings']} pings, "
                 f"median {row['delay_ms']:.3f} ms, range of delays {row['spread_ms']:.3f} ms.")
    if str(row["total_pings"]) != expected:
        lines.append(f"Check {run}. Expected {expected} transmissions. Excluded from fit.")
        row["use_for_fit"] = "no"
    if row["valid_pings"] != row["total_pings"] or row["spread_ms"] > 0.1:
        lines.append(f"Check {run}. Missing or unstable arrivals. Excluded from fit.")
        row["use_for_fit"] = "no"
    if not row["distance_m"]:
        row["use_for_fit"] = "no"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Folder containing runs.csv and recordings")
    parser.add_argument("--tx", type=int, default=1, help="Recorded waveform channel, from 1")
    parser.add_argument("--rx", type=int, default=2, help="Hydrophone channel, from 1")
    parser.add_argument("--pulse-ms", type=float, default=10)
    parser.add_argument("--min-ms", type=float, default=0.25)
    parser.add_argument("--max-ms", type=float, default=12)
    args = parser.parse_args()
    if min(args.tx, args.rx) < 1 or args.tx == args.rx:
        parser.error("Use different channel numbers, counting from 1.")
    if not (0 < args.pulse_ms < np.inf and 0 <= args.min_ms < args.max_ms < np.inf):
        parser.error("Check pulse length and lag limits.")
    folder = args.folder
    columns = ["run_id", "acoustic_file", "distance_m", "use_for_fit"]
    try:
        runs = read_table(folder / "runs.csv", columns)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    if len({r["run_id"] for r in runs}) != len(runs) or not all(r["run_id"] for r in runs):
        parser.error("Give each row a unique run_id.")
    files = [r["acoustic_file"].casefold() for r in runs if r["acoustic_file"]]
    if len(set(files)) != len(files):
        parser.error("Each recording should appear once in runs.csv.")
    if not any((folder / r["acoustic_file"]).is_file() for r in runs):
        print("Ready. Save near.wav and far.wav beside runs.csv, then run again.")
        return
    # A failed retake must never leave a previous plot looking like a new result.
    output = folder / "results" / datetime.now().strftime("%Y-%m-%d_%H-%M-%S_%f")
    output.mkdir(parents=True)
    rows, pings, lines = [], [], []
    for row in runs:
        path = folder / row["acoustic_file"]
        if not path.is_file():
            if row["distance_m"]:
                lines.append(f"Missing recording for {row['run_id']} at {path.name}.")
            continue
        try:
            analyse_recording(path, row, args, output, pings)
        except (ValueError, OSError) as error:
            lines.append(f"Recheck {path.name}. {error}")
            continue
        row["setup_id"] = row.get("setup_id") or folder.resolve().name
        check_run(row, lines)
        rows.append(row)
    if not rows:
        lines.append("No usable recordings. Check the reference waveform, channels and levels.")
    elif len({(r["setup_id"], r["fs_hz"]) for r in rows}) > 1:
        lines.append("Mixed setups or sample rates. Keep one setup per folder and rerun.")
    else:
        try:
            lines.extend(summarize(folder, output, rows))
        except ValueError as error:
            lines.append(f"Check distances and timing. {error}")
    write_table(output / "pings.csv", pings, [
        "run_id", "ping_id", "fs_hz", "reference_index_samples", "first_arrival_index_samples",
        "lag_samples", "strongest_lag_samples", "threshold", "accepted", "rejection_reason"])
    write_table(output / "runs.csv", rows, [
        "setup_id", *columns, "fs_hz", "expected_pings", "valid_pings", "total_pings", "median_lag_samples",
        "strongest_lag_samples", "delay_ms", "spread_ms", "residual_us"])
    summary = "\n".join(lines)
    (output / "summary.txt").write_text(summary + "\n", encoding="utf-8")
    print(summary)
    print(f"Review the plots and ping counts in {output}. The first candidate can be an echo.")


if __name__ == "__main__":
    main()
