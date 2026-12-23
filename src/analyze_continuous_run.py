"""Analyze one recorded 596-second chirp sequence with reference groups."""
import argparse
import csv
from datetime import datetime, timedelta, timezone
import html
import json
from pathlib import Path
import wave

import numpy as np

import arrival_check as ac
import long_run as lr


def write_csv(path, columns, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(rows)


def delay_groups(groups, starts):
    reference_span = starts[-1] - starts[0]
    baseline = np.mean(groups[0])
    clock_ratio = (np.mean(groups[-1]) - baseline) / reference_span
    delays = [(times - baseline - (start + np.arange(len(times)) - 1) * clock_ratio) * 1e6
              for start, times in zip(starts, groups)]
    return delays, (clock_ratio - 1) * 1e6


def fit_ranges(ranges, delays_us):
    slope, intercept = np.polyfit(ranges, delays_us, 1)
    prediction = slope * ranges + intercept
    residual = delays_us - prediction
    if slope <= 0:
        raise ValueError("Delay does not increase with range")
    return dict(speed_m_s=float(1e6 / slope), slope_us_m=float(slope),
                intercept_us=float(intercept), residual_rms_us=float(np.sqrt(np.mean(residual**2))),
                r_squared=float(1 - np.sum(residual**2) / np.sum((delays_us - np.mean(delays_us))**2)),
                residual_us=residual.tolist())


def prefix_check(spans, groups, template_file, starts, ranges, fs):
    """Sensitivity to template length, retaining the peak near the full-band match."""
    template = ac.chirp_template(template_file, fs)
    onset = np.flatnonzero(abs(template) > .01 * max(abs(template)))[0]
    rows = []
    for ms in range(4, 11):
        short = template[:onset + round(ms * fs / 1000)]
        selected = []
        for group in groups:
            times = []
            for timestamp in group:
                left = round((timestamp - .005) * fs) / fs
                signal, _ = lr.clip(spans, left, left + .024)
                envelope = ac.matched_envelope(signal, short)
                center = round((timestamp - left) * fs)
                lo, hi = center - round(.0015 * fs), center + round(.0015 * fs)
                peak = lo + int(np.argmax(envelope[lo:hi]))
                times.append(left + ac.relative_peak(envelope, peak) / fs)
            selected.append(np.asarray(times))
        delays, _ = delay_groups(selected, starts)
        medians = np.array([np.median(d) for d in delays[1:-1]])
        rows.append([ms, *medians, fit_ranges(ranges, medians)["speed_m_s"]])
    return rows


def plots(out, groups, delays, traces, ranges, labels, starts, flags, fit, profiler=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    colors = ["#7d8791", "#167c80", "#3884b8", "#8261a7", "#c27832", "#c34862", "#7d8791"]
    fig, axes = plt.subplots(2, 1, figsize=(9.4, 7.4), constrained_layout=True)
    for start, delay, name, color in zip(starts, delays, labels, colors):
        axes[0].scatter(start + np.arange(len(delay)), delay, color=color, s=14, label=name)
    axes[0].set(xlabel="Nominal seconds from playback start", ylabel="Clock-corrected delay (µs)",
                title="56 detected chirps in seven groups")
    axes[0].grid(alpha=.2)
    axes[0].legend(ncol=7, loc="upper left", fontsize=8)
    medians = np.array([np.median(d) for d in delays[1:-1]])
    spreads = np.array([[m - np.min(d), np.max(d) - m] for m, d in zip(medians, delays[1:-1])]).T
    axes[1].errorbar(ranges, medians, yerr=spreads, fmt="o", color="#167c80",
                     ecolor="#488e92", capsize=4, label="Group median and min–max")
    x = np.linspace(min(ranges), max(ranges), 100)
    axes[1].plot(x, fit["slope_us_m"] * x + fit["intercept_us"], "--", color="#173b50",
                 label=f"Fit: {fit['speed_m_s']:.1f} m/s")
    if profiler is not None:
        # Only the slope is known. Center the comparison at the data centroid.
        axes[1].plot(x, medians.mean() + (x-ranges.mean()) * 1e6 / profiler,
                     color="#b24f1c", linewidth=1.3,
                     label=f"Device slope: {profiler:,.3f} m/s (centered)")
    for name, x, y in zip(labels[1:-1], ranges, medians):
        offset = (0, 9) if name in ("A", "B") else (5, -14)
        axes[1].annotate(name, (x, y), xytext=offset, textcoords="offset points")
    axes[1].set(xlabel="Recorded horizontal distance (m)", ylabel="Clock-corrected delay (µs)",
                title="Provisional speed from five positions")
    axes[1].grid(alpha=.2)
    axes[1].legend(loc="upper left", fontsize=9)
    fig.savefig(out / "delay_fit.png", dpi=180)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(9.4, 4.7), constrained_layout=True)
    axis = np.arange(-150,301) / 100
    for trace, label, color in zip(traces, labels, colors):
        ax.plot(axis, trace, label=label, color=color, linewidth=1.4,
                linestyle="--" if label=="R end" else "-")
    ax.axvline(0, color="#222", linewidth=.7)
    ax.set(xlabel="Time relative to each selected matched peak (ms)", ylabel="Normalized correlation envelope",
           title="Direct-arrival and multipath ambiguity check")
    ax.grid(alpha=.2)
    ax.legend(ncol=7, fontsize=8, loc="upper right")
    fig.savefig(out / "correlation_peaks.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recordings", type=Path, required=True)
    parser.add_argument("--template", type=Path, required=True)
    parser.add_argument("--start", required=True, help="Approximate playback time in UTC, ISO date and time")
    parser.add_argument("--ranges", nargs=5, type=float, required=True, help="Five horizontal ranges in metres, in measured order")
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profiler-speed", type=float, help="Independent profiler measurement, m/s")
    parser.add_argument("--profiler-utc", help="Device reading time, ISO 8601 in UTC")
    parser.add_argument("--profiler-pressure-dbar", type=float, help="Displayed pressure in dbar")
    parser.add_argument("--profiler-temperature-c", type=float, help="Displayed temperature in degrees Celsius")
    args = parser.parse_args()
    ranges = np.asarray(args.ranges)
    if not np.isfinite(ranges).all() or min(ranges) <= 0 or len(set(ranges)) != 5:
        parser.error("Enter five distinct positive measured ranges")
    if args.profiler_speed is not None and not (np.isfinite(args.profiler_speed) and args.profiler_speed > 0):
        parser.error("Enter a positive measured profiler speed")
    device_values = (args.profiler_pressure_dbar, args.profiler_temperature_c)
    if any(v is not None and not np.isfinite(v) for v in device_values):
        parser.error("Device readings must be finite")
    if args.profiler_speed is None and any(v is not None for v in (*device_values, args.profiler_utc)):
        parser.error("Device metadata requires --profiler-speed")
    device_time = None
    if args.profiler_utc is not None:
        try:
            device_time = datetime.fromisoformat(args.profiler_utc.replace("Z", "+00:00"))
        except ValueError:
            parser.error("Use an ISO date and time for --profiler-utc")
        if device_time.tzinfo is None:
            device_time = device_time.replace(tzinfo=timezone.utc)
        device_time = device_time.astimezone(timezone.utc)
    starts = lr.STARTS_10MIN
    labels = ["R start", *("EDCBA" if args.reverse else "ABCDE"), "R end"]
    args.output.mkdir(parents=True, exist_ok=True)
    files = ac.recording_index(args.recordings)
    if not files:
        raise ValueError("No timestamped raw WAVs found")
    start = ac.utc_time(args.start, files)
    inventory = []
    for begin, end, path in files:
        with wave.open(str(path), "rb") as wav:
            inventory.append([path.name, begin.isoformat(), end.isoformat(), wav.getframerate(),
                              wav.getnchannels(), wav.getsampwidth()*8, wav.getnframes(), ac.sequence(path)])
    with wave.open(str(args.template), "rb") as wav:
        if wav.getnframes() != 596 * wav.getframerate():
            raise ValueError("Expected the 596-second transmitted WAV")
    spans = lr.intervals(args.recordings, "Back" if args.reverse else "Out", args.start, 596)
    groups, flags, traces = lr.measure(spans, args.template, starts)
    fs = inventory[0][3]
    delays, ppm = delay_groups(groups, starts)
    medians = np.asarray([np.median(d) for d in delays[1:-1]])
    fit = fit_ranges(ranges, medians)
    reference = [None, *ranges.tolist(), None]
    summaries, pings = [], []
    for label, scheduled, times, corrections, distance in zip(labels, starts, groups, delays, reference):
        group_flags = set()
        for i, (time, delay) in enumerate(zip(times, corrections), 1):
            left = round((time-.015)*fs)/fs
            signal, _ = lr.clip(spans, left, left+.045)
            template = ac.chirp_template(args.template, fs)
            envelope = ac.matched_envelope(signal, template)
            _, issues = ac.locate(signal, template, int(np.argmax(envelope)), fs, [])
            group_flags.update(issues)
            pings.append([label, i, scheduled+i-1, (start+timedelta(seconds=float(time))).isoformat(),
                          distance, delay, float(np.max(np.abs(signal))), "; ".join(sorted(issues))])
        summaries.append([label, scheduled, (start+timedelta(seconds=float(times[0]))).isoformat(), distance,
                          len(times), float(np.median(corrections)), float(np.ptp(corrections)),
                          float((np.polyfit(np.arange(len(times)), times, 1)[0]-1)*1e6),
                          "; ".join(sorted(group_flags))])
    sensitivity = prefix_check(spans, groups, args.template, starts, ranges, fs)
    write_csv(args.output/"recording_inventory.csv", ["file","start_utc","end_utc","fs_hz","channels","bits","frames","sequence"], inventory)
    write_csv(args.output/"group_delays.csv", ["mark","scheduled_s","first_match_utc","horizontal_range_m","pings","median_delay_us","spread_us","local_rate_difference_ppm","checks"], summaries)
    write_csv(args.output/"ping_delays.csv", ["mark","ping","scheduled_s","match_utc","horizontal_range_m","corrected_delay_us","peak_full_scale","checks"], pings)
    write_csv(args.output/"prefix_sensitivity.csv", ["prefix_ms",*labels[1:-1],"speed_m_s"], sensitivity)
    result = dict(approximate_start_utc=start.isoformat(), first_match_utc=summaries[0][2],
                  last_match_utc=pings[-1][3], pings_detected=len(pings), sample_rate_hz=fs,
                  clock_rate_difference_ppm=ppm, horizontal_ranges_m=ranges.tolist(), fit=fit,
                  flags=sorted(flags), profiler_speed_m_s=args.profiler_speed,
                  reference_range_m=None, assumptions=["reference returned to same mark",
                      "linear relative clock drift", "horizontal ranges approximate acoustic ranges",
                      "selected matched peak corresponds to consistent propagation path"])
    comparison = "<p>Profiler reading pending.</p>"
    if args.profiler_speed is not None:
        speed = args.profiler_speed
        diff = fit["speed_m_s"] - speed
        obs_us = float(medians[-1] - medians[0])
        pred_us = float((ranges[-1] - ranges[0]) * 1e6 / speed)
        result.update(profiler_difference_m_s=diff, profiler_absolute_difference_m_s=abs(diff),
                      profiler_difference_percent=100*diff/speed,
                      profiler_temperature_c=args.profiler_temperature_c,
                      profiler_pressure_dbar=args.profiler_pressure_dbar,
                      profiler_depth_m=None, profiler_utc=None, profiler_seconds_from_last_match=None,
                      endpoint_delay_change_us=obs_us, profiler_endpoint_delay_change_us=pred_us)
        details = []
        if device_time is not None:
            gap = (device_time-datetime.fromisoformat(result["last_match_utc"])).total_seconds()
            result.update(profiler_utc=device_time.isoformat(), profiler_seconds_from_last_match=gap)
            minutes, seconds = divmod(round(abs(gap)), 60)
            relation = "after" if gap >= 0 else "before"
            details.append(f"{device_time:%Y-%m-%d %H:%M:%S} UTC ({minutes} min {seconds} s {relation} the last matched chirp)")
        if args.profiler_temperature_c is not None:
            details.append(f"{args.profiler_temperature_c:.3f} °C")
        if args.profiler_pressure_dbar is not None:
            details.append(f"{args.profiler_pressure_dbar:.3f} dbar")
        context = "<p>" + " · ".join(details) + "</p>" if details else ""
        comparison = f"""<h2>Independent device comparison</h2>
<p>The acoustic estimate was <strong>{diff:+,.3f} m/s ({100*diff/speed:+.2f}%)</strong> relative to the
device reading of <strong>{speed:,.3f} m/s</strong>. The fit used only the recorded delays and horizontal marks.</p>
{context}
<p>The measurement depth is unconfirmed. The device line below uses the measured sound speed and
passes through the mean distance and delay so that the slopes can be compared.</p>
<p>From {labels[1]} to {labels[-2]}, the delay changed by {obs_us:.2f} µs.
The nominal distance change at the device speed predicts {pred_us:.2f} µs.
The difference is {obs_us-pred_us:+.2f} µs. This endpoint check is separate from the five-position fit.</p>"""
    (args.output/"summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    plots(args.output,groups,delays,traces,ranges,labels,starts,flags,fit,args.profiler_speed)
    rows = "".join(f"<tr><td>{html.escape(row[0])}</td><td>{'Unknown' if row[3] is None else f'{row[3]:.2f}'}</td><td>{row[4]}</td><td>{row[5]:.2f}</td><td>{row[6]:.2f}</td><td>{html.escape(row[8]) or 'No timing flag'}</td></tr>" for row in summaries)
    page = f"""<!doctype html><meta charset="utf-8"><title>Pool run measurement</title>
<style>body{{max-width:980px;margin:28px auto;font:16px system-ui;color:#183949}}td,th{{padding:9px 14px;text-align:left;border-bottom:1px solid #cadbdc}}img{{width:100%}}h2{{color:#087679}}</style>
<h1>One hydrophone · 596-second run</h1><h2>Provisional speed {fit['speed_m_s']:,.3f} m/s</h2>
<p>{len(pings)} matched chirps. Recorder sequence continuity passed across the run. First matched timestamp {summaries[0][2]}. Relative rate difference {ppm:.3f} ppm. Fit residual RMS {fit['residual_rms_us']:.2f} µs. R² {fit['r_squared']:.4f}.</p>
{comparison}
<h2>Travel time by position</h2>
<p>The unmeasured reference range is excluded from the distance fit. The reference groups anchor the clock correction. Horizontal distances approximate the actual path lengths. This run cannot uniquely separate errors in positioning, timing and peak selection.</p>
<table><tr><th>Mark</th><th>Range (m)</th><th>Pings</th><th>Delay (µs)</th><th>Spread (µs)</th><th>Checks</th></tr>{rows}</table>
<h2>Timing and distance</h2><img src="delay_fit.png" alt="Recorded timing and distance fit">
<h2>Correlation peaks</h2><img src="correlation_peaks.png" alt="Correlation peak shapes">
<p>Reference groups contain competing peaks. Delays from the strongest correlation peak are provisional; early-prefix sensitivity is recorded in prefix_sensitivity.csv. The R-to-R return anchors the linear drift estimate; agreement of reference residuals is therefore not an independent clock-stability test.</p>
<p>Raw WAV inventory, group delays, individual pings, sensitivity checks and numeric summary are stored beside this report.</p>"""
    (args.output/"report.html").write_text(page, encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
