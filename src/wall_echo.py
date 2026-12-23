"""Check mono pool recordings using the direct chirp and a wall echo.

Run: python wall_echo.py wall_runs.csv --wav-dir recordings
The HTML report preserves competing peaks so the wall assignment can be reviewed.
"""

import argparse
import csv
import html
import math
import re
import wave
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np


def read_samples(path, begin=0, end=None):
    with wave.open(str(path), "rb") as wav:
        fs = wav.getframerate()
        width = wav.getsampwidth()
        if wav.getnchannels() != 1:
            raise ValueError(f"{path.name}: expected mono hydrophone WAV")
        first = round(begin * fs)
        last = wav.getnframes() if end is None else round(end * fs)
        if not 0 <= first < last <= wav.getnframes():
            raise ValueError(f"{path.name}: invalid recording interval")
        wav.setpos(first)
        raw = wav.readframes(last - first)
    if width == 3:
        packed = np.frombuffer(raw, np.uint8).reshape(-1, 3).astype(np.int32)
        values = packed[:, 0] + (packed[:, 1] << 8) + (packed[:, 2] << 16)
        values = (values ^ 0x800000) - 0x800000
    elif width in (2, 4):
        values = np.frombuffer(raw, dtype=f"<i{width}")
    elif width == 1:
        values = np.frombuffer(raw, np.uint8).astype(np.int16) - 128
    else:
        raise ValueError(f"Unsupported PCM width {width}")
    return values.astype(np.float32) / (2 ** (8 * width - 1)), fs


def recording_index(directory):
    files = []
    for path in sorted(directory.rglob("*.wav")):
        stamp = re.search(r"(\d{8}_\d{6})", path.stem)
        if stamp:
            start = datetime.strptime(stamp.group(1), "%Y%m%d_%H%M%S").replace(tzinfo=timezone.utc)
            with wave.open(str(path), "rb") as wav:
                duration = wav.getnframes() / wav.getframerate()
            files.append((start, start + timedelta(seconds=duration), path))
    return sorted(files)


def utc_time(value, files):
    if re.fullmatch(r"\d{2}:\d{2}:\d{2}(\.\d+)?", value):
        dates = {start.date() for start, _, _ in files}
        if len(dates) != 1:
            raise ValueError("Use full UTC date and time when recordings span dates")
        value = f"{next(iter(dates))}T{value}"
    result = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return result.replace(tzinfo=timezone.utc) if result.tzinfo is None else result.astimezone(timezone.utc)


def load_run(row, directory, index):
    filename = row.get("recording_file", "").strip()
    if filename and (not re.search(r"\d{8}_\d{6}", filename) or not row.get("utc_start") or row.get("start_s") or row.get("end_s")):
        path = directory / filename
        return read_samples(path, float(row.get("start_s") or 0), float(row["end_s"]) if row.get("end_s") else None)
    start = utc_time(row["utc_start"], index)
    end = utc_time(row["utc_end"], index)
    if end <= start or end - start > timedelta(minutes=3):
        raise ValueError("Enter a recording window of 1–180 seconds")
    chunks, rates = [], set()
    cursor = start
    for file_start, file_end, path in index:
        low, high = max(start, file_start), min(end, file_end)
        if high <= low:
            continue
        if abs((low - cursor).total_seconds()) > 0.0001:
            raise ValueError("UTC window has a gap or overlapping files")
        samples, fs = read_samples(path, (low - file_start).total_seconds(), (high - file_start).total_seconds())
        chunks.append(samples)
        rates.add(fs)
        cursor = high
    if not chunks or cursor < end or len(rates) != 1:
        raise ValueError("UTC window not completely covered at a single sample rate")
    return np.concatenate(chunks), rates.pop()


def read_runs(path):
    if path.suffix.lower() != ".pdf":
        with path.open(newline="", encoding="utf-8-sig") as stream:
            return list(csv.DictReader(stream))
    from pypdf import PdfReader

    fields = PdfReader(str(path)).get_fields()
    if not fields or "pilot_near_tx_wall_m" not in fields:
        raise ValueError("Use the new fillable Wall Reflection Measurement Log PDF")
    def value(name):
        return str(fields.get(name, {}).get("/V") or "").strip()
    date = value("session_date")
    keys = ("tx_wall_m", "rx_wall_m", "tx_rx_m", "tx_depth_m", "rx_depth_m", "utc_start", "utc_end", "recording_file")
    ids = ["pilot_near", "pilot_far", "pilot_return"] + [f"A{i}" for i in range(1, 6)] + [f"B{i}" for i in range(5, 0, -1)]
    rows = []
    for run_id in ids:
        row = {key: value(f"{run_id}_{key}") for key in keys}
        row["run_id"] = run_id
        row["expected_pings"] = 3 if run_id.startswith("pilot") else 10
        row["use_for_fit"] = "yes" if value(f"{run_id}_use_for_fit") not in ("", "/Off") else "no"
        # A manually saved separate WAV may use its own arbitrary start time.
        # Continuous timestamped files are selected by the UTC intervals.
        if row["recording_file"] and not re.search(r"\d{8}_\d{6}", row["recording_file"]):
            row["utc_start"] = ""
            row["utc_end"] = ""
        if date:
            for key in ("utc_start", "utc_end"):
                if re.fullmatch(r"\d{2}:\d{2}:\d{2}(\.\d+)?", row[key]):
                    row[key] = f"{date}T{row[key]}"
        rows.append(row)
    return rows


def chirp_template(path, fs):
    samples, source_rate = read_samples(path, 0, 1)
    active = np.flatnonzero(np.abs(samples) > np.max(np.abs(samples)) * 0.01)
    if not len(active):
        raise ValueError("First second of template has no chirp")
    start = max(0, active[0] - round(0.002 * source_rate))
    end = min(len(samples), active[-1] + round(0.002 * source_rate))
    samples = samples[start:end]
    target_time = np.arange(round(len(samples) / source_rate * fs)) / fs
    return np.interp(target_time, np.arange(len(samples)) / source_rate, samples)


def matched_envelope(samples, template):
    length = len(samples) + len(template) - 1
    nfft = 1 << (length - 1).bit_length()
    correlation = np.fft.fft(samples, nfft) * np.fft.fft(template[::-1], nfft)
    correlation[1:nfft // 2] *= 2
    correlation[nfft // 2 + 1:] = 0
    envelope = np.abs(np.fft.ifft(correlation))
    return envelope[len(template) - 1:len(samples)]


def peak_indices(values, min_separation):
    local = np.flatnonzero((values[1:-1] >= values[:-2]) & (values[1:-1] > values[2:])) + 1
    ordered = sorted(local, key=lambda index: values[index], reverse=True)
    picked = []
    for index in ordered:
        if all(abs(index - previous) >= min_separation for previous in picked):
            picked.append(int(index))
    return picked


def detect_pings(samples, template, fs):
    # Process two-second blocks with overlap so ping detection works across block boundaries.
    step, overlap = 2 * fs, round(0.05 * fs)
    all_peaks = []
    for start in range(0, len(samples), step):
        low, high = max(0, start - overlap), min(len(samples), start + step + overlap)
        if high - low < len(template) + 3:
            continue
        values = matched_envelope(samples[low:high], template)
        noise = np.median(values) + 1e-15
        work = values.copy()
        for _ in range(6):
            index = int(np.argmax(work))
            strength = work[index]
            if strength < 12 * noise:
                break
            absolute = low + index
            if start <= absolute < start + step:
                all_peaks.append((absolute, strength))
            radius = round(0.4 * fs)
            work[max(0, index - radius): min(len(work), index + radius + 1)] = 0
    if not all_peaks:
        return []
    maximum = max(strength for _, strength in all_peaks)
    selected = []
    for index, strength in sorted(all_peaks, key=lambda item: item[1], reverse=True):
        if strength >= 0.10 * maximum and all(abs(index - prior) > 0.4 * fs for prior in selected):
            selected.append(index)
    return sorted(selected)


def excess_path(row):
    a, b, direct = (float(row[key]) for key in ("tx_wall_m", "rx_wall_m", "tx_rx_m"))
    if min(a, b, direct) <= 0 or direct + 0.01 < abs(a - b):
        raise ValueError("Check wall distances and centre-to-centre separation (metres)")
    return math.sqrt(direct ** 2 + 4 * a * b) - direct


def relative_peak(values, index):
    if 0 < index < len(values) - 1:
        a, b, c = values[index - 1:index + 2]
        denominator = a - 2 * b + c
        if denominator < 0:
            return index + float(np.clip(0.5 * (a - c) / denominator, -0.5, 0.5))
    return float(index)


def examine_ping(samples, fs, template, position, gate):
    # A close transmitter/receiver pair should give a prominent first arrival.
    before = round(0.012 * fs)
    after = round(0.035 * fs)
    low, high = max(0, position - before), min(len(samples), position + after + len(template))
    waveform = samples[low:high]
    envelope = matched_envelope(waveform, template)
    search_low = max(0, position - low - round(0.004 * fs))
    search_high = min(len(envelope), position - low + round(0.004 * fs) + 1)
    direct = int(search_low + np.argmax(envelope[search_low:search_high]))
    ref = relative_peak(envelope, direct)
    values = envelope / max(envelope[direct], 1e-15)
    noise = float(np.median(values[:max(1, direct - round(0.005 * fs))]))
    offset = (np.arange(len(values)) - ref) * 1000 / fs
    region = np.flatnonzero((offset >= -4) & (offset <= 20))
    local = peak_indices(values[region], max(1, round(0.15e-3 * fs)))
    candidates = []
    for item in local:
        index = int(region[item])
        if values[index] >= max(0.025, 5 * noise):
            delay = (relative_peak(envelope, index) - ref) * 1000 / fs
            candidates.append((delay, float(values[index])))
    candidates.sort()
    in_gate = sorted((p for p in candidates if gate[0] <= p[0] <= gate[1]), key=lambda p: p[1], reverse=True)
    earlier = any(-4 <= delay <= -0.3 and amplitude >= 0.25 for delay, amplitude in candidates)
    ambiguous = len(in_gate) > 1 and in_gate[1][1] > 0.65 * in_gate[0][1]
    selected = in_gate[0] if in_gate else None
    show = (offset >= -1.5) & (offset <= 12)
    step = max(1, np.count_nonzero(show) // 900)
    trace = list(zip(offset[show][::step], 20 * np.log10(np.maximum(values[show][::step], 1e-5))))
    return dict(time=(low + ref) / fs, chosen=selected, peaks=candidates, earlier=earlier,
                ambiguous=ambiguous, clipping=bool(np.max(np.abs(waveform)) >= 0.999), trace=trace)


def write_csv(path, rows, columns):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def svg_plot(traces, gate, selected):
    width, height = 800, 230
    left, top, right, bottom = 45, 18, 785, 188
    x = lambda v: left + (v + 1.5) / 13.5 * (right - left)
    y = lambda v: bottom - (max(-45, min(0, v)) + 45) / 45 * (bottom - top)
    items = [f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="Matched filter envelope in decibels versus delay in milliseconds">']
    items.append(f'<rect x="{x(max(-1.5, gate[0])):.1f}" y="{top}" width="{max(0, x(min(12, gate[1]))-x(max(-1.5, gate[0]))):.1f}" height="{bottom-top}" fill="#e4f2ec"/>')
    for tick in range(0, 13, 2):
        items.append(f'<path d="M{x(tick):.1f} {top}V{bottom}" stroke="#dbe5e7"/><text x="{x(tick):.1f}" y="{bottom+15}" text-anchor="middle">{tick}</text>')
    for tick in (-40, -30, -20, -10, 0):
        items.append(f'<path d="M{left} {y(tick):.1f}H{right}" stroke="#dbe5e7"/><text x="{left-5}" y="{y(tick)+4:.1f}" text-anchor="end">{tick}</text>')
    colors = ["#197c87", "#c47c24", "#5176a6", "#8e548f"]
    for i, trace in enumerate(traces):
        points = " ".join(f"{x(a):.1f},{y(b):.1f}" for a, b in trace)
        items.append(f'<polyline points="{points}" fill="none" stroke="{colors[i%len(colors)]}" stroke-width="1.3" opacity=".7"/>')
    if selected is not None and -1.5 <= selected <= 12:
        items.append(f'<path d="M{x(selected):.1f} {top}V{bottom}" stroke="#253b47" stroke-dasharray="4 3"/>')
    items.append('<text x="400" y="223" text-anchor="middle">Delay after strongest arrival (ms)</text><text x="8" y="12">dB</text></svg>')
    return "".join(items)


def fit_runs(runs):
    valid = [row for row in runs if row.get("use_for_fit", "").lower() == "yes" and row.get("status") == "candidate"]
    if len({round(row["excess_path_m"], 3) for row in valid}) < 3:
        return "At least three distinct, reviewed geometry positions are needed for the fit.", None
    x = np.array([row["excess_path_m"] for row in valid])
    y = np.array([row["median_delay_ms"] / 1000 for row in valid])
    slope, intercept = np.polyfit(x, y, 1)
    residual = y - (slope * x + intercept)
    if slope <= 0:
        return "Provisional fit has a nonpositive slope. The wall assignment needs review.", None
    return (f"Provisional speed {1/slope:.1f} m/s; intercept {intercept*1000:.3f} ms; "
            f"residual RMS {np.sqrt(np.mean(residual**2))*1000:.3f} ms. "
            "Confirm the same wall across all positions before reporting this estimate."), 1/slope


def compare_profiler(path, runs, speed):
    if speed is None:
        return "Profiler comparison follows the reviewed wall-echo fit."
    if not path.exists():
        return "Add before/after depth and sound-speed readings to profiles.csv."
    accepted = [r for r in runs if r.get("status") == "candidate" and r.get("use_for_fit", "").lower() == "yes"]
    try:
        depths = np.array([float(r[key]) for r in accepted for key in ("tx_depth_m", "rx_depth_m")])
    except (ValueError, TypeError, KeyError):
        return "Enter both instrument depths for the profiler comparison."
    if not len(depths) or np.ptp(depths) > 0.1:
        return "Instrument depths vary by more than 0.10 m; inspect the full profiler data before comparison."
    depth = float(np.mean(depths))
    with path.open(newline="", encoding="utf-8-sig") as stream:
        profiles = list(csv.DictReader(stream))
    estimates = []
    for phase in ("before", "after"):
        pairs = []
        for row in profiles:
            if row.get("phase", "").lower() == phase:
                try:
                    pair = (float(row["depth_m"]), float(row["speed_m_per_s"]))
                    if all(math.isfinite(v) for v in pair) and pair[1] > 0:
                        pairs.append(pair)
                except (ValueError, TypeError, KeyError):
                    continue
        if not pairs:
            return "Enter before and after profiler readings in profiles.csv."
        pairs.sort()
        z, c = zip(*pairs)
        if z[0] <= depth <= z[-1]:
            estimates.append((float(np.interp(depth, z, c)), "interpolated" if depth not in z else "at measured depth"))
        else:
            nearest = min(pairs, key=lambda p: abs(p[0] - depth))
            if abs(nearest[0] - depth) > 0.05:
                return f"Profiler does not cover the acoustic depth ({depth:.2f} m); compare manually."
            estimates.append((nearest[1], f"nearest depth {nearest[0]:.2f} m"))
    reference = float(np.mean([item[0] for item in estimates]))
    error = speed - reference
    return (f"Profiler comparison at acoustic depth {depth:.2f} m: before {estimates[0][0]:.1f} m/s ({estimates[0][1]}), "
            f"after {estimates[1][0]:.1f} m/s ({estimates[1][1]}), mean {reference:.1f} m/s. "
            f"Signed error {error:+.1f} m/s ({100*error/reference:+.2f}%). Review depth and instrument uncertainty.")


def geometry_plot(runs):
    points = [row for row in runs if row.get("median_delay_ms") is not None]
    if not points:
        return ""
    width, height = 800, 290
    left, top, right, bottom = 60, 20, 785, 238
    xmax = max(row["excess_path_m"] for row in points) * 1.15
    ymax = max(row["median_delay_ms"] for row in points) * 1.2
    x = lambda v: left + v / xmax * (right - left)
    y = lambda v: bottom - v / ymax * (bottom - top)
    items = [f'<section><h2>Geometry check</h2><p>Each point is the median selected delay for one placement. The same wall should follow a consistent rising trend, and repeats at the same geometry should agree.</p><svg viewBox="0 0 {width} {height}">']
    for fraction in np.linspace(0, 1, 6):
        a, b = xmax * fraction, ymax * fraction
        items.append(f'<path d="M{x(a):.1f} {top}V{bottom} M{left} {y(b):.1f}H{right}" stroke="#dbe5e7"/><text x="{x(a):.1f}" y="{bottom+15}" text-anchor="middle">{a:.2f}</text><text x="{left-6}" y="{y(b)+4:.1f}" text-anchor="end">{b:.2f}</text>')
    for row in points:
        color = "#197c87" if row["status"] == "candidate" else "#c47c24"
        cx, cy = x(row["excess_path_m"]), y(row["median_delay_ms"])
        items.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="6" fill="{color}"><title>{html.escape(row["run_id"])}: {row["median_delay_ms"]:.4f} ms</title></circle>')
    items.append('<text x="420" y="277" text-anchor="middle">Reflected minus direct path length (m)</text><text x="10" y="12">ms</text></svg>')
    items.append('<table><thead><tr><th>Run</th><th>Extra path (m)</th><th>Delay (ms)</th><th>Status</th></tr></thead><tbody>')
    for row in points:
        items.append(f'<tr><td>{html.escape(row["run_id"])}</td><td>{row["excess_path_m"]:.3f}</td><td>{row["median_delay_ms"]:.4f}</td><td>{row["status"]}</td></tr>')
    return "".join(items) + '</tbody></table></section>'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("--wav-dir", type=Path, default=Path("recordings"))
    parser.add_argument("--template", type=Path, default=Path("TX_test_3.wav"))
    parser.add_argument("--profiles", type=Path, default=Path("profiles.csv"))
    parser.add_argument("--output", type=Path, default=Path("wall_results"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rows = read_runs(args.runs)
    write_csv(args.output / "runs_input.csv", rows, ["run_id", "recording_file", "start_s", "end_s", "utc_start", "utc_end",
              "tx_wall_m", "rx_wall_m", "tx_rx_m", "tx_depth_m", "rx_depth_m", "expected_pings",
              "use_for_fit", "echo_min_ms", "echo_max_ms", "notes"])
    index = recording_index(args.wav_dir)
    runs, pings, cards = [], [], []
    for row in rows:
        if not (row.get("recording_file") or row.get("utc_start")):
            continue
        name = row["run_id"]
        try:
            distance = excess_path(row)
            # Broad plausible-water gate; use the geometry and peak trajectory to verify identity.
            gate = (float(row.get("echo_min_ms") or distance / 1800 * 1000),
                    float(row.get("echo_max_ms") or distance / 1200 * 1000))
            if not 0 < gate[0] < gate[1] <= 20:
                raise ValueError("The echo window must be within 0–20 ms")
            samples, fs = load_run(row, args.wav_dir, index)
            template = chirp_template(args.template, fs)
            positions = detect_pings(samples, template, fs)
            results = [examine_ping(samples, fs, template, position, gate) for position in positions]
            chosen = [result["chosen"][0] for result in results if result["chosen"] is not None]
            delays = np.array(chosen)
            median = float(np.median(delays)) if len(delays) else None
            spread = float(np.ptp(delays)) if len(delays) else None
            expected = int(row.get("expected_pings") or len(positions))
            issues = []
            if len(positions) != expected: issues.append(f"detected {len(positions)}/{expected} pings")
            if len(chosen) != expected: issues.append(f"echo in {len(chosen)}/{expected} pings")
            if spread is not None and spread > 0.12: issues.append("delay spread above 0.12 ms")
            if any(r["clipping"] for r in results): issues.append("clipping")
            if any(r["earlier"] for r in results): issues.append("significant earlier arrival; verify reference")
            if any(r["ambiguous"] for r in results): issues.append("competing peaks in geometry window")
            if not results: issues.append("no chirps detected")
            status = "review" if issues else "candidate"
            summary = dict(run_id=name, excess_path_m=distance, detected_pings=len(positions), expected_pings=expected,
                           echo_pings=len(chosen), median_delay_ms=median, spread_ms=spread, status=status,
                           issues="; ".join(issues), use_for_fit=row.get("use_for_fit", ""),
                           tx_depth_m=row.get("tx_depth_m", ""), rx_depth_m=row.get("rx_depth_m", ""))
            runs.append(summary)
            for number, result in enumerate(results, 1):
                selected = result["chosen"]
                pings.append(dict(run_id=name, ping=number, relative_recording_time_s=result["time"],
                                  selected_delay_ms=selected[0] if selected else None,
                                  selected_relative_amplitude=selected[1] if selected else None,
                                  competing_peaks=" | ".join(f"{p[0]:.4f} ms ({20*math.log10(p[1]):.1f} dB)" for p in result["peaks"]),
                                  earlier_reference_warning=result["earlier"], ambiguous=result["ambiguous"], clipped=result["clipping"]))
            detail = f"{len(chosen)}/{expected} echo candidates; path difference {distance:.3f} m; median {median:.4f} ms" if median is not None else "No echo candidate selected"
            cards.append(f'<section><h2>{html.escape(name)} — {status}</h2><p>{html.escape(detail)}. {html.escape(summary["issues"])}</p>{svg_plot([r["trace"] for r in results], gate, median)}</section>')
            print(name, status, detail, summary["issues"])
        except (ValueError, OSError, KeyError, wave.Error) as error:
            runs.append(dict(run_id=name, status="error", issues=str(error), use_for_fit=row.get("use_for_fit", "")))
            cards.append(f'<section><h2>{html.escape(name)}</h2><p>{html.escape(str(error))}</p></section>')
            print(name, "error", error)
    write_csv(args.output / "runs_checked.csv", runs, ["run_id", "excess_path_m", "detected_pings", "expected_pings", "echo_pings", "median_delay_ms", "spread_ms", "status", "issues", "use_for_fit", "tx_depth_m", "rx_depth_m"])
    write_csv(args.output / "pings_checked.csv", pings, ["run_id", "ping", "relative_recording_time_s", "selected_delay_ms", "selected_relative_amplitude", "competing_peaks", "earlier_reference_warning", "ambiguous", "clipped"])
    fit, speed = fit_runs(runs)
    profiler = compare_profiler(args.profiles, runs, speed)
    report = '<!doctype html><meta charset="utf-8"><title>Wall echo recording check</title><style>body{font:16px system-ui;color:#183946;max-width:1050px;margin:32px auto;padding:0 18px;background:#f5f8f7}section{background:white;border:1px solid #dbe5e7;border-radius:10px;padding:16px;margin:16px 0}svg{width:100%;font-size:11px}h2{margin:0 0 6px}p{line-height:1.5}table{border-collapse:collapse;width:100%}th,td{padding:7px;text-align:left;border-bottom:1px solid #dbe5e7}</style><h1>Wall echo recording check</h1><p>Each panel aligns chirps at the strongest arrival. The shaded area is a broad geometry-based echo window. Verify that the chosen peak moves consistently with wall distance. A candidate is provisional, even when repeatable.</p>'
    report += f'<p><strong>{html.escape(fit)}</strong></p><p>{html.escape(profiler)}</p>' + geometry_plot(runs) + ("".join(cards) if cards else '<p>Fill in wall_runs.csv first.</p>')
    (args.output / "report.html").write_text(report, encoding="utf-8")
    print(fit)
    print(profiler)
    print("Open", args.output / "report.html")


if __name__ == "__main__":
    main()
