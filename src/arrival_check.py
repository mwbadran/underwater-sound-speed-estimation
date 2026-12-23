"""Pool direct-arrival checks for an uninterrupted WAV or two aligned receivers."""
import argparse
import csv
import html
import re
import sys
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "WallReflection"))
from wall_echo import (chirp_template, detect_pings, matched_envelope, relative_peak,
                       recording_index, utc_time)

SINGLE = ["Still", "Out", "Reverse", "Mid", "MidBack", "Repeat", "End"]
DUAL = ["E1", "F", "E2", "A1", "A2", "A3", "B3", "B2", "B1"]
# Field screening thresholds for a roughly 0.4 m span, not instrument specifications.
TOL_US = 20.0


def log_rows(path, dual):
    from pypdf import PdfReader

    fields = PdfReader(path).get_fields()
    def get(key):
        return str(fields.get(key, {}).get("/V") or "").strip()
    names = DUAL if dual else SINGLE
    if names[0] + "_r1" not in fields:
        raise ValueError("Use the operator log for this setup, saved with its form fields.")
    for name in names:
        ranges = [get(name + "_r" + str(i)) for i in range(1, 3 if dual else 4)]
        begin, end = [get(name + "_" + key) for key in ("start", "end")]
        date = get("date")
        if date and begin and end:
            begin, end = date + "T" + begin, date + "T" + end
        yield name, ranges, begin, end


def read_chunk(path, start, end, channels):
    with wave.open(str(path), "rb") as w:
        fs = w.getframerate()
        if w.getnchannels() != channels or fs < 35000:
            raise ValueError(f"Check channel count or sample rate in {path.name}")
        first = round(start * fs)
        stop = w.getnframes() if end is None else round(end * fs)
        if not 0 <= first < stop <= w.getnframes() or stop-first > fs*120:
            raise ValueError("Use a single run window of at most 120 seconds")
        w.setpos(first)
        width = w.getsampwidth()
        buf = w.readframes(stop-first)
        if len(buf) != (stop-first) * width * channels:
            raise ValueError("Truncated WAV")
    if width == 3:
        packed = np.frombuffer(buf, np.uint8).reshape(-1, 3).astype(np.int32)
        raw = packed[:, 0] + (packed[:, 1] << 8) + (packed[:, 2] << 16)
        raw = (raw ^ 0x800000) - 0x800000
    elif width in (2, 4):
        raw = np.frombuffer(buf, dtype=f"<i{width}")
    else:
        raise ValueError("Export 16, 24 or 32 bit PCM WAV")
    values = raw.astype(np.float32).reshape(-1, channels)
    values /= 2 ** (width*8 - 1)
    return values, fs


def sequence(path):
    with path.open("rb") as stream:
        match = re.search(rb"(\d+) = Seq #", stream.read(512))
    return int(match[1]) if match else None


def read_source(directory, name, begin, end, channels):
    single = directory / (name + ".wav")
    if single.exists():
        return read_chunk(single, 0, None, channels)
    if not begin or not end:
        raise ValueError(f"Provide {single} or UTC start/end and all original minute files")
    files = recording_index(directory)
    start, finish = utc_time(begin, files), utc_time(end, files)
    if not 0 < (finish - start).total_seconds() <= 120:
        raise ValueError("Use a single UTC interval of at most 120 seconds")
    cursor = start
    parts = []
    rate = last_seq = prev_frames = None
    for t0, t1, path in files:
        left, right = max(start, t0), min(finish, t1)
        if left >= right:
            continue
        if left != cursor:
            raise ValueError("Missing or overlapping minute files")
        chunk, fs = read_chunk(path, (left-t0).total_seconds(), (right-t0).total_seconds(), channels)
        seq = sequence(path)
        if rate and fs != rate:
            raise ValueError("Recording rate changed")
        if seq is not None and last_seq is not None and (seq-last_seq) % (2**32) != prev_frames:
            raise ValueError("Recorder sequence jump between files")
        parts.append(chunk)
        last_seq, prev_frames = seq, round((t1-t0).total_seconds()*fs)
        cursor, rate = right, fs
    if cursor != finish:
        raise ValueError("Missing WAV coverage for this UTC window")
    return np.concatenate(parts), rate


def recording(root, name, start, end, dual):
    if not dual:
        return read_source(root, name, start, end, 1)
    stereo = root / "Stereo"
    if (stereo / (name + ".wav")).exists() or (start and recording_index(stereo)):
        return read_source(stereo, name, start, end, 2)
    left, fs = read_source(root / "H1", name, start, end, 1)
    right, rate = read_source(root / "H2", name, start, end, 1)
    if rate != fs or left.shape != right.shape:
        raise ValueError("H1 and H2 require aligned exports of the same rate and length")
    return np.column_stack([left, right]), fs


def locate(samples, template, center, fs, traces):
    # Keep a competing earlier arrival visible even if a later reflection is stronger.
    left = max(0, center - round(.012 * fs))
    right = min(len(samples), center + round(.012 * fs) + len(template))
    piece = samples[left:right]
    if len(piece) < len(template) + round(.004 * fs):
        raise ValueError("Incomplete ping; include quiet margins")
    env = matched_envelope(piece, template)
    peak = int(np.argmax(env))
    if peak < .005*fs or len(env) - peak < .003*fs:
        raise ValueError("Arrival near search edge; check channel alignment or recording limits")
    base = np.median(env[:peak-round(.004*fs)])
    if env[peak] < max(12*base, 1e-10):
        raise ValueError("Weak or missing chirp")
    flags = set()
    if np.max(np.abs(piece)) >= .999:
        flags.add("clipping")
    local = np.flatnonzero((env[1:-1] > env[:-2]) & (env[1:-1] >= env[2:]))+1
    early = local[(local < peak-.00020*fs) & (env[local] > max(.18*env[peak], 8*base))]
    if len(early):
        # A clean 3–8 kHz chirp has a correlation sidelobe near -0.32 ms.
        # Compare each candidate with the expected template response at that lag.
        reference = matched_envelope(np.pad(template, len(template)), template)
        relative = early - peak + np.argmax(reference)
        sidelobes = np.interp(relative, np.arange(len(reference)), reference/reference.max(),
                              left=0, right=0)
        early = early[env[early]/env[peak] > sidelobes + .05]
    if len(early):
        flags.add("earlier peak: inspect possible reflection or leakage")
    other = local[(abs(local-peak) > .00020*fs) & (env[local] > .75*env[peak])]
    if len(other):
        flags.add("competing strong peaks")
    axis = np.arange(-150, 301) / 100
    relative_ms = (np.arange(len(env)) - peak) * 1000 / fs
    traces.append(np.interp(axis, relative_ms, env / env[peak]))
    return (left + relative_peak(env, peak))/fs, flags


def find_train(x, fs, template, schedule):
    rough = np.array(detect_pings(x, template, fs))
    if len(rough) < len(schedule):
        raise ValueError(f"Detected only {len(rough)} possible pings for {len(schedule)} expected")
    # Motion in the silent gaps may create extra detections; require one complete train.
    starts = [t for t in rough if np.all(np.min(np.abs(rough[:,None] - (t + schedule*fs)), axis=0) < .025*fs)]
    if len(starts) != 1:
        raise ValueError("Need exactly one full timed train. Check for missed pings, repeats or timing jumps.")
    return [int(rough[np.argmin(abs(rough - (starts[0]+t*fs)))]) for t in schedule]


def analyze(samples, fs, template, ranges, name, dual, traces=None, short=False):
    flags = set()
    if traces is None:
        traces = []
    if dual:
        schedule = np.arange(3 if name in ("E1","F","E2") else 10)
    else:
        hold_count, spacing = (3, 13) if short else (10, 20)
        schedule = np.concatenate([np.arange(hold_count) + offset*spacing for offset in range(3)])
    centers = find_train(samples[:,0], fs, template, schedule)
    times = []
    for center in centers:
        arrivals = []
        for channel in samples.T:
            arrival, warnings = locate(channel, template, center, fs, traces)
            flags.update(warnings)
            arrivals.append(arrival)
        times.append(arrivals)
    t = np.array(times)
    drift = None
    if dual:
        delta = ranges[1] - ranges[0]
        estimates = 1e6*(t[:,1]-t[:,0])
        if np.max(np.abs(np.diff(t,axis=0)-1)) > .001:
            flags.add("irregular ping times")
    else:
        holds = t[:,0].reshape(3,hold_count)
        first, middle, last = holds
        delta = ranges[1] - (ranges[0]+ranges[2])/2
        if abs(ranges[0]-ranges[2]) > .01:
            flags.add("return range differs by more than 1 cm")
        # Symmetric subtraction cancels unknown start and linear clock drift.
        estimates = 1e6*((middle-first) - .5*(last-first))
        drift = np.median(last-first-2*spacing) * 1e6 / (2*spacing)
        steps = np.diff(holds,axis=1)
        if np.max(np.abs((steps-1)*1e6-drift)) > 40:
            flags.add("timing jump or motion within a hold")
        if name in ("Still","End") and (np.ptp(ranges) > .005 or abs(np.median(estimates)) > TOL_US):
            flags.add("stationary control failed")
        if name not in ("Still","End") and abs(delta) < .03:
            flags.add("too little measured range change")
    if np.ptp(estimates) > 2*TOL_US:
        flags.add("timing varies across pings")
    return delta, estimates, flags, t, drift


def summarize(rows, dual):
    by_name = {r["name"]:r for r in rows}
    def valid(name):
        return name in by_name and not by_name[name]["flags"]
    if dual:
        if not all(valid(k) for k in ("E1","E2")):
            return "Check both equal-range recordings before estimating speed."
        e1, e2 = by_name["E1"], by_name["E2"]
        if abs(e1["dx"]-e2["dx"]) > .01 or abs(e1["us"]-e2["us"]) > TOL_US:
            return "Equal-range check changed. Verify channels, timing and range before the main run."
        if not valid("F") or by_name["F"]["us"] <= max(e1["us"],e2["us"]) + TOL_US:
            return "Check the far pilot. H2 should arrive later relative to H1 than at equal range."
        main = [r for r in rows if r["name"].startswith(("A","B")) and not r["flags"]]
        if len({r["name"][1] for r in main}) < 3:
            return "Pilot shows the expected direction. Collect three distinct main ranges and their repeats."
        if not all(valid(k) for k in DUAL[3:]):
            return "Complete both main passes and review any flagged runs."
        for i in "123":
            a, b = by_name["A"+i], by_name["B"+i]
            if abs(a["dx"]-b["dx"]) > .01 or abs(a["us"]-b["us"]) > TOL_US:
                return "Outward and return results disagree. Recheck or repeat mark " + i
        x = np.array([r["dx"] for r in main])
        y = np.array([r["us"] for r in main])
        if min(np.diff([by_name["A"+i]["dx"] for i in "123"])) < .03:
            return "Check the three increasing transmitter range differences."
        slope, offset = np.polyfit(x,y,1)
        error = y-(slope*x+offset)
    else:
        if not valid("Still"):
            return "A clean stationary control is required. Inspect the first playback."
        if not valid("Out"):
            return "Check the outward pilot after the stationary control."
        if by_name["Out"]["us"] <= TOL_US:
            return "No clear positive outward shift. Check direction and playback timing."
        if not valid("Reverse"):
            return "Outward delay is positive. Now check C-A-C for the opposite sign."
        if by_name["Reverse"]["us"] >= -TOL_US:
            return "Reverse pilot failed. Recheck the movements and received peaks."
        if not valid("Mid") or not valid("End"):
            return "Direction check passed. Complete the middle mark and final stationary control."
        main = [r for r in rows if not r["flags"] and r["name"] not in ("Still","End")]
        x = np.array([r["dx"] for r in main])
        y = np.array([r["us"] for r in main])
        if min(np.abs(x)) < .03 or any(x*y <= 0):
            return "Recheck the recorded ranges and delay signs."
        if abs(by_name["Mid"]["dx"]-by_name["Out"]["dx"]) < .03:
            return "Use a distinct middle distance."
        slope = np.dot(x,y)/np.dot(x,x)
        error = y-slope*x
    if slope <= 0 or max(abs(error)) > TOL_US:
        return "Review timing or geometry. The largest delay residual exceeds the field threshold or slope is invalid."
    return f"Provisional speed {1e6/slope:.1f} m/s. Maximum delay residual {max(abs(error)):.1f} us. Check direct arrivals and compare independently with the profiler."


def arrival_plot(name, traces, dual):
    # Show common competing arrivals across pings at each stationary position.
    groups = [traces[::2], traces[1::2]] if dual else np.split(np.asarray(traces),3)
    labels = ["H1", "H2"] if dual else ["First", "Middle", "Return"]
    items = [f"<h3>{html.escape(name)}</h3>", '<svg viewBox="0 0 800 200" style="max-width:850px;width:100%;font:13px system-ui">']
    for tick in (-1, 0, 1, 2, 3):
        x = 45 + (tick+1.5)*160
        items.append(f'<path d="M{x} 22V158" stroke="#bcced0"/><text x="{x}" y="175" text-anchor="middle">{tick}</text>')
    for tick in (0, -10, -20, -30, -40):
        y = 22-3.4*tick
        items.append(f'<path d="M45 {y}H765" stroke="#d9e2e4"/><text x="10" y="{y+4}">{tick}</text>')
    for i,(group,label,color) in enumerate(zip(groups,labels,["#087779","#c15b1a","#354bb2"])):
        db = 20*np.log10(np.maximum(np.median(group,axis=0),.01))
        points = " ".join(f"{45+j*1.6:.1f},{22-3.4*value:.1f}" for j,value in enumerate(db))
        items.append(f'<polyline fill="none" stroke="{color}" stroke-width="1.6" points="{points}"/>')
        items.append(f'<text x="{240+i*110}" y="14" fill="{color}">{label}</text>')
    items.append('<text x="410" y="196" text-anchor="middle">Time relative to each selected peak (ms) · median level (dB)</text></svg>')
    return "".join(items)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dual", action="store_true")
    mode.add_argument("--short", action="store_true")
    args = parser.parse_args()
    base, dual = args.folder.resolve(), args.dual
    root = base/"recordings"
    log = base/"Filled.pdf"
    if not log.exists():
        log = base/"Operator_log.pdf"
    out = base/"results"
    out.mkdir(exist_ok=True)
    template = base/("TX_test_3.wav" if dual else "TX_continuous_pilot_50s.wav")
    if args.short:
        template = base/"TX_7-17kHz_29s.wav"
    rows, details, plots = [], [], []
    for name, values, start, end in log_rows(log,dual):
        if not any(values) and not start and not end:
            continue
        print("Checking", name, flush=True)
        try:
            ranges = np.array([float(v) for v in values])
            if not np.isfinite(ranges).all() or min(ranges) <= 0:
                raise ValueError("Use positive measured ranges in metres")
            samples, fs = recording(root, name, start, end, dual)
            pulse = chirp_template(template, fs)
            traces = []
            dx, measures, flags, times, drift = analyze(samples, fs, pulse, ranges, name, dual, traces, args.short)
            plots.append(arrival_plot(name, traces, dual))
            if dual and name in ("E1","E2","A1","B1") and abs(dx) > .01:
                flags.add("check equal ranges")
            for i, delay in enumerate(measures):
                arrivals = times[i] if dual else times[i::len(measures),0]
                details.append([name, i+1, *arrivals, delay])
            rows.append(dict(name=name, dx=dx, us=float(np.median(measures)),
                             spread=float(np.ptp(measures)), flags=sorted(flags), drift=drift))
        except (ValueError, OSError, wave.Error, EOFError) as exc:
            rows.append(dict(name=name, flags=[str(exc)]))
    message = summarize(rows,dual) if rows else "Save a completed log as Filled.pdf in the same folder as Check.cmd."
    if any(row["flags"] for row in rows):
        message += " Flagged rows need review and are excluded from the estimate."
    delay_type = "H2 minus H1" if dual else "Middle minus mean of outer groups"
    page = ['<!doctype html><meta charset="utf-8"><title>Pool recording check</title>',
            '<style>body{font:17px system-ui;max-width:1050px;margin:40px auto;padding:10px;color:#16364a}table{border-collapse:collapse;width:100%}th,td{text-align:left;padding:12px;border-bottom:1px solid #acc}th{background:#e8f6f2}strong{color:#006761}.warn{color:#973d10}</style>',
            '<h1>'+delay_type+'</h1><p><strong>'+html.escape(message)+'</strong></p>',
            '<table><tr><th>Run</th><th>Range change (m)</th><th>Delay (µs)</th><th>Spread (µs)</th><th>Drift (µs/s)</th><th>Checks</th></tr>']
    with (out/"summary.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["run","delta_m","median_us","spread_us","clock_drift_us_per_s","flags"])
        for row in rows:
            status = ", ".join(row["flags"]) or "Check direct path"
            cells = [row["name"]]+["" if row.get(k) is None else f"{row[k]:.4f}" for k in ("dx","us","spread","drift")]+[status]
            writer.writerow(cells)
            print(" | ".join(cells))
            style = "warn" if row["flags"] else ""
            page.append(f'<tr class="{style}">'+"".join("<td>"+html.escape(v)+"</td>" for v in cells)+"</tr>")
    page.append("</table><p>Strongest matched chirp peaks are timing candidates. A stronger reflection can bias the measurement. The 20 µs control and residual limits are screening choices for a 40 cm span. Review the measured ranges, repeated passes and timing stability.</p>")
    if dual:
        page.append("<p>Verify sample alignment independently. The fit includes an intercept for fixed channel delay.</p>")
    else:
        page.append("<p>The two outer groups correct steady clock drift. A playback interruption, a clock jump or a change in the dominant path can still distort the result.</p>")
    if plots:
        page.append("<h2>Direct arrival checks</h2><p>Each curve is centred on its own selected peak. Look for a repeatable earlier peak to the left of zero or a competing peak near zero. Check the delay in the table above.</p>")
        page.extend(plots)
    (out/"report.html").write_text("".join(page), encoding="utf-8")
    with (out/"pings.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        names = ["H1_s","H2_s"] if dual else ["first_s","middle_s","last_s"]
        writer.writerow(["run","ping",*names,"delay_us"])
        writer.writerows(details)
    print(message)


if __name__ == "__main__":
    main()
