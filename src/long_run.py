"""Analyze long continuous playback using the first and last three pings as clock anchors."""
from datetime import timedelta
from pathlib import Path
import csv
import html
import sys
import wave

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
import arrival_check as ac

STARTS = [0, 48, 83, 118, 153, 188, 243]
STARTS_10MIN = [0, 123, 208, 293, 378, 463, 593]
COUNTS = [3, 10, 10, 10, 10, 10, 3]
MARKS = "ABCDE"


def intervals(directory, run, stamp, duration=246):
    """Yield all continuous source pieces, timed relative to the approximate start."""
    separate = directory / (run + ".wav")
    if separate.exists():
        with wave.open(str(separate), "rb") as wav:
            duration = wav.getnframes()/wav.getframerate()
        return [(0, duration, separate)]
    files = ac.recording_index(directory)
    if not stamp or not files:
        raise ValueError("Enter playback UTC and copy all minute files or provide " + separate.name)
    start = ac.utc_time(stamp, files)
    spans = [(round((a-start).total_seconds(),6), round((b-start).total_seconds(),6), path)
             for a,b,path in files if b > start-timedelta(seconds=15) and a < start+timedelta(seconds=duration+20)]
    if not spans:
        raise ValueError("No WAV files at the specified UTC time")
    return spans


def clip(spans, begin, end):
    pieces = []
    rate = None
    cursor = begin
    for a,b,path in spans:
        left, right = max(a,begin), min(b,end)
        if right <= left:
            continue
        if abs(left-cursor) > 1e-6:
            raise ValueError("Missing or overlapping minute WAVs")
        data, fs = ac.read_chunk(path, left-a, right-a, 1)
        if rate and fs != rate:
            raise ValueError("Recording sample rate changed")
        pieces.append(data[:,0])
        rate, cursor = fs, right
    if not pieces or abs(cursor-end) > 1e-6:
        raise ValueError("Incomplete recording. Include the first and final chirps.")
    return np.concatenate(pieces), rate


def continuity(spans, first, last, fs):
    previous_end = previous_seq = None
    for a,b,path in spans:
        if b <= first or a >= last:
            continue
        if previous_end is not None and abs(a-previous_end)>1e-6:
            raise ValueError("Missing or overlapping files during the run")
        seq = ac.sequence(path)
        if seq is not None and previous_seq is not None and (seq - previous_seq) % (2**32) != 0:
            raise ValueError("Recorder sample sequence jump")
        with wave.open(str(path),"rb") as w:
            if w.getframerate()!=fs or w.getnchannels()!=1:
                raise ValueError("Need continuous mono WAVs at a fixed sample rate")
            previous_seq = None if seq is None else (seq+w.getnframes()) % (2**32)
        previous_end = b


def measure(spans, template_file, starts=STARTS):
    begin = max(-15, spans[0][0])
    end = min(15 if begin < 0 else 30, spans[-1][1])
    x, fs = clip(spans, begin, end)
    template = ac.chirp_template(template_file, fs)
    centers = ac.find_train(x, fs, template, np.arange(3))
    anchor = begin + centers[0]/fs
    continuity(spans, anchor, anchor+starts[-1]+COUNTS[-1]-1+.03, fs)
    groups, warnings, plots = [],set(),[]
    for start, count in zip(starts, COUNTS):
        times, traces = [], []
        for j in range(count):
            expected = anchor + start + j
            left = round((expected-.08)*fs)/fs
            data, rate = clip(spans, left, left+.18)
            if rate!=fs:
                raise ValueError("Rate changed")
            env = ac.matched_envelope(data, template)
            peak = int(np.argmax(env))
            if abs(peak/fs-.08) > .05:
                raise ValueError(f"Missing or shifted chirp near {start+j} s")
            timestamp, flags = ac.locate(data, template, peak, fs, traces)
            warnings.update(flags)
            times.append(left+timestamp)
        plots.append(np.median(traces,axis=0))
        groups.append(np.array(times))
    return groups, warnings, plots


def analyze(groups, ranges, stationary, starts=STARTS):
    # Interpolate clock offset between the two reference groups and account for
    # small changes in the measured reference range.
    reference_span = starts[-1] - starts[0]
    slope = (np.mean(groups[-1])-np.mean(groups[0])) / reference_span
    base = np.mean(groups[0])
    warnings, blocks, pings = set(),[],[]
    for start, times, distance in zip(starts, groups, ranges):
        relative = start + np.arange(len(times)) - 1
        residual = (times-base-relative*slope)*1e6
        ref_range = ranges[0]+(ranges[-1]-ranges[0])*relative/reference_span
        dx = distance - ref_range
        if np.ptp(residual) > 40:
            warnings.add(f"motion or timing jump near {start} s")
        if stationary and max(abs(residual)) > ac.TOL_US:
            warnings.add("stationary timing control failed")
        if starts[0] < start < starts[-1]:
            blocks.append((float(np.mean(dx)),float(np.median(residual))))
        for j, delay in enumerate(residual):
            pings.append([start,j+1,distance,times[j],delay])
    if abs(ranges[-1]-ranges[0]) > .01:
        warnings.add("reference positions differ by over 1 cm")
    speed = None
    if not stationary:
        x,y = np.array(blocks).T
        if np.ptp(x) < .1 or len(set(np.round(x,3))) < 3:
            warnings.add("use at least three distinct ranges and a wider span")
        else:
            beta, intercept = np.polyfit(x,y,1)
            if beta <= 0 or np.max(np.abs(y-intercept-beta*x)) > ac.TOL_US or abs(intercept)>ac.TOL_US:
                warnings.add("delay trend inconsistent with the measured reference and ranges")
            else:
                speed = 1e6/beta
    return blocks, warnings, speed, (slope-1)*1e6, pings


def shape_plot(traces):
    svg=['<svg viewBox="0 0 780 190" width="100%" style="font-size:12px">']
    for v in [-1,0,1,2,3]:
        x=35+(v+1.5)*155
        svg.append(f'<path d="M{x} 23V155" stroke="#c1d6db"/><text x="{x}" y="170">{v}</text>')
    for label,trace,color,i in zip(["R1","1","2","3","4","5","R2"],traces,
            ["#234859","#cc6526","#6b4297","#008766","#2971b9","#c64678","#212121"],range(7)):
        points=" ".join(f"{35+n*1.55:.1f},{155-130*v:.1f}" for n,v in enumerate(trace))
        svg.append(f'<text x="{100+i*90}" y="15" fill="{color}">{label}</text><polyline points="{points}" fill="none" stroke="{color}" stroke-width="1.3"/>')
    return "".join(svg)+'<text x="215" y="187">Time about each selected peak (ms) · normalized amplitude</text></svg>'


def main(root=HERE, template_name="TX_246s.wav", starts=STARTS):
    from pypdf import PdfReader

    duration = starts[-1] + COUNTS[-1]
    with wave.open(str(root/template_name), "rb") as wav:
        if wav.getnframes() != duration * wav.getframerate():
            raise ValueError("Transmit WAV duration does not match the measurement schedule.")
    log=root/"Filled.pdf"
    fields = PdfReader(log if log.exists() else root/"Operator_log.pdf").get_fields()
    if not fields or "Out_A" not in fields:
        raise ValueError(f"Save the {duration} s operator log as Filled.pdf, retaining fillable fields.")
    def get(key):
        return str(fields[key].get("/V") or "").strip()
    out=root/"results"
    out.mkdir(exist_ok=True)
    rows, details, cards, valid = [],[],[],{}
    for run in ("Still","Out","Back"):
        stamp=get(run+"_utc")
        if not stamp and not get(run+"_start") and not (root/"recordings"/(run+".wav")).exists():
            continue
        print("Checking",run,flush=True)
        try:
            if stamp and get("date"):
                stamp=get("date")+"T"+stamp
            labels = list(MARKS[::-1] if run=="Back" else MARKS)
            if run=="Still":
                keys=["start"]*7
            else:
                keys=["start",*labels,"end"]
            ranges=[float(get(run+"_"+key)) for key in keys]
            if not all(np.isfinite(ranges)) or min(ranges)<=0:
                raise ValueError("Enter the actual positive ranges in metres")
            spans=intervals(root/"recordings",run,stamp,duration)
            groups,flags,traces=measure(spans,root/template_name,starts)
            blocks,issues,speed,ppm,pings=analyze(groups,ranges,run=="Still",starts)
            flags.update(issues)
            if not flags:
                valid[run]=(blocks,speed)
            notes=", ".join(sorted(flags)) or "Timing screen passed. Verify the direct arrival."
            print(run, notes, f"Clock difference {ppm:.2f} ppm")
            details.extend([[run,*p] for p in pings])
            cards.append(f"<h2>{run}</h2><p>{html.escape(notes)} Estimated clock difference {ppm:.2f} ppm.</p>")
            cards.append("<table><tr><th>Hold</th><th>Range (m)</th><th>Corrected delay (µs)</th></tr>")
            for i,(dx,delay) in enumerate(blocks):
                label="R" if run=="Still" else labels[i]
                rows.append([run,label,ranges[i+1],dx,delay,ppm,notes])
                cards.append(f"<tr><td>{label}</td><td>{ranges[i+1]:.3f}</td><td>{delay:.1f}</td></tr>")
            cards.append("</table>"+shape_plot(traces))
        except (ValueError,OSError,wave.Error,EOFError) as exc:
            print(run,"Review:",exc)
            cards.append(f"<h2>{run}</h2><p>Review log and recording. {html.escape(str(exc))}</p>")
    if "Still" not in valid:
        status="Check the stationary control before moving. Enter R start and provide all 56 pings."
    elif "Out" not in valid or "Back" not in valid:
        status="Stationary timing passed. Complete or review Out and Back."
    else:
        a,b=valid["Out"][1],valid["Back"][1]
        if abs(a-b)>.05*np.mean([a,b]):
            status="Out and Back differ by more than 5%. Check movement, clock drift and peak selection."
        else:
            status=f"Provisional speeds: Out {a:.1f} m/s, Back {b:.1f} m/s. Check direct arrivals and compare with the independent profiler."
    print(status)
    content=f'<meta charset="utf-8"><title>{duration} s timing check</title><style>body{{font:16px system-ui;color:#15374a;max-width:860px;margin:30px auto}}td,th{{padding:6px 22px;border-bottom:1px solid #cee;text-align:left}}h2{{color:#086765}}</style>'
    content+=f'<h1>{duration} s timing check</h1><p>Template: {html.escape(template_name)}</p><strong>{status}</strong>'
    content+='<p>Reference groups correct steady clock drift. Timing jumps, changing clock rates and strong reflections can still bias a run. Inspect earlier peaks left of zero. The 20 µs timing and 5% agreement checks are practical screening choices.</p>'
    (out/"report.html").write_text(content+"".join(cards),encoding="utf8")
    for name,header,data in [("summary",["run","mark","range_m","delta_m","delay_us","ppm","checks"],rows),
                              ("pings",["run","group_s","ping","range_m","match_s","delay_us"],details)]:
        with (out/(name+".csv")).open("w",newline="") as stream:
            writer=csv.writer(stream)
            writer.writerow(header)
            writer.writerows(data)


if __name__=="__main__":
    if sys.argv[1:] == ["--low-band"]:
        main(HERE.parent / "LowBand", "TX_3-8kHz_246s.wav")
    elif sys.argv[1:] == ["--low-band-10min"]:
        main(HERE.parent / "LowBand10Min", "TX_3-8kHz_596s.wav", STARTS_10MIN)
    else:
        main()
