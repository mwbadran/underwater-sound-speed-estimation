"""Cross-check the forward pool sweep directly from mono WAVs, without a speed prior.

Uses the original 3-8 kHz pulse and 596 s schedule. The early-cycle detector is
specific to this waveform and hardware. Do not transfer its gates to other data.
"""
import argparse
import json
from pathlib import Path

import numpy as np

import long_run as lr
import arrival_check as ac
from analyze_continuous_run import delay_groups, fit_ranges, write_csv


def early_cycles(spans, matched_time, fs):
    # Matched lag marks the beginning of a padded template. Remove the local
    # offset, then follow five like-numbered crossings of the rising chirp.
    left = round((matched_time - .001) * fs) / fs
    samples, _ = lr.clip(spans, left, left + .005)
    us = (np.arange(len(samples)) / fs + (left - matched_time)) * 1e6
    wave = samples.astype(float)
    wave -= wave[(us > 1000) & (us < 1700)].mean()
    idx = np.flatnonzero((wave[1:] * wave[:-1] < 0) &
                         (us[:-1] > 2025) & (us[:-1] < 2710))
    if len(idx) != 5 or wave[idx[0]] <= 0:
        raise ValueError("Early cycles cannot be aligned unambiguously")
    crossings = us[idx] + 1e6 / fs * wave[idx] / (wave[idx] - wave[idx + 1])
    if np.any(np.abs(np.diff(crossings) - 143) > 12):
        raise ValueError("Unexpected early-cycle spacing")
    # Four peak amplitudes in the same half-cycles. Quadratic interpolation
    # reduces dependence on where the sampler landed relative to each peak.
    peaks = []
    for start, stop in zip(idx, idx[1:]):
        k = start + np.argmax(abs(wave[start:stop]))
        a, b, c = abs(wave[k-1:k+2])
        peaks.append(b - (a-c)**2 / (8 * (a-2*b+c)))
    return crossings, peaks


def corr(a, b):
    return float(np.corrcoef(a, b)[0, 1])


def residual(x, y):
    return y - np.polyval(np.polyfit(x, y, 1), x)


def held_model(blocks):
    # Each column is one hold. Search for a shared oscillation in sampled time.
    # The 1 Hz measurements alone cannot identify the physical oscillation rate.
    samples = np.array(blocks).T
    times = np.arange(len(samples)) - (len(samples)-1)/2
    phase = np.linspace(.1, .49, 391)[:, None] * 2*np.pi * times
    design = np.stack([np.ones_like(phase), np.broadcast_to(times, phase.shape),
                       np.sin(phase), np.cos(phase)], axis=-1)
    params = np.linalg.pinv(design) @ samples
    err = np.sum((design @ params - samples)**2, axis=(1, 2))
    k = np.argmin(err)
    return float(1 / (.1 + k*.001)), params[k, 0]


def offset_check(x, y):
    # Fit intercept + slope * sqrt(x^2 + h^2), h >= 0. Parameterize h = tan(theta)
    # in metres. The centered/scaled predictor below stays finite in the limit
    # h -> infinity, where it approaches x^2/2. Its scale is absorbed in the slope.
    theta = np.linspace(0, np.pi/2, 10001)[:, None]
    s = np.sin(theta)
    pred = x**2 / (np.hypot(x*np.cos(theta), s) + s)
    rows = []
    for i in range(len(x)):
        keep = np.arange(len(x)) != i
        z = pred - pred[:, keep].mean(axis=1, keepdims=True)
        v = y - y[keep].mean()
        beta = (z[:, keep] @ v[keep]) / np.sum(z[:, keep]**2, axis=1)
        error = v - beta[:, None]*z
        k = np.argmin(np.sum(error[:, keep]**2, axis=1))
        h = "unbounded" if k == len(theta)-1 else f"{np.tan(theta[k,0]):.4f}"
        rows.append([chr(65+i), h, float(error[0,i]), float(error[k,i])])
    rms = np.sqrt(np.mean(np.array([r[2:] for r in rows])**2, axis=0))
    return rows, rms


def process(folder, recordings, template):
    saved = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    fs = saved["sample_rate_hz"]
    x = np.array(saved["horizontal_ranges_m"])
    if np.any(np.diff(x) <= 0) or fs != 256000:
        raise ValueError("Expected increasing marks and the 256 kHz mono recording")
    starts = lr.STARTS_10MIN
    spans = lr.intervals(recordings, "Out", saved["approximate_start_utc"], 596)
    groups, flags, _ = lr.measure(spans, template, starts)
    full, full_ppm = delay_groups(groups, starts)
    original = fit_ranges(x, np.array([np.median(b) for b in full[1:-1]]))
    if abs(original["speed_m_s"] - saved["fit"]["speed_m_s"]) > .01:
        raise ValueError("Re-detected full-pulse speed disagrees with the saved fit")
    records = [early_cycles(spans, t, fs) for group in groups for t in group]
    crosses, peaks = map(np.array, zip(*records))
    limits = np.cumsum([len(group) for group in groups])[:-1]
    # Subtract a constant per cycle to make the five matches comparable.
    corrections = crosses - np.median(crosses, axis=0)
    gain = np.mean(peaks / np.median(peaks[limits[0]:limits[1]], axis=0), axis=1)
    gains = np.split(gain, limits)

    def anchor(adjust):
        updated = [g + offset * 1e-6 for g, offset in zip(groups, np.split(adjust, limits))]
        return delay_groups(updated, starts)

    def fit(blocks):
        return fit_ranges(x, np.array([np.median(v) for v in blocks[1:-1]]))["speed_m_s"]

    single = [fit(anchor(c)[0]) for c in corrections.T]
    early, early_ppm = anchor(np.median(corrections, axis=1))
    time = np.arange(10)
    levels = np.array([np.median(1/b) for b in gains[1:-1]])
    med = np.array([np.median(b) for b in early[1:-1]])
    correlations = [corr(residual(time, a), residual(time, 1/b))
                    for a, b in zip(early[1:-1], gains[1:-1])]
    rates = [early_ppm + np.polyfit(time, a, 1)[0] for a in early[1:-1]]
    period, centers = held_model(early[1:-1])
    full_period, full_centers = held_model(full[1:-1])
    cv, rms = offset_check(x, np.array([np.median(v) for v in full[1:-1]]))
    rows = []
    for label, block, early_block, amps in zip(["R start", *"ABCDE", "R end"], full, early, gains):
        for i, (u, v, w) in enumerate(zip(block, early_block, amps)):
            rows.append([label, i+1, float(u), float(v), float(w), *crosses[len(rows)]])
    write_csv(folder / "early_cycles.csv",
              ["mark", "ping", "full_us", "early_us", "early_gain_relative_to_A",
               *[f"crossing_{i}_us_from_template_lag" for i in range(1,6)]], rows)
    write_csv(folder / "offset_check.csv",
              ["excluded_mark", "offset_fit_other_four_m", "linear_error_us", "offset_model_error_us"], cv)
    stats = dict(full_m_s=fit(full), early_m_s=fit(early), per_crossing_m_s=single,
                 early_group_us=med.tolist(), full_rate_ppm=full_ppm, early_rate_ppm=early_ppm,
                 within_rates_ppm=np.array(rates).tolist(), return_gain_ratio=gains[-1].mean()/gains[0].mean(),
                 within_correlations=correlations, across_residual_corr=corr(residual(x, med), residual(x, levels)),
                 period_s=period, full_period_s=full_period,
                 full_with_cycle_m_s=fit_ranges(x, full_centers)["speed_m_s"],
                 early_with_cycle_m_s=fit_ranges(x, centers)["speed_m_s"],
                 linear_cv_rms_us=rms[0], offset_cv_rms_us=rms[1], flags=sorted(flags))
    (folder / "timing_checks.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats, early, gains


def chart(delays, amps):
    """Two separately labelled axes for the B hold, aligned by ping."""
    t = np.arange(10)
    y1 = residual(t, delays)
    y2 = 100*residual(t, amps) / amps.mean()
    svg = ['<svg viewBox="0 0 690 305" width="100%" role="img" aria-label="Delay and amplitude deviations at mark B for ten consecutive pings">']
    for y, pos, color, title, unit in [(y1, 77, "#06676d", "Arrival relative to trend", "µs"),
                                       (y2, 210, "#994718", "Amplitude relative to trend", "%")]:
        height = np.ceil(np.max(abs(y))*10)/10
        svg.append(f'<text x="10" y="{pos-56}" font-size="15" font-weight="bold" fill="{color}">{title}</text>')
        for sign in (-1, 0, 1):
            h = pos-44*sign
            svg.append(f'<path d="M90 {h} H666" stroke="#c8d3da"/><text x="80" y="{h+5}" text-anchor="end" fill="#49616f" font-size="13">{sign*height:g} {unit}</text>')
        points = [(90+64*i, pos-44*v/height) for i, v in enumerate(y)]
        curve = " ".join(f"{a},{b:.3f}" for a,b in points)
        svg.append(f'<polyline points="{curve}" stroke="{color}" stroke-width="2.3" fill="none"/>')
        for a,b in points:
            svg.append(f'<circle cx="{a}" cy="{b:.3f}" r="4" fill="{color}"/>')
    for i in range(10):
        svg.append(f'<text x="{90+64*i}" y="276" text-anchor="middle" font-size="14">{i+1}</text>')
    return "".join(svg) + '<text x="378" y="300" text-anchor="middle" font-size="14">Ping at position B</text></svg>'


def report(folder, s, early, amps):
    rows = []
    for i,label in enumerate("ABCDE"):
        change = "—" if not i else f"{np.diff(s['early_group_us'])[i-1]:.2f}"
        rows.append(f"""<tr><th>{label}</th><td>{s['early_group_us'][i]:.2f}</td>
            <td>{change}</td><td>{np.median(amps[i+1]):.3f}</td>
            <td>{s['within_rates_ppm'][i]:.3f}</td></tr>""")
    page = f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>What the pool recordings can tell us</title>
<style>
body{{font:16px/1.5 system-ui,sans-serif;color:#1b3746;margin:36px auto;padding:0 18px 38px;max-width:790px}}
h1,h2{{line-height:1.19;letter-spacing:-.025em}}h1{{font-size:2em;margin:8px 0}}h2{{font-size:1.25em;margin:26px 0 8px;color:#00686d}}
p{{margin:8px 0 13px}}header{{border-top:4px solid #00686d;padding-top:11px}}small{{color:#475f6c}}
table{{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;font-size:.91em}}
th,td{{padding:7px 8px;border-bottom:1px solid #cad9de;text-align:right}}th:first-child{{text-align:left}}
thead th{{background:#e8f4f2}}section,svg,table{{break-inside:avoid}}a{{color:#00686d}}div{{overflow-x:auto}}
@media print{{body{{font-size:10.5pt;margin:0}}svg{{max-height:215px}}h2{{margin:14px 0 6px}}}}
</style>
<header><small>POOL EXPERIMENT &nbsp; / &nbsp; 22 DECEMBER 2026 &nbsp; / &nbsp; FORWARD RUN</small>
<h1>What the recordings can tell us</h1></header>
<p><strong>Keep {s['full_m_s']:,.1f} m/s as the estimate based on the horizontal marks.</strong>
All 56 chirps were recovered from the original WAVs. The checks below use no assumed water speed or profiler reading.
They show a small recurring timing variation. The absolute distance and timing errors remain unresolved.</p>
<section><h2>Does the result depend on how we time a chirp?</h2>
<table><thead><tr><th>Arrival measurement</th><th>Median at each mark</th><th>After fitting the oscillation</th></tr></thead>
<tbody><tr><th>Whole chirp</th><td>{s['full_m_s']:,.1f} m/s</td><td>{s['full_with_cycle_m_s']:,.1f} m/s</td></tr>
<tr><th>Early cycles</th><td>{s['early_m_s']:,.1f} m/s</td><td>{s['early_with_cycle_m_s']:,.1f} m/s</td></tr></tbody></table>
<p>We first located each pulse with the transmitted waveform. We then timed five matching zero crossings early in each received pulse and recomputed both reference times.
Using each crossing individually gave {min(s['per_crossing_m_s']):,.0f}–{max(s['per_crossing_m_s']):,.0f} m/s.
The two methods share the same distance marks and clock assumptions. Early echoes could affect both.</p></section>
<section><h2>Later arrivals tended to be weaker</h2>
{chart(early[2], amps[2])}
<p>At B, pings 2, 6 and 10 arrived early and were stronger. The chart removes a straight trend from each series.
Across the five holds, the correlation of detrended delay with inverse early amplitude ranged from
{min(s['within_correlations']):.2f} to {max(s['within_correlations']):.2f}. A moving receiver or a changing sound path could produce this pattern.
A clock error alone would not explain the amplitude changes.</p>
<p>Fitting a sine wave with a common period plus a separate level, phase, amplitude and trend at each mark gives a period of
{s['period_s']:.2f} s in the one-ping-per-second samples. This does not establish the physical frequency or cause.
The fitted midpoint levels change the estimate very little.</p></section>
<section><h2>Were the four steps equal?</h2><div>
<table><thead><tr><th>Mark</th><th>Early delay<br>(µs)</th><th>Step from prior<br>mark (µs)</th><th>Early amplitude<br>relative to A</th><th>Local timing<br>rate (ppm)</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table></div>
<p>Each nominal step was 10 cm. The increments differ, and the largest timing increment coincides with the largest increase in inverse amplitude.
The hydrophone may have moved unequal distances. Orientation, source level and echoes also affect amplitude, so we cannot convert these changes to centimetres.</p>
<p>Fitting a single unknown height or sideways offset and predicting one omitted mark at a time gave
{s['offset_cv_rms_us']:.2f} µs root mean square error, compared with {s['linear_cv_rms_us']:.2f} µs using the horizontal marks.
The fitted offset ranged from zero to an unbounded value. Five marks do not support a reliable correction.</p></section>
<section><h2>Did the reference or clock change?</h2>
<p>The last three pulses averaged {100*(s['return_gain_ratio']-1):.1f}% stronger than the first three over the early cycles.
Both reference groups had competing peaks. A return to exactly the same separation cannot be verified from strength alone.</p>
<p>The two reference groups imply {s['early_rate_ppm']:.3f} parts per million of relative timing drift from early cycles
and {s['full_rate_ppm']:.3f} from whole chirps. The local rates above use the one-second gaps within each ten-ping hold.
Each includes motion and timing variation. No chirps cover the long gaps.</p>
<p>Each 10 cm step occurred 85 seconds later. An extra timing trend of 0.01 µs per second across A–E therefore changes the fitted slope by
8.5 µs per metre. The same five medians cannot separate this effect from travel time.
A photo showing the submerged centres against a scale, measured mounting dimensions, or an independent transmitter timing record would help.
A profiler reading gives an independent comparison.</p></section>
<p><small>Methods context · <a href="https://eprintspublications.npl.co.uk/1590/">NPL on tank reflections</a> ·
<a href="https://dosits.org/science/advanced-topics/propagation-modeling/">Discovery of Sound in the Sea on spreading assumptions</a><br>
Data · <a href="early_cycles.csv">56 chirps</a> · <a href="offset_check.csv">Offset test</a> · <a href="timing_checks.json">Numeric results</a></small></p></html>"""
    (folder / "timing_checks.html").write_text(page, encoding="utf-8")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recordings", required=True, type=Path)
    parser.add_argument("--template", required=True, type=Path)
    parser.add_argument("--folder", type=Path, required=True, help="Original forward analysis directory")
    args = parser.parse_args()
    results, early_blocks, amp_blocks = process(args.folder, args.recordings, args.template)
    report(args.folder, results, early_blocks, amp_blocks)
    print(json.dumps(results, indent=2))
