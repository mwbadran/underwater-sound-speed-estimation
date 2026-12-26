# Estimating sound speed in water

**Project 9 · Underwater Acoustic Signal Processing**

Mohammed Badran and Zahi Haddad

We estimate the speed of sound from changes in chirp arrival time as a hydrophone moves away from a fixed underwater transmitter.

## Pool experiment · 22 December 2026

The fit to the five horizontal marks gave **1,691 m/s, with a 95% interval of 1,502 to 1,933 m/s**. The independent device read **1,510.6 m/s**, which is 180 m/s (11.9%) lower and just inside that interval (p = 0.056). We recovered all 56 chirps in one forward run. The device reading was used only for comparison after fitting.

The interval is wide because the marks span only 40 cm. The five medians scatter about the line by 7.4 µs, equal to about 1.2 cm of path, and that is enough to move the speed by hundreds of m/s. The interval covers this random scatter only. A shared offset, an echo or a moved reference would shift the result without widening it.

![Left, delay against distance for five marks with the fitted line, its 95% band and the slope expected at the device speed. Right, the acoustic estimate with its wide interval, and the device reading near the lower end.](results/uncertainty.png)

The device displayed 15.282 °C and 0.091 dbar at 15:15:35 UTC, about 44 minutes after the final matched chirp at 14:31:12 UTC. The measurement depth relative to the acoustic path is unconfirmed. For seawater at that temperature and 35 to 40 ppt salinity, the Mackenzie (1981) equation gives 1,507.6 to 1,513.5 m/s, which agrees with the device. This assumes the pool holds seawater.

The transmitter played one continuous 596 s sequence of 3–8 kHz chirps. A mono hydrophone recorded at 256 kHz. Three chirps at the closest reference position opened the run. We then held the hydrophone at five marks for ten chirps each and returned to the reference position for the last three chirps.

| Mark | Horizontal distance | Median delay relative to the reference after clock correction |
| --- | ---: | ---: |
| A | 50 cm | 204.01 µs |
| B | 60 cm | 262.97 µs |
| C | 70 cm | 313.30 µs |
| D | 80 cm | 371.54 µs |
| E | 90 cm | 445.47 µs |

The reference groups 593 s apart provide a linear estimate of relative clock drift. Their separation from the transmitter was unmeasured. The fit uses a free intercept and only the five marks. Its slope is 591.5 ± 23.3 µs/m (one standard error, three degrees of freedom), with a residual RMS of 5.70 µs. R² is 0.9954, but a high R² does not show that the speed is accurate. The timing fit assumes that the reference separation was the same at both ends.

From A to E, the delay increased by 241.46 µs. A 40 cm increase in path length at the device speed would take 264.80 µs. This 23.34 µs difference compares only the endpoints. The reported speed uses all five marks.

### What the recordings support

| Check | Result |
| --- | --- |
| Fit a recurring four-second variation during the holds | 1,688.2 m/s |
| Time five early zero crossings of each pulse | 1,711.2 m/s |
| Predict each omitted mark from the other four | 10.94 µs RMS using horizontal marks, 11.63 µs with an additional fitted perpendicular offset |

Later arrivals generally coincided with weaker signals during the holds. Motion and changing propagation paths could both contribute. Both reference groups had competing peaks. The final group was about 8.6% stronger over the early cycles. Amplitude alone cannot establish how far the hydrophone moved.

Every 10 cm step occurred 85 s later, so a residual timing trend can mimic a change in propagation time. The true three-dimensional distances were not independently measured. These checks do not establish a unique correction or verify absolute accuracy.

### What could explain the difference

We ran the same analysis on synthetic recordings with a true speed of 1,510.6 m/s and one error added at a time.

| Case | Analysis result | Reading |
| --- | ---: | --- |
| No error, 6 ppm clock difference | 1,510.3 m/s | The processing itself is unbiased |
| Steady change in clock rate, 30 µs at mid-run | 1,510.8 m/s | Cancels, because the marks are centred in the run |
| Final reference 7.4 cm farther away | 1,688.8 m/s | Would explain the whole difference |
| 25 cm perpendicular offset | 1,609.6 m/s | Would explain about half |
| Surface echo, both instruments 0.2 m deep | 1,595.6 m/s | No warning flag, R² 1.0000 |
| Surface echo, both instruments 0.3 m deep | 1,060.2 m/s | Flagged |
| Surface echo, both instruments 1.5 m deep | 1,511.8 m/s | Negligible |

The echo cases assume a perfect surface reflection, so they show the possible size of the effect. At A the delay is 204 µs, or about 31 cm of path beyond the reference. If the reference sat on the same line as the marks, this limits a shared offset to about 22 cm, which lowers the estimate to no less than about 1,607 m/s. An offset alone therefore does not reach the device value. The stronger final reference group also does not suggest a larger final gap, although amplitude is weak evidence.

### Reproduce the forward analysis

Use Python 3.10 or newer. From the repository root, set `RAW_DIR` to the local directory containing the 13 original timestamped WAVs. The recording files and generated reports stay local.

```sh
python -m pip install -r requirements.txt
RAW_DIR="data/forward_20261222"
TX="data/TX_3-8kHz_596s.wav"
OUT="results/forward_20261222"
python src/generate_10min_signal.py --output "$TX"
python src/analyze_continuous_run.py --recordings "$RAW_DIR" --template "$TX" \
  --start 2026-12-22T14:21:25 --ranges 0.50 0.60 0.70 0.80 0.90 --output "$OUT" \
  --profiler-speed 1510.595 --profiler-utc 2026-12-22T15:15:35Z \
  --profiler-pressure-dbar 0.091 --profiler-temperature-c 15.282
python src/timing_checks.py --recordings "$RAW_DIR" --template "$TX" --folder "$OUT"
python src/forward_sensitivity.py "$OUT"
```

The UTC start is an approximate search time. The analyzer finds the actual arrivals and checks sample continuity. Open `report.html` for the main fit and `timing_checks.html` for the early arrival and motion checks. The early-cycle timing windows are specific to this recording setup.

The fit and timing checks use no target speed. The `forward_sensitivity.md` report reads the independent device speed from `summary.json` for the sensitivity calculations. Omitting all four profiler arguments leaves the acoustic estimate unchanged and makes the sensitivity report use a labeled hypothetical comparison.

### Uncertainty, tests and planning

The five published medians are in `data/forward_20261222_marks.csv`, so the headline, interval and figure can be reproduced without the recordings.

```sh
python src/uncertainty.py data/forward_20261222_marks.csv --device 1510.595 --temperature 15.282
```

It also accepts the `group_delays.csv` files written by the analyzer. Give an outward and a return pass together, with `--drift`, to separate a leftover clock rate from sound speed.

To repeat a synthetic check, write a recording with a known speed and pass it to `analyze_continuous_run.py`. It needs about 330 MB of disk space.

```sh
python src/synthetic_run.py data/synthetic --speed 1510.595 --reference-end 0.474
```

Before booking a retest, predict what a set of marks can achieve.

```sh
python src/design_check.py --marks 0.5 1 1.5 2 2.5 --passes 2 --depth 1.5
```

| Marks | Passes | Expected 95% interval |
| --- | ---: | ---: |
| 0.5 to 0.9 m, as used | 1 | ± 167 m/s |
| 0.5 to 2.5 m | 2 | ± 18 m/s |
| 1 to 4 m | 2 | ± 12 m/s |
| 2 to 8 m | 2 | ± 6 m/s |

These assume the same 1.1 cm placement scatter. Echo bias is separate and depends on depth.

Run the tests with `python -m pip install pytest` and `python -m pytest -q`.

## Simulation

From the project folder, with Python 3.10 or newer, run

```sh
python -m pip install -r requirements.txt
python src/estimate_speed.py
```

This runs 100 simulated pings, prints two estimates and writes `results/simulation.png`. To save a copy of the 10 ms chirp for inspection, run `python src/generate_signal.py`. Neither script plays audio or controls lab hardware.

![One simulated ping has a weak direct arrival and a stronger echo. The travel-time fit compares the two peak choices.](results/simulation.png)

The simulation uses a 7–17 kHz linear chirp sampled at 96 kHz. The five target distances are 2, 3.5, 5, 6.5 and 8 m. We move the receiver out and back, with a small change in placement each time. Both instruments are 1.25 m below the surface. Each placement has ten pings.

The first peak is the direct path in the illustrated ping. We made the surface echo stronger to see what happens if we choose the largest peak. For this example, the first peak gives about **1,506 m/s** and the largest gives about **1,724 m/s**. The input speed is **1,500 m/s**. Closely spaced echoes can still shift the first peak.

## Method

1. Cross-correlate the received samples with the transmitted chirp. Take the magnitude of the analytic signal of the correlation to find the envelope.
2. In the simulation, keep peaks above both five times the maximum noise-only envelope and 25% of the ping's maximum envelope. Compare the earliest candidate with the strongest one. These example thresholds need testing on pilot data.
3. For each placement, convert the median lag from samples to seconds. A lag of $k$ samples at sample rate $f_s$ gives $t=k/f_s$.
4. Fit the measured delays against the independently measured distances by least squares.

$$
t_i = \beta_0 + \beta_1 d_i + \varepsilon_i, \qquad
\hat{c}=1/\hat{\beta}_1 .
$$

The intercept absorbs a fixed equipment delay. The slope is in seconds per metre. One-way propagation gives the reciprocal directly. A changing offset between recordings will bias the fit.

## Other experimental setups

These earlier methods use different recordings from the forward run.

### Wall reflections

`src/wall_echo.py` uses `data/wall_runs_template.csv`, mono recordings and a 10 ms transmit template. The transmitter and hydrophone move together relative to a selected wall. The fit uses the delay between the direct and reflected arrivals and the difference between their path lengths.

### Synchronized reference and hydrophone

- Confirm the waveform, output level and recording settings with lab staff. Save a noise-only recording. Use a transmit reference and hydrophone on a common clock, or a repeatable trigger tied to the recorded samples.
- Record the actual acoustic centre-to-centre distance and both depths for each placement. Test the nearest and farthest ranges first. Check for clipping, electrical leakage and overlapping echoes. Repeat a near position at the end to check timing drift.
- Save profiler readings near the path before and after the sweep, including depth, time, units and instrument accuracy. Keep the original exports and two copies of the recordings in approved storage.
- Agree on the peak selection and rejection rules using pilot data before comparing with the profiler.

#### From synchronized WAV recordings

Use a separate folder for each setup. The lab operates the equipment. Confirm sample rate, band, pulse spacing and output levels before using the example signals. From the repository root, these commands reproduce the example files and analyze recordings in a session folder named `data/pool`.

```sh
python src/generate_signal.py --count 3 --level 0.25 --output data/pool/TX_test_3.wav
python src/generate_signal.py --count 10 --level 0.25 --output data/pool/TX_run_10.wav
python src/pool.py data/pool --tx 1 --rx 2
```

Save one WAV per placement. Channel numbers start at 1. The reference must contain the transmitted waveform recorded simultaneously with the hydrophone. Trigger-only files need separate timing logic. The example trains contain 10 ms chirps spaced one second apart. Keep silence on both ends of the recording. Use `--help` on either script to see the adjustable parameters.

Put `runs.csv` beside the WAVs. For a fresh session copy `data/runs_template.csv`, then fill `run_id`, `acoustic_file`, `distance_m`, `tx_depth_m`, `rx_depth_m` and `use_for_fit`. The optional `expected_pings` column checks for missing transmissions. Use IDs `near`, `far` and `return` with `use_for_fit=no` for the pilot and repeat check. Use `yes` for accepted sweep placements. Delay plots work before distances are entered.

Open the latest timestamped folder under the session's `results`. Each ping uses its own recorded transmit pulse as a correlation template. The command-line default excludes delays below 0.25 ms. For short paths, add `--min-ms 0`. This admits all positive sample lags. Compare the near, far and return curves in `pilot.png` to identify leakage and check that the shift exceeds repeatability errors.

Candidates must exceed three times the maximum envelope in the early negative-lag window and 25% of the strongest in-window response. A parabola through each peak and its two neighbours estimates fractional-sample lag. Overlapping paths can bias this estimate. A missing detection, unexpected count or delay spread above 0.1 ms excludes that placement from the provisional fit. Check these starting rules on the pilot traces before reading profiler values.

For a level path, enter one `before` and one `after` row in `profiles.csv` with `phase`, `depth_m` and `speed_m_per_s`. Automatic comparison uses the mean only when all supplied depths match. Keep full exports separately and assess variation in the water before interpreting the mean. The run table in the results folder can also be passed to `estimate_speed.py`.

### Quick check from measured delays

Copy the run, ping and profile templates in `data/` to `runs.csv`, `pings.csv` and `profiles.csv` in the same folder. Use one row per placement, ping or profiler depth reading respectively. To check a fit, complete these columns in `data/runs.csv`.

| Column | Value |
| --- | --- |
| `setup_id` | Same timing reference, equipment and settings for all selected rows |
| `run_id` | Unique placement label, e.g. A1 or B5 |
| `distance_m` | Measured path length in metres |
| `fs_hz` | Sample rate in Hz |
| `median_lag_samples` | Median of checked receive lags relative to the transmit reference, in samples |
| `use_for_fit` | Set to `yes` for valid rows in one setup |

Choose at least three distinct distances, preferably five. Then run

```sh
python src/estimate_speed.py data/runs.csv
```

This prints the fitted speed, offset and residuals. It saves `results/fit.png`. Inspect large residuals while a retake is possible. This mode uses checked lags.

## Remaining work

- Find the depth of both instruments, any sideways offset and the reference separation in lab notes or photos. Depth sets the size of the surface echo.
- Analyze a return run with `--reverse` if one was recorded, then fit both passes together.
- Confirm with lab staff that the pool holds seawater.
- Check whether the device measurement and the acoustic path were at the same depth.
- If a retest is possible, use a longer span, go out and back, measure depths and the reference separation, and record the transmit signal on the same clock.

Keep raw data and filled logs under `data/`. Git ignores everything there except blank templates. Share recordings separately using storage approved by the lab.
