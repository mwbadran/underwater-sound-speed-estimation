# Estimating sound speed in water

**Project 9 · Underwater Acoustic Signal Processing**

Mohammed Badran and Zahi Haddad

How close can we get to a sound-speed profiler using one acoustic transmitter and one receiver? We measure one-way travel time at several distances and estimate the speed from the slope of a straight line.

**Current stage — pre-lab simulation.** The example below uses synthetic echoes and noise. The pool recordings and independent profiler readings still need to be collected.

## Run the example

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

## At the pool

- Confirm the waveform, output level and recording settings with lab staff. Save a noise-only recording. Use a transmit reference and hydrophone on a common clock, or a repeatable trigger tied to the recorded samples.
- Record the actual acoustic centre-to-centre distance and both depths for each placement. Test the nearest and farthest ranges first. Check for clipping, electrical leakage and overlapping echoes. Repeat a near position at the end to check timing drift.
- Save profiler readings near the path before and after the sweep, including depth, time, units and instrument accuracy. Keep the original exports and two copies of the recordings in approved storage.
- Agree on the peak selection and rejection rules using pilot data before comparing with the profiler.

### Quick check from measured delays

Copy the three `data/*_template.csv` files to `runs.csv`, `pings.csv` and `profiles.csv` in the same folder. Use one row per placement, ping or profiler depth reading respectively. To check a fit, complete these columns in `data/runs.csv`.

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

This prints the fitted speed, offset and residuals. It saves `results/fit.png`. Inspect large residuals while a retake is possible. This mode uses checked lags. Reading raw recordings automatically depends on the lab's channel layout and file format.

## Remaining work

- **Mohammed** — implement reference timing and direct-path detection on the lab recordings.
- **Zahi** — verify geometry, extract a depth-matched profiler value and assess measurement uncertainty.
- **Both** — compare the passes, report signed, absolute and percentage errors against the profiler, and reproduce all figures from a clean copy.

Keep raw data and filled logs under `data/`. Git ignores everything there except the blank templates. Pull before editing and check `git status` before pushing. Share the recordings separately using storage approved by the lab.
