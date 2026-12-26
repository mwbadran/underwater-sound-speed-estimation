"""Put an uncertainty on the fitted sound speed and test it against the device reading.

Input is one CSV per pass with the columns mark, horizontal_range_m and
median_delay_us. Both data/forward_20261222_marks.csv and the group_delays.csv written
by analyze_continuous_run.py work. No recordings are needed.

    python src/uncertainty.py data/forward_20261222_marks.csv --device 1510.595 --temperature 15.282

Give an outward and a return pass together to fit one speed with a separate fixed
delay for each. Add --drift to also fit a common leftover clock rate, which needs the
marks to be visited in both directions.
"""
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy import stats

RESULTS = Path(__file__).resolve().parents[1] / "results"


def read_pass(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        rows = [r for r in csv.DictReader(stream) if r["horizontal_range_m"].strip()]
    x = np.array([float(r["horizontal_range_m"]) for r in rows])
    y = np.array([float(r["median_delay_us"]) for r in rows])
    t = np.array([float(r.get("scheduled_s") or "nan") for r in rows])
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)) or np.any(x <= 0):
        raise ValueError(f"Check the ranges and delays in {path}")
    return x, y, t


def fit(passes, offset=0., drift=False, level=.95):
    """Least squares with a common slope and one intercept per pass.

    The interval uses the scatter of positions about the line and Student's t. The
    repeated pings at one position are not independent placements, so they do not
    add degrees of freedom.
    """
    x = np.concatenate([np.hypot(p[0], offset) for p in passes])
    y = np.concatenate([p[1] for p in passes])
    which = np.concatenate([np.full(len(p[0]), i) for i, p in enumerate(passes)])
    columns = [x] + [(which == i).astype(float) for i in range(len(passes))]
    if drift:
        t = np.concatenate([p[2] for p in passes])
        if not np.all(np.isfinite(t)):
            raise ValueError("Fitting drift needs scheduled_s for every mark")
        columns.append((t - t.mean()) / 1000)  # coefficient in ns/s, i.e. 0.001 ppm
    design = np.column_stack(columns)
    scaled = design / np.linalg.norm(design, axis=0)
    if np.linalg.cond(scaled) > 200:
        raise ValueError("Distance and time increase together, so drift cannot be separated "
                         "from sound speed. Add a pass in the opposite direction.")
    dof = len(y) - design.shape[1]
    if dof < 1:
        raise ValueError("Not enough positions to estimate an uncertainty")
    beta = np.linalg.lstsq(design, y, rcond=None)[0]
    residual = y - design @ beta
    sigma = np.sqrt(residual @ residual / dof)
    covariance = sigma**2 * np.linalg.inv(design.T @ design)
    slope, error = beta[0], np.sqrt(covariance[0, 0])
    q = stats.t.ppf(.5 + level/2, dof)
    if slope <= 0:
        raise ValueError("Delay does not increase with distance")
    # The reciprocal is asymmetric, so convert the ends of the slope interval.
    upper = 1e6/(slope - q*error) if slope > q*error else np.inf
    return dict(speed=1e6/slope, low=1e6/(slope + q*error), high=upper, slope=slope,
                slope_error=error, dof=dof, scatter_us=sigma, intercepts=beta[1:1+len(passes)],
                residual=residual, covariance=covariance, level=level,
                drift_ppm=beta[-1]/1000 if drift else None)


def consistency(result, device):
    """Two-sided p value for the device speed, counting position scatter only."""
    t = (result["slope"] - 1e6/device) / result["slope_error"]
    return float(t), float(2*stats.t.sf(abs(t), result["dof"]))


def largest_offset(one_pass):
    """Largest common perpendicular offset that the reference position allows.

    Delays are measured from the reference group. If the reference lay on the same
    line as the marks, its path cannot be shorter than the perpendicular offset.
    Returns None if offsets up to 1.5 m remain possible.
    """
    allowed = [(0., fit([one_pass])["speed"])]
    for h in np.arange(.005, 1.5, .005):
        r = fit([one_pass], offset=h)
        if -r["intercepts"][0]/r["slope"] < h:
            return allowed[-1]
        allowed.append((float(h), r["speed"]))
    return None


def seawater_speed(temperature, salinity, depth=0.):
    """Mackenzie (1981), J. Acoust. Soc. Am. 70, 807. For 2-30 C and 25-40 ppt."""
    t, s, z = temperature, salinity - 35, depth
    return (1448.96 + 4.591*t - 5.304e-2*t**2 + 2.374e-4*t**3 + 1.340*s + 1.630e-2*z
            + 1.675e-7*z**2 - 1.025e-2*t*s - 7.139e-13*t*z**3)


def plot(one_pass, result, device, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x, y, _ = one_pass
    blue, orange, ink, muted = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e"
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "text.color": ink, "axes.labelcolor": muted, "xtick.color": muted,
                         "ytick.color": muted, "axes.edgecolor": "#c3c2b7"})
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.5, 4.1), layout="constrained",
                                      gridspec_kw=dict(width_ratios=[1.25, 1]))
    line = np.linspace(x.min()-.03, x.max()+.03, 80)
    middle = result["slope"]*line + result["intercepts"][0]
    # Pointwise band for the fitted line.
    design = np.column_stack([line, np.ones_like(line)])
    error = np.sqrt(np.einsum("ij,jk,ik->i", design, result["covariance"], design))
    q = stats.t.ppf(.5 + result["level"]/2, result["dof"])
    left.fill_between(line*100, middle-q*error, middle+q*error, color=blue, alpha=.13, lw=0,
                      label="95% band for the fit")
    left.plot(line*100, middle, color=blue, lw=2, label="Fit to five marks")
    if device:
        left.plot(line*100, y.mean() + (line-x.mean())*1e6/device, color=orange, lw=2, ls="--",
                  label="Slope at device speed")
    left.plot(x*100, y, "o", color=blue, ms=8, mec="white", mew=1.5)
    left.set(xlabel="Horizontal distance (cm)", ylabel="Delay relative to reference (µs)")
    left.set_title("Delay against distance", loc="left", fontsize=11)
    left.grid(color="#e1e0d9", lw=.8)
    left.set_axisbelow(True)
    left.legend(frameon=False, loc="upper left", fontsize=9)

    right.plot([result["low"], result["high"]], [1, 1], color=blue, lw=2, solid_capstyle="round")
    right.plot(result["speed"], 1, "o", color=blue, ms=9, mec="white", mew=1.5)
    right.text(result["speed"], 1.12, f"Acoustic fit   {result['speed']:,.0f} m/s", ha="center")
    right.text(result["speed"], .84, f"95% interval {result['low']:,.0f} to {result['high']:,.0f}",
               ha="center", color=muted, fontsize=9)
    if device:
        right.plot(device, .4, "D", color=orange, ms=8, mec="white", mew=1.5)
        right.axvline(device, color=orange, lw=1, ls="--", alpha=.6)
        right.text(device+12, .4, f"Device   {device:,.1f} m/s", va="center")
    right.set(ylim=(.1, 1.4), yticks=[], xlabel="Sound speed (m/s)")
    right.spines["left"].set_visible(False)
    right.set_title("Speed estimate and device reading", loc="left", fontsize=11)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("passes", nargs="+", type=Path)
    parser.add_argument("--device", type=float, help="Independent sound speed, m/s")
    parser.add_argument("--temperature", type=float, help="Water temperature, C")
    parser.add_argument("--drift", action="store_true", help="Also fit a leftover clock rate")
    parser.add_argument("--plot", type=Path, default=RESULTS/"uncertainty.png")
    args = parser.parse_args()
    if args.device is not None and not (np.isfinite(args.device) and args.device > 0):
        parser.error("Enter a positive device speed")
    try:
        passes = [read_pass(p) for p in args.passes]
        r = fit(passes, drift=args.drift)
    except (ValueError, KeyError, OSError) as error:
        parser.error(str(error))
    print(f"Sound speed      {r['speed']:,.1f} m/s")
    print(f"95% interval     {r['low']:,.0f} to {r['high']:,.0f} m/s "
          f"(slope {r['slope']:.1f} +/- {r['slope_error']:.1f} us/m, {r['dof']} degrees of freedom)")
    print(f"Position scatter {r['scatter_us']:.2f} us, equal to {r['scatter_us']*r['speed']/1e4:.1f} cm of path")
    if args.drift:
        print(f"Leftover drift   {r['drift_ppm']:+.4f} ppm")
    if args.device:
        t, p = consistency(r, args.device)
        verdict = "inside" if r["low"] <= args.device <= r["high"] else "outside"
        print(f"Device reading   {args.device:,.1f} m/s is {verdict} the interval (t = {t:.2f}, p = {p:.3f})")
    if len(passes) == 1:
        limit = largest_offset(passes[0])
        if limit:
            print(f"Offset limit     {100*limit[0]:.0f} cm at most if the reference was on the same line, "
                  f"giving {limit[1]:,.0f} m/s")
        else:
            print("Offset limit     none from these delays")
        plot(passes[0], r, args.device, args.plot)
        print(f"Saved {args.plot}")
    if args.temperature is not None:
        speeds = [seawater_speed(args.temperature, s) for s in (35, 40)]
        print(f"Seawater check   {speeds[0]:,.1f} to {speeds[1]:,.1f} m/s for 35 to 40 ppt at {args.temperature:g} C")
    print("The interval covers random position scatter only. A shared offset, an echo or a moved "
          "reference shifts the result without widening it.")


if __name__ == "__main__":
    main()
