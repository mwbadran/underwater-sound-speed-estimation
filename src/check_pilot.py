"""Inspect short WAV captures with a simultaneously recorded Tx waveform and hydrophone."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.io import wavfile
from scipy.signal import correlate, correlation_lags, hilbert

from generate_signal import RESULTS


def read_channels(path, tx, rx, *, reject_clipping=False):
    fs, data = wavfile.read(path)
    if data.ndim != 2 or max(tx, rx) > data.shape[1]:
        raise ValueError(f"{path.name} needs both selected channels in one synchronized WAV.")
    if fs <= 0 or len(data) < 3:
        raise ValueError(f"Invalid recording length or sample rate in {path.name}.")

    pair = data[:, [tx - 1, rx - 1]].astype(float)
    if np.issubdtype(data.dtype, np.integer):
        limits = np.iinfo(data.dtype)
        at_rail = (pair == limits.min) | (pair == limits.max)
    else:
        at_rail = np.abs(pair) >= 1
    pair -= pair.mean(axis=0)
    peaks = np.max(np.abs(pair), axis=0)
    if not np.all(np.isfinite(peaks)) or np.any(peaks == 0):
        raise ValueError(f"{path.name} has a silent, constant or invalid channel.")
    print(f"{path.name}  {fs} Hz, {len(pair)/fs:.3f} s, Tx {tx}, Rx {rx}")
    for channel, hit in zip((tx, rx), at_rail.any(axis=0)):
        if hit:
            message = f"{path.name} channel {channel} reaches full scale. Check for clipping."
            if reject_clipping:
                raise ValueError(message)
            print(f"  {message}")
    return fs, (pair / peaks).T


def inspect(path, tx, rx, max_ms, trace_ax, lag_ax):
    fs, (reference, received) = read_channels(path, tx, rx)
    time_ms = np.arange(len(reference)) * 1000 / fs
    trace_ax.plot(time_ms, reference + 1.2, label=f"Tx {tx}", lw=0.8)
    trace_ax.plot(time_ms, received - 1.2, label=f"Rx {rx}", lw=0.8)
    trace_ax.set(title=path.name, xlabel="Recording time (ms)", yticks=[])
    trace_ax.legend(loc="upper right", ncol=2)

    # Positive lag means that the hydrophone signal follows the reference.
    correlation = correlate(received, reference, mode="full", method="fft")
    lags = correlation_lags(len(received), len(reference))
    envelope = np.abs(hilbert(correlation))
    envelope /= np.linalg.norm(reference) * np.linalg.norm(received)
    lag_ms = lags * 1000 / fs
    window = np.abs(lag_ms) <= max_ms
    peak = np.argmax(envelope)
    print(f"  Strongest correlation at {lags[peak]} samples ({lag_ms[peak]:+.3f} ms).")
    if not window[peak]:
        print("  Strongest peak outside plot. Increase --max-ms or check timing.")
    if lags[peak] <= 0:
        print("  Check channel order, electrical leakage and timing.")
    lag_ax.plot(lag_ms[window], envelope[window], label=path.name, lw=1.4)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="+", help="One short capture per distance")
    parser.add_argument("--tx", type=int, default=1, help="Reference channel, counting from 1")
    parser.add_argument("--rx", type=int, default=2, help="Hydrophone channel, counting from 1")
    parser.add_argument("--max-ms", type=float, default=12, help="Lag plot half-width in ms")
    args = parser.parse_args()
    if args.tx == args.rx or min(args.tx, args.rx) < 1:
        parser.error("Select two distinct channels numbered from 1.")
    if not 0 < args.max_ms < np.inf:
        parser.error("Choose a positive finite lag limit.")
    fig, axes = plt.subplots(len(args.files) + 1, figsize=(10, 3 * (len(args.files) + 1)),
                             layout="constrained")
    for path, trace_ax in zip(args.files, axes[:-1]):
        try:
            inspect(path, args.tx, args.rx, args.max_ms, trace_ax, axes[-1])
        except (ValueError, OSError) as error:
            parser.error(str(error))
    axes[-1].axvline(0, ls="--", lw=1, color="gray")
    axes[-1].set(title="Look for a repeatable peak that moves later with distance",
                 xlabel="Rx lag relative to Tx (ms)", ylabel="Correlation envelope")
    axes[-1].legend()
    RESULTS.mkdir(exist_ok=True)
    output = RESULTS / "pilot.png"
    fig.savefig(output, dpi=150)
    print(f"Saved {output}. The strongest peak may be an echo. Check earlier arrivals.")


if __name__ == "__main__":
    main()
