"""Save one chirp or a spaced train as a mono PCM WAV for offline inspection."""

import argparse
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import chirp

FS = 96_000  # samples per second
RESULTS = Path(__file__).resolve().parents[1] / "results"


def make_chirp(fs=FS, duration=0.010, f0=7000, f1=17000):
    """Return a chirp with a smooth start and end."""
    if not 0 < f0 < f1 < fs / 2 or not 3 <= duration * fs < np.inf:
        raise ValueError("Check the frequencies, sample rate and pulse length.")
    t = np.arange(round(fs * duration)) / fs
    s = chirp(t, f0=f0, t1=duration, f1=f1, method="linear")
    return s * np.hanning(len(t))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fs", type=int, default=FS, help="Sample rate in Hz")
    parser.add_argument("--f0", type=float, default=7000, help="Start frequency in Hz")
    parser.add_argument("--f1", type=float, default=17000, help="End frequency in Hz")
    parser.add_argument("--ms", type=float, default=10, help="Pulse length in milliseconds")
    parser.add_argument("--count", type=int, default=1, help="Number of pings")
    parser.add_argument("--interval", type=float, default=1, help="Seconds between ping starts")
    parser.add_argument("--level", type=float, default=0.5, help="Digital amplitude, 0 to 1")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.count < 1 or not 0 < args.level <= 1 or not 0 < args.interval < np.inf:
        parser.error("Use a positive ping count and interval, and amplitude in (0, 1].")
    try:
        signal = make_chirp(args.fs, args.ms / 1000, args.f0, args.f1)
    except ValueError as error:
        parser.error(str(error))
    if args.count > 1:
        # Each ping has quiet time before and after, including the first and last.
        period = round(args.interval * args.fs)
        if period <= len(signal):
            parser.error("The ping interval must exceed the pulse length.")
        slot = np.zeros(period)
        start = (period - len(signal)) // 2
        slot[start:start + len(signal)] = signal
        signal = np.tile(slot, args.count)

    name = "chirp.wav" if args.count == 1 else f"chirp_{args.count}.wav"
    path = args.output or RESULTS / name
    path.parent.mkdir(exist_ok=True, parents=True)
    wavfile.write(path, args.fs, np.round(args.level * 32767 * signal).astype(np.int16))
    print(f"Saved {path} ({args.count} ping(s), {args.fs} Hz, {len(signal)/args.fs:g} s).")
    print("Confirm the band, sample rate and playback level with the lab before use.")


if __name__ == "__main__":
    main()
