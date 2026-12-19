"""Generate a linear chirp for the offline Project 9 simulation."""

from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import chirp

FS = 96_000  # samples per second
RESULTS = Path(__file__).resolve().parents[1] / "results"


def make_chirp(fs=FS, duration=0.010, f0=7000, f1=17000):
    """Return a chirp with a smooth start and end."""
    if not 0 < f0 < f1 < fs / 2 or duration * fs < 3:
        raise ValueError("Check the frequencies, sample rate and pulse length.")
    t = np.arange(round(fs * duration)) / fs
    s = chirp(t, f0=f0, t1=duration, f1=f1, method="linear")
    return s * np.hanning(len(t))


if __name__ == "__main__":
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / "chirp.wav"
    wavfile.write(path, FS, np.round(0.5 * 32767 * make_chirp()).astype(np.int16))
    print(f"Saved {path} for offline inspection. No audio was played.")
