"""Generate the exact 3-8 kHz waveform used for the 596-second field run."""
import argparse
from pathlib import Path
import wave

import numpy as np

from long_run import STARTS_10MIN, COUNTS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/TX_3-8kHz_596s.wav"))
    args = parser.parse_args()
    fs = 24000
    n = fs // 100
    t = np.arange(n)/fs
    phase = 2*np.pi*(3000*t + .5*(8000-3000)/.01*t*t)
    ramp = fs//1000
    window = np.ones(n)
    window[:ramp] = np.sin(np.linspace(0,np.pi/2,ramp))**2
    window[-ramp:] = window[:ramp][::-1]
    pulse = np.zeros(fs, dtype="<i2")
    pulse[(fs-n)//2:(fs+n)//2] = np.rint(8192 * window * np.sin(phase))
    pulse_bytes, silence = pulse.tobytes(), bytes(2*fs)
    starts = {s+j for s,count in zip(STARTS_10MIN,COUNTS) for j in range(count)}
    duration = STARTS_10MIN[-1] + COUNTS[-1]
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with wave.open(str(args.output),"wb") as wav:
        wav.setparams((1,2,fs,0,"NONE","not compressed"))
        for second in range(duration):
            wav.writeframesraw(pulse_bytes if second in starts else silence)
    print(f"{args.output}: {duration} s, {len(starts)} chirps, {fs} Hz")


if __name__=="__main__":
    main()
