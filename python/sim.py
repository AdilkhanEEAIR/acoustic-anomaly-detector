import argparse
import math
import wave

import numpy as np

from common import FEATURES, load_model, tree_predict

FS = 4000
WINDOW = 2048
SHIFT = 11
DC_INITIAL = 256
ADC_MAX = 1023


class ChipSim:
    def __init__(self):
        self.dc = DC_INITIAL
        self.prev_dev = 0
        self.prev_x = 0
        self.first = True

    def window(self, samples):
        x = np.asarray(samples, dtype=np.int64)
        dev = x - self.dc
        adev = np.abs(dev)

        diff = np.diff(np.concatenate(([self.prev_x], x)))
        if self.first:
            diff = diff[1:]
        sum_diff2 = int(np.sum(diff * diff))

        signs = np.sign(dev[dev != 0])
        if self.prev_dev != 0:
            signs = np.concatenate(([np.sign(self.prev_dev)], signs))
        zc = int(np.count_nonzero(signs[1:] != signs[:-1]))

        mean = int(np.sum(x)) >> SHIFT
        rms = math.isqrt(int(np.sum(adev * adev)) >> SHIFT)
        p2p = int(x.max() - x.min())
        crest = (p2p // 2) * 100 // rms if rms else 0
        mad = int(np.sum(adev)) >> SHIFT
        diff_rms = math.isqrt(sum_diff2 >> SHIFT)

        nonzero = dev[dev != 0]
        if len(nonzero):
            self.prev_dev = int(nonzero[-1])
        self.prev_x = int(x[-1])
        self.first = False
        self.dc = mean

        return {
            "mean": mean,
            "rms": rms,
            "p2p": p2p,
            "crest_x100": crest,
            "zcr": zc,
            "mad": mad,
            "diff_rms": diff_rms,
        }


def to_adc(signal, level, peak=None):
    peak = peak or np.max(np.abs(signal)) or 1.0
    scaled = DC_INITIAL + signal / peak * level
    return np.clip(np.round(scaled), 0, ADC_MAX).astype(np.int64)


def read_wav(path, level):
    with wave.open(path, "rb") as w:
        rate = w.getframerate()
        width = w.getsampwidth()
        channels = w.getnchannels()
        raw = w.readframes(w.getnframes())
    if width != 2:
        raise SystemExit("Only 16-bit WAV files are supported.")
    audio = np.frombuffer(raw, dtype=np.int16).astype(np.float64)
    audio = audio.reshape(-1, channels).mean(axis=1)
    t_new = np.arange(0, len(audio) / rate, 1 / FS)
    resampled = np.interp(t_new, np.arange(len(audio)) / rate, audio)
    return to_adc(resampled - resampled.mean(), level)


def demo_signal(seconds, level):
    rng = np.random.default_rng(0)
    t = np.arange(int(seconds * FS)) / FS
    half = len(t) // 2
    hum = np.sin(2 * np.pi * 180 * t) + 0.3 * rng.normal(size=len(t))
    hum[half:] += 0.9 * np.sin(2 * np.pi * 35 * t[half:])
    clicks = (rng.random(len(t)) < 0.004) * rng.normal(scale=4.0, size=len(t))
    hum[half:] += clicks[half:]
    return to_adc(hum, level, peak=2.0)


def main():
    parser = argparse.ArgumentParser(
        description="Python model of the firmware: same integer features, same tree"
    )
    parser.add_argument("--wav", help="16-bit WAV file with fan sound")
    parser.add_argument("--demo", action="store_true", help="synthetic signal: normal hum, then a fault")
    parser.add_argument("--seconds", type=float, default=10.0, help="length of the demo signal")
    parser.add_argument("--level", type=int, default=60, help="signal peak in ADC counts")
    args = parser.parse_args()

    if args.wav:
        samples = read_wav(args.wav, args.level)
    elif args.demo:
        samples = demo_signal(args.seconds, args.level)
    else:
        raise SystemExit("Use --wav FILE or --demo.")

    model = load_model()
    chip = ChipSim()
    print("window,mean," + ",".join(FEATURES) + ",pred")
    for i in range(len(samples) // WINDOW):
        feats = chip.window(samples[i * WINDOW : (i + 1) * WINDOW])
        row = [feats[name] for name in FEATURES]
        pred = model["classes"][tree_predict(model, row)] if model else "none"
        print(",".join(map(str, [i, feats["mean"], *row, pred])))


if __name__ == "__main__":
    main()
