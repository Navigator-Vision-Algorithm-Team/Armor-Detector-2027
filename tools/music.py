"""Original 38-bar instrumental underscore, generated from oscillators and noise."""

import subprocess
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy import signal
from scipy.io import wavfile

SR = 48000
BEAT = 60 / 96
SECONDS = 95
R = np.random.default_rng(270427)
TAU = 2 * np.pi
mix = np.zeros((SR * SECONDS, 2), np.float32)
send = np.zeros_like(mix)


def timebase(sec):
    return np.arange(int(sec * SR), dtype=np.float32) / SR


def filt(x, hz, kind="lowpass"):
    return signal.sosfilt(signal.butter(2, hz, btype=kind, fs=SR, output="sos"), x).astype(
        "float32"
    )


def place(beat, x, level, pan=0, room=0.13):
    start = max(0, round((beat * BEAT + 0.026) * SR))
    n = min(len(x), len(mix) - start)
    if n <= 0:
        return
    vol = np.array([np.cos((pan + 1) * np.pi / 4), np.sin((pan + 1) * np.pi / 4)], np.float32)
    stereo = x[:n, None] * vol[None, :] * level
    mix[start : start + n] += stereo
    send[start : start + n] += room * stereo


@lru_cache(None)
def tone(inst, note):
    f = 440 * 2 ** ((note - 69) / 12)
    t = timebase(2.6 if inst in ("keys", "bell") else 1.55)
    w = t * TAU * f
    if inst == "keys":
        ph = w + 0.007 * np.sin(28 * t)
        x = (
            np.sin(ph + 0.57 * np.exp(-5 * t) * np.sin(2 * ph))
            + 0.14 * np.sin(2.002 * ph) * np.exp(-2 * t)
            + 0.09 * np.sin(3.995 * ph) * np.exp(-8 * t)
        )
        x *= np.exp(-1.32 * t) * (1 - np.exp(-210 * t))
    elif inst == "wood":
        x = (
            np.sin(w)
            + 0.32 * np.sin(3.996 * w) * np.exp(-18 * t)
            + 0.085 * np.sin(9.14 * w) * np.exp(-32 * t)
        )
        x *= np.exp(-4.65 * t) * (1 - np.exp(-700 * t))
        x += 0.14 * filt(R.standard_normal(len(t)), 2300) * np.exp(-155 * t)
    elif inst == "bell":
        x = (
            np.sin(w)
            + 0.24 * np.sin(w * 2.006) * np.exp(-6 * t)
            + 0.13 * np.sin(w * 5.11) * np.exp(-12 * t)
        )
        x *= np.exp(-2.55 * t) * (1 - np.exp(-420 * t))
    elif inst == "bass":
        ph = w + 0.18 * (1 - np.exp(-34 * t))
        x = np.tanh(
            1.26 * np.sin(ph)
            + 0.48 * np.sin(2 * ph) * np.exp(-2.5 * t)
            + 0.19 * np.sin(3 * ph) * np.exp(-7 * t)
        )
        x *= np.exp(-1.6 * t) * (1 - np.exp(-300 * t))
    else:
        # Plucked nylon-string partials with a pick-position notch and short body resonance.
        x = np.zeros_like(t)
        for i in range(1, 14):
            a = np.sin(0.235 * np.pi * i) * np.sin(0.44 * np.pi * i) / i**1.16
            x += a * np.sin(w * i * (1 + 0.00003 * i * i)) * np.exp(-(3.4 + i * 1.51) * t)
        x *= 1 - np.exp(-970 * t)
        x += 0.12 * filt(R.standard_normal(len(t)), 4200) * np.exp(-132 * t)
    return x.astype("float32")


def play(inst, b, n, d, vol, pan=0, room=0.23):
    x = tone(inst, n)
    rel = 0.17 if inst in ("keys", "bell") else 0.052
    end = int(d * BEAT * SR)
    y = x[: end + int(rel * SR)].copy()
    tail = min(len(y), int(rel * SR))
    y[-tail:] *= np.linspace(1, 0, tail, dtype=np.float32) ** 2
    place(b + R.uniform(-0.008, 0.008), y, vol * R.uniform(0.949, 1.045), pan, room)


def percussion(b, kind, v, p=0):
    t = timebase(0.36)
    a = R.standard_normal(len(t))
    if kind == "kick":
        x = np.sin(TAU * (52 * t + 1.96 * (1 - np.exp(-30 * t)))) * np.exp(-13 * t)
        x += 0.11 * filt(a, 2800) * np.exp(-172 * t)
    elif kind == "brush":
        x = filt(a, [1300, 8600], "bandpass") * np.exp(-22 * t)
        x += 0.5 * np.sin(217 * t * TAU) * np.exp(-31 * t)
        for off in [0.009, 0.019]:
            x += (
                np.roll(
                    filt(R.standard_normal(len(t)), 3700, "highpass") * np.exp(-86 * t),
                    int(off * SR),
                )
                * 0.32
            )
    elif kind == "rim":
        x = (np.sin(641 * t * TAU) + 0.42 * np.sin(1124 * t * TAU)) * np.exp(-62 * t) + filt(
            a, 4800
        ) * np.exp(-110 * t)
    else:
        env = np.exp(-37 * t) * (1 - np.exp(-500 * t))
        x = filt(a, [6400, 13800], "bandpass") * env
    place(b, x.astype("float32"), v, p, 0.03 if kind == "kick" else 0.23)


# Bass and four-part piano voicings.
harmony = {
    "D": (38, [54, 57, 61, 64]),
    "G": (31, [54, 57, 59, 62]),
    "A": (33, [55, 59, 61, 64]),
    "B": (35, [54, 57, 62, 66]),
    "F": (30, [52, 57, 61, 66]),
    "E": (40, [55, 59, 62, 66]),
    "C": (35, [54, 57, 63, 66]),
    "S": (33, [55, 57, 62, 64]),
    "T": (38, [54, 57, 59, 64]),
}
form = ["G", "S", "D", "F", "G", "A", "B", "F", "E", "A", "G", "A", "F", "B", "E", "C", "E", "S", "D", "F", "G", "A", "B", "F", "E", "A", "G", "A", "B", "F", "G", "F", "E", "A", "G", "A", "T", "D"]
phrases = [
    [(0, 74, 1.2), (1.54, 76, 0.4), (2, 78, 0.72), (3.55, 81, 0.4)],
    [(0, 85, 0.82), (1, 81, 0.36), (1.54, 78, 1.2), (3.54, 76, 0.4)],
    [(0, 74, 0.66), (0.54, 71, 0.40), (1.55, 74, 0.42), (2, 78, 1.3)],
    [(0.55, 76, 0.5), (1, 73, 0.45), (1.55, 71, 0.42), (2, 69, 1.5)],
    [(0, 71, 0.48), (0.55, 74, 0.36), (1, 78, 1.22), (2.55, 76, 0.38), (3, 74, 0.56)],
    [(0.55, 73, 0.42), (1, 69, 1.2), (2.55, 73, 0.46), (3, 76, 0.76)],
    [(0, 78, 0.48), (0.55, 76, 0.42), (1, 74, 0.75), (2.55, 71, 0.44), (3, 74, 0.83)],
    [(0, 73, 1.35), (2, 69, 0.52), (2.55, 71, 0.4), (3, 73, 0.5)],
]
reply = [
    [(0, 83, 1.1), (1.55, 81, 0.41), (2, 78, 0.75), (3, 74, 0.75)],
    [(0.55, 76, 0.4), (1, 81, 0.48), (1.55, 83, 0.42), (2, 85, 1.42)],
    [(0, 81, 0.83), (1.55, 78, 0.46), (2, 76, 0.7), (3, 73, 0.45)],
    [(0, 74, 1.33), (2.55, 78, 0.39), (3, 81, 0.6)],
    [(0, 79, 0.9), (1, 78, 0.44), (1.55, 76, 1.15), (3.55, 74, 0.42)],
    [(0, 75, 0.8), (1, 78, 0.5), (2.55, 81, 0.5), (3, 78, 0.64)],
    [(0, 79, 0.64), (1.55, 78, 0.41), (2, 74, 0.73), (3, 71, 0.54)],
    [(0, 69, 1.21), (1.55, 74, 0.41), (2, 76, 1.4)],
]
outro = [
    [(0.54, 71, 0.55), (1.55, 74, 0.43), (2, 78, 1.4)],
    [(0, 76, 0.71), (1, 73, 0.45), (1.54, 71, 0.44), (2, 69, 1.2)],
    [(0, 74, 0.88), (1.54, 76, 0.45), (2, 78, 0.7), (3, 81, 0.73)],
    [(0, 86, 2.6)],
]


def compose():
    assert len(form) == 38
    for bar, ch in enumerate(form):
        b = bar * 4
        root, keys = harmony[ch]
        last = bar == 37
        section = bar >= 2 and bar < 36
        for pos, length, v in (
            [(0, 3.6, 0.11)]
            if last
            else [(0, 1.36, 0.079), (1.55, 0.48, 0.046), (2.56, 0.97, 0.06)]
        ):
            for j, key in enumerate(keys):
                play("keys", b + pos + 0.009 * j, key, length, v, -0.38 + j * 0.15, 0.24)
        for pos in [] if last else [0.55, 1.85, 3.54]:
            for j, key in enumerate(keys[:3]):
                play("guitar", b + pos + j * 0.014, key + 12, 0.29, 0.067, 0.39, 0.24)
        play("bass", b, root, 1.48, 0.266, 0, 0.032)
        if not last:
            play("bass", b + 2.06, root + 7 if bar % 2 == 0 else root + 12, 1, 0.193, 0, 0.032)
            if bar % 2:
                play("bass", b + 3.54, harmony[form[bar + 1]][0] + 2, 0.4, 0.141, 0, 0.04)
        percussion(b, "kick", 0.30 if section else 0.22)
        if not last:
            for j in range(8):
                percussion(
                    b + j * 0.5 + (j % 2) * 0.044,
                    "shaker",
                    (0.078 if j % 2 else 0.038) * R.uniform(0.84, 1.11),
                    0.23 * (-1) ** j,
                )
            for j in (1, 3):
                percussion(b + j + 0.012, "rim", 0.094, -0.22)
                if section:
                    percussion(b + j + 0.021, "brush", 0.135 if j == 3 else 0.107, 0.08)
            if section:
                percussion(b + 2.04, "kick", 0.231)
            if bar % 4 == 1:
                percussion(b + 3.56, "rim", 0.064, 0.36)
        if bar < 2:
            notes = (
                [(0.55, 71, 0.43), (1, 74, 0.62), (2.55, 78, 0.5)]
                if bar == 0
                else [(0, 76, 1.3), (2.55, 69, 0.44), (3, 73, 0.65)]
            )
        elif bar >= 34:
            notes = outro[bar - 34]
        elif 10 <= bar < 18:
            notes = reply[bar - 10]
        elif 26 <= bar < 34:
            notes = (
                [
                    [(0, 79, 0.9), (1.55, 78, 0.44), (2, 74, 1.1)],
                    [(0, 76, 0.88), (1.55, 81, 1.1)],
                    [(0, 83, 0.62), (1, 81, 0.42), (2.54, 78, 0.8)],
                    [(0.55, 76, 0.47), (1, 73, 1.5)],
                ][bar - 26]
                if bar < 30
                else phrases[bar - 26]
            )
        else:
            notes = phrases[(bar - 2) % 8]
        for j, (off, n, dur) in enumerate(notes):
            play("wood", b + off, n, dur, 0.146 if section else 0.123, -0.072, 0.30)
            if bar >= 18 and j % 2 == 0 or bar in (0, 9, 17, 37):
                play("bell", b + off + 0.018, n + 12, dur + 0.3, 0.039, 0.21, 0.42)
            if 10 <= bar < 18 or 26 <= bar < 34:
                play("guitar", b + off + 0.03, n - 12, dur, 0.095, -0.26, 0.23)
    # Short stereo room and a low-level syncopated echo.
    for ch in range(2):
        t = timebase(1.3)
        ir = R.standard_normal(len(t)) * np.exp(-5.8 * t)
        ir[:950] = 0
        ir = filt(ir, 6100)
        ir /= np.linalg.norm(ir)
        mix[:, ch] += signal.oaconvolve(send[:, 1 - ch], ir)[: len(mix)] * 0.71
        d = int(0.75 * BEAT * SR)
        mix[d:, ch] += send[:-d, 1 - ch] * 0.26
        mix[:, ch] = filt(mix[:, ch], 34, "highpass")
    mix[-SR:] *= np.linspace(1, 0, SR)[:, None]
    mix[:720] *= np.linspace(0, 1, 720)[:, None]
    return np.tanh(mix * 1.14) * 0.93


if __name__ == "__main__":
    Path(".work").mkdir(exist_ok=True)
    wavfile.write(".work/score.wav", SR, compose())
    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-y",
            "-i",
            "RMU2027_Academic.mp4",
            "-i",
            ".work/score.wav",
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "copy",
            "-af",
            "loudnorm=I=-17.5:TP=-1.8:LRA=8:print_format=summary",
            "-ar",
            "48000",
            "-c:a",
            "aac",
            "-b:a",
            "256k",
            "-movflags",
            "+faststart",
            "RMU2027_Academic_Music.mp4",
        ],
        check=True,
    )
