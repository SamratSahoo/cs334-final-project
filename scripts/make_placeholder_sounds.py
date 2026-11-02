#!/usr/bin/env python3
"""Synthesise stand-in robot sounds so the piece can be rehearsed.

These fill any section whose folder in sounds/ is empty. They are not recordings
of the robots: drop your real ones into sounds/reachy and sounds/gita and these
stop being used. Run from the repository root:

    uv run python scripts/make_placeholder_sounds.py
"""

from pathlib import Path

import numpy as np
import soundfile as sf

RATE = 22050
OUTPUT = Path("sounds/_placeholder")
rng = np.random.default_rng(334)


def time_axis(seconds: float) -> np.ndarray:
    return np.arange(int(RATE * seconds)) / RATE


def fade(signal: np.ndarray, attack: float = 0.004, release: float = 0.02) -> np.ndarray:
    envelope = np.ones(len(signal))
    a, r = int(attack * RATE), int(release * RATE)
    envelope[:a] = np.linspace(0, 1, a)
    envelope[-r:] = np.linspace(1, 0, r)
    return signal * envelope


def normalise(signal: np.ndarray) -> np.ndarray:
    return 0.8 * signal / np.max(np.abs(signal))


def servo_tick() -> np.ndarray:
    t = time_axis(0.09)
    return fade(np.exp(-t * 90) * (rng.normal(0, 1, len(t)) + np.sin(2 * np.pi * 2400 * t)))


def antenna_click() -> np.ndarray:
    t = time_axis(0.06)
    return fade(np.exp(-t * 160) * np.sin(2 * np.pi * 3600 * t))


def chirp_tone() -> np.ndarray:
    t = time_axis(0.8)
    tone = sum(np.sin(2 * np.pi * 440 * n * t) / n**1.5 for n in (1, 2, 3))
    return fade(np.exp(-t * 3.5) * tone, release=0.08)


def servo_bed() -> np.ndarray:
    t = time_axis(5.0)
    whirr = np.sin(2 * np.pi * (220 * t + 2.0 * np.sin(2 * np.pi * 0.4 * t)))
    return fade((whirr + 0.4 * np.sin(2 * np.pi * 330 * t)) * (0.7 + 0.3 * np.sin(2 * np.pi * 0.2 * t)), 0.6, 0.8)


def thump() -> np.ndarray:
    t = time_axis(0.22)
    return fade(np.exp(-t * 22) * np.sin(2 * np.pi * (70 * t + 18 * np.exp(-t * 40))))


def wheel_click() -> np.ndarray:
    t = time_axis(0.11)
    noise = np.convolve(rng.normal(0, 1, len(t)), np.ones(14) / 14, mode="same")
    return fade(np.exp(-t * 55) * noise)


def motor_tone() -> np.ndarray:
    t = time_axis(1.1)
    tone = sum(np.sin(2 * np.pi * 110 * n * t) / n for n in (1, 2, 3, 4))
    return fade(np.exp(-t * 1.8) * tone, 0.01, 0.1)


def motor_bed() -> np.ndarray:
    t = time_axis(6.0)
    hum = sum(np.sin(2 * np.pi * 55 * n * t) / n for n in (1, 2, 3))
    return fade(hum * (0.8 + 0.2 * np.sin(2 * np.pi * 0.15 * t)), 0.8, 1.0)


SOUNDS = {
    "reachy": {
        "servo-tick": servo_tick,
        "antenna-click": antenna_click,
        "chirp": chirp_tone,
        "servo-bed": servo_bed,
    },
    "gita": {
        "thump": thump,
        "wheel-click": wheel_click,
        "motor": motor_tone,
        "motor-bed": motor_bed,
    },
}

for section, sounds in SOUNDS.items():
    folder = OUTPUT / section
    folder.mkdir(parents=True, exist_ok=True)
    for name, make in sounds.items():
        sf.write(folder / f"{name}.wav", normalise(make()), RATE, subtype="PCM_16")
        print(folder / f"{name}.wav")
