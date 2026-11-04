#!/usr/bin/env python3
"""Turn the robots' recordings into an instrument kit for the composer.

    uv run python scripts/import_clips.py "~/Downloads/CS 334"

The folder holds "Drone Sounds" and "Gita Sounds" (any other subfolder, such as
Reachy's, is ignored). Recordings can be videos. Raw, these clips are hard on the
ear: the drones' are mostly rotor hiss (half their energy above 4 kHz, with the
hiss never more than a few dB below the sound), and Gita's are dull thuds. So
every sound here is made from the recordings, but reshaped:

    clean      a spectral noise gate learnt from each clip's own quietest moments
    resynth    the rotor's (or motor's) measured harmonic recipe, rebuilt as a
               pure, steady tone: in tune, still with the robot's timbre, with a
               little of the cleaned recording mixed back in for grit

Each pitched instrument is built in its own register, so pads, melody and
arpeggio sit apart instead of all piling up at the rotor's 700 Hz:

Drones (the lead section)
    pad     three detuned rotor voices at A3 (220 Hz), plus a grain cloud of the hum
    lead    resynthesised rotor, held, with a slow vibrato, at A4 (440 Hz)
    pluck   resynthesised rotor, struck (highs die first, like a string), at A4
    bell    a brighter, quicker pluck at A5 (880 Hz), for arpeggios
    hat     rotor clicks, high-passed and cut short; one left open
    air     the cleaned hum, darkened, as a bed

Gita (the rhythm section)
    kick    Gita's thumps, low-passed, with a pitch drop and a little drive
    clap    Gita's thumps, band-passed and stacked a few ms apart
    tick    a thump's top end, very short
    bass    the motor's harmonic recipe at bass pitch, warmed, with a sub
    motor   the cleaned motor whine, darkened, as a bed

Every file is named with its role and pitch ("gen-drones-pluck-tone-727Hz-1"),
which the sound bank reads. Rerunning replaces what an earlier run made.
Needs ffmpeg and numpy only.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
RATE = 44100
MEDIA = {".mov", ".mp4", ".m4a", ".wav", ".aif", ".aiff", ".mp3", ".flac", ".ogg"}
RNG = np.random.default_rng(334)


# Loading and spectra.


def load(path: Path) -> np.ndarray:
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", str(RATE), "-f", "f32le", "-"],
        check=True,
        capture_output=True,
    ).stdout
    return np.frombuffer(raw, dtype="<f4").astype(np.float64)


def stft(x: np.ndarray, n: int = 2048, hop: int = 512) -> np.ndarray:
    window = np.hanning(n)
    pad = np.concatenate((np.zeros(n), x, np.zeros(n)))
    frames = [np.fft.rfft(pad[i : i + n] * window) for i in range(0, len(pad) - n, hop)]
    return np.array(frames)


def istft(spec: np.ndarray, length: int, n: int = 2048, hop: int = 512) -> np.ndarray:
    window = np.hanning(n)
    out = np.zeros(hop * len(spec) + n)
    weight = np.zeros_like(out)
    for k, frame in enumerate(spec):
        out[k * hop : k * hop + n] += np.fft.irfft(frame, n) * window
        weight[k * hop : k * hop + n] += window**2
    out /= np.maximum(weight, 1e-8)
    return out[n : n + length]


def gate(x: np.ndarray, strength: float = 1.6, keep: float = 0.06) -> np.ndarray:
    """Spectral noise gate. The noise is learnt per frequency from the clip's
    quietest fifth of frames, then taken off every frame, leaving a little so
    nothing sounds hollow."""
    spec = stft(x)
    mag = np.abs(spec)
    loudness = mag.sum(axis=1)
    quiet = mag[loudness <= np.percentile(loudness, 20)]
    noise = np.median(quiet, axis=0) if len(quiet) else np.zeros(mag.shape[1])
    cleaned = np.maximum(mag - strength * noise, keep * mag)
    return istft(cleaned * np.exp(1j * np.angle(spec)), len(x))


def shelf(x: np.ndarray, low: float | None = None, high: float | None = None, order: int = 4) -> np.ndarray:
    """Zero-phase filter in the frequency domain: low cut below ``low``, high
    cut above ``high``, each with a Butterworth-shaped slope."""
    spec = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1 / RATE)
    gain = np.ones_like(f)
    if high is not None:
        gain /= np.sqrt(1 + (f / high) ** (2 * order))
    if low is not None:
        gain /= np.sqrt(1 + (low / np.maximum(f, 1e-3)) ** (2 * order))
    return np.fft.irfft(spec * gain, len(x))


def drive(x: np.ndarray, amount: float) -> np.ndarray:
    """Soft saturation: warmth on the way in, never a hard clip."""
    return np.tanh(amount * x) / np.tanh(amount)


def normal(x: np.ndarray, peak: float = 0.9) -> np.ndarray:
    top = float(np.max(np.abs(x))) or 1.0
    return (x * (peak / top)).astype(np.float32)


def fades(x: np.ndarray, fade_in: float, fade_out: float) -> np.ndarray:
    y = x.copy()
    a, b = int(fade_in * RATE), int(fade_out * RATE)
    if a:
        y[:a] *= np.linspace(0, 1, a) ** 2
    if b:
        y[-b:] *= np.linspace(1, 0, b) ** 2
    return y


# Analysis.


def steady(x: np.ndarray, seconds: float) -> np.ndarray:
    """The loudest stretch of this length whose loudness holds steady."""
    size = int(seconds * RATE)
    if len(x) <= size:
        return x
    hop = RATE // 20
    env = np.array([np.sqrt(np.mean(x[i : i + hop] ** 2)) for i in range(0, len(x) - hop, hop)])
    best, best_score = 0, -1.0
    per = size // hop
    for start in range(0, len(env) - per):
        e = env[start : start + per]
        score = e.mean() / (1 + 3 * e.std() / (e.mean() + 1e-9))
        if score > best_score:
            best, best_score = start, score
    return x[best * hop : best * hop + size]


def recipe(x: np.ndarray, band: tuple[float, float], harmonics: int = 12) -> tuple[float, np.ndarray]:
    """(fundamental Hz, relative amplitude of each harmonic) over the clip."""
    n = 16384
    hop = n // 2
    acc = np.zeros(n // 2 + 1)
    for i in range(0, max(1, len(x) - n), hop):
        acc += np.abs(np.fft.rfft(x[i : i + n] * np.hanning(n), n))
    f = np.fft.rfftfreq(n, 1 / RATE)
    inside = (f > band[0]) & (f < band[1])
    f0 = float(f[inside][np.argmax(acc[inside])])
    amps = []
    for k in range(1, harmonics + 1):
        window = (f > k * f0 * 0.97) & (f < k * f0 * 1.03)
        amps.append(float(acc[window].max()) if window.any() else 0.0)
    amps = np.array(amps)
    return f0, amps / (amps.max() or 1.0)


def onsets(x: np.ndarray, count: int) -> list[int]:
    """Sample positions of the sharpest attacks, at least a quarter second apart."""
    hop = RATE // 200
    env = np.sqrt(np.convolve(x**2, np.ones(hop) / hop, mode="same")[::hop] + 1e-12)
    rise = np.diff(np.log(env), prepend=np.log(env[0]))
    loud = env > 0.2 * env.max()
    order = np.argsort(rise)[::-1]
    chosen: list[int] = []
    for i in order:
        if not loud[i]:
            continue
        if all(abs(int(i) - j) * hop > RATE // 4 for j in chosen):
            chosen.append(int(i))
        if len(chosen) == count:
            break
    return [max(0, i * hop - RATE // 200) for i in sorted(chosen)]


# Building instruments.


def additive(f0: float, amps: np.ndarray, seconds: float, decay: np.ndarray | None = None,
             vibrato: float = 0.0, detune_cents: float = 0.0) -> np.ndarray:
    """A tone from a harmonic recipe. ``decay`` gives each harmonic its own fade
    (seconds), as on a struck string; ``vibrato`` is in cents."""
    t = np.arange(int(seconds * RATE)) / RATE
    wobble = 0.0
    if vibrato:
        # Vibrato fades in, as a player's does.
        depth = vibrato * np.clip((t - 0.25) / 0.6, 0, 1)
        wobble = depth * np.sin(2 * np.pi * 5.2 * t)
    cents = detune_cents + wobble
    freq = f0 * 2 ** (cents / 1200)
    phase = 2 * np.pi * np.cumsum(np.broadcast_to(freq, t.shape)) / RATE
    out = np.zeros_like(t)
    for k, a in enumerate(amps, 1):
        if a < 1e-3 or k * f0 > 16000:
            continue
        partial = a * np.sin(k * phase + RNG.uniform(0, 2 * np.pi))
        if decay is not None:
            partial *= np.exp(-t / decay[k - 1])
        out += partial
    return out


def envelope(seconds: float, attack: float, release: float) -> np.ndarray:
    n = int(seconds * RATE)
    env = np.ones(n)
    a, r = int(attack * RATE), int(release * RATE)
    if a:
        env[:a] = np.linspace(0, 1, a) ** 1.5
    if r:
        env[-r:] *= np.linspace(1, 0, r) ** 2
    return env


def grit(clean: np.ndarray, f0: float, seconds: float) -> np.ndarray:
    """A strip of the cleaned recording around the fundamental, for texture."""
    body = steady(clean, seconds)
    if len(body) < int(seconds * RATE):
        body = np.resize(body, int(seconds * RATE))
    return shelf(body, low=f0 * 0.7, high=f0 * 6)


def pluck(f0: float, amps: np.ndarray, clean: np.ndarray, at: float | None = None,
          seconds: float = 1.4, ring: float = 0.9) -> np.ndarray:
    """The rotor's recipe, struck, at pitch ``at`` (its own if None)."""
    hz = f0 if at is None else at
    warm = amps * np.exp(-0.15 * np.arange(len(amps)))
    decay = ring / np.arange(1, len(amps) + 1) ** 0.7  # Highs die first.
    tone = additive(hz, warm, seconds, decay=decay)
    tone += 0.06 * np.std(tone) / (np.std(clean) + 1e-9) * grit(clean, f0, seconds) * np.exp(-np.arange(int(seconds * RATE)) / RATE / 0.25)
    tone *= envelope(seconds, 0.003, 0.25)
    return normal(shelf(tone, low=120, high=6500))


def lead(f0: float, amps: np.ndarray, clean: np.ndarray, at: float | None = None) -> np.ndarray:
    seconds = 2.4
    hz = f0 if at is None else at
    # A gentler top than the raw rotor, so a held note does not grate.
    soft = amps * np.exp(-0.3 * np.arange(len(amps)))
    tone = additive(hz, soft, seconds, vibrato=12)
    tone += 0.05 * np.std(tone) / (np.std(clean) + 1e-9) * grit(clean, f0, seconds)
    tone *= envelope(seconds, 0.04, 0.5)
    return normal(shelf(tone, low=150, high=5000))


def pad(f0: float, amps: np.ndarray, clean: np.ndarray, at: float | None = None) -> np.ndarray:
    seconds = 6.5
    hz = f0 if at is None else at
    soft = amps * np.exp(-0.4 * np.arange(len(amps)))
    voices = sum(additive(hz, soft, seconds, detune_cents=c) for c in (-7.0, 0.0, 6.0))
    t = np.arange(len(voices)) / RATE
    voices *= 1 + 0.12 * np.sin(2 * np.pi * 0.27 * t)  # A slow breath.
    cloud = granular(clean, seconds, f0)
    voices = voices / (np.std(voices) + 1e-9) + 0.35 * cloud / (np.std(cloud) + 1e-9)
    voices *= envelope(seconds, 0.35, 1.2)
    return normal(shelf(voices, low=110, high=3200), 0.8)


def granular(clean: np.ndarray, seconds: float, f0: float) -> np.ndarray:
    """A cloud of short, soft grains of the cleaned hum, scattered in time."""
    out = np.zeros(int(seconds * RATE))
    grain = int(0.14 * RATE)
    window = np.hanning(grain)
    source = shelf(clean, low=f0 * 0.8, high=f0 * 4)
    for _ in range(int(seconds * 45)):
        start = int(RNG.integers(0, max(1, len(source) - grain)))
        at = int(RNG.integers(0, len(out) - grain))
        out[at : at + grain] += source[start : start + grain] * window
    return out


def hat(click: np.ndarray, open_: bool) -> np.ndarray:
    seconds = 0.35 if open_ else 0.09
    piece = np.resize(click, int(seconds * RATE)) if len(click) < seconds * RATE else click[: int(seconds * RATE)]
    piece = shelf(piece, low=6500 if not open_ else 5000, high=15000)
    t = np.arange(len(piece)) / RATE
    piece *= np.exp(-t / (0.12 if open_ else 0.022))
    return normal(fades(piece, 0.0005, 0.01), 0.8)


def kick(thump: np.ndarray) -> np.ndarray:
    seconds = 0.45
    body = shelf(thump, high=260)
    # A pitch drop: read the thump fast at first, slowing to normal, the way a
    # drum skin's pitch falls as it settles.
    t = np.arange(int(seconds * RATE)) / RATE
    rate = 0.85 + 0.6 * np.exp(-t / 0.035)
    where = np.cumsum(rate)
    where = where[where < len(body) - 1]
    dropped = np.interp(where, np.arange(len(body)), body)
    dropped *= np.exp(-np.arange(len(dropped)) / RATE / 0.16)
    click = shelf(thump[: len(dropped)], low=1800) * np.exp(-np.arange(len(dropped)) / RATE / 0.006)
    out = dropped / (np.max(np.abs(dropped)) + 1e-9) + 0.12 * click / (np.max(np.abs(click)) + 1e-9)
    return normal(fades(drive(out, 2.2), 0.001, 0.05))


def clap(thump: np.ndarray) -> np.ndarray:
    seconds = 0.4
    body = shelf(thump, low=700, high=4800)
    body = np.resize(body, int(seconds * RATE)) if len(body) < seconds * RATE else body[: int(seconds * RATE)]
    out = np.zeros(len(body))
    # Three slaps a few milliseconds apart, as hands never land together.
    for delay, gain in ((0, 1.0), (0.009, 0.8), (0.021, 0.65)):
        d = int(delay * RATE)
        out[d:] += gain * body[: len(body) - d]
    out *= np.exp(-np.arange(len(out)) / RATE / 0.09)
    return normal(fades(drive(out / (np.max(np.abs(out)) + 1e-9), 1.4), 0.0005, 0.05), 0.85)


def tick(thump: np.ndarray) -> np.ndarray:
    piece = shelf(thump[: int(0.08 * RATE)], low=1500, high=7000)
    piece *= np.exp(-np.arange(len(piece)) / RATE / 0.015)
    return normal(fades(piece, 0.0005, 0.01), 0.7)


def bass(amps: np.ndarray, f0: float) -> np.ndarray:
    seconds = 1.6
    warm = amps[:8] * np.exp(-0.2 * np.arange(8))
    tone = additive(f0, warm, seconds)
    t = np.arange(len(tone)) / RATE
    tone += 0.5 * np.sin(2 * np.pi * f0 * t)  # A sub for weight.
    tone = drive(tone / (np.max(np.abs(tone)) + 1e-9), 1.8)
    tone *= np.minimum(1, t / 0.004) * (0.6 + 0.4 * np.exp(-t / 0.18))
    tone *= envelope(seconds, 0.0, 0.3)
    return normal(shelf(tone, low=35, high=1100))


def bed(clean: np.ndarray, high: float) -> np.ndarray:
    seconds = 6.0
    body = steady(clean, seconds)
    if len(body) < int(seconds * RATE):
        body = np.resize(body, int(seconds * RATE))
    body = shelf(body, low=90, high=high)
    # Smooth the loudness so the bed swells rather than flutters.
    env = np.sqrt(np.convolve(body**2, np.ones(RATE // 5) / (RATE // 5), mode="same")) + 1e-6
    body = body / env * np.sqrt(np.mean(body**2))
    return normal(fades(body, 0.8, 1.5), 0.7)


# The kit.


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("folder", type=Path, help='Folder with "Drone Sounds" and "Gita Sounds" inside')
    args = parser.parse_args()
    folder = args.folder.expanduser()

    def clips(sub: str) -> list[Path]:
        source = folder / sub
        return sorted(p for p in source.glob("*") if p.suffix.lower() in MEDIA) if source.is_dir() else []

    drone_clips, gita_clips = clips("Drone Sounds"), clips("Gita Sounds")
    if not drone_clips or not gita_clips:
        sys.exit(f'Need both "Drone Sounds" and "Gita Sounds" in {folder}')

    out = {s: ROOT / "sounds" / s for s in ("drones", "gita")}
    for target in out.values():
        target.mkdir(parents=True, exist_ok=True)
        for old in list(target.glob("gen-*.wav")) + list(target.glob("clip-*.wav")):
            old.unlink()  # Only what this script made before.
    written: list[str] = []

    def save(section: str, name: str, audio: np.ndarray) -> None:
        sf.write(out[section] / f"gen-{section}-{name}.wav", audio, RATE)
        written.append(f"{section}/{name}")

    # Drones.
    for k, path in enumerate(drone_clips, 1):
        raw = load(path)
        clean = gate(raw)
        f0, amps = recipe(clean, (400.0, 1200.0))
        # Each instrument in its own register, all from this rotor's recipe.
        save("drones", f"pluck-tone-440Hz-{k}", pluck(f0, amps, clean, at=440.0))
        save("drones", f"lead-tone-440Hz-{k}", lead(f0, amps, clean, at=440.0))
        save("drones", f"bell-tone-880Hz-{k}", pluck(f0, amps[:6], clean, at=880.0, seconds=1.0, ring=0.45))
        if k <= 2:
            save("drones", f"pad-tone-220Hz-{k}", pad(f0, amps, clean, at=220.0))
        for j, at in enumerate(onsets(raw, 2), 1):
            save("drones", f"hat-hit-{k}{j}", hat(raw[at:], open_=False))
        if k == 1:
            save("drones", "openhat-hit-1", hat(raw[onsets(raw, 1)[0]:], open_=True))
            save("drones", "air-texture-1", bed(clean, high=1800))

    # Gita.
    thumps = []
    for path in gita_clips:
        raw = load(path)
        for at in onsets(raw, 3):
            piece = raw[at : at + RATE // 2]
            low = shelf(piece, high=250)
            thumps.append((float(np.sqrt(np.mean(low**2))), piece))
    thumps.sort(key=lambda item: -item[0])
    for j, (_, piece) in enumerate(thumps[:2], 1):
        save("gita", f"kick-hit-{j}", kick(piece))
    for j, (_, piece) in enumerate(thumps[2:4], 1):
        save("gita", f"clap-hit-{j}", clap(piece))
    save("gita", "tick-hit-1", tick(thumps[-1][1]))

    # The motor clips with the steadiest whine give the bass and the bed.
    motors = []
    for path in gita_clips:
        clean = gate(load(path))
        f0, amps = recipe(clean, (70.0, 500.0))
        purity = amps[0] / (amps.sum() + 1e-9)
        motors.append((purity, f0, amps, clean))
    motors.sort(key=lambda m: -m[0])
    _, f0, amps, clean = motors[0]
    save("gita", "bass-tone-110Hz-1", bass(amps, 110.0))
    save("gita", "motor-texture-1", bed(clean, high=1500))

    for line in written:
        print(line)
    print(f"Wrote {len(written)} sounds into sounds/drones and sounds/gita.")


if __name__ == "__main__":
    main()
