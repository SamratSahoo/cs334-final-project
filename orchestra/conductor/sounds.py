"""The robots' sound bank.

Drop recordings into ``sounds/drones/`` and ``sounds/gita/`` (or cut them
from videos with ``scripts/import_clips.py``). Each file is
analysed once so the sequencer knows how to use it:

    hit      short and percussive, played as rhythm
    tone     has a stable pitch, retuned to play melody and bass
    texture  long, held underneath as a bed of sound

A section with no recordings of its own falls back to the synthesised
placeholders in ``sounds/_placeholder/`` so the piece can still be rehearsed.
"""

from __future__ import annotations

import json
import logging
import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

log = logging.getLogger(__name__)

SECTIONS = ("drones", "gita")
ROLES = ("hit", "tone", "texture")
# Instruments scripts/import_clips.py makes, read from the file name. A bank
# without them still plays, from roles alone.
INSTRUMENTS = ("pluck", "lead", "pad", "bell", "openhat", "hat", "air", "kick", "clap", "tick", "bass", "motor")
AUDIO_SUFFIXES = {".wav", ".flac", ".ogg", ".mp3", ".aif", ".aiff"}
MANIFEST = "manifest.json"

SQRT2 = math.sqrt(2.0)
HIT_MAX_SECONDS = 0.45
TEXTURE_MIN_SECONDS = 2.5
TARGET_RMS = 0.12


@dataclass(slots=True)
class Sample:
    id: str  # Path relative to the sounds folder; also its URL.
    section: str
    name: str
    duration: float
    role: str
    root_hz: float | None  # Natural pitch, or None if it has no clear pitch.
    gain: float  # Loudness normalisation.
    placeholder: bool = False
    instrument: str | None = None


def estimate_pitch(mono: np.ndarray, rate: int) -> float | None:
    """Autocorrelation pitch estimate. None means noise-like, so do not retune.

    Robot sounds are often unpitched, and retuning those just sounds wrong, so
    this only claims a pitch when the signal is strongly periodic.
    """
    size = min(len(mono), rate)
    if size < 2048:
        return None
    start = (len(mono) - size) // 2
    window = mono[start : start + size] * np.hanning(size)
    window -= window.mean()
    energy = float(window @ window)
    if energy < 1e-8:
        return None

    spectrum = np.fft.rfft(window, 2 * size)
    correlation = np.fft.irfft(spectrum * np.conj(spectrum))[:size]
    correlation /= correlation[0]

    # Correlation starts at 1 and slides down from lag zero, so the search has
    # to begin after that first fall. Otherwise the slope itself reads as a peak.
    high_lag = min(int(rate / 50), size - 2)
    negative = np.flatnonzero(correlation[:high_lag] < 0.0)
    if negative.size == 0:
        return None
    low_lag = max(int(rate / 1600), int(negative[0]))
    region = correlation[low_lag:high_lag]
    if region.size < 3:
        return None
    lag = int(np.argmax(region)) + low_lag
    if correlation[lag] < 0.6 or lag in (low_lag, high_lag - 1):
        return None
    # Interpolate between lag bins so the tuning is accurate at high pitches.
    before, peak, after = correlation[lag - 1 : lag + 2]
    curvature = before - 2 * peak + after
    offset = 0.5 * (before - after) / curvature if curvature < 0 else 0.0
    return rate / (lag + offset)


def classify(duration: float, root_hz: float | None) -> str:
    if duration >= TEXTURE_MIN_SECONDS:
        return "texture"
    if duration <= HIT_MAX_SECONDS or root_hz is None:
        return "hit"
    return "tone"


def _named_instrument(stem: str) -> str | None:
    for name in INSTRUMENTS:
        if re.search(rf"(^|[-_ ]){name}([-_ ]|$)", stem, re.IGNORECASE):
            return name
    return None


def _named_role(stem: str) -> str | None:
    """A role written in the name, such as "-hit-", is what the cutter meant."""
    for role in ROLES:
        if re.search(rf"(^|[-_ ]){role}([-_ ]|$)", stem, re.IGNORECASE):
            return role
    return None


def analyse(path: Path, sample_id: str, section: str, placeholder: bool) -> Sample | None:
    try:
        data, rate = sf.read(path, dtype="float32", always_2d=True)
    except Exception as exc:  # soundfile raises several unrelated types.
        log.warning("Skipping unreadable sound %s: %s", path, exc)
        return None
    if len(data) == 0:
        return None
    mono = data.mean(axis=1)
    duration = len(mono) / rate
    # A pitch in the name (scripts/import_clips.py writes "-tone-727Hz-")
    # was measured from the spectrum, which hears a pitch through noise that
    # autocorrelation cannot, so it wins.
    named = re.search(r"(\d+(?:\.\d+)?)\s*hz", path.stem, re.IGNORECASE)
    root_hz = float(named.group(1)) if named else estimate_pitch(mono, rate)
    # Measure loudness over the loud part, so a short hit in a long silent file
    # is not boosted until it clips.
    frame = max(1, rate // 50)
    envelope = np.sqrt(
        np.convolve(mono**2, np.ones(frame) / frame, mode="same").clip(min=0.0)
    )
    active = envelope[envelope > 0.2 * envelope.max()] if envelope.max() > 0 else envelope
    rms = float(np.sqrt(np.mean(active**2))) if active.size else 0.0
    gain = min(4.0, TARGET_RMS / rms) if rms > 1e-6 else 1.0
    return Sample(
        id=sample_id,
        section=section,
        name=path.stem,
        duration=round(duration, 3),
        role=_named_role(path.stem) or classify(duration, root_hz),
        root_hz=round(root_hz, 2) if root_hz else None,
        gain=round(gain, 3),
        placeholder=placeholder,
        instrument=_named_instrument(path.stem),
    )


class SoundBank:
    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.samples: list[Sample] = []
        self._overrides: dict[str, str] = {}
        self._cache: dict[str, tuple[float, Sample]] = {}
        self._load_overrides()
        self.rescan()

    def _load_overrides(self) -> None:
        path = self.folder / MANIFEST
        if path.exists():
            self._overrides = json.loads(path.read_text()).get("roles", {})

    def _save_overrides(self) -> None:
        path = self.folder / MANIFEST
        path.write_text(json.dumps({"roles": self._overrides}, indent=2) + "\n")

    def _section_files(self, section: str) -> tuple[list[Path], bool]:
        own = self.folder / section
        files = [p for p in sorted(own.glob("*")) if p.suffix.lower() in AUDIO_SUFFIXES]
        if files:
            return files, False
        fallback = self.folder / "_placeholder" / section
        files = [p for p in sorted(fallback.glob("*")) if p.suffix.lower() in AUDIO_SUFFIXES]
        return files, True

    def rescan(self) -> None:
        samples = []
        for section in SECTIONS:
            files, placeholder = self._section_files(section)
            for path in files:
                sample_id = path.relative_to(self.folder).as_posix()
                stamp = path.stat().st_mtime
                cached = self._cache.get(sample_id)
                sample = cached[1] if cached and cached[0] == stamp else None
                if sample is None:
                    sample = analyse(path, sample_id, section, placeholder)
                    if sample is None:
                        continue
                    self._cache[sample_id] = (stamp, sample)
                if sample_id in self._overrides:
                    sample.role = self._overrides[sample_id]
                samples.append(sample)
        self.samples = samples

    def set_role(self, sample_id: str, role: str) -> None:
        if role not in ROLES:
            raise ValueError(f"unknown role {role!r}")
        self._overrides[sample_id] = role
        self._save_overrides()
        self.rescan()

    def by_role(self, section: str, role: str) -> list[Sample]:
        return [s for s in self.samples if s.section == section and s.role == role]

    def by_instrument(self, section: str, instrument: str) -> list[Sample]:
        return [s for s in self.samples if s.section == section and s.instrument == instrument]

    def manifest(self) -> list[dict]:
        return [asdict(sample) for sample in self.samples]


def tuning_rate(sample: Sample, midi_note: float, reach: float = 0.5) -> float:
    """Playback rate that makes this sample sound the given note.

    Far-off transpositions turn a recording into a chipmunk or a rumble, so the
    note is played in whichever octave keeps it within `reach` octaves of the
    recording's own pitch: half an octave either way, normally. Parts that
    mean a different octave (a run that climbs, a line doubled an octave up)
    ask for more, or they would fold back onto the octave they started from.
    """
    if sample.root_hz is None:
        return 1.0
    target_hz = 440.0 * 2.0 ** ((midi_note - 69.0) / 12.0)
    rate = target_hz / sample.root_hz
    limit = 2.0 ** reach
    while rate > limit:
        rate /= 2.0
    while rate < 1.0 / limit:
        rate *= 2.0
    return rate


def midi_from_hz(hz: float) -> float:
    return 69.0 + 12.0 * math.log2(hz / 440.0)
