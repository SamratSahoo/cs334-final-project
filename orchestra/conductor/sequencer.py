"""The composer: turns musical state into timed notes for each robot's section.

The clock runs in sixteenth notes and phase-locks to the conductor. Every ictus
nudges the grid toward the hand, so the ensemble follows the wand the way
players follow a baton instead of drifting away from it.

Notes are generated slightly ahead of time, stamped with when they should sound.
The browser's audio clock can then play them sample-accurately, and both robots
can react to the same notes.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Iterable

from .gesture import Beat
from .score import Music, section_levels
from .sounds import Sample, SoundBank, tuning_rate

LOOKAHEAD = 0.14  # Seconds of notes prepared in advance.
STEPS_PER_BEAT = 4
# Fraction of the timing error corrected on each beat. Below 1 so one sloppy
# beat cannot jolt the whole ensemble.
PHASE_LOCK = 0.55

# Semitones above the root. Minor pentatonic: any two notes sit well together,
# which keeps a wand-driven melody from ever landing on a clash.
SCALES = {
    "minor pentatonic": (0, 3, 5, 7, 10),
    "major pentatonic": (0, 2, 4, 7, 9),
    "dorian": (0, 2, 3, 5, 7, 9, 10),
}
ROOTS = {"C": 48, "D": 50, "E": 52, "F": 53, "G": 55, "A": 57, "B": 59}
# Bass movement, as scale degrees, one per bar.
PROGRESSION = (0, 3, 1, 2)


def euclid(pulses: int, steps: int, rotate: int = 0) -> list[bool]:
    """Spread pulses as evenly as possible across steps.

    Evenly spaced rhythms of this kind underlie many traditional patterns, and
    they stay musical at any density, so a single number can drive busyness.
    """
    pulses = max(0, min(pulses, steps))
    pattern = [(i * pulses) % steps < pulses for i in range(steps)]
    if pulses == 0:
        return pattern
    rotate %= steps
    return pattern[rotate:] + pattern[:rotate]


@dataclass(slots=True)
class Note:
    sample: str
    section: str
    voice: str
    at: float  # Monotonic time to sound the note.
    gain: float
    rate: float
    pan: float
    length: float  # Seconds; 0 lets the sample ring out.

    def to_wire(self) -> dict:
        return {
            "s": self.sample,
            "sec": self.section,
            "v": self.voice,
            "at": round(self.at, 4),
            "g": round(self.gain, 3),
            "r": round(self.rate, 4),
            "p": round(self.pan, 2),
            "l": round(self.length, 3),
        }


class Sequencer:
    def __init__(self, bank: SoundBank, meter: int = 4, seed: int | None = None) -> None:
        self.bank = bank
        self.meter = meter
        self.scale = "minor pentatonic"
        self.root = "A"
        self.master = 1.0
        self.rng = random.Random(seed)
        self.step = 0
        self.next_time: float | None = None
        self._textures: dict[str, float] = {}

    @property
    def steps_per_bar(self) -> int:
        return self.meter * STEPS_PER_BEAT

    def reset(self) -> None:
        self.step = 0
        self.next_time = None
        self._textures.clear()

    def on_beat(self, beat: Beat, music: Music) -> None:
        """Pull the grid toward the conductor's ictus."""
        if self.next_time is None:
            return
        step_length = 60.0 / music.bpm / STEPS_PER_BEAT
        # Where on the grid the ictus fell, relative to the next step.
        steps_to_beat = (self.step % STEPS_PER_BEAT) or STEPS_PER_BEAT
        nearest_grid = self.next_time - steps_to_beat * step_length
        if beat.t - nearest_grid > 2 * step_length:
            nearest_grid += STEPS_PER_BEAT * step_length
        self.next_time += PHASE_LOCK * (beat.t - nearest_grid)

        # A clearly marked downbeat also re-aligns the bar, as players would.
        if beat.number == 1:
            bar_step = self.step % self.steps_per_bar
            if STEPS_PER_BEAT * 2 <= bar_step <= self.steps_per_bar - STEPS_PER_BEAT:
                self.step += self.steps_per_bar - bar_step

    def advance(self, now: float, music: Music) -> list[Note]:
        if not music.playing:
            self.reset()
            return []
        if self.next_time is None:
            self.next_time = now + 0.02
            self.step = 0

        notes: list[Note] = []
        step_length = 60.0 / music.bpm / STEPS_PER_BEAT
        # A long stall (a stopped debugger, a hiccup) must not fire a burst of
        # stale notes all at once.
        if self.next_time < now - 0.25:
            self.next_time = now
        while self.next_time < now + LOOKAHEAD:
            notes.extend(self._play_step(self.next_time, music, step_length))
            self.next_time += step_length
            self.step += 1
        return notes

    def _note_number(self, degree: int, octave: int) -> int:
        scale = SCALES[self.scale]
        octave += degree // len(scale)
        return ROOTS[self.root] + scale[degree % len(scale)] + 12 * octave

    def _pick(self, pool: Iterable[Sample]) -> Sample | None:
        choices = list(pool)
        return self.rng.choice(choices) if choices else None

    def _play_step(self, at: float, music: Music, step_length: float) -> list[Note]:
        reachy_level, gita_level = section_levels(music.balance)
        bar_step = self.step % self.steps_per_bar
        bar = self.step // self.steps_per_bar
        chord = PROGRESSION[bar % len(PROGRESSION)]
        on_beat = bar_step % STEPS_PER_BEAT == 0
        downbeat = bar_step == 0
        notes: list[Note] = []

        def add(sample: Sample | None, voice: str, gain: float, rate: float, pan: float, length: float) -> None:
            if sample is None:
                return
            level = reachy_level if sample.section == "reachy" else gita_level
            final_gain = sample.gain * gain * level * music.dynamics * self.master
            if final_gain > 0.002:
                notes.append(Note(sample.id, sample.section, voice, at, final_gain, rate, pan, length))

        # Length of tones: short and detached when staccato, overlapping when legato.
        tone_length = step_length * (1.0 + 7.0 * music.articulation)
        steps = self.steps_per_bar

        # Reachy leads: quick rhythm above and the melody, on the left.
        reachy_pulses = round(3 + 8 * music.density)
        if euclid(reachy_pulses, steps, rotate=2)[bar_step]:
            add(self._pick(self.bank.by_role("reachy", "hit")), "rhythm",
                1.0 if on_beat else 0.7, 1.0, -0.45, 0.0)

        melody_pulses = round(2 + 5 * music.density)
        if euclid(melody_pulses, steps, rotate=1)[bar_step]:
            sample = self._pick(self.bank.by_role("reachy", "tone"))
            if sample:
                degree = chord + self.rng.choice((0, 2, 4)) + round(music.register * 4)
                midi = self._note_number(degree, 2)
                add(sample, "melody", 0.8, tuning_rate(sample, midi), -0.35, tone_length)

        # Gita anchors: heavy pulse and bass, on the right.
        gita_pulses = round(2 + 4 * music.density)
        if downbeat or euclid(gita_pulses, steps)[bar_step]:
            add(self._pick(self.bank.by_role("gita", "hit")), "pulse",
                1.1 if downbeat else 0.8, 1.0, 0.45, 0.0)

        if on_beat and (bar_step % (STEPS_PER_BEAT * 2) == 0 or music.density > 0.55):
            sample = self._pick(self.bank.by_role("gita", "tone"))
            if sample:
                midi = self._note_number(chord + round(music.register * 2), 0)
                add(sample, "bass", 0.9, tuning_rate(sample, midi), 0.35, tone_length * 1.5)

        # Textures: each section's long sound is reinstated at the top of a bar
        # when flowing gestures call for sustain.
        if downbeat and music.articulation > 0.45:
            for section, pan in (("reachy", -0.6), ("gita", 0.6)):
                if at < self._textures.get(section, 0.0):
                    continue
                sample = self._pick(self.bank.by_role(section, "texture"))
                if sample:
                    add(sample, "texture", 0.45, 1.0, pan, 0.0)
                    self._textures[section] = at + sample.duration * 0.8

        return notes
