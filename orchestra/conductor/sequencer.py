"""The composer: one continuous piece, which the conductor shapes as it plays.

It is always playing. With the wand still, a base layer carries on: pads on
the chords, the bass, a soft bell arpeggio, the drones' air. Conducting builds
the arrangement up a layer at a time (kick, melody, clap and hats, a driving
bass, four on the floor) and stopping lets it settle back, a layer per bar,
so the music never lurches from one thing to another.

What holds it together:

    one form      32 bars, A A B A, over a fixed chord progression
    one theme     composed when the piece begins; every phrase states it,
                  answers it or varies it, transposed onto the bar's chord
    one band      each instrument's sample is chosen once, for the whole piece
    bar lines     the layers, the register and the B section change only on them

The clock runs in sixteenth notes and phase-locks to the conductor. Every ictus
nudges the grid toward the hand, and the tempo eases toward the conductor's,
then drifts back home when they stop.

Notes are generated slightly ahead of time, stamped with when they should sound.
The browser's audio clock can then play them sample-accurately, and both robots
can react to the same notes.
"""

from __future__ import annotations

import math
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
    "minor": (0, 2, 3, 5, 7, 8, 10),
    "major": (0, 2, 4, 5, 7, 9, 11),
    "minor pentatonic": (0, 3, 5, 7, 10),
    "major pentatonic": (0, 2, 4, 7, 9),
    "dorian": (0, 2, 3, 5, 7, 9, 10),
}
ROOTS = {"C": 48, "D": 50, "E": 52, "F": 53, "G": 55, "A": 57, "B": 59}
# Bass movement, as scale degrees, one per bar, for scales without proper triads.
PROGRESSION = (0, 3, 1, 2, 0, 3, 4, 2)
# In a seven-note scale the chords are proper triads: in A minor the A section is
# Am - F - C - G - Am - F - Dm - Em, and the B section Dm - F - Am - Em - Dm - F - G - G,
# which leans back into the A section's Am.
PROGRESSION_7 = (0, 5, 2, 6, 0, 5, 3, 4)
PROGRESSION_7_B = (3, 5, 0, 4, 3, 5, 6, 6)
# The chords always come from a full seven-note scale, so they are real triads;
# a five-note melody scale sits on top of its parent. A minor pentatonic over
# Am - F - C - G never fights the harmony.
HARMONY = {"minor pentatonic": "minor", "major pentatonic": "major"}
MAJOR_PROGRESSION = (0, 4, 5, 3, 0, 4, 3, 4)  # I - V - vi - IV - I - V - IV - V.
MAJOR_PROGRESSION_B = (5, 3, 0, 4, 5, 3, 1, 4)  # vi - IV - I - V - vi - IV - ii - V.

# Each instrument's place in the room: how much reverb, and where it sits.
WET = {"pad": 0.55, "lead": 0.4, "pluck": 0.35, "arp": 0.3, "hat": 0.12, "openhat": 0.2,
       "clap": 0.25, "kick": 0.04, "tick": 0.15, "bass": 0.03, "air": 0.5, "motor": 0.3}
PAN = {"pad": -0.25, "lead": -0.2, "pluck": -0.3, "arp": -0.45, "hat": -0.5, "openhat": -0.5,
       "air": -0.6, "kick": 0.05, "clap": 0.2, "tick": 0.4, "bass": 0.1, "motor": 0.6}
PHRASE_BARS = 2  # The theme is two bars long.
SECTION_BARS = 8  # Theme, answer, theme, cadence.
FORM = "AABA"  # Sections, round and round.
SLOW_BPM = 70.0  # Tempo drive runs from here (sparse)...
FAST_BPM = 140.0  # ...to here (driving).
HOME_BPM = 84.0  # The tempo the piece settles at while nobody conducts.
TEMPO_FOLLOW = 1.2  # Seconds to catch up with the conductor's tempo.
TEMPO_RETURN = 8.0  # Seconds to drift back home after they stop.
LEVELS = 4  # Layers above the base: 0 is the base alone, 4 everything.
# The most layers each tempo allows: (below this bpm, at most this layer).
TEMPO_CAPS = ((82.0, 1), (95.0, 2), (118.0, 3), (float("inf"), 4))
# Overall loudness while nobody conducts, and the most conducting adds.
IDLE_LOUDNESS = 0.55
# Rhythmic cells, one beat each, as the sixteenths that sound. The theme is
# built from these, so its rhythm is simple enough to recognise when it returns.
CELLS = ((0,), (0, 2), (0, 3), (0, 2, 3), (0, 1, 2), (2,), (0, 1, 2, 3))
# Octaves of retuning allowed where a part means a different octave (a run,
# a ripple, a line doubled up); everything else keeps to half an octave.
OCTAVE_REACH = 1.5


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
    attack: float = 0.0  # Seconds to fade in over, for pads that swell.
    wet: float = 0.0  # How much goes to the reverb, 0..1.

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
            "a": round(self.attack, 3),
            "w": round(self.wet, 2),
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
        self.tempo = HOME_BPM
        self.level = 0  # Layers playing above the base, 0..LEVELS.
        self._level_target = 0
        self._loud = IDLE_LOUDNESS
        self._balance = 0.0
        self._octave = 0  # The melody's octave, from the wand's height, per phrase.
        self._last_time: float | None = None
        self._bar = -1
        self._rose = False  # The level went up at this bar: mark it with a crash.
        self._textures: dict[str, float] = {}
        self._voices: dict[str, Sample | None] = {}
        self.fancy = False  # Set while the conductor draws circles: the music dresses up.
        self._was_fancy = False
        self._run: list[int] = []  # A rising run under way, as degrees still to play.
        self._crash = False  # Mark the end of a fancy passage on the next downbeat.
        self._last_degree = 0  # The melody's last note, for its grace notes.
        self._theme: dict[int, int] = {}  # Step in the two-bar theme -> degree above the chord root.
        self._answer: dict[int, int] = {}
        self.new_piece()

    @property
    def steps_per_bar(self) -> int:
        return self.meter * STEPS_PER_BEAT

    @property
    def section(self) -> str:
        return FORM[(max(self.step, 0) // (self.steps_per_bar * SECTION_BARS)) % len(FORM)]

    def reset(self) -> None:
        """A stop: silence, and the piece starts again from its top."""
        self.step = 0
        self.next_time = None
        self.level = self._level_target = 0
        self._bar = -1
        self._textures.clear()

    def new_piece(self) -> None:
        """Compose the theme and choose the band. Both last the whole piece."""
        self._voices = {}
        steps = self.steps_per_bar
        rng = self.rng
        # The theme's rhythm: a beat-long cell per beat; its second bar ends
        # held, so the phrase breathes.
        onsets: list[int] = []
        for beat in range(2 * self.meter):
            if beat == 2 * self.meter - 1:
                continue  # A rest before the answer.
            if beat == 2 * self.meter - 2:
                cell = (0,)  # The held note.
            elif beat == 0:
                cell = rng.choice([c for c in CELLS if c[0] == 0])
            else:
                cell = rng.choice(CELLS)
            onsets += [beat * STEPS_PER_BEAT + k for k in cell]
        # Its contour: mostly steps, a leap now and then, from the chord's third or fifth.
        degree = rng.choice((2, 4))
        theme = {}
        for i, at in enumerate(onsets):
            if i:
                degree += rng.choice((-1, -1, 1, 1, 1, -2, 2, 0, 3, -3))
                degree = max(-2, min(6, degree))
            theme[at] = degree
        self._theme = theme
        # The answer: the same first bar a step lower, then a fall home to the root.
        answer = {at: d - 1 for at, d in theme.items() if at < steps}
        tail = [at for at in onsets if at >= steps]
        start = answer[max(answer)] if answer else 2
        for k, at in enumerate(tail):
            remaining = len(tail) - 1 - k
            answer[at] = 0 if remaining == 0 else round(start * remaining / len(tail))
        self._answer = answer

    def on_beat(self, beat: Beat, music: Music) -> None:
        """Pull the grid toward the conductor's ictus."""
        if self.next_time is None:
            return
        step_length = 60.0 / self.tempo / STEPS_PER_BEAT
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
        if self.next_time is None:
            self.next_time = now + 0.02
            self.step = 0
            self._bar = -1
            if music.playing:
                self.tempo = music.bpm  # Coming in under a conductor: their tempo.
        dt = 0.0 if self._last_time is None else max(0.0, min(0.5, now - self._last_time))
        self._last_time = now
        self._follow(music, dt)

        notes: list[Note] = []
        # A long stall (a stopped debugger, a hiccup) must not fire a burst of
        # stale notes all at once.
        if self.next_time < now - 0.25:
            self.next_time = now
        while self.next_time < now + LOOKAHEAD:
            step_length = 60.0 / self.tempo / STEPS_PER_BEAT
            notes.extend(self._play_step(self.next_time, music, step_length))
            self.next_time += step_length
            self.step += 1
        return notes

    def _follow(self, music: Music, dt: float) -> None:
        """Tempo, loudness and balance ease toward the conductor, or back home."""
        def ease(current: float, target: float, tau: float) -> float:
            return current + (target - current) * (1.0 - math.exp(-dt / tau)) if dt > 0 else current

        if music.playing:
            self.tempo = ease(self.tempo, max(SLOW_BPM - 10, min(FAST_BPM + 10, music.bpm)), TEMPO_FOLLOW)
            loud = IDLE_LOUDNESS + (1.0 - IDLE_LOUDNESS) * music.dynamics
        else:
            self.tempo = ease(self.tempo, HOME_BPM, TEMPO_RETURN)
            loud = IDLE_LOUDNESS
        self._loud = ease(self._loud, loud, 0.25 if loud > self._loud else 1.5)
        self._balance = ease(self._balance, music.balance if music.playing else 0.0, 0.3 if music.playing else 4.0)
        drive = max(0.0, min(1.0, (self.tempo - SLOW_BPM) / (FAST_BPM - SLOW_BPM)))
        if music.playing:
            energy = 0.3 * music.dynamics + 0.3 * music.density + 0.4 * drive
            # Conducting at all brings in the first layer; the rest are earned,
            # and slow conducting keeps it spacious however big the gestures.
            target = 1 + min(LEVELS - 1, int(energy * LEVELS))
            target = min(target, next(level for edge, level in TEMPO_CAPS if self.tempo < edge))
        else:
            target = 0
        self._level_target = target

    def _note_number(self, degree: int, octave: int) -> int:
        scale = SCALES[self.scale]
        octave += degree // len(scale)
        return ROOTS[self.root] + scale[degree % len(scale)] + 12 * octave

    def _pick(self, pool: Iterable[Sample]) -> Sample | None:
        choices = list(pool)
        return self.rng.choice(choices) if choices else None

    def _instrument(self, key: str, section: str, instrument: str, role: str) -> Sample | None:
        """The piece's sound for an instrument, or one of the role's if the bank
        has none made for it (hand-dropped recordings, the placeholders).
        Chosen once, so the band does not change under the music."""
        if key not in self._voices or (self._voices[key] is not None and self._voices[key] not in self.bank.samples):
            pool = self.bank.by_instrument(section, instrument)
            self._voices[key] = self._pick(pool) if pool else self._pick(self.bank.by_role(section, role))
        return self._voices[key]

    @property
    def harmony(self) -> str:
        return HARMONY.get(self.scale, self.scale)

    def _harmony_note(self, degree: int, octave: int) -> int:
        scale = SCALES[self.harmony]
        octave += degree // len(scale)
        return ROOTS[self.root] + scale[degree % len(scale)] + 12 * octave

    def _chord(self, bar: int) -> tuple[int, list[int]]:
        """(root degree, chord-tone degrees) for a bar, in the harmony's scale."""
        b_section = FORM[(bar // SECTION_BARS) % len(FORM)] == "B"
        if len(SCALES[self.harmony]) != 7:
            progression = PROGRESSION
        elif self.harmony == "major":
            progression = MAJOR_PROGRESSION_B if b_section else MAJOR_PROGRESSION
        else:
            progression = PROGRESSION_7_B if b_section else PROGRESSION_7
        root = progression[bar % len(progression)]
        return root, [root, root + 2, root + 4]

    def _melody_note(self, midi: int, chord: list[int], strong: bool, home: bool) -> int:
        """Fit a melody note to the bar's chord.

        On the beat it lands on a chord tone; between beats any scale note will
        do, except one a semitone from a chord tone, the harshest clash. The
        phrase's last note goes home to the chord's root. Only notes in the
        melody's own scale are ever chosen.
        """
        pcs = [self._harmony_note(d, 0) % 12 for d in chord]
        allowed = {(ROOTS[self.root] + step) % 12 for step in SCALES[self.scale]}
        targets = [pcs[0]] if home else pcs
        clash = any((midi - c) % 12 in (1, 11) for c in pcs)
        if not (strong or home or clash):
            return midi
        for shift in (0, -1, 1, -2, 2, -3, 3, -4, 4, -5, 5, 6):
            candidate = midi + shift
            if candidate % 12 in targets and candidate % 12 in allowed:
                return candidate
        return midi

    def _on_bar(self, music: Music) -> None:
        """What may change only on a bar line: the layers and the register."""
        self._rose = False
        if self.fancy and self._level_target < 3:
            self._level_target = 3  # Circles fill the band out, at the least.
        if self._level_target > self.level:
            self.level += 1
            self._rose = self.level >= 2
        elif self._level_target < self.level:
            self.level -= 1
        bar = self.step // self.steps_per_bar
        if bar % PHRASE_BARS == 0:
            # The wand's height lifts or drops the melody an octave, held for a phrase.
            if music.playing and music.register > 0.5:
                self._octave = 1
            elif music.playing and music.register < -0.5:
                self._octave = -1
            elif abs(music.register) < 0.3 or not music.playing:
                self._octave = 0

    def _melody_degree(self, bar: int, bar_step: int) -> tuple[int, bool] | None:
        """The melody at this step, as a degree above the chord root, and
        whether it closes the phrase; None for no note.

        Each section runs theme, answer, theme, answer. The B section turns the
        theme upside down, higher up, so it is new yet clearly the same tune.
        """
        steps = self.steps_per_bar
        in_section = bar % SECTION_BARS
        phrase = (in_section // PHRASE_BARS) % 2  # 0 theme, 1 answer.
        at = (in_section % PHRASE_BARS) * steps + bar_step
        line = self._answer if phrase else self._theme
        if at not in line:
            return None
        degree = line[at]
        if FORM[(bar // SECTION_BARS) % len(FORM)] == "B":
            degree = 4 - degree if not phrase else degree + 2
        closes = phrase == 1 and at == max(line)
        return degree, closes

    def _play_step(self, at: float, music: Music, step_length: float) -> list[Note]:
        """One sixteenth of the arrangement. Layers, from the base up:

            0  pads on the chords, the bass on the root, a soft bell arpeggio, the air bed
            1  a kick on the strong beats, and the theme's main notes
            2  clap on the backbeat, off-beat hats, the whole theme, a walking bass
            3  busier kick and hats, eighth-note bass, an open hat to end the bar
            4  four on the floor, sixteenth hats, the theme doubled an octave up

        Within a layer the wand still shapes it: loudness from the stroke, the
        drones/Gita balance from left and right, note length from smoothness,
        and the melody's octave from height.
        """
        steps = self.steps_per_bar
        bar_step = self.step % steps
        bar = self.step // steps
        if bar != self._bar:
            self._bar = bar
            self._on_bar(music)
        if self.fancy and not self._was_fancy:
            # Into the circles: a rising run, an octave and a bit, a sixteenth a note.
            self._run = list(range(0, len(SCALES[self.harmony]) + 2))
        elif self._was_fancy and not self.fancy:
            self._crash = True
        self._was_fancy = self.fancy
        level = self.level
        drones_level, gita_level = section_levels(self._balance)
        root, chord = self._chord(bar)
        beat = bar_step // STEPS_PER_BEAT
        on_beat = bar_step % STEPS_PER_BEAT == 0
        eighth = bar_step % 2 == 0
        downbeat = bar_step == 0
        strong = on_beat and (beat == 0 or (self.meter % 2 == 0 and beat == self.meter // 2))
        backbeat = on_beat and (beat % 2 == 1 if self.meter % 2 == 0 else beat == self.meter - 1)
        bar_length = step_length * steps
        tone_length = step_length * (1.0 + 7.0 * music.articulation)
        notes: list[Note] = []

        def add(sample: Sample | None, voice: str, kind: str, gain: float, rate: float = 1.0,
                length: float = 0.0, attack: float = 0.0, pan: float | None = None) -> None:
            if sample is None:
                return
            section_level = drones_level if sample.section == "drones" else gita_level
            final_gain = sample.gain * gain * section_level * self._loud * self.master
            if final_gain > 0.002:
                notes.append(Note(sample.id, sample.section, voice, at, final_gain, rate,
                                  PAN.get(kind, 0.0) if pan is None else pan, length, attack, WET.get(kind, 0.1)))

        def pitched(sample: Sample | None, degree: int, octave: int, reach: float = 0.5) -> float:
            return tuning_rate(sample, self._harmony_note(degree, octave), reach) if sample else 1.0

        # Pads: the chord, every bar, at every level. Swelling slowly when the
        # music is calm, more quickly as it builds.
        if downbeat:
            pad = self._instrument("pad", "drones", "pad", "tone")
            if pad is not None:
                swell = (1.6, 1.4, 0.8, 0.5, 0.35)[level]
                loud = (0.4, 0.38, 0.3, 0.26, 0.22)[level]
                for k, degree in enumerate(chord):
                    add(pad, "texture", "pad", loud * (1.0 if k == 0 else 0.8), pitched(pad, degree, 1),
                        bar_length * 1.15, swell, pan=-0.45 + 0.45 * k)

        # Bass, from Gita: the root, then more of a line as it builds.
        bass = self._instrument("bass", "gita", "bass", "tone")
        if bass is not None:
            octave = -1 if bass.instrument == "bass" else 0
            fifth = root + 4
            if level <= 1:
                pattern = {0: (root, bar_length * (0.95 if level == 0 else 0.5))}
                if level == 1 and self.meter % 2 == 0:
                    pattern[steps // 2] = (root, bar_length * 0.45)
            elif level == 2:
                pattern = {0: (root, step_length * 5), 6: (root, step_length * 2),
                           8: (fifth, step_length * 3), 14: (root, step_length * 2)}
            else:
                pattern = {s: (root, step_length * 1.6) for s in range(0, steps, 2)}
                pattern[steps - 2] = (fifth, step_length * 1.6)
            if bar_step in pattern:
                degree, length = pattern[bar_step]
                accent = 1.0 if strong else 0.72
                add(bass, "bass", "bass", 0.75 * accent, pitched(bass, degree, octave), length)

        # Drums, from Gita.
        kick = self._instrument("kick", "gita", "kick", "hit")
        if level >= 1 and kick is not None:
            kicks = {1: {0}, 2: {0, 8, 10} if steps == 16 else {0}, 3: {0, 8, 10} | ({6} if steps == 16 else set()),
                     4: set(range(0, steps, STEPS_PER_BEAT))}[level]
            if level == 1 and self.meter % 2 == 0:
                kicks = {0, steps // 2}
            if bar_step in kicks:
                add(kick, "pulse", "kick", 1.0 if downbeat else 0.82)
        if level >= 2 and backbeat:
            add(self._instrument("clap", "gita", "clap", "hit"), "pulse", "clap", 0.7)
        elif level == 1 and backbeat and beat == self.meter - 1:
            add(self._instrument("tick", "gita", "tick", "hit"), "pulse", "tick", 0.45)

        # Hats, from the drones' rotor clicks: two, alternating, the same all piece.
        if level >= 2:
            if level == 2:
                play, gain = (not on_beat and eighth), 0.4
            elif level == 3:
                play, gain = eighth or bar_step % 4 == 3, 0.4 if not on_beat else 0.22
            else:
                play, gain = True, 0.42 if bar_step % 4 == 2 else 0.2
            if play:
                if level >= 3 and bar_step == steps - 2 and self.bank.by_instrument("drones", "openhat"):
                    add(self._instrument("openhat", "drones", "openhat", "hit"), "rhythm", "openhat", 0.38)
                else:
                    which = "hat-a" if (bar_step // 2) % 2 == 0 else "hat-b"
                    add(self._instrument(which, "drones", "hat", "hit"), "rhythm", "hat", gain)
        # A crash where a new layer comes in, so the build is heard as a build.
        if self._rose and downbeat:
            add(self._instrument("openhat", "drones", "openhat", "hit"), "rhythm", "openhat", 0.45)

        # Arpeggio: the chord's tones in turn on a bell, above everything. Quarter
        # notes at the base, eighths as it builds, sixteenths at full drive.
        # Only with a made instrument: a plain recording would muddy the melody.
        bell = bool(self.bank.by_instrument("drones", "bell"))
        arp = self._instrument("arp", "drones", "bell" if bell else "pluck", "tone") \
            if bell or self.bank.by_instrument("drones", "pluck") else None
        if arp is not None:
            every = (4, 4, 2, 2, 1)[level]
            if bar_step % every == 0:
                order = (0, 1, 2, 1) if level < 4 else (0, 1, 2, 3, 2, 1)
                k = (bar_step // every) % len(order)
                degree = chord[order[k] % 3] + (len(SCALES[self.harmony]) if order[k] == 3 else 0)
                ring = (bar_length * 0.6, bar_length * 0.45, step_length * 3, step_length * 2.5, step_length * 1.5)[level]
                gain = (0.2, 0.22, 0.26, 0.28, 0.26)[level]
                add(arp, "melody", "arp", gain * (1.0 if on_beat else 0.75), pitched(arp, degree, 2), ring)

        # The melody: the theme, from the first layer up. At layer 1 only its
        # notes on the beat; from 2 all of it; at 4 doubled an octave up.
        if level >= 1:
            found = self._melody_degree(bar, bar_step)
            if found is not None and (level >= 2 or on_beat):
                degree, closes = found
                self._last_degree = degree
                lead = self._instrument("lead", "drones", "lead", "tone")
                if lead is not None:
                    midi = self._note_number(root + degree, 1 + self._octave)
                    midi = self._melody_note(midi, chord, on_beat, closes)
                    stretch = 1.5 if closes else 1.0
                    length = tone_length * stretch * (1.6 if level == 1 else 1.0)
                    kind = "lead" if lead.instrument == "lead" else "pluck"
                    add(lead, "melody", kind, 0.6, tuning_rate(lead, midi), length, 0.03 if kind == "lead" else 0.0)
                    if level >= 4:
                        double = self._instrument("double", "drones", "pluck", "tone")
                        add(double, "melody", "pluck", 0.3, tuning_rate(double, midi + 12, OCTAVE_REACH),
                            tone_length * 0.8)

        # Circles: the music dresses up while they last.
        bell_pool = self.bank.by_instrument("drones", "bell") or self.bank.by_instrument("drones", "pluck")
        sparkle = self._instrument("sparkle", "drones", "bell" if self.bank.by_instrument("drones", "bell") else "pluck",
                                   "tone") if bell_pool else None
        if self._run and sparkle is not None:
            degree = self._run.pop(0)
            add(sparkle, "melody", "arp", 0.3, pitched(sparkle, root + degree, 1, OCTAVE_REACH), step_length * 2.0,
                pan=-0.6 + 1.2 * degree / 9)
        elif self.fancy and sparkle is not None:
            # Sixteenth-note ripples up and down two octaves of the chord,
            # left and right in turn.
            ripple = (0, 1, 2, 3, 4, 5, 4, 3, 2, 1)
            k = ripple[self.step % len(ripple)]
            degree = chord[k % 3] + len(SCALES[self.harmony]) * (k // 3)
            add(sparkle, "melody", "arp", 0.2 if on_beat else 0.15, pitched(sparkle, degree, 1, OCTAVE_REACH),
                step_length * 2.5, pan=0.55 if self.step % 2 else -0.55)
        if self.fancy and downbeat:
            pad = self._instrument("pad", "drones", "pad", "tone")
            for k, degree in enumerate(chord):  # The pads doubled an octave up: a shimmer.
                add(pad, "texture", "pad", 0.14, pitched(pad, degree, 2, OCTAVE_REACH), bar_length, 0.3,
                    pan=0.45 - 0.45 * k)
        if self.fancy and level >= 1 and bar_step % 2 == 1 and self._melody_degree(bar, bar_step) is None:
            # Grace notes between the theme's own: the note above the last one.
            lead = self._instrument("lead", "drones", "lead", "tone")
            if lead is not None:
                midi = self._note_number(root + self._last_degree + 1, 1 + self._octave)
                midi = self._melody_note(midi, chord, False, False)
                add(lead, "melody", "lead", 0.28, tuning_rate(lead, midi), step_length * 0.9)
        if self._crash and downbeat:
            self._crash = False
            add(self._instrument("openhat", "drones", "openhat", "hit"), "rhythm", "openhat", 0.5)

        # Beds: the drones' air and Gita's motor, under the calmer layers.
        if downbeat and level <= 2:
            for section, instrument in (("drones", "air"), ("gita", "motor")):
                if at < self._textures.get(section, 0.0):
                    continue
                sample = self._instrument(f"bed-{section}", section, instrument, "texture")
                if sample:
                    add(sample, "texture", instrument, (0.34, 0.28, 0.2)[level], attack=1.0)
                    self._textures[section] = at + sample.duration * 0.8

        return notes
