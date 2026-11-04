"""The composer: one continuous piece, which the conductor shapes as it plays.

It is always playing, and meant to soothe. With the wand still, a base layer
carries on: pads on the chords, the bass, a soft bell arpeggio, the drones'
air. Conducting brings in more, a layer at a time: a soft kick and the theme,
then the rest of the theme with a gentle backbeat, then hats and a fuller bass,
then the theme doubled above. Each layer fades in and out over a couple of bars
rather than switching, and only ever adds to those below it, so nothing under
the listener changes pattern. Conducting sets where the music is heading; it
glides there.

What holds it together:

    one form      32 bars, A A B A, over a fixed chord progression
    one theme     composed when the piece begins; every phrase states it,
                  answers it or varies it, transposed onto the bar's chord
    one band      each instrument's sample is chosen once, for the whole piece
    bar lines     the layers, the register and the B section change only on them

The clock runs in sixteenth notes and phase-locks to the conductor, gently.
The tempo eases toward the conductor's, kept in a calm range (fast conducting
is heard as half time), then drifts back home when they stop.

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
PHASE_LOCK = 0.3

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
# The soothing turn: I - vi - IV - V (in F, F - Dm - Bb - C), as Musique
# Machinique has it, and for the B section a lift to IV - ii - V - I.
MAJOR_PROGRESSION = (0, 5, 3, 4, 0, 5, 3, 4)
MAJOR_PROGRESSION_B = (3, 1, 4, 0, 3, 1, 4, 4)

# Each instrument's place in the room: how much reverb, and where it sits.
WET = {"pad": 0.6, "lead": 0.5, "pluck": 0.45, "arp": 0.5, "hat": 0.25, "openhat": 0.3,
       "clap": 0.35, "kick": 0.1, "tick": 0.3, "bass": 0.08, "air": 0.55, "motor": 0.35}
# Each instrument softened above this many Hz: warmth, as the Musique
# Machinique score does it (pads 1.5 kHz, bass 420 Hz, the lead 2.6 kHz).
LOWPASS = {"pad": 1500, "bass": 420, "lead": 2600, "pluck": 4000, "arp": 5000, "air": 2200, "motor": 2400}
# The pads' chords sit in this range (MIDI), each voiced as close as it can be
# to the last, keeping shared notes: chords that glide rather than jump.
PAD_RANGE = (53, 72)
# Seconds of fade-in on every note: nothing starts with a click.
ATTACK = {"pad": 1.2, "lead": 0.05, "pluck": 0.008, "arp": 0.01, "hat": 0.002, "openhat": 0.002,
          "clap": 0.002, "kick": 0.0, "tick": 0.002, "bass": 0.02, "air": 1.0, "motor": 1.0}
PAN = {"pad": -0.2, "lead": -0.15, "pluck": -0.25, "arp": -0.35, "hat": -0.35, "openhat": -0.35,
       "air": -0.5, "kick": 0.05, "clap": 0.15, "tick": 0.3, "bass": 0.1, "motor": 0.5}
PHRASE_BARS = 2  # The theme is two bars long.
SECTION_BARS = 8  # Theme, answer, theme, cadence.
FORM = "AABA"  # Sections, round and round.
SLOW_BPM = 70.0  # How hard the conductor is driving runs from here (gentle)...
FAST_BPM = 140.0  # ...to here (driving): more layers, not more speed.
HOME_BPM = 76.0  # The tempo the piece settles at while nobody conducts.
# The music's own tempo stays in this calm range. Conducting faster than its
# top is heard as half time (the conductor's 160 is the music's 80): Kitchen
# sessions read 157-180 bpm, which as tempo was frantic.
CALM_TEMPO = (64.0, 104.0)
TEMPO_FOLLOW = 3.0  # Seconds to ease toward the conductor's tempo.
TEMPO_RETURN = 10.0  # Seconds to drift back home after they stop.
LEVELS = 4  # Layers above the base: 0 is the base alone, 4 everything.
# How the music's energy moves toward where the conductor is taking it:
# seconds to rise, and to fall. Gestures set a direction, not a switch.
ENERGY_RISE, ENERGY_FALL = 3.0, 5.0
LAYER_FADE_BARS = 2.0  # A layer fades fully in or out over this many bars.
# Overall loudness while nobody conducts, and the most conducting adds: a
# narrow range, eased slowly, so a big stroke swells rather than jumps.
IDLE_LOUDNESS = 0.6
FULL_LOUDNESS = 0.9
LOUDNESS_EASE = 2.0
# Rhythmic cells, one beat each, as the sixteenths that sound. The theme is
# built from these, so its rhythm is simple enough to recognise when it returns.
# Mostly quarter notes, some pairs of eighths, and beats left out so a note
# sings on through them: a theme you could hum, not a run of sixteenths.
CELLS = ((0,), (0,), (0,), (0, 2), (0, 2), ())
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
    lowpass: float = 0.0  # Hz to soften the sound above; 0 leaves it as it is.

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
            "f": round(self.lowpass),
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
        self.level = 0  # Layers mostly in, 0..LEVELS (for the page; the music uses the mixes).
        self.energy = 0.0  # Where the music is, 0..1, gliding toward the conductor's.
        self._energy_target = 0.0
        self.mix = [1.0] + [0.0] * LEVELS  # Each layer's volume, fading in and out.
        self._beat_steps = STEPS_PER_BEAT  # Sixteenths per conductor's beat (2 in half time).
        self._loud = IDLE_LOUDNESS
        self._balance = 0.0
        self._octave = 0  # The melody's octave, from the wand's height, per phrase.
        self._last_time: float | None = None
        self._bar = -1
        self._textures: dict[str, float] = {}
        self._voices: dict[str, Sample | None] = {}
        self.fancy = False  # Set while the conductor draws circles: the music dresses up.
        self._was_fancy = False
        self._run: list[int] = []  # A rising run under way, as degrees still to play.
        self._last_degree = 0  # The melody's last note, for its grace notes.
        self._voicing: list[int] = []  # The pads' last chord, as MIDI notes.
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
        self.level = 0
        self.energy = self._energy_target = 0.0
        self.mix = [1.0] + [0.0] * LEVELS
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
                cell = rng.choice([c for c in CELLS if c and c[0] == 0])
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
        # Where on the grid the ictus fell, relative to the next step. In half
        # time the conductor's beats fall every eighth, so snap to those.
        grid = self._beat_steps
        steps_to_beat = (self.step % grid) or grid
        nearest_grid = self.next_time - steps_to_beat * step_length
        if beat.t - nearest_grid > grid / 2 * step_length:
            nearest_grid += grid * step_length
        self.next_time += PHASE_LOCK * (beat.t - nearest_grid)

        # A clearly marked downbeat also re-aligns the bar, as players would
        # (not in half time, where the conductor's bar is half the music's).
        if beat.number == 1 and grid == STEPS_PER_BEAT:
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
        """Tempo, loudness, balance and energy glide toward the conductor, or home."""
        def ease(current: float, target: float, tau: float) -> float:
            return current + (target - current) * (1.0 - math.exp(-dt / tau)) if dt > 0 else current

        low, high = CALM_TEMPO
        if music.playing:
            wanted, self._beat_steps = music.bpm, STEPS_PER_BEAT
            while wanted > high:
                wanted /= 2.0  # Heard as half time.
                self._beat_steps //= 2
            self._beat_steps = max(1, self._beat_steps)
            self.tempo = ease(self.tempo, max(low, wanted), TEMPO_FOLLOW)
            loud = IDLE_LOUDNESS + (FULL_LOUDNESS - IDLE_LOUDNESS) * music.dynamics
        else:
            self.tempo = ease(self.tempo, HOME_BPM, TEMPO_RETURN)
            self._beat_steps = STEPS_PER_BEAT
            loud = IDLE_LOUDNESS
        self._loud = ease(self._loud, loud, LOUDNESS_EASE)
        self._balance = ease(self._balance, music.balance if music.playing else 0.0, 1.5 if music.playing else 4.0)
        # How hard the conductor drives, from their own tempo (not the music's
        # halved one): conducting faster fills the music out.
        drive = max(0.0, min(1.0, ((music.bpm if music.playing else self.tempo) - SLOW_BPM) / (FAST_BPM - SLOW_BPM)))
        if music.playing:
            # Conducting at all brings in the first layer; the rest are earned.
            target = 0.3 + 0.7 * (0.35 * music.dynamics + 0.3 * music.density + 0.35 * drive)
        else:
            target = 0.0
        if self.fancy:
            target = max(target, 0.7)  # Circles fill the band out, at the least.
        self._energy_target = target
        self.energy = ease(self.energy, target, ENERGY_RISE if target > self.energy else ENERGY_FALL)
        # Each layer fades toward in or out, over a couple of bars.
        bar_seconds = 60.0 / self.tempo * self.meter
        step = dt / (LAYER_FADE_BARS * bar_seconds)
        for k in range(1, LEVELS + 1):
            want = 1.0 if self.energy * LEVELS >= k - 0.75 else 0.0
            self.mix[k] = min(1.0, self.mix[k] + step) if want > self.mix[k] else max(0.0, self.mix[k] - step)
        self.level = sum(1 for m in self.mix[1:] if m >= 0.5)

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
        """What may change only on a bar line. The melody keeps its register:
        octave leaps with the wand's height were among the abrupt changes."""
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

    def _voice_chord(self, chord: list[int]) -> list[int]:
        """The chord as MIDI notes in the pads' range, as close as it can be to
        the last chord: shared notes held, the others moving by the smallest
        steps. Chords then glide into each other rather than jumping."""
        low, high = PAD_RANGE
        classes = [self._harmony_note(d, 0) % 12 for d in chord]
        options = [[m for m in range(low, high + 1) if m % 12 == pc] for pc in classes]
        previous = self._voicing or [62, 65, 69]
        centre = sum(previous) / len(previous)
        best, best_cost = None, None
        for a in options[0]:
            for b in options[1]:
                for c in options[2]:
                    notes = sorted((a, b, c))
                    if notes[-1] - notes[0] > 12:
                        continue  # Kept close: within an octave.
                    cost = sum(abs(x - y) for x, y in zip(notes, sorted(previous)))
                    cost += 0.25 * abs(sum(notes) / 3 - centre)  # And from wandering off.
                    if best_cost is None or cost < best_cost:
                        best, best_cost = notes, cost
        self._voicing = best or sorted(o[0] for o in options)
        return self._voicing

    def _held_for(self, bar: int, bar_step: int) -> int:
        """Sixteenths until the theme's next note: each note is held until the
        next one begins, legato, as a singer would."""
        steps = self.steps_per_bar
        in_section = bar % SECTION_BARS
        phrase = (in_section // PHRASE_BARS) % 2
        at = (in_section % PHRASE_BARS) * steps + bar_step
        line = self._answer if phrase else self._theme
        later = [k for k in line if k > at]
        return (min(later) if later else PHRASE_BARS * steps) - at

    def _play_step(self, at: float, music: Music, step_length: float) -> list[Note]:
        """One sixteenth of the arrangement. Each layer only adds to those below,
        and plays at its own fading volume (self.mix), so layers come and go
        over a couple of bars and nothing underneath changes pattern:

            0  pads on the chords, the bass on the root, a bell on each beat, the air bed
            1  a soft kick on the strong beats, the theme's notes on the beat
            2  the rest of the theme, a soft tick on the backbeat, the bell in eighths
            3  quiet off-beat hats, a soft clap on the backbeat, a little more bass
            4  the theme doubled an octave above, the pads shimmering an octave up

        The wand still shapes it, gently: loudness swells with the stroke, the
        drones/Gita balance follows left and right, notes lengthen when the
        gestures flow.
        """
        steps = self.steps_per_bar
        bar_step = self.step % steps
        bar = self.step // steps
        if bar != self._bar:
            self._bar = bar
            self._on_bar(music)
        if self.fancy and not self._was_fancy:
            # Into the circles: a gentle rising run, an eighth a note.
            self._run = list(range(0, len(SCALES[self.harmony]) + 1))
        self._was_fancy = self.fancy
        mix = self.mix
        drones_level, gita_level = section_levels(self._balance)
        root, chord = self._chord(bar)
        beat = bar_step // STEPS_PER_BEAT
        on_beat = bar_step % STEPS_PER_BEAT == 0
        eighth = bar_step % 2 == 0
        downbeat = bar_step == 0
        strong = on_beat and (beat == 0 or (self.meter % 2 == 0 and beat == self.meter // 2))
        backbeat = on_beat and (beat % 2 == 1 if self.meter % 2 == 0 else beat == self.meter - 1)
        bar_length = step_length * steps
        notes: list[Note] = []

        def add(sample: Sample | None, voice: str, kind: str, gain: float, rate: float = 1.0,
                length: float = 0.0, attack: float | None = None, pan: float | None = None,
                layer: int = 0) -> None:
            if sample is None or mix[layer] <= 0.0:
                return
            section_level = drones_level if sample.section == "drones" else gita_level
            final_gain = sample.gain * gain * mix[layer] * section_level * self._loud * self.master
            if final_gain > 0.002:
                notes.append(Note(sample.id, sample.section, voice, at, final_gain, rate,
                                  PAN.get(kind, 0.0) if pan is None else pan, length,
                                  ATTACK.get(kind, 0.0) if attack is None else attack, WET.get(kind, 0.1),
                                  LOWPASS.get(kind, 0.0)))

        def pitched(sample: Sample | None, degree: int, octave: int, reach: float = 0.5) -> float:
            return tuning_rate(sample, self._harmony_note(degree, octave), reach) if sample else 1.0

        # Base: pads, swelling in on every chord.
        pad = self._instrument("pad", "drones", "pad", "tone")
        voicing = self._voicing
        if downbeat:
            voicing = self._voice_chord(chord)
        if downbeat and pad is not None:
            for k, midi in enumerate(voicing):
                add(pad, "texture", "pad", 0.34, tuning_rate(pad, midi, OCTAVE_REACH),
                    bar_length * 1.3, 1.4, pan=-0.35 + 0.35 * k)
            # 4: the same chord an octave up, a shimmer above.
            for k, midi in enumerate(voicing):
                add(pad, "texture", "pad", 0.11, tuning_rate(pad, midi + 12, OCTAVE_REACH), bar_length * 1.2, 1.6,
                    pan=0.35 - 0.35 * k, layer=4)

        # Bass, from Gita: the root held through the bar, the fifth halfway
        # once the music moves, and from 3 a little pickup into each half.
        bass = self._instrument("bass", "gita", "bass", "tone")
        if bass is not None:
            octave = -1 if bass.instrument == "bass" else 0
            half = steps // 2 if self.meter % 2 == 0 else None
            if downbeat:
                add(bass, "bass", "bass", 0.62, pitched(bass, root, octave), bar_length * (0.95 - 0.45 * mix[1]))
            if half is not None and bar_step == half:
                add(bass, "bass", "bass", 0.5, pitched(bass, root + 4, octave), bar_length * 0.45, layer=1)
            if half is not None and bar_step in (half - 2, steps - 2):
                add(bass, "bass", "bass", 0.32, pitched(bass, root, octave), step_length * 1.8, layer=3)

        # A soft pulse, from Gita: kick on the strong beats, a tick then a clap
        # on the backbeat. Never four on the floor.
        kick = self._instrument("kick", "gita", "kick", "hit")
        if strong:
            add(kick, "pulse", "kick", 0.6 if downbeat else 0.45, layer=1)
        if backbeat:
            add(self._instrument("tick", "gita", "tick", "hit"), "pulse", "tick", 0.3, layer=2)
            add(self._instrument("clap", "gita", "clap", "hit"), "pulse", "clap", 0.28, layer=3)

        # Hats, from the drones' rotor clicks: quiet, off the beat, from 3.
        if not on_beat and eighth:
            which = "hat-a" if (bar_step // 4) % 2 == 0 else "hat-b"
            add(self._instrument(which, "drones", "hat", "hit"), "rhythm", "hat", 0.2, layer=3)

        # The bell: a chord tone on each beat, and from 2 the eighths between.
        bell = bool(self.bank.by_instrument("drones", "bell"))
        arp = self._instrument("arp", "drones", "bell" if bell else "pluck", "tone") \
            if bell or self.bank.by_instrument("drones", "pluck") else None
        if arp is not None and eighth and voicing:
            # The pads' own chord an octave up, so the bell moves as smoothly.
            order = (0, 1, 2, 1, 0, 1, 2, 3)
            k = order[(bar_step // 2) % len(order)]
            midi = voicing[k] + 12 if k < 3 else voicing[0] + 24
            ring = bar_length * 0.5
            if on_beat:
                add(arp, "melody", "arp", 0.16, tuning_rate(arp, midi, OCTAVE_REACH), ring)
            else:
                add(arp, "melody", "arp", 0.11, tuning_rate(arp, midi, OCTAVE_REACH), ring * 0.7, layer=2)

        # The theme: its notes on the beat from 1, all of it from 2, doubled an
        # octave above at 4. Long, legato, in one register.
        found = self._melody_degree(bar, bar_step)
        lead = self._instrument("lead", "drones", "lead", "tone")
        if found is not None and lead is not None:
            degree, closes = found
            self._last_degree = degree
            midi = self._note_number(root + degree, 1)
            midi = self._melody_note(midi, chord, on_beat, closes)
            # Held until the next note begins (and the phrase's last note longer),
            # shortened only a little when the gestures turn crisp.
            held = self._held_for(bar, bar_step) * step_length
            length = max(step_length * 2, held * (0.75 + 0.25 * music.articulation)) * (1.5 if closes else 1.0)
            kind = "lead" if lead.instrument == "lead" else "pluck"
            layer = 1 if on_beat else 2
            add(lead, "melody", kind, 0.5, tuning_rate(lead, midi), length, layer=layer)
            double = self._instrument("double", "drones", "pluck", "tone")
            add(double, "melody", "pluck", 0.16, tuning_rate(double, midi + 12, OCTAVE_REACH), length * 0.8,
                layer=max(layer, 4))

        # Circles: the music dresses up, gently. A rising run as they begin,
        # then ripples through the chord in eighths, side to side.
        bell_pool = self.bank.by_instrument("drones", "bell") or self.bank.by_instrument("drones", "pluck")
        sparkle = self._instrument("sparkle", "drones", "bell" if self.bank.by_instrument("drones", "bell") else "pluck",
                                   "tone") if bell_pool else None
        if sparkle is not None and eighth:
            if self._run:
                degree = self._run.pop(0)
                add(sparkle, "melody", "arp", 0.2, pitched(sparkle, root + degree, 1, OCTAVE_REACH), step_length * 4,
                    pan=-0.4 + 0.8 * degree / 8)
            elif self.fancy:
                ripple = (0, 1, 2, 3, 4, 3, 2, 1)
                k = ripple[(self.step // 2) % len(ripple)]
                degree = chord[k % 3] + len(SCALES[self.harmony]) * (k // 3)
                add(sparkle, "melody", "arp", 0.13, pitched(sparkle, degree, 1, OCTAVE_REACH), step_length * 5,
                    pan=0.4 if (self.step // 2) % 2 else -0.4)

        # Beds: the drones' air and Gita's motor, under the calmer music.
        if downbeat:
            for section, instrument in (("drones", "air"), ("gita", "motor")):
                if at < self._textures.get(section, 0.0):
                    continue
                sample = self._instrument(f"bed-{section}", section, instrument, "texture")
                if sample:
                    add(sample, "texture", instrument, 0.3 * (1.0 - 0.5 * mix[3]))
                    self._textures[section] = at + sample.duration * 0.8

        return notes
