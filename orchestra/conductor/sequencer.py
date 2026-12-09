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

The clock runs in sixteenth notes and follows the conductor as players do. It
reads their beat from the last few strokes (a line fitted through them, so one
uneven stroke does not throw it), comes in on their next beat with the start of
a section, and from then on keeps its beats on theirs, correcting smoothly.
Fast conducting is heard as half time, locked exactly two to one. When they
stop, the tempo drifts back home.

Notes are generated slightly ahead of time, stamped with when they should sound.
The browser's audio clock can then play them sample-accurately, and both robots
can react to the same notes.
"""

from __future__ import annotations

import itertools
import math
import random
from collections import deque
from statistics import median
from dataclasses import dataclass
from typing import Iterable

from .gesture import Beat
from .score import Music, section_levels
from .sounds import Sample, SoundBank, tuning_rate

LOOKAHEAD = 0.14  # Seconds of notes prepared in advance.
STEPS_PER_BEAT = 4
# Fraction of the timing error corrected on each beat. Below 1 so one sloppy
# beat cannot jolt the whole ensemble.
# Following the conductor's beat, as a phase-locked loop: each stroke moves the
# music's timing part of the way onto it, and its tempo a little toward theirs.
FOLLOW_BEATS = 6  # Strokes remembered.
LOCK_PHASE = 0.5  # Share of a stroke's timing gap closed...
LOCK_GLIDE = 0.02  # ...spread over this many seconds (shifts of a few ms: inaudible as a jump).
LOCK_TEMPO = 0.12  # Seconds per stroke period per second of gap: how fast the tempo follows.
LOST_BEATS = 2.5  # Beat periods without a stroke: their beat is lost.
# The music aims this far ahead of each detected stroke, so it is heard on the
# bottom of the stroke rather than after it: the beat is detected ~35 ms after
# the wand's lowest point (measured on the Kitchen sessions), and the browser
# plays each note 30 ms after its time (it takes off its device's own output
# latency itself).
STROKE_LEAD = 0.065
# The entrance waits for a steady beat: this many strokes, evenly spaced...
STEADY_STROKES = 3
STEADY_SPREAD = 0.25  # ...gaps within this share of each other...
ENTRANCE_WAIT = 1.5  # ...but no longer than this (s) after conducting begins.
ROUGH_TEMPO = 2.0  # Seconds to ease toward their rough tempo while not locked on.
# The music takes the conductor's beat as its own, or every second or fourth
# stroke (half or quarter time), whichever keeps it at most this fast (bpm).
# Kitchen sessions were mostly 150-230 strokes a minute: fast waving, which
# heard one to one was frantic. With the top here that whole range is half
# time; a boundary inside it (one was at 224) sent the music back and forth or
# left it in quarter time crawling at 44. It returns to one to one only below
# the second figure.
CALM_TOP = (130.0, 115.0)
STROKES = (60.0 / 300.0, 60.0 / 35.0)  # Seconds between strokes that read as a beat.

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
# The chords, bar by bar, as (degree of the scale, degree in the bass, colour,
# quality). Colour: "" a triad, "7" with its seventh, "add9" with the ninth,
# "sus" a suspended fourth for the first half of the bar that resolves to the
# triad halfway. Quality forces the third: "M" major, "m" minor (None: as the
# scale has it).
#
# Major, A section: the bass walks down a step a bar (in F: F E D C Bb A G,
# then C), the progression under countless tender songs, with a sigh of a
# suspension into the last bar:  I(add9)  V/7  vi7  iii/5  IV(maj7)  I/3  ii7  Vsus-V.
MAJOR_A = ((0, 0, "add9", None), (4, 6, "", None), (5, 5, "7", None), (2, 4, "", None),
           (3, 3, "7", None), (0, 2, "", None), (1, 1, "7", None), (4, 4, "sus", None))
# Major, B section: the subdominant, then the same chord turned minor (borrowed
# from the minor key: Bb to Bbm in F, the most bittersweet move there is), home
# over its third, the relative minor, and a long dominant that leans back into A.
MAJOR_B = ((3, 3, "7", None), (3, 3, "", "m"), (0, 2, "", None), (5, 5, "7", None),
           (1, 1, "7", None), (0, 4, "", None), (4, 4, "sus", None), (4, 4, "7", None))
# Minor, A section: a lament, the bass falling from the tonic to the dominant
# (in A: A G F E), the dominant made major for its pull home, then again.
MINOR_A = ((0, 0, "add9", None), (4, 6, "", None), (5, 5, "7", None), (4, 4, "", "M"),
           (5, 5, "", None), (3, 3, "7", None), (6, 6, "", None), (4, 4, "sus", "M"))
MINOR_B = ((5, 5, "7", None), (6, 6, "", None), (2, 2, "add9", None), (5, 5, "", None),
           (3, 3, "7", None), (0, 4, "", None), (4, 4, "sus", "M"), (4, 4, "7", "M"))
# The chords come from a full seven-note scale; a five-note melody scale sits
# on top of its parent (a pentatonic melody over these never fights them), and
# dorian borrows the minor key's chords.
HARMONY = {"minor pentatonic": "minor", "major pentatonic": "major", "dorian": "minor"}
# The melody's shape over each section: where it heads in each bar, in
# semitones above the home note it sings around. The A section rises to its
# high point in the sixth bar, then comes home; the B section starts higher and
# reaches higher still. Sighs (a note a step above the chord tone on the
# strong beat, falling onto it) come in these bars.
CONTOUR = {"A": (4, 7, 9, 4, 9, 12, 9, 2), "B": (9, 12, 9, 12, 10, 14, 12, 7)}
SIGHS = {"A": (2, 5, 7), "B": (1, 3, 6)}
# Each section's bars swell and ease, a phrase at a time.
PHRASE_SHAPE = (0.9, 0.96, 1.05, 0.92, 0.97, 1.1, 1.0, 0.88)

# Each instrument's place in the room: how much reverb, and where it sits.
WET = {"pad": 0.6, "lead": 0.5, "pluck": 0.45, "arp": 0.5, "hat": 0.25, "openhat": 0.3,
       "clap": 0.35, "kick": 0.1, "tick": 0.3, "bass": 0.08, "air": 0.55, "motor": 0.35}
# Each instrument softened above this many Hz: warmth, as the Musique
# Machinique score does it (pads 1.5 kHz, bass 420 Hz, the lead 2.6 kHz).
LOWPASS = {"pad": 1500, "bass": 420, "lead": 2600, "pluck": 4000, "arp": 5000, "kick": 120}
# The air bed is a smear of tones between F and F# (and Gita's motor, between
# Eb and F): clusters that sour every chord. Only the breath above them is kept.
HIGHPASS = {"air": 2500}
# Seconds each instrument takes to die away when its note ends: short enough
# that one chord never smears into the next (long tails had the last chord's E
# ringing under the next chord's F).
RELEASE = {"pad": 0.4, "bass": 0.15, "lead": 0.25, "pluck": 0.2, "arp": 0.3}
# Registers, in semitones from the home note the melody sings around (placed
# between E4 and Eb5): the pads' chords below it, the bass below them, so the
# melody sings above its accompaniment rather than inside it.
PAD_RANGE = (-16, 0)
BASS_RANGE = (-32, -18)
MELODY_RANGE = (-1, 14)  # Not higher: the lead's long notes get cut short pitched further up.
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
# Conducting faster than HALF_TIME is heard as half time (the conductor's 160
# is the music's 80): Kitchen sessions read 157-180 bpm, which as tempo was
# frantic.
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
# The melody's rhythms, a bar at a time, as the beats (in quarters) its notes
# start on, for 2, 3 and 4 beats in a bar: lyrical figures (a dotted quarter
# and an eighth, a half note and two quarters, quarters with a pair of
# eighths), and the cadences that end each phrase on a long note.
RHYTHMS = {
    4: ((0, 1.5, 2, 3), (0, 1, 2, 3), (0, 2, 3), (0, 1, 1.5, 2), (0, 1, 2), (0, 1.5, 2)),
    3: ((0, 1.5, 2), (0, 1, 2), (0, 2), (0, 1, 1.5)),
    2: ((0, 1.5), (0, 1), (0,), (0, 0.5, 1)),
}
CADENCES = {4: ((0, 2), (0,), (0, 1, 2)), 3: ((0,), (0, 2)), 2: ((0,), (0, 1))}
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
    release: float = 0.0  # Seconds to die away when it ends; 0 lets the browser choose.
    highpass: float = 0.0  # Hz to thin the sound below; 0 leaves it as it is.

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
            "rl": round(self.release, 3),
            "hp": round(self.highpass),
        }


@dataclass(frozen=True, slots=True)
class Chord:
    """One chord, as pitch classes (0 = C): its root first, then the rest."""

    tones: tuple[int, ...]
    bass: int  # The pitch class in the bass (its root, or an inversion).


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
        self._strokes: deque[float] = deque(maxlen=FOLLOW_BEATS)  # When their recent beats fell.
        self._stroke = 60.0 / HOME_BPM  # Seconds per conductor's stroke, as the music follows it.
        self._entered = False  # Come in under the conductor, this time they conduct.
        self._locked = False  # Its timing is following their strokes.
        self._waiting_since: float | None = None  # Conducting began, entrance not yet made.
        self._glide = 0.0  # Timing correction still to be spread into the next steps.
        self._off_range = 0  # Strokes in a row the tempo has been outside the calm range.
        self._reanchor = False  # Put the next stroke on one of the music's beat points outright.
        self._loud = IDLE_LOUDNESS
        self._balance = 0.0
        self._last_time: float | None = None
        self._bar = -1
        self._textures: dict[str, float] = {}
        self._voices: dict[str, Sample | None] = {}
        self.fancy = False  # Set while the conductor draws circles: the music dresses up.
        self._was_fancy = False
        self._run: list[int] = []  # A rising run under way, as degrees still to play.
        self._voicing: list[int] = []  # The pads' last chord, as MIDI notes.
        self._bass_note: int | None = None  # The bass's last note, so its line moves by step.
        self._lines: dict[tuple, dict[str, list[tuple[int, int]]]] = {}  # Composed melodies, per key.
        self._theme: dict[int, int] = {}  # Step in the two-bar theme -> degree above the chord root.
        self._answer: dict[int, int] = {}
        self.new_piece()

    @property
    def steps_per_bar(self) -> int:
        return self.meter * STEPS_PER_BEAT

    @property
    def section(self) -> str:
        return FORM[(max(self.step, 0) // (self.steps_per_bar * SECTION_BARS)) % len(FORM)]

    def reset(self, fade_in: bool = False) -> None:
        """A stop: silence, and the piece starts again from its top (fading in
        from nothing, if asked, rather than at its usual loudness)."""
        if fade_in:
            self._loud = 0.0
        self.step = 0
        self.next_time = None
        self.level = 0
        self.energy = self._energy_target = 0.0
        self.mix = [1.0] + [0.0] * LEVELS
        self._bar = -1
        self._textures.clear()
        self._entered = self._locked = False  # Come in again, on their beat, once the stop is cleared.
        self._waiting_since = None
        self._glide = 0.0

    def new_piece(self) -> None:
        """Compose the theme's rhythm and choose the band. Both last the whole
        piece. The theme is two bars; the answer starts the same way (so it is
        recognisably the same tune) and ends each phrase on a long note."""
        self._voices = {}
        self._lines = {}
        steps = self.steps_per_bar
        rng = self.rng
        figures = RHYTHMS.get(self.meter, RHYTHMS[4])
        first = rng.choice(figures)
        second = rng.choice([f for f in figures if f != first])
        cadence = rng.choice(CADENCES.get(self.meter, CADENCES[4]))

        def onsets(bar: int, figure: tuple) -> dict[int, int]:
            return {bar * steps + round(beat * STEPS_PER_BEAT): 0 for beat in figure}

        self._theme = {**onsets(0, first), **onsets(1, second)}
        self._answer = {**onsets(0, first), **onsets(1, cadence)}

    def on_beat(self, beat: Beat, music: Music) -> None:
        """A stroke of the baton."""
        strokes = self._strokes
        if strokes and beat.t - STROKE_LEAD - strokes[-1] > max(1.0, LOST_BEATS * self._stroke):
            strokes.clear()  # A pause: read their beat afresh.
            self._locked = False
        strokes.append(beat.t - STROKE_LEAD)  # When it should be heard.
        if self._locked and self.next_time is not None:
            self._follow_stroke(beat.t - STROKE_LEAD)

    def _steady(self) -> float | None:
        """Their stroke period, once the last strokes are evenly spaced."""
        times = list(self._strokes)[-STEADY_STROKES:]
        if len(times) < STEADY_STROKES:
            return None
        gaps = [b - a for a, b in zip(times, times[1:])]
        period = median(gaps)
        if not STROKES[0] <= period <= STROKES[1]:
            return None
        if max(gaps) > (1 + STEADY_SPREAD) * min(gaps):
            return None
        return period

    def _come_in(self, now: float, period: float | None) -> None:
        """The entrance. With a steady beat: at their tempo, on their next
        stroke, from the top of a section (the home chord and the theme from
        its start), as an orchestra comes in under a conductor. Without one,
        it simply carries on, and fills out as before."""
        self._entered = True
        self._waiting_since = None
        if period is None:
            return
        self._stroke = period
        self._choose_ratio(60.0 / period, at_once=True)
        self.tempo = 60.0 / period / self._ratio
        step_length = 60.0 / self.tempo / STEPS_PER_BEAT
        last = self._strokes[-1]
        downbeat = last + math.ceil((now + 0.03 - last) / period) * period
        steps = self.steps_per_bar
        bar = self.step // steps + 1
        while bar % SECTION_BARS or FORM[(bar // SECTION_BARS) % len(FORM)] != "A":
            bar += 1
        lead_in = max(0, math.floor((downbeat - now) / step_length))
        self.step = bar * steps - lead_in
        self.next_time = downbeat - lead_in * step_length
        self._glide = 0.0
        self._locked = True
        self._reanchor = False

    @property
    def _ratio(self) -> int:
        """Conductor's strokes per beat of the music: 1, 2 (half time) or 4."""
        return STEPS_PER_BEAT // self._beat_steps

    def _choose_ratio(self, their_bpm: float, at_once: bool = False) -> None:
        """One to one, half or quarter time: the least that keeps the music at
        most CALM_TOP[0]. Once playing it changes only if their beat stays
        well outside that for several strokes, so it never flips back and forth."""
        top, back = CALM_TOP
        wanted = 1
        while wanted < STEPS_PER_BEAT and their_bpm / wanted > top:
            wanted *= 2
        if not at_once and wanted != self._ratio:
            if wanted > self._ratio:
                outside = their_bpm / self._ratio > 1.12 * top
            else:
                outside = their_bpm / (self._ratio // 2) < 0.9 * back
            self._off_range = self._off_range + 1 if outside else 0
            if self._off_range < 4:
                return
        self._off_range = 0
        self._beat_steps = STEPS_PER_BEAT // wanted

    def _follow_stroke(self, t: float) -> None:
        """A stroke while locked: move the music's nearest point on their beat
        part of the way onto it, and its tempo a little toward theirs."""
        step_length = 60.0 / self.tempo / STEPS_PER_BEAT
        unit = self._beat_steps
        at = self.step + (t - (self.next_time + self._glide)) / step_length  # The step the stroke fell on.
        if self._reanchor:
            # Just locked on again, or into half or quarter time: their stroke
            # becomes one of the music's beat points (moving the count by a
            # sixteenth at most), and the music goes onto it at once.
            self._reanchor = False
            self.step -= round(at) % unit
            at = self.step + (t - (self.next_time + self._glide)) / step_length
            nearest = round(at / unit) * unit
            self._glide += t - (self.next_time + self._glide + (nearest - self.step) * step_length)
            return
        nearest = round(at / unit) * unit
        gap = t - (self.next_time + self._glide + (nearest - self.step) * step_length)
        if abs(gap) > 0.45 * unit * step_length:
            return  # Between two of the music's beats: ambiguous, so let it pass.
        self._glide += LOCK_PHASE * gap
        self._stroke = min(STROKES[1], max(STROKES[0], self._stroke + LOCK_TEMPO * gap))
        ratio = self._ratio
        self._choose_ratio(60.0 / self._stroke)
        if self._ratio != ratio:
            self._reanchor = True  # Re-counted on the next stroke.
        self.tempo = 60.0 / self._stroke / self._ratio

    def advance(self, now: float, music: Music) -> list[Note]:
        if self.next_time is None:
            self.next_time = now + 0.02
            self.step = 0
            self._bar = -1
            if music.playing:
                # Starting under a conductor: their rough tempo, until their
                # strokes give the exact one.
                self._choose_ratio(music.bpm, at_once=True)
                self.tempo = music.bpm / self._ratio
        dt = 0.0 if self._last_time is None else max(0.0, min(0.5, now - self._last_time))
        self._last_time = now
        if self._strokes and now - self._strokes[-1] > max(1.0, LOST_BEATS * self._stroke):
            self._locked = False  # They have stopped beating.
        if not music.playing:
            self._entered = self._locked = False
            self._waiting_since = None
        elif not self._entered:
            self._waiting_since = self._waiting_since or now
            period = self._steady()
            if period is not None or now - self._waiting_since > ENTRANCE_WAIT:
                self._come_in(now, period)
        elif not self._locked:
            period = self._steady()
            if period is not None:
                # Their beat came back (or came steady) after the entrance:
                # lock on at the next stroke without restarting the section.
                self._stroke = period
                self._choose_ratio(60.0 / period, at_once=True)
                self.tempo = 60.0 / period / self._ratio
                self._locked = True
                self._reanchor = True  # Onto their beat at the next stroke.
        if self._glide:
            # A stroke's correction, spread over the next moments.
            share = self._glide * (1.0 - math.exp(-dt / LOCK_GLIDE)) if dt > 0 else 0.0
            self.next_time += share
            self._glide -= share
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

        if music.playing:
            if not self._locked:
                # No steady beat to lock onto (yet, or any more): follow their
                # rough tempo, as the beat detector reads it. Locked, the tempo
                # is the lock's, set stroke by stroke.
                self._choose_ratio(music.bpm, at_once=not self._entered)
                self.tempo = ease(self.tempo, music.bpm / self._ratio, ROUGH_TEMPO)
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
        if music.playing and self._entered:
            # Conducting at all brings in the first layer (once the orchestra
            # has come in, not while it waits for a steady beat); the rest are earned.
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

    @property
    def _home(self) -> int:
        """The home note the melody sings around, as MIDI: the key's tonic
        placed between E4 and Eb5. The other parts sit below it."""
        midi = ROOTS[self.root] + 12
        while midi < 64:
            midi += 12
        while midi > 75:
            midi -= 12
        return midi

    def _chord_at(self, bar: int, bar_step: int = 0) -> Chord:
        """The chord sounding at this point of the form."""
        section = FORM[(bar // SECTION_BARS) % len(FORM)]
        table = (MAJOR_A, MAJOR_B) if self.harmony == "major" else (MINOR_A, MINOR_B)
        degree, bass_degree, colour, quality = table[section == "B"][bar % SECTION_BARS]
        scale = SCALES["major" if self.harmony == "major" else "minor"]
        tonic = ROOTS[self.root] % 12

        def pc(d: int) -> int:
            return (tonic + scale[d % 7]) % 12

        root = pc(degree)
        third = pc(degree + 2)
        if quality == "M":
            third = (root + 4) % 12
        elif quality == "m":
            third = (root + 3) % 12
        suspended = colour == "sus" and bar_step < self.steps_per_bar // 2
        tones = [root, pc(degree + 3) if suspended else third, pc(degree + 4)]
        if colour == "7":
            tones.append(pc(degree + 6))
        elif colour == "add9":
            tones.append(pc(degree + 1))
        return Chord(tuple(tones), pc(bass_degree))

    def _allowed(self) -> set[int]:
        """The melody scale's pitch classes."""
        return {(ROOTS[self.root] + step) % 12 for step in SCALES[self.scale]}

    def _voice_chord(self, chord: Chord) -> list[int]:
        """The chord as MIDI notes in the pads' range (below the melody), as
        close as it can be to the last chord: shared notes held, the others
        moving by the smallest steps. Chords then glide into each other."""
        home = self._home
        low, high = home + PAD_RANGE[0], home + PAD_RANGE[1]
        previous = self._voicing or [home - 9, home - 5, home - 2]
        centre = sum(previous) / len(previous)
        # Every note of the chord if it can be voiced cleanly; for a four-note
        # chord, failing that, without its root (the bass has it).
        for tones in (chord.tones, chord.tones[1:] if len(chord.tones) == 4 else None):
            if tones is None:
                continue
            options = [[m for m in range(low, high + 1) if m % 12 == pc] for pc in tones]
            best, best_cost = None, None
            for notes in itertools.product(*options):
                notes = sorted(notes)
                if len(set(notes)) < len(notes) or notes[-1] - notes[0] > (12 if len(notes) == 3 else 14):
                    continue  # Kept close: within an octave (and a step, for four notes).
                if any(b - a == 1 for a, b in zip(notes, notes[1:])):
                    continue  # No two neighbours a semitone apart: a cluster that sours the chord.
                cost = sum(min(abs(x - y) for y in previous) for x in notes)
                cost += 0.3 * abs(sum(notes) / len(notes) - centre)  # And from wandering off.
                if best_cost is None or cost < best_cost:
                    best, best_cost = notes, cost
            if best:
                self._voicing = list(best)
                return self._voicing
        options = [[m for m in range(low, high + 1) if m % 12 == pc] for pc in chord.tones[:3]]
        self._voicing = sorted(o[0] for o in options if o)
        return self._voicing

    def _bass_for(self, chord: Chord) -> int:
        """The chord's bass note, in the octave nearest the last one: the line
        moves by step where the harmony lets it."""
        home = self._home
        low, high = home + BASS_RANGE[0], home + BASS_RANGE[1]
        options = [m for m in range(low, high + 1) if m % 12 == chord.bass]
        last = self._bass_note if self._bass_note is not None else (low + high) // 2
        self._bass_note = min(options, key=lambda m: abs(m - last))
        return self._bass_note

    def _line(self, section: str) -> list[tuple[int, int]]:
        """The melody of a section, as (step within the section, MIDI note),
        composed once per key from the theme's rhythm, the section's shape and
        its chords: chord tones on the strong beats, steps between, sighs."""
        key = (self.scale, self.root, self.meter)
        if key not in self._lines:
            self._lines[key] = {name: self._compose(name) for name in ("A", "B")}
        return self._lines[key][section]

    def _compose(self, section: str) -> list[tuple[int, int]]:
        steps = self.steps_per_bar
        home = self._home
        allowed = self._allowed()
        low, high = home + MELODY_RANGE[0], home + MELODY_RANGE[1]
        scale_notes = [m for m in range(low, high + 1) if m % 12 in allowed]
        contour = CONTOUR[section]
        bar0 = FORM.index(section) * SECTION_BARS  # A bar index whose section is this one.
        events: list[tuple[int, int]] = []
        previous = home + contour[0]
        before = None  # The note before the previous one: no hovering back and forth.
        for bar in range(SECTION_BARS):
            phrase = (bar // PHRASE_BARS) % 2
            line = self._answer if phrase else self._theme
            onsets = sorted(at - (bar % PHRASE_BARS) * steps for at in line
                            if (bar % PHRASE_BARS) * steps <= at < (bar % PHRASE_BARS + 1) * steps)
            here = home + contour[bar]
            there = home + contour[min(bar + 1, SECTION_BARS - 1)]
            first = len(events)
            for k, at in enumerate(onsets):
                chord = self._chord_at(bar0 + bar, at)
                aim = here + (there - here) * at / steps
                strong = at % STEPS_PER_BEAT == 0 and (k == 0 or at == steps // 2)
                # Chord tones, but none a semitone above another chord tone (the
                # root of a major-seventh chord over its seventh, say: a rub).
                tones = [m for m in scale_notes if m % 12 in chord.tones
                         and not any((m - t) % 12 == 1 for t in chord.tones)]
                if strong and tones:
                    # A chord tone near where the line is heading, without a wide leap.
                    pick = min(tones, key=lambda m: abs(m - aim) + 0.6 * max(0, abs(m - previous) - 5)
                               + (1.5 if m == before else 0.0) + (2.5 if m == previous else 0.0))
                else:
                    # A passing note: a step or two from the last, on toward
                    # where the line is heading (never back where it just was),
                    # and never a semitone from a chord tone (the harshest rub).
                    near = [m for m in scale_notes if 1 <= abs(m - previous) <= 4
                            and not any((m - t) % 12 in (1, 11) for t in chord.tones)]
                    pick = min(near or scale_notes, key=lambda m: abs(m - aim) + 0.3 * abs(m - previous)
                               + (2.0 if m == before else 0.0))
                events.append((bar * steps + at, pick))
                before, previous = previous, pick
            same_chord = len(events) - first >= 2 and \
                self._chord_at(bar0 + bar, events[first][0] % steps) == self._chord_at(bar0 + bar, events[first + 1][0] % steps)
            if bar in SIGHS[section] and same_chord:
                # A sigh: the strong beat takes the scale note above the chord
                # tone, and falls onto it on the next note (under the same chord:
                # resolving as the harmony moves on would leave it clashing).
                at0, resolved = events[first]
                above = [m for m in scale_notes if m > resolved]
                chord = self._chord_at(bar0 + bar, at0 % steps)
                clean = above and not any((above[0] - t) % 12 in (1, 11) for t in chord.tones)
                if clean and above[0] - resolved <= 3:
                    events[first] = (at0, above[0])
                    events[first + 1] = (events[first + 1][0], resolved)
        # The same note struck again straight after is held instead, as a
        # singer would (F held over Bb turning to Bbm, rather than F F F).
        held = [events[0]] if events else []
        for step, midi in events[1:]:
            if midi != held[-1][1]:
                held.append((step, midi))
        return held

    def _next_in_line(self, line: list[tuple[int, int]], at: int) -> int:
        """Steps from this note of the line to the next (held legato till then)."""
        later = [step for step, _ in line if step > at]
        return (min(later) if later else SECTION_BARS * self.steps_per_bar) - at

    def _play_step(self, at: float, music: Music, step_length: float) -> list[Note]:
        """One sixteenth of the arrangement. Each layer only adds to those below,
        and plays at its own fading volume (self.mix), so layers come and go
        over a couple of bars and nothing underneath changes pattern:

            0  the chords on the pads, the bass walking under them, a bell above
            1  a soft kick on the strong beats, the melody's notes on the beat
            2  all of the melody, a soft tick on the backbeat, the bell in eighths
            3  a second voice a third below the melody, quiet hats, a soft clap
            4  the chords shimmering an octave up, the second voice fuller

        Registers stay apart: the bass low, the chords in the middle, the
        melody singing above them, the bell above that. Each chord ends where
        the next begins. Each section's bars swell and ease (PHRASE_SHAPE).
        The wand shapes it, gently: loudness swells with the stroke, the
        drones/Gita balance follows left and right, notes lengthen when the
        gestures flow.
        """
        steps = self.steps_per_bar
        bar_step = self.step % steps
        bar = self.step // steps
        self._bar = bar
        if self.fancy and not self._was_fancy:
            self._run = [m for m in range(self._home, self._home + 13) if m % 12 in self._allowed()]
        self._was_fancy = self.fancy
        mix = self.mix
        drones_level, gita_level = section_levels(self._balance)
        section = FORM[(bar // SECTION_BARS) % len(FORM)]
        in_section = bar % SECTION_BARS
        shape = PHRASE_SHAPE[in_section]
        chord = self._chord_at(bar, bar_step)
        beat = bar_step // STEPS_PER_BEAT
        on_beat = bar_step % STEPS_PER_BEAT == 0
        eighth = bar_step % 2 == 0
        downbeat = bar_step == 0
        half = steps // 2
        strong = on_beat and (beat == 0 or (self.meter % 2 == 0 and beat == self.meter // 2))
        backbeat = on_beat and (beat % 2 == 1 if self.meter % 2 == 0 else beat == self.meter - 1)
        bar_length = step_length * steps
        # A suspended chord resolves halfway through its bar: a chord change there.
        colour = (MAJOR_A, MAJOR_B) if self.harmony == "major" else (MINOR_A, MINOR_B)
        suspended = colour[section == "B"][in_section][2] == "sus"
        change = downbeat or (suspended and bar_step == half)
        until_change = ((half if suspended and bar_step < half else steps) - bar_step) * step_length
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
                                  LOWPASS.get(kind, 0.0), RELEASE.get(kind, 0.0), HIGHPASS.get(kind, 0.0)))

        # The chords, on the pads: each lasting exactly until the next.
        pad = self._instrument("pad", "drones", "pad", "tone")
        voicing = self._voicing
        if change:
            voicing = self._voice_chord(chord)
        if change and pad is not None:
            swell = 0.5 if mix[2] < 0.5 else 0.3
            for k, midi in enumerate(voicing):
                add(pad, "texture", "pad", 0.3 * shape, tuning_rate(pad, midi, OCTAVE_REACH),
                    until_change, swell, pan=-0.35 + 0.7 * k / max(1, len(voicing) - 1))
                # 4: the chord an octave up, a shimmer above.
                add(pad, "texture", "pad", 0.09 * shape, tuning_rate(pad, midi + 12, OCTAVE_REACH),
                    until_change, swell + 0.2, pan=0.35 - 0.7 * k / max(1, len(voicing) - 1), layer=4)

        # While the orchestra waits for the conductor's steady beat, the pulse
        # holds: only the pads sound, so nothing ticks against their first
        # strokes, and everyone comes in together on their beat.
        waiting = self._waiting_since is not None and not self._entered

        # The bass, from Gita: the chord's bass note (its inversions make a line
        # that walks by step), again halfway through the bar.
        bass = self._instrument("bass", "gita", "bass", "tone")
        if bass is not None and not waiting:
            if change:
                low = self._bass_for(chord)
                add(bass, "bass", "bass", 0.6 if downbeat else 0.45, tuning_rate(bass, low, 1.0), until_change)
            elif bar_step == half and self._bass_note is not None:
                add(bass, "bass", "bass", 0.42, tuning_rate(bass, self._bass_note, 1.0), until_change, layer=1)

        # A soft pulse, from Gita: kick on the strong beats, a tick then a clap
        # on the backbeat. Never four on the floor.
        kick = self._instrument("kick", "gita", "kick", "hit")
        if strong:
            add(kick, "pulse", "kick", 0.6 if downbeat else 0.45, layer=1)
        if backbeat:
            add(self._instrument("tick", "gita", "tick", "hit"), "pulse", "tick", 0.3, layer=2)
            add(self._instrument("clap", "gita", "clap", "hit"), "pulse", "clap", 0.25, layer=3)

        # Hats, from the drones' rotor clicks: quiet, off the beat, from 3.
        if not on_beat and eighth:
            which = "hat-a" if (bar_step // 4) % 2 == 0 else "hat-b"
            add(self._instrument(which, "drones", "hat", "hit"), "rhythm", "hat", 0.18, layer=3)

        # The bell: the chord's own notes two octaves above the pads, on each
        # beat, and from 2 the eighths between; ringing no further than the chord.
        bell = bool(self.bank.by_instrument("drones", "bell"))
        arp = self._instrument("arp", "drones", "bell" if bell else "pluck", "tone") \
            if bell or self.bank.by_instrument("drones", "pluck") else None
        if arp is not None and eighth and voicing and not waiting:
            order = (0, 1, 2, 1, 0, 1, 2, 1)
            midi = voicing[order[(bar_step // 2) % len(order)] % len(voicing)] + 24
            ring = min(bar_length * 0.5, until_change)
            gain = (0.12 if on_beat else 0.08) * shape
            add(arp, "melody", "arp", gain, tuning_rate(arp, midi, OCTAVE_REACH), ring, layer=0 if on_beat else 2)

        # The melody: composed for this section (chord tones on the strong
        # beats, steps between, sighs), its notes on the beat from 1, all of it
        # from 2; held legato until the next note. From 3, a second voice a
        # third (or sixth) below it, on chord tones: sweetness, not clutter.
        lead = self._instrument("lead", "drones", "lead", "tone")
        line = self._line(section)
        here = in_section * steps + bar_step
        found = next((midi for step, midi in line if step == here), None)
        if found is not None and lead is not None:
            held = self._next_in_line(line, here) * step_length
            length = max(step_length * 2, held * (0.8 + 0.2 * music.articulation))
            kind = "lead" if lead.instrument == "lead" else "pluck"
            layer = 1 if on_beat else 2
            add(lead, "melody", kind, 0.48 * shape, tuning_rate(lead, found, OCTAVE_REACH), length, layer=layer)
            harmony_pcs = chord.tones
            below = [m for m in range(found - 9, found - 2) if m % 12 in harmony_pcs]
            double = self._instrument("double", "drones", "pluck", "tone")
            if below and double is not None:
                second = max(below)  # The nearest chord tone a third or more below.
                add(double, "melody", "pluck", (0.16 + 0.08 * mix[4]) * shape,
                    tuning_rate(double, second, OCTAVE_REACH), length * 0.9, layer=max(layer, 3))

        # Circles: the music dresses up, gently. A rising run as they begin,
        # then ripples through the chord in eighths, side to side, above it all.
        bell_pool = self.bank.by_instrument("drones", "bell") or self.bank.by_instrument("drones", "pluck")
        sparkle = self._instrument("sparkle", "drones", "bell" if self.bank.by_instrument("drones", "bell") else "pluck",
                                   "tone") if bell_pool else None
        if sparkle is not None and eighth:
            if self._run:
                midi = self._run.pop(0) + 12
                add(sparkle, "melody", "arp", 0.18, tuning_rate(sparkle, midi, OCTAVE_REACH), step_length * 4,
                    pan=-0.4 + 0.8 * (midi - self._home - 12) / 12)
            elif self.fancy and voicing:
                ripple = (0, 1, 2, 3, 4, 3, 2, 1)
                k = ripple[(self.step // 2) % len(ripple)]
                midi = voicing[k % len(voicing)] + 24 + 12 * (k // len(voicing))
                add(sparkle, "melody", "arp", 0.12, tuning_rate(sparkle, midi, OCTAVE_REACH),
                    min(step_length * 5, until_change), pan=0.4 if (self.step // 2) % 2 else -0.4)

        # The drones' air: only its breath, high above the music (its tones are
        # a smear that soured every chord). Gita's motor bed is left out for the
        # same reason: a cluster from Eb to F.
        if downbeat and at >= self._textures.get("drones", 0.0):
            sample = self._instrument("bed-drones", "drones", "air", "texture")
            if sample:
                add(sample, "texture", "air", 0.22 * (1.0 - 0.5 * mix[3]))
                self._textures["drones"] = at + sample.duration * 0.8

        return notes
