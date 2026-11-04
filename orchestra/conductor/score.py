"""The mapping from wand to music. This is the file to change to change the piece.

    conduct(wand features, previous music, your settings) -> new music

Nothing here touches hardware or sockets, so it can be edited freely and tested
in isolation. What each gesture means:

    beat rate              -> tempo
    size of the beat       -> loudness and busyness
    wand left / right      -> which section leads: the drones left, Gita right
    wand high / low        -> register, up to an octave either way
    flowing / angular      -> long notes / short notes
    first two beats        -> the orchestra enters
    stop beating           -> it holds for a moment, then releases
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

from .gesture import WandFeatures


@dataclass(slots=True)
class Mapping:
    """Settings exposed on the dashboard."""

    sensitivity: float = 1.0  # Scales how much gesture it takes to play loud.
    full_gesture: float = 0.32  # Metres of beat drop that reads as fortissimo.
    min_bpm: float = 45.0
    max_bpm: float = 180.0
    fallback_bpm: float = 96.0  # Used until enough beats have been seen.
    hold_beats: float = 3.0  # Beats of stillness before the release.
    min_hold: float = 2.0  # Seconds; stops a fast tempo cutting off too eagerly.
    lost_grace: float = 0.8  # Seconds the wand may vanish before the release.


@dataclass(slots=True)
class Music:
    """The musical state the sequencer and both robots read from."""

    playing: bool = False
    bpm: float = 96.0
    dynamics: float = 0.0  # 0 silent .. 1 full.
    density: float = 0.0  # 0 sparse .. 1 busy.
    balance: float = 0.0  # -1 all drones .. +1 all Gita.
    register: float = 0.0  # -1 an octave down .. +1 an octave up.
    articulation: float = 0.5  # 0 staccato .. 1 legato.
    beats_heard: int = 0
    last_beat: float | None = None
    last_seen: float | None = None


def _ease(current: float, target: float, dt: float, tau: float) -> float:
    if dt <= 0:
        return current
    return current + (target - current) * (1.0 - math.exp(-dt / tau))


def conduct(wand: WandFeatures, previous: Music, mapping: Mapping, dt: float) -> Music:
    """Compute the next musical state from the wand. Pure: it reads, never writes."""
    music = replace(previous)
    t = wand.t

    if wand.tracked:
        music.last_seen = t
    if wand.beat:
        music.last_beat = wand.beat.t
        music.beats_heard += 1

    if wand.bpm:
        target_bpm = min(mapping.max_bpm, max(mapping.min_bpm, wand.bpm))
        # A shaky reading moves tempo slowly; a steady pattern moves it quickly.
        music.bpm = _ease(music.bpm, target_bpm, dt, 0.25 + 0.75 * (1.0 - wand.confidence))

    # Entrance: two beats make a tempo, so the second one brings everyone in.
    if not music.playing and music.beats_heard >= 2:
        music.playing = True

    # Release: stillness or a lost wand lets the music die away.
    if music.playing:
        beat_period = 60.0 / max(music.bpm, 1.0)
        hold = max(mapping.min_hold, mapping.hold_beats * beat_period)
        lost = music.last_seen is None or t - music.last_seen > mapping.lost_grace
        still = music.last_beat is None or t - music.last_beat > hold
        if lost or still:
            music.playing = False
            music.beats_heard = 0

    level = min(1.0, wand.gesture_size / mapping.full_gesture * mapping.sensitivity)
    target_dynamics = 0.12 + 0.88 * level if music.playing else 0.0
    # Attacks follow the hand; decays linger, like a hall.
    tau = 0.12 if target_dynamics > music.dynamics else 0.6
    music.dynamics = _ease(music.dynamics, target_dynamics, dt, tau)
    # Busyness follows overall intensity, not just stroke size, so quick small
    # gestures still fill the texture out.
    density_target = min(1.0, 0.4 * level + 0.7 * wand.intensity)
    music.density = _ease(music.density, density_target, dt, 0.5)

    if wand.tracked:
        music.balance = _ease(music.balance, wand.lateral, dt, 0.18)
        # Register follows the hand's height, biased up a little when vigorous so
        # intense passages sound brighter. Height alone still spans the range.
        register = max(-1.0, min(1.0, wand.height + 0.25 * wand.intensity))
        music.register = _ease(music.register, register, dt, 0.3)
        music.articulation = _ease(music.articulation, wand.smoothness, dt, 0.4)

    return music


# The quieter section never drops below this: the wand shifts the emphasis
# between drones and Gita, but never silences either. (Pinned at one side, it
# once silenced the drones for a whole performance.)
SECTION_FLOOR = 0.4


def section_levels(balance: float) -> tuple[float, float]:
    """(drones, gita) levels. An equal-power crossfade, squeezed so the
    section the wand is away from still plays at SECTION_FLOOR."""
    angle = (max(-1.0, min(1.0, balance)) + 1.0) * math.pi / 4.0
    squeeze = lambda level: SECTION_FLOOR + (1.0 - SECTION_FLOOR) * level
    return squeeze(math.cos(angle)), squeeze(math.sin(angle))
