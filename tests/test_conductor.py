import math

import numpy as np
import pytest

from orchestra.conductor.gesture import BeatDetector, GestureAnalyzer, OneEuroFilter, WandFeatures
from orchestra.conductor.score import Mapping, Music, conduct, section_levels
from orchestra.mocap.natnet import MocapFrame
from orchestra.mocap.sim import RATE_HZ, SimulatedConductor
from orchestra.mocap.wand import WandPose, WandTracker


def perform(bpm: float, seconds: float, *, seed: int = 1, start: float = 0.0):
    """Run the simulated conductor through the real tracking and gesture code."""
    conductor = SimulatedConductor(lambda _: None, seed=seed)
    conductor.bpm = bpm
    tracker, analyzer = WandTracker(), GestureAnalyzer()
    dt = 1.0 / RATE_HZ
    results = []
    for i in range(int(seconds * RATE_HZ)):
        t = start + i * dt
        pose = tracker.update(t, conductor.markers_at(t, dt))
        if pose:
            results.append(analyzer.update(pose))
    return results


@pytest.mark.parametrize("bpm", [60, 72, 96, 120, 144])
def test_tempo_is_recovered_from_a_conducted_pattern(bpm):
    features = perform(bpm, 14.0)
    assert features[-1].bpm == pytest.approx(bpm, rel=0.05)
    assert features[-1].confidence > 0.5


@pytest.mark.parametrize("bpm", [72, 96, 120])
def test_every_beat_is_found_with_none_extra(bpm):
    seconds = 14.0
    features = perform(bpm, seconds, start=2.0)
    beats = [f.beat for f in features if f.beat]
    assert len(beats) == pytest.approx(seconds * bpm / 60, abs=2)


def test_downbeat_is_recognised_by_its_larger_drop():
    features = perform(96, 16.0)
    beats = [f.beat for f in features if f.beat][8:]
    downs = [b.depth for b in beats if b.number == 1]
    others = [b.depth for b in beats if b.number != 1]
    assert np.mean(downs) > np.mean(others)


def test_second_beat_goes_to_the_conductors_left_and_third_to_their_right():
    """Direction is how a section gets cued, so it must match the mapping."""
    conductor = SimulatedConductor(lambda _: None, seed=1)
    tracker, analyzer = WandTracker(), GestureAnalyzer()
    dt = 1.0 / RATE_HZ
    lateral_at_beat: dict[int, list[float]] = {2: [], 3: []}
    conductor._phase = 0.0
    for i in range(int(4.0 * 60 / conductor.bpm * RATE_HZ)):
        pose = tracker.update(i * dt, conductor.markers_at(0.0, dt))
        features = analyzer.update(pose)
        beat = int(conductor._phase) + 1
        if beat in lateral_at_beat and conductor._phase % 1 < 0.05:
            lateral_at_beat[beat].append(features.lateral)
    assert np.mean(lateral_at_beat[2]) < 0
    assert np.mean(lateral_at_beat[3]) > 0


def test_flourish_fires_on_fast_shakes_not_on_conducting():
    from orchestra.conductor.gesture import FlourishDetector

    def fires(freq, amplitude, seconds):
        detector = FlourishDetector()
        count = 0
        dt = 1 / 120
        for i in range(int(seconds / dt)):
            t = i * dt
            vy = amplitude * 2 * math.pi * freq * math.cos(2 * math.pi * freq * t)
            if detector.update(t, vy):
                count += 1
        return count

    assert fires(1.5, 0.15, 4) == 0  # gentle conducting
    assert fires(2.0, 0.18, 4) == 0  # brisk conducting, still not a flourish
    assert fires(5.0, 0.20, 1.2) >= 1  # a deliberate fast shake


def test_flourish_cooldown_limits_repeats():
    from orchestra.conductor.gesture import FlourishDetector

    detector = FlourishDetector()
    count = 0
    dt = 1 / 120
    for i in range(int(6.0 / dt)):  # 6 s of continuous fast shaking
        t = i * dt
        vy = 0.2 * 2 * math.pi * 5.0 * math.cos(2 * math.pi * 5.0 * t)
        if detector.update(t, vy):
            count += 1
    assert 1 <= count <= 2  # the cooldown stops it firing every shake


def test_small_tremor_is_not_mistaken_for_a_beat():
    detector = BeatDetector()
    beats = 0
    for i in range(2000):
        t = i / 120
        y = 1.3 + 0.004 * math.sin(t * 30)
        vy = 0.004 * 30 * math.cos(t * 30)
        beats += detector.update(t, y, vy) is not None
    assert beats == 0


def articulation_of(path, seconds: float = 8.0, jitter: float = 0.0004) -> float:
    """Smoothness measured from a tip path given as t -> (lateral, height)."""
    rng = np.random.default_rng(3)
    analyzer = GestureAnalyzer()
    dt = 1.0 / RATE_HZ
    features = None
    for i in range(int(seconds * RATE_HZ)):
        t = i * dt
        x, y = path(t)
        tip = np.array((x, 1.3 + y, 0.5)) + rng.normal(0, jitter, 3)
        butt = tip - np.array((0.0, 0.1, 0.3))
        features = analyzer.update(WandPose(t, tip, butt, 2))
    return features.smoothness


def test_flowing_strokes_read_as_legato():
    circle = lambda t: (0.2 * math.cos(math.tau * t), 0.2 * math.sin(math.tau * t))  # noqa: E731
    stroke = lambda t: (0.0, 0.15 * math.sin(math.tau * 1.2 * t))  # noqa: E731
    assert articulation_of(circle) > 0.85
    assert articulation_of(stroke) > 0.7


def test_short_flicks_with_rests_read_as_staccato():
    def flick(t):
        # A quick 90 ms dart each beat, then the wand waits.
        phase = (t * 1.5) % 1.0
        fall = min(1.0, phase / 0.135)
        return 0.0, 0.2 * (1.0 - fall) if phase < 0.5 else 0.2 * ((phase - 0.5) / 0.5) ** 8

    assert articulation_of(flick) < 0.3


def test_articulation_is_not_confused_by_marker_noise():
    circle = lambda t: (0.2 * math.cos(math.tau * t), 0.2 * math.sin(math.tau * t))  # noqa: E731
    assert articulation_of(circle, jitter=0.001) > 0.7


def test_one_euro_filter_steadies_noise_but_follows_real_motion():
    rng = np.random.default_rng(0)
    still_filter = OneEuroFilter()
    still = [still_filter(rng.normal(0, 0.001, 3), 1 / 120)[0] for _ in range(500)]
    assert np.std(still[100:]) < 0.0007

    fast_filter = OneEuroFilter()
    for i in range(120):
        value = fast_filter(np.array((i * 2.0 / 120, 0, 0)), 1 / 120)
    assert i * 2.0 / 120 - value[0] < 0.05


def wand(t, *, beat=None, tracked=True, **fields):
    return WandFeatures(t=t, tracked=tracked, beat=beat, **fields)


def beat_at(t):
    from orchestra.conductor.gesture import Beat

    return Beat(t, 0.15, 1)


def test_orchestra_enters_on_the_second_beat():
    mapping, music = Mapping(), Music()
    music = conduct(wand(0.0, beat=beat_at(0.0)), music, mapping, 0.01)
    assert not music.playing
    music = conduct(wand(0.6, beat=beat_at(0.6)), music, mapping, 0.01)
    assert music.playing


def test_stopping_the_gesture_releases_after_a_hold():
    mapping, music = Mapping(), Music(playing=True, last_beat=0.0, last_seen=0.0, bpm=120)
    assert conduct(wand(1.0), music, mapping, 0.01).playing
    assert not conduct(wand(3.0), music, mapping, 0.01).playing


def test_losing_the_wand_releases_within_the_grace_period():
    mapping = Mapping()
    music = Music(playing=True, last_beat=0.0, last_seen=0.0, bpm=120)
    assert conduct(wand(0.5, tracked=False), music, mapping, 0.01).playing
    assert not conduct(wand(mapping.lost_grace + 0.1, tracked=False), music, mapping, 0.01).playing


def test_bigger_gestures_play_louder():
    mapping = Mapping()

    def level(size):
        music = Music(playing=True, last_beat=0.0, last_seen=0.0)
        for i in range(200):
            t = i * 0.01
            music.last_beat = t
            music = conduct(wand(t, gesture_size=size), music, mapping, 0.01)
        return music.dynamics

    assert level(0.3) > 2 * level(0.05)


def test_wand_position_steers_balance_and_register():
    mapping, music = Mapping(), Music()
    for i in range(300):
        music = conduct(wand(i * 0.01, lateral=-1.0, height=1.0), music, mapping, 0.01)
    assert music.balance == pytest.approx(-1.0, abs=0.02)
    assert music.register == pytest.approx(1.0, abs=0.02)


def test_tempo_stays_inside_the_configured_range():
    mapping, music = Mapping(max_bpm=150), Music(bpm=150)
    for i in range(500):
        music = conduct(wand(i * 0.01, bpm=400.0, confidence=1.0), music, mapping, 0.01)
    assert music.bpm <= 150


def test_conduct_does_not_mutate_its_input():
    music = Music()
    conduct(wand(0.0, beat=beat_at(0.0), lateral=1.0), music, Mapping(), 0.1)
    assert music == Music()


def test_balance_shifts_the_emphasis_but_never_silences_a_section():
    """Regression: a wand pinned at one side once silenced the drones entirely."""
    from orchestra.conductor.score import SECTION_FLOOR

    for balance in np.linspace(-1, 1, 21):
        drones, gita = section_levels(float(balance))
        assert min(drones, gita) >= SECTION_FLOOR - 1e-9
        assert 1.0 <= drones**2 + gita**2 <= 1.6  # Loudness stays roughly steady.
    assert section_levels(-1.0)[0] > section_levels(-1.0)[1]  # Left: the drones lead.
    assert section_levels(1.0)[1] > section_levels(1.0)[0]  # Right: Gita leads.


def test_simulated_frames_flow_to_the_callback():
    frames: list[MocapFrame] = []
    conductor = SimulatedConductor(frames.append, seed=1)
    conductor.start()
    import time

    time.sleep(0.1)
    conductor.stop()
    assert len(frames) > 3
    assert len(frames[0].markers) == 2


# Circles.


def trace(path, seconds, rate=120.0, noise=0.002, seed=0):
    """Run a tip path through the circle detector, with marker-like jitter."""
    from orchestra.conductor.gesture import CircleDetector

    rng = np.random.default_rng(seed)
    detector = CircleDetector()
    starts, circling = [], 0
    n = int(seconds * rate)
    for i in range(n):
        t = i / rate
        if detector.update(t, np.array(path(t)) + rng.normal(0, noise, 3)):
            starts.append(t)
        circling += detector.circling
    return starts, circling / n


def circle(rev_per_s=1.5, radius=0.2, tilt=0.3):
    # Like the recording: a vertical loop, turned a little from facing straight on.
    def at(t):
        a = 2 * math.pi * rev_per_s * t
        return (0.5 + radius * math.cos(a) * math.cos(tilt), 1.25 + radius * math.sin(a),
                2.25 + radius * math.cos(a) * math.sin(tilt))
    return at


@pytest.mark.parametrize("rev_per_s, radius", [(1.5, 0.2), (0.9, 0.3), (2.2, 0.1)])
def test_circles_are_noticed_and_fire_again_every_few_seconds_while_they_last(rev_per_s, radius):
    starts, circling = trace(circle(rev_per_s, radius), 10.0)
    assert starts[0] < 2.2  # Noticed within about two turns...
    assert len(starts) == 3 and all(3.9 < b - a < 4.3 for a, b in zip(starts, starts[1:]))  # ...then every 4 s.
    assert circling > 0.75


def test_the_other_way_round_counts_too():
    path = circle()
    starts, _ = trace(lambda t: path(-t), 4.0)
    assert len(starts) == 1


def test_conducting_is_not_mistaken_for_circles():
    for bpm in (60, 96, 144):
        assert not any(f.circling or f.circle for f in perform(bpm, 20.0))


def test_shakes_waves_and_figure_eights_are_not_circles():
    shake = lambda t: (0.5, 1.25 + 0.2 * math.sin(2 * math.pi * 5 * t), 2.25)
    wave = lambda t: (0.5 + 0.3 * math.sin(2 * math.pi * 1.5 * t), 1.25 + 0.03 * math.sin(2 * math.pi * 3 * t), 2.25)
    eight = lambda t: (0.5 + 0.25 * math.sin(2 * math.pi * 0.8 * t), 1.25 + 0.15 * math.sin(4 * math.pi * 0.8 * t), 2.25)
    for path in (shake, wave, eight):
        starts, circling = trace(path, 6.0)
        assert starts == [] and circling == 0.0


def test_circling_again_straight_after_waits_out_the_cooldown():
    path = circle()
    still = lambda t: path(0.0)
    joined = lambda t: path(t) if t < 2.5 or t > 3.2 else still(t)
    starts, _ = trace(joined, 5.0)
    assert len(starts) == 1  # The second burst began inside the 4 s cooldown.
