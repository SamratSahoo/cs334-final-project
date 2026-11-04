from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from orchestra.conductor.gesture import Beat
from orchestra.conductor.score import Music
from orchestra.conductor.sequencer import PAN, ROOTS, SCALES, Sequencer, euclid
from orchestra.conductor.sounds import (
    SoundBank,
    classify,
    estimate_pitch,
    midi_from_hz,
    tuning_rate,
)

RATE = 44100


def tone(path: Path, hz: float, seconds: float) -> None:
    t = np.arange(int(RATE * seconds)) / RATE
    sf.write(path, 0.3 * np.sin(2 * np.pi * hz * t), RATE)


def noise(path: Path, seconds: float) -> None:
    rng = np.random.default_rng(0)
    sf.write(path, 0.3 * rng.uniform(-1, 1, int(RATE * seconds)), RATE)


@pytest.fixture
def bank(tmp_path) -> SoundBank:
    for section in ("drones", "gita"):
        folder = tmp_path / section
        folder.mkdir()
        noise(folder / "hit.wav", 0.2)
        tone(folder / "tone.wav", 220.0, 1.0)
        tone(folder / "bed.wav", 110.0, 4.0)
    return SoundBank(tmp_path)


@pytest.mark.parametrize("hz", [80.0, 220.0, 440.0, 1000.0])
def test_pitch_estimate_is_accurate(hz, tmp_path):
    t = np.arange(RATE) / RATE
    assert estimate_pitch(np.sin(2 * np.pi * hz * t), RATE) == pytest.approx(hz, rel=0.01)


def test_a_falling_thump_never_gets_a_nonsense_pitch():
    """Regression: a low swept thump once reported -9973 Hz from a false peak."""
    t = np.arange(int(RATE * 0.22)) / RATE
    thump = np.exp(-t * 22) * np.sin(2 * np.pi * (70 * t + 18 * np.exp(-t * 40)))
    pitch = estimate_pitch(thump, RATE)
    assert pitch is None or 20 < pitch < 2000


def test_every_placeholder_sound_has_a_sensible_pitch():
    root = Path(__file__).resolve().parent.parent / "sounds"
    for sample in SoundBank(root).samples:
        assert sample.root_hz is None or 20 < sample.root_hz < 2000, sample.name


def test_noise_is_not_given_a_pitch():
    assert estimate_pitch(np.random.default_rng(0).uniform(-1, 1, RATE), RATE) is None


def test_classification_rules():
    assert classify(0.2, 440.0) == "hit"
    assert classify(1.0, None) == "hit"
    assert classify(1.0, 440.0) == "tone"
    assert classify(5.0, None) == "texture"


def test_bank_analyses_and_sorts_a_folder(bank):
    assert {s.role for s in bank.samples} == {"hit", "tone", "texture"}
    assert len(bank.by_role("drones", "tone")) == 1
    assert bank.by_role("gita", "tone")[0].root_hz == pytest.approx(220.0, rel=0.01)


def test_role_overrides_persist_across_restarts(bank, tmp_path):
    bank.set_role("drones/hit.wav", "tone")
    assert SoundBank(tmp_path).by_role("drones", "tone")[0].name in {"hit", "tone"}
    assert len(SoundBank(tmp_path).by_role("drones", "tone")) == 2


def test_unknown_roles_are_rejected(bank):
    with pytest.raises(ValueError):
        bank.set_role("drones/hit.wav", "banana")


def test_corrupt_audio_is_skipped_not_fatal(tmp_path):
    (tmp_path / "drones").mkdir()
    (tmp_path / "drones" / "broken.wav").write_bytes(b"this is not audio")
    assert SoundBank(tmp_path).samples == []


def test_placeholders_only_fill_sections_with_no_recordings(tmp_path):
    for section in ("drones", "gita"):
        (tmp_path / "_placeholder" / section).mkdir(parents=True)
        noise(tmp_path / "_placeholder" / section / "p.wav", 0.2)
    (tmp_path / "drones").mkdir()
    noise(tmp_path / "drones" / "real.wav", 0.2)
    samples = {s.section: s for s in SoundBank(tmp_path).samples}
    assert not samples["drones"].placeholder
    assert samples["gita"].placeholder


def test_tuning_reaches_the_requested_note(bank):
    sample = bank.by_role("drones", "tone")[0]  # 220 Hz.
    assert tuning_rate(sample, midi_from_hz(260.0)) == pytest.approx(260 / 220, rel=0.01)


def test_a_note_plays_in_the_octave_nearest_the_recording(bank):
    sample = bank.by_role("drones", "tone")[0]  # 220 Hz.
    # 330 Hz is a fifth up; the same note an octave down needs less retuning.
    assert tuning_rate(sample, midi_from_hz(330.0)) == pytest.approx(0.75, rel=0.01)


def test_tuning_folds_extreme_transpositions_back_by_octaves(bank):
    sample = bank.by_role("drones", "tone")[0]
    for midi in (20, 60, 110):
        assert 2 ** -0.5 <= tuning_rate(sample, midi) <= 2 ** 0.5


def test_unpitched_samples_are_never_retuned(bank):
    assert tuning_rate(bank.by_role("drones", "hit")[0], 90) == 1.0


@pytest.mark.parametrize("pulses,steps", [(3, 8), (5, 16), (0, 16), (16, 16)])
def test_euclidean_rhythm_has_the_right_number_of_hits(pulses, steps):
    assert sum(euclid(pulses, steps)) == pulses


def test_euclidean_rhythm_is_evenly_spaced():
    hits = [i for i, on in enumerate(euclid(4, 16)) if on]
    assert hits == [0, 4, 8, 12]


def playing(**fields) -> Music:
    return Music(**{"playing": True, "bpm": 120.0, "dynamics": 0.8, "density": 0.6, **fields})


def render(sequencer, music, seconds, start=100.0):
    notes, t = [], start
    while t < start + seconds:
        notes += sequencer.advance(t, music)
        t += 0.01
    return notes


def test_with_the_wand_still_the_base_plays_but_no_drums_or_melody(bank):
    notes = render(Sequencer(bank, seed=1), Music(), 12.0)
    assert {n.voice for n in notes} >= {"texture", "bass"}
    assert not [n for n in notes if n.voice in ("melody", "pulse", "rhythm")]


def test_conducting_brings_layers_in_gradually_and_stopping_lets_them_fade(bank):
    sequencer = Sequencer(bank, seed=1)
    bar = 4 * 60.0 / sequencer.tempo
    t, mixes = 100.0, []
    for k in range(int(30.0 / 0.02)):
        sequencer.advance(t, playing(dynamics=1.0, density=1.0))
        t += 0.02
        mixes.append(list(sequencer.mix))
    assert sequencer.level == 4
    # No layer ever jumps: a full fade in or out takes at least 2 s (100 ticks here).
    worst = max(abs(b[k] - a[k]) for a, b in zip(mixes, mixes[1:]) for k in range(5))
    assert worst < 0.01
    step_before = sequencer.step
    for k in range(int(30.0 / 0.02)):
        sequencer.advance(t, Music())
        t += 0.02
    assert sequencer.level == 0 and max(sequencer.mix[1:]) == 0.0  # Faded back to the base...
    assert sequencer.step > step_before  # ...without the piece restarting.


def test_notes_arrive_ahead_of_their_playback_time(bank):
    sequencer = Sequencer(bank, seed=1)
    notes = sequencer.advance(100.0, playing())
    assert notes
    assert all(note.at >= 100.0 for note in notes)


def test_note_times_never_go_backwards(bank):
    times = [n.at for n in render(Sequencer(bank, seed=1), playing(), 5.0)]
    assert times == sorted(times)


def test_wand_position_moves_the_lead_between_sections(bank):
    def energy(balance):
        notes = render(Sequencer(bank, seed=1), playing(balance=balance), 8.0)
        return {s: sum(n.gain for n in notes if n.section == s) for s in ("drones", "gita")}

    left, right = energy(-0.9), energy(0.9)
    assert left["drones"] > left["gita"]
    assert right["gita"] > right["drones"]


def test_more_density_means_more_notes(bank):
    sparse = render(Sequencer(bank, seed=1), playing(density=0.0, dynamics=0.3, bpm=100), 16.0)
    busy = render(Sequencer(bank, seed=1), playing(density=1.0, dynamics=0.3, bpm=100), 16.0)
    assert len(busy) > 1.3 * len(sparse)


def test_louder_strokes_swell_the_music(bank):
    quiet = render(Sequencer(bank, seed=1), playing(dynamics=0.2), 16.0)
    loud = render(Sequencer(bank, seed=1), playing(dynamics=1.0), 16.0)
    late = lambda notes: [n.gain for n in notes if n.at > 108.0]  # Once the swell has come in.
    assert np.mean(late(loud)) > 1.2 * np.mean(late(quiet))


def test_legato_sustains_longer_than_staccato(bank):
    def length(articulation):
        notes = render(Sequencer(bank, seed=1), playing(articulation=articulation), 8.0)
        return np.mean([n.length for n in notes if n.voice == "melody"])

    # Notes are held into the next by design; crisp gestures shorten them a little.
    assert length(1.0) > 1.2 * length(0.0)


def test_melody_stays_in_the_chosen_scale(bank):
    sequencer = Sequencer(bank, seed=1)
    sample = bank.by_role("drones", "tone")[0]
    allowed = {(ROOTS["A"] + step) % 12 for step in SCALES["minor pentatonic"]}
    notes = render(sequencer, playing(), 16.0)
    melody = [n for n in notes if n.voice == "melody"]
    assert melody
    for note in melody:
        midi = midi_from_hz(sample.root_hz * note.rate)
        assert round(midi) % 12 in allowed
        assert midi == pytest.approx(round(midi), abs=0.2)


def test_grid_is_pulled_onto_the_conductors_beat(bank):
    sequencer = Sequencer(bank, seed=1)
    music = playing()
    sequencer.advance(100.0, music)
    grid_before = sequencer.next_time
    # The hand lands 30 ms after the grid's beat. It stays put while the grid
    # converges on it, so the correction settles at 30 ms rather than growing.
    step = 60.0 / music.bpm / 4
    steps_back = (sequencer.step % 4) or 4
    hand = grid_before - steps_back * step + 0.03
    sequencer.on_beat(Beat(hand, 0.1, 2), music)
    first_correction = sequencer.next_time - grid_before
    assert 0 < first_correction < 0.03  # One beat only moves it part of the way.
    for _ in range(8):
        sequencer.on_beat(Beat(hand, 0.1, 2), music)
    assert sequencer.next_time - grid_before == pytest.approx(0.03, abs=0.002)


def test_stall_does_not_fire_a_burst_of_stale_notes(bank):
    sequencer = Sequencer(bank, seed=1)
    music = playing()
    sequencer.advance(100.0, music)
    assert len(sequencer.advance(160.0, music)) < 12


def test_a_stop_resets_for_a_clean_entrance(bank):
    sequencer = Sequencer(bank, seed=1)
    render(sequencer, playing(), 2.0)
    sequencer.reset()
    assert sequencer.next_time is None
    assert sequencer.step == 0 and sequencer.level == 0


def test_the_theme_returns_and_the_band_never_changes(bank, tmp_path):
    for k in range(3):  # More choices, so a fresh pick per phrase would show.
        tone(tmp_path / "drones" / f"extra{k}.wav", 220.0 * (1 + k / 7), 1.0)
    bank.rescan()
    sequencer = Sequencer(bank, seed=3)
    bar = 4 * 60.0 / 64.0  # playing() at 120 bpm is heard in half time, at the calm floor.
    notes = render(sequencer, playing(), 34 * bar)
    lead = sequencer._voices["lead"]
    melody = [n for n in notes if n.sample == lead.id]
    assert melody and sequencer._voices["lead"] is lead  # One sound for the theme, all piece.
    starts = sorted({n.at for n in notes if n.voice == "texture" and n.attack >= 1.0})  # One pad chord a bar.

    def rhythm(first_bar):
        a, b = starts[first_bar], starts[first_bar + 2]
        return [round((n.at - a) / (b - a) * 32) for n in melody if a <= n.at < b - 1e-6]  # In sixteenths.

    # Bars 24-25 and 28-29 both state the theme, in the last A section.
    assert rhythm(24) and rhythm(24) == rhythm(28)


def test_faster_conducting_fills_the_music_out_but_keeps_it_calm(bank):
    def run(bpm):
        sequencer = Sequencer(bank, seed=1)
        music = Music(playing=True, bpm=bpm, dynamics=0.6, density=0.4, articulation=0.5)
        notes = render(sequencer, music, 24.0)
        bars = (sequencer.step - 0) / sequencer.steps_per_bar
        return sum(1 for n in notes if n.voice in ("rhythm", "pulse")) / bars, sequencer.tempo

    slow, slow_tempo = run(70)
    fast, fast_tempo = run(160)
    assert fast > 1.4 * slow  # Fuller...
    assert fast_tempo <= 104.0 + 1e-6  # ...but heard in half time, not frantic.


# The arrangement, with the kit scripts/import_clips.py builds from the clips.

KIT = Path(__file__).resolve().parent.parent / "sounds"


@pytest.fixture
def kit() -> SoundBank:
    bank = SoundBank(KIT)
    if not bank.by_instrument("gita", "kick"):
        pytest.skip("the instrument kit has not been built (scripts/import_clips.py)")
    return bank


def bar_of(sequencer, bpm, bars=4, **fields):
    music = playing(bpm=bpm, **fields)
    return render(sequencer, music, bars * 4 * 60.0 / bpm), 60.0 / bpm


def beats_of(notes, kind, beat):
    """Beat positions (within the bar, from 0) where an instrument played."""
    start = min(n.at for n in notes)  # The grid starts just after the first tick.
    return sorted({round(((n.at - start) / beat) % 4, 2) for n in notes if kind in n.sample})


def test_groove_puts_the_clap_on_two_and_four(kit):
    notes, beat = bar_of(Sequencer(kit, seed=1), 100, density=0.4)
    assert beats_of(notes, "clap", beat) == [1.0, 3.0]
    assert {0.0, 2.0} <= set(beats_of(notes, "kick", beat))


def test_even_driven_hard_the_pulse_stays_gentle(kit):
    notes, beat = bar_of(Sequencer(kit, seed=1), 104, bars=16, density=1.0, dynamics=1.0)
    kicks = beats_of(notes, "kick", beat)
    assert set(kicks) <= {0.0, 2.0}  # Kick on the strong beats only: never four on the floor.
    assert not [n for n in notes if "openhat" in n.sample]  # And no crashes.


def test_slow_tempo_is_spacious_with_swelling_pads(kit):
    notes, beat = bar_of(Sequencer(kit, seed=1), 70, density=0.3)
    assert not [n for n in notes if "clap" in n.sample]
    pads = [n for n in notes if "pad" in n.sample]
    assert pads and all(n.attack >= 1.0 and n.wet > 0.4 for n in pads)


def test_pads_play_the_chords_of_the_key(kit):
    sequencer = Sequencer(kit, seed=1)
    sequencer.scale = "minor"
    notes, beat = bar_of(sequencer, 100, bars=4)
    sample = {s.id: s for s in kit.samples}
    chords = {}
    for n in notes:
        if "pad" in n.sample:
            bar = int(round((n.at - min(m.at for m in notes)) / (4 * beat)))
            pitch = round(midi_from_hz(sample[n.sample].root_hz * n.rate)) % 12
            chords.setdefault(bar, set()).add(pitch)
    a, c, d, e, f, g, b = 9, 0, 2, 4, 5, 7, 11
    assert [chords[k] for k in range(4)] == [{a, c, e}, {f, a, c}, {c, e, g}, {g, b, d}]  # Am F C G.


def test_circles_dress_the_music_up_gently_with_a_run_and_a_ripple(kit):
    sequencer = Sequencer(kit, seed=1)
    sequencer.scale = "minor"
    music = playing(bpm=100, dynamics=0.5, density=0.3)
    plain = render(sequencer, music, 4.8)
    sequencer.fancy = True
    fancy = render(sequencer, music, 4.8, start=104.8)
    sequencer.fancy = False
    after = render(sequencer, music, 4.8, start=109.6)
    bells = lambda notes: [n for n in notes if "bell" in n.sample]
    assert len(bells(fancy)) > 1.8 * len(bells(plain))
    assert {n.pan for n in bells(fancy)} >= {0.4, -0.4}  # Rippling gently side to side.
    run = sorted((n for n in bells(fancy) if abs(n.pan) != 0.4 and n.pan != PAN["arp"]), key=lambda n: n.at)
    assert len(run) >= 6
    assert [n.rate for n in run] == sorted(n.rate for n in run)  # It opens on a rising run.
    assert not [n for n in after if "openhat" in n.sample]  # And ends without a crash.