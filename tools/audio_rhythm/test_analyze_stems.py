#!/usr/bin/env python3
"""Tests of analyze_stems.py on synthetic multi-stem WAV fixtures.

Run: python3 -m unittest discover -s tools/audio_rhythm
The check that compiles the generated tables needs `sx` on PATH or in SX.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_stems as az  # noqa: E402

RATE = az.RATE
ROOT = Path(__file__).resolve().parents[2]

# C, A minor, F and G: a root for the bass and a triad for the pads.
CHORDS = (
    (130.81, (261.63, 329.63, 392.00)),
    (110.00, (220.00, 261.63, 329.63)),
    (87.31, (174.61, 220.00, 261.63)),
    (98.00, (196.00, 246.94, 293.66)),
)


def write_wav(path: Path, x: np.ndarray) -> None:
    pcm = (np.clip(x, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1 if x.ndim == 1 else x.shape[1])
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(pcm.tobytes())


class Track:
    def __init__(self, length: int):
        self.length = length
        self.buf = np.zeros(length)

    def add(self, at: int, sound: np.ndarray) -> None:
        end = min(self.length, at + len(sound))
        self.buf[at:end] += sound[:end - at]


def seconds(s: float) -> np.ndarray:
    return np.arange(int(s * RATE)) / RATE


def kick(rng, gain: float) -> np.ndarray:
    t = seconds(0.15)
    phase = 2 * np.pi * (50.0 * t + 100.0 * 0.04 * (1.0 - np.exp(-t / 0.04)))
    body = np.cos(phase) * np.exp(-t / 0.05)
    body[:48] += rng.uniform(-0.6, 0.6, 48)
    return gain * body


def snare(rng, gain: float) -> np.ndarray:
    t = seconds(0.12)
    return gain * (0.7 * rng.uniform(-1, 1, len(t)) + 0.4 * np.cos(2 * np.pi * 200 * t)) * np.exp(-t / 0.03)


def hat(rng, gain: float) -> np.ndarray:
    t = seconds(0.04)
    return gain * np.diff(rng.uniform(-1, 1, len(t) + 1)) * np.exp(-t / 0.008)


def tone(freqs, dur: float, gain: float, attack: float, decay: float | None = None) -> np.ndarray:
    t = seconds(dur)
    x = sum(np.sin(2 * np.pi * f * t) + 0.3 * np.sin(4 * np.pi * f * t) for f in freqs) / len(freqs)
    env = np.minimum(1.0, t / attack) if attack > 0 else np.ones(len(t))
    if decay is not None:
        env = env * np.exp(-t / decay)
    env[-240:] *= np.linspace(1.0, 0.0, 240)
    return gain * x * env


def pluck(freq: float, gain: float) -> np.ndarray:
    t = seconds(0.5)
    x = sum(np.cos(2 * np.pi * freq * h * t) / h for h in range(1, 6))
    return gain * x * np.exp(-t / 0.15)


def drum_fixture(folder: Path) -> list[int]:
    """20 bars of 4/4 at 120 bpm from frame 3000, in 5 phrases: calm, building,
    soaring, climax with brass, and breath. Returns the beat frames."""
    rng = np.random.default_rng(7)
    beat = 24000
    offset = 3000
    length = 20 * 4 * beat
    drums, bass, strings, brass = (Track(length) for _ in range(4))
    beats = [offset + i * beat for i in range(80)]
    for i, at in enumerate(beats):
        bar, pos = divmod(i, 4)
        phrase, in_phrase = divmod(bar, 4)
        g = (0.1, 0.15 + 0.3 * (in_phrase * 4 + pos) / 15, 0.6, 1.0, 0.06)[phrase]
        if pos in (0, 2):
            drums.add(at, kick(rng, g * (1.0 if pos == 0 else 0.8)))
        else:
            drums.add(at, snare(rng, g * 0.7))
        drums.add(at, hat(rng, g * 0.15))
        drums.add(at + beat // 2, hat(rng, g * 0.15))
        if pos == 0:
            root, triad = CHORDS[bar % 4]
            bass.add(at, tone((root,), 2.0, g * 0.5, 0.005, 0.8))
            strings.add(at, tone(triad, 2.0, g * 0.3, 0.15))
            if phrase == 3:
                brass.add(at, tone(triad, 1.5, 0.5, 0.03))
    write_wav(folder / "Drums.wav", drums.buf)
    write_wav(folder / "Bass.wav", bass.buf)
    write_wav(folder / "Strings.wav", np.stack([strings.buf, 0.8 * strings.buf], axis=1))
    write_wav(folder / "Brass.wav", brass.buf)
    return beats


def drumless_fixture(folder: Path) -> list[int]:
    """12 bars of 4/4 at 84 bpm from frame 7000 with no drums: a guitar pluck
    on each beat, accented on the downbeat, and a string swell for each bar's
    chord. Returns the beat frames."""
    beat = 60.0 * RATE / 84.0
    offset = 7000
    length = int(round(12 * 4 * beat))
    guitar, strings = Track(length), Track(length)
    beats = [int(round(offset + i * beat)) for i in range(48)]
    for i, at in enumerate(beats):
        bar, pos = divmod(i, 4)
        phrase = bar // 4
        g = (0.2, 0.2 + 0.5 * (bar % 4 * 4 + pos) / 15, 0.8)[phrase]
        root, triad = CHORDS[bar % 4]
        guitar.add(at, pluck(triad[pos % 3], g * (1.0 if pos == 0 else 0.55)))
        if pos == 0:
            strings.add(at, tone(triad, 4 * beat / RATE, g * 0.25, 0.15))
    write_wav(folder / "Guitar.wav", guitar.buf)
    write_wav(folder / "Strings.wav", strings.buf)
    return beats


def phrase_points(t: az.RhythmTrack, start: int, end: int) -> slice:
    return slice(-(-start // az.ENVELOPE_HOP), -(-end // az.ENVELOPE_HOP))


class AnalyzeStemsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name) / "stems"
        (root / "Morning Dew").mkdir(parents=True)
        (root / "Endure").mkdir()
        cls.drum_beats = drum_fixture(root / "Morning Dew")
        cls.drumless_beats = drumless_fixture(root / "Endure")
        cls.tracks = az.build_tracks(root, log=lambda _: None)
        cls.drums = cls.tracks[0]
        cls.drumless = cls.tracks[3]

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def assert_beats(self, found: list[int], want: list[int], tolerance: int):
        self.assertEqual(len(found), len(want))
        worst = max(abs(a - b) for a, b in zip(found, want))
        self.assertLessEqual(worst, tolerance)

    def test_drum_beats_land_within_2_ms_of_the_kicks_and_snares(self):
        self.assertTrue(self.drums.analyzed)
        self.assertEqual(self.drums.beat_source, "drums, percussion and bass")
        self.assert_beats(self.drums.beats, self.drum_beats, 96)
        self.assertAlmostEqual(self.drums.bpm, 120.0, delta=0.1)

    def test_drumless_beats_come_from_the_guitar_and_strings_onsets(self):
        self.assertEqual(self.drumless.beat_source, "guitar and strings")
        self.assert_beats(self.drumless.beats, self.drumless_beats, 240)
        self.assertAlmostEqual(self.drumless.bpm, 84.0, delta=0.2)

    def test_downbeats_fall_on_the_first_beat_of_each_bar(self):
        for track, beats in ((self.drums, self.drum_beats), (self.drumless, self.drumless_beats)):
            self.assertEqual(track.beats_per_bar, 4)
            self.assertEqual(len(track.downbeats), len(beats) // 4)
            for got, want in zip(track.downbeats, beats[::4]):
                self.assertLessEqual(abs(got - want), 240)
            self.assertTrue(set(track.downbeats) <= set(track.beats))

    def test_envelopes_hold_one_byte_a_tenth_of_a_second_and_follow_their_stems(self):
        for t in (self.drums, self.drumless):
            n = -(-t.length // 4800)
            for env in (t.pulse, t.swell, t.climax):
                self.assertEqual(len(env), n)
                self.assertTrue(all(0 <= v <= 255 for v in env))
        self.assertEqual(max(self.drumless.pulse), 0)
        bar = 96000
        calm = phrase_points(self.drums, 3000, 3000 + 4 * bar)
        climax = phrase_points(self.drums, 3000 + 12 * bar, 3000 + 16 * bar)
        self.assertGreater(np.mean(self.drums.climax[climax]), 150)
        self.assertLess(np.mean(self.drums.climax[calm]), 30)
        self.assertGreater(np.mean(self.drums.pulse[climax]), np.mean(self.drums.pulse[calm]) + 50)
        swell_bar = 4 * 60.0 * RATE / 84.0
        quiet = phrase_points(self.drumless, 7000, int(7000 + 4 * swell_bar))
        loud = phrase_points(self.drumless, int(7000 + 8 * swell_bar), self.drumless.length)
        self.assertGreater(np.mean(self.drumless.swell[loud]), np.mean(self.drumless.swell[quiet]) + 50)

    def test_sections_follow_the_dynamics_of_each_4_bar_phrase(self):
        moods = [s.mood for s in self.drums.sections]
        self.assertEqual(moods, ["calm", "building", "soaring", "climax", "breath"])
        self.assertEqual(self.drums.sections[0].start, 0)
        for k, s in enumerate(self.drums.sections[1:], start=1):
            self.assertEqual(s.start, self.drums.downbeats[4 * k])

    def test_a_stage_with_no_stem_folder_gets_a_placeholder_grid(self):
        t = self.tracks[1]
        self.assertFalse(t.analyzed)
        self.assertEqual(t.name, "Friendship")
        az.check_track(t)

    def test_numbered_stage_mix_and_quiet_drum_bleed_stay_clean(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "Breathe"
            folder.mkdir()
            beats = drumless_fixture(folder)
            guitar, _ = az.read_wav(folder / "Guitar.wav")
            strings, _ = az.read_wav(folder / "Strings.wav")
            full_mix = np.clip(guitar + strings, -1.0, 1.0)
            write_wav(folder / "0 Breathe.wav", full_mix)
            # Simulate -40 dB stem-separator bleed in Drums/Percussion.
            write_wav(folder / "10 Drums.wav", 0.005 * full_mix)
            stems = az.load_stage(folder)
            self.assertIn("mix", stems.roles)
            self.assertNotIn("other", stems.roles)
            self.assertAlmostEqual(float(np.max(np.abs(stems.mix - full_mix))), 0.0, delta=1e-3)
            t = az.analyze_stage("Breathe", stems)
            self.assertEqual(t.beat_source, "guitar and strings")
            self.assertEqual(max(t.pulse), 0)
            self.assert_beats(t.beats, beats, 240)

    def test_the_generated_sx_holds_each_table_as_written(self):
        text = az.emit_sx(self.tracks)
        self.assertEqual(text.count("{"), text.count("}"))
        self.assertEqual(text.count("["), text.count("]"))
        self.assertIn("RHYTHM_TRACKS : [MUSIC_TRACK_COUNT]RhythmTrack : .[", text)
        bodies = text.split("\n    .{\n")[1:]
        self.assertEqual(len(bodies), len(az.STAGES))
        for t, body in zip(self.tracks, bodies):
            self.assertIn(f'name = "{t.name}",', body)
            self.assertIn(f"length = {t.length},", body)
            for label in ("beats", "downbeats", "pulse", "swell", "climax"):
                m = re.search(rf"^        {label} = \.\[\n(.*?)\n        \],$", body, re.S | re.M)
                self.assertIsNotNone(m, label)
                values = [int(v) for v in re.findall(r"-?\d+", m.group(1))]
                self.assertEqual(values, getattr(t, label), label)
            sections = re.findall(r"\.\{ start = (\d+), mood = \.(\w+) \},", body)
            self.assertEqual(sections, [(str(s.start), s.mood) for s in t.sections])

    def test_sx_compiles_the_generated_tables_and_queries_them(self):
        sx = os.environ.get("SX") or shutil.which("sx")
        if sx is None:
            self.skipTest("sx is not on PATH and SX is not set")
        t = self.drums
        frame = t.beats[10] + 5
        with tempfile.TemporaryDirectory() as tmp:
            audio = Path(tmp) / "audio"
            game = Path(tmp) / "game"
            shutil.copytree(ROOT / "src" / "audio", audio)
            game.mkdir()
            shutil.copy2(ROOT / "src" / "game" / "stages.sx", game / "stages.sx")
            (audio / "rhythm_tables.sx").write_text(az.emit_sx(self.tracks))
            (audio / "probe.test.sx").write_text(
                '@import "modules/std.sx";\n'
                '@import "modules/std/test.sx";\n'
                '@import "audio_mixer.sx";\n'
                '@import "rhythm_meta.sx";\n'
                '@test("the generated tables load and answer a query") {\n'
                "    t := rhythm_track(.stage1);\n"
                "    try test.expect(t.analyzed);\n"
                f"    try test.expectEqual(t.beats.len, {len(t.beats)});\n"
                f"    try test.expectEqual(t.length, {t.length});\n"
                f"    s := rhythm_sample_at(.stage1, {frame}.0);\n"
                f"    try test.expectEqual(s.beat_frame, {t.beats[10]});\n"
                f"    try test.expectEqual(s.next_beat, {t.beats[11]});\n"
                "}\n")
            run = subprocess.run([sx, "test", "probe.test.sx"], cwd=audio, capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)


if __name__ == "__main__":
    unittest.main()
