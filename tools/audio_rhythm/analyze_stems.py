#!/usr/bin/env python3
"""Analyze the stems of the 6 map stages into src/audio/rhythm_tables.sx.

Usage:
    python3 tools/audio_rhythm/analyze_stems.py [--stems DIR] [--out PATH]

DIR holds one folder of 48 kHz WAV stems for each stage, named as in
STAGES (stage 1 to stage 6). The stems stay outside `assets/`. The file
name of a stem gives its role (STEM_ROLES). A stage with no folder, and
each stage when --stems is not given, gets a placeholder grid.

For each stage the tool writes:
  - beat and downbeat frames, as integer frames of the stems from the
    start of the loop: from the Drums, Percussion and Bass stems when the
    stage has drums or percussion, else from the Guitar and Strings stems;
  - 10 Hz envelopes of 3 channels, 0..255: pulse (Drums, Percussion),
    swell (Strings, Woodwinds, Synth, Guitar) and climax (Brass in loud
    passages, and the peaks of the full mix);
  - sections with a mood (calm, building, soaring, climax, breath), each
    from frame 0 or a downbeat.

Needs numpy.
"""
from __future__ import annotations

import argparse
import math
import struct
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

STAGES = ("Morning Dew", "Friendship", "Defeat", "Endure", "Duel", "Breathe")
RATE = 48000
ENVELOPE_HZ = 10
ENVELOPE_HOP = RATE // ENVELOPE_HZ
MOODS = ("calm", "building", "soaring", "climax", "breath")

# The first role whose keyword is in the lower-case file name wins, so
# "Bass Drum" is drums and "Bassoon" is woodwinds. Other stems count in
# the full mix only.
STEM_ROLES = (
    ("woodwinds", ("woodwind", "wind", "flute", "clarinet", "oboe", "bassoon")),
    ("drums", ("drum", "kit")),
    ("percussion", ("perc",)),
    ("bass", ("bass",)),
    ("guitar", ("guitar", "gtr")),
    ("strings", ("string", "violin", "viola", "cello")),
    ("synth", ("synth", "pad")),
    ("brass", ("brass", "horn", "trumpet", "trombone", "tuba")),
    ("mix", ("mix", "master")),
)
PULSE_ROLES = ("drums", "percussion")
SWELL_ROLES = ("strings", "woodwinds", "synth", "guitar")
DRUMLESS_BEAT_ROLES = ("guitar", "strings")

ONSET_HOP = 240
ONSET_WIN = 1024
ONSET_FPS = RATE / ONSET_HOP
TEMPO_MIN_BPM = 50.0
TEMPO_MAX_BPM = 200.0
TEMPO_PRIOR_BPM = 110.0
DP_TIGHTNESS = 100.0
# A beat moves to the sample where the energy of the first difference over
# the next REFINE_SPAN samples, over that of the last REFINE_SPAN samples,
# is highest within REFINE_REACH samples, when that ratio is at least
# REFINE_MIN_RATIO.
REFINE_SPAN = 96
REFINE_REACH = 1200
REFINE_MIN_RATIO = 2.0
RHYTHMIC_RMS_RATIO = 0.05
CHROMA_WIN = 4096
CHROMA_HOP = 2048
ENVELOPE_RANGE_DB = 36.0
PHRASE_BARS = 4

# The placeholder grid of a stage: its tempo, and whether it has drums.
PLACEHOLDER_GRIDS = (
    (84.0, True),
    (100.0, True),
    (72.0, True),
    (76.0, False),
    (128.0, True),
    (64.0, False),
)
PLACEHOLDER_PHRASES = ("calm", "calm", "building", "soaring", "soaring", "climax", "breath", "calm")
PLACEHOLDER_LEVELS = {
    "calm": (0.20, 0.35, 0.0),
    "building": (0.45, 0.55, 0.10),
    "soaring": (0.70, 0.80, 0.25),
    "climax": (0.95, 0.95, 0.90),
    "breath": (0.10, 0.40, 0.0),
}


class StemError(Exception):
    pass


@dataclass
class Section:
    start: int
    mood: str


@dataclass
class RhythmTrack:
    name: str
    analyzed: bool
    rate: int
    length: int
    bpm: float
    beats_per_bar: int
    beats: list[int]
    downbeats: list[int]
    sections: list[Section]
    pulse: list[int]
    swell: list[int]
    climax: list[int]
    beat_source: str = field(default="placeholder")


def envelope_points(length: int) -> int:
    return -(-length // ENVELOPE_HOP)


# ── WAV ───────────────────────────────────────────────────────────────────


def read_wav(path: Path) -> tuple[np.ndarray, int]:
    """The mono mean of the channels of a PCM or float WAV, and its rate."""
    data = path.read_bytes()
    if data[0:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise StemError(f"{path}: not a RIFF WAVE file")
    fmt = None
    pcm = None
    pos = 12
    while pos + 8 <= len(data):
        cid = data[pos:pos + 4]
        size = struct.unpack("<I", data[pos + 4:pos + 8])[0]
        body = data[pos + 8:pos + 8 + size]
        if cid == b"fmt ":
            tag, channels, rate = struct.unpack("<HHI", body[0:8])
            bits = struct.unpack("<H", body[14:16])[0]
            if tag == 0xFFFE:
                tag = struct.unpack("<H", body[24:26])[0]
            fmt = (tag, channels, rate, bits)
        elif cid == b"data":
            pcm = body
        pos += 8 + size + (size & 1)
    if fmt is None or pcm is None:
        raise StemError(f"{path}: no fmt or data chunk")
    tag, channels, rate, bits = fmt
    if tag == 1 and bits == 16:
        x = np.frombuffer(pcm, dtype="<i2").astype(np.float64) / 32768.0
    elif tag == 1 and bits == 24:
        b = np.frombuffer(pcm[:len(pcm) // 3 * 3], dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        v = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        x = ((v ^ 0x800000) - 0x800000).astype(np.float64) / 8388608.0
    elif tag == 1 and bits == 32:
        x = np.frombuffer(pcm, dtype="<i4").astype(np.float64) / 2147483648.0
    elif tag == 3 and bits == 32:
        x = np.frombuffer(pcm, dtype="<f4").astype(np.float64)
    elif tag == 3 and bits == 64:
        x = np.frombuffer(pcm, dtype="<f8").astype(np.float64)
    else:
        raise StemError(f"{path}: format tag {tag} with {bits} bits is not PCM 16/24/32 or float 32/64")
    x = x[:len(x) // channels * channels].reshape(-1, channels).mean(axis=1)
    return x, rate


def stem_role(path: Path, stage_name: str | None = None) -> str:
    name = path.stem.lower()
    if stage_name is not None:
        stripped = name.lstrip("0123456789 _-.")
        if stripped == stage_name.lower():
            return "mix"
    for role, keywords in STEM_ROLES:
        if any(k in name for k in keywords):
            return role
    return "other"


@dataclass
class StageStems:
    length: int
    roles: dict[str, np.ndarray]
    mix: np.ndarray

    def group(self, roles) -> np.ndarray | None:
        parts = [self.roles[r] for r in roles if r in self.roles]
        if not parts:
            return None
        return np.sum(parts, axis=0)


def load_stage(folder: Path) -> StageStems:
    stems = []
    for path in sorted(folder.iterdir()):
        if path.suffix.lower() != ".wav":
            continue
        x, rate = read_wav(path)
        if rate != RATE:
            raise StemError(f"{path}: {rate} Hz, the stems must be {RATE} Hz")
        stems.append((stem_role(path, folder.name), x))
    if not stems:
        raise StemError(f"{folder}: no WAV stems")
    length = max(len(x) for _, x in stems)
    roles: dict[str, np.ndarray] = {}
    for role, x in stems:
        padded = np.zeros(length)
        padded[:len(x)] = x
        roles[role] = roles[role] + padded if role in roles else padded
    if "mix" in roles:
        mix = roles["mix"]
    else:
        mix = np.sum(list(roles.values()), axis=0)
    return StageStems(length=length, roles=roles, mix=mix)


# ── Beats ─────────────────────────────────────────────────────────────────


def frames_of(x: np.ndarray, win: int, hop: int) -> tuple[np.ndarray, int]:
    """A view of the windows of `x` centred on 0, hop, 2 hop, ..."""
    padded = np.concatenate([np.zeros(win // 2), x, np.zeros(win)])
    count = len(x) // hop + 1
    view = np.lib.stride_tricks.sliding_window_view(padded, win)[::hop][:count]
    return view, count


def spectra(x: np.ndarray, win: int, hop: int) -> np.ndarray:
    view, count = frames_of(x, win, hop)
    window = np.hanning(win)
    out = np.empty((count, win // 2 + 1))
    block = 2048
    for at in range(0, count, block):
        out[at:at + block] = np.abs(np.fft.rfft(view[at:at + block] * window, axis=1))
    return out


def onset_curve(x: np.ndarray) -> np.ndarray:
    """Spectral flux of the log magnitude at ONSET_FPS, in units of its deviation."""
    logmag = np.log1p(100.0 * spectra(x, ONSET_WIN, ONSET_HOP))
    flux = np.zeros(len(logmag))
    flux[1:] = np.maximum(logmag[1:] - logmag[:-1], 0.0).sum(axis=1)
    sd = flux.std()
    return flux / sd if sd > 0 else flux


def tempo_period(onset: np.ndarray) -> float:
    """The beat period in onset frames with the strongest autocorrelation."""
    n = len(onset)
    centred = onset - onset.mean()
    spec = np.fft.rfft(centred, 2 * n)
    ac = np.fft.irfft(spec * np.conj(spec))[:n]
    lo = int(math.floor(60.0 * ONSET_FPS / TEMPO_MAX_BPM))
    hi = min(int(math.ceil(60.0 * ONSET_FPS / TEMPO_MIN_BPM)), n - 2)
    lags = np.arange(lo, hi + 1)
    bpm = 60.0 * ONSET_FPS / lags
    prior = np.exp(-0.5 * np.log2(bpm / TEMPO_PRIOR_BPM) ** 2)
    weighted = ac[lags] * prior
    k = int(np.argmax(weighted))
    lag = float(lags[k])
    if 0 < k < len(lags) - 1:
        a, b, c = weighted[k - 1], weighted[k], weighted[k + 1]
        den = a - 2.0 * b + c
        if den != 0.0:
            lag += 0.5 * (a - c) / den
    return lag


def track_beats(onset: np.ndarray, period: float) -> list[int]:
    """Beat onset frames by dynamic programming over the onset curve."""
    n = len(onset)
    far = int(round(2.0 * period))
    near = max(1, int(round(period / 2.0)))
    gaps = np.arange(far, near - 1, -1)
    penalty = -DP_TIGHTNESS * np.log(gaps / period) ** 2
    score = onset.astype(np.float64).copy()
    back: list[int | None] = [None] * n
    for t in range(near, n):
        lo = t - far
        cand_gap = gaps
        cand_pen = penalty
        if lo < 0:
            cand_gap = gaps[-lo:]
            cand_pen = penalty[-lo:]
            lo = 0
        prev = score[t - cand_gap] + cand_pen
        j = int(np.argmax(prev))
        score[t] = onset[t] + prev[j]
        back[t] = int(t - cand_gap[j])
    tail = max(0, n - int(math.ceil(period)))
    t = tail + int(np.argmax(score[tail:]))
    beats = [t]
    while (p := back[t]) is not None:
        t = p
        beats.append(t)
    beats.reverse()
    return beats


def refine_beat(energy_cs: np.ndarray, floor: float, frame: int, length: int) -> int:
    lo = max(REFINE_SPAN, frame - REFINE_REACH)
    hi = min(length - REFINE_SPAN, frame + REFINE_REACH)
    if hi <= lo:
        return frame
    n = np.arange(lo, hi + 1)
    after = energy_cs[n + REFINE_SPAN] - energy_cs[n]
    before = energy_cs[n] - energy_cs[n - REFINE_SPAN]
    ratio = (after + floor) / (before + floor)
    k = int(np.argmax(ratio))
    if ratio[k] < REFINE_MIN_RATIO:
        return frame
    return int(n[k])


def find_beats(source: np.ndarray, length: int) -> tuple[list[int], np.ndarray]:
    onset = onset_curve(source)
    period = tempo_period(onset)
    onset_beats = track_beats(onset, period)
    # The first difference keeps the attacks and drops the bass periods,
    # which swing the energy of a 2 ms window.
    edge = np.diff(source, prepend=source[:1])
    energy = edge * edge
    energy_cs = np.concatenate([[0.0], np.cumsum(energy)])
    floor = 1e-4 * energy.mean() * REFINE_SPAN
    beats = []
    for f in onset_beats:
        frame = int(round(f * ONSET_HOP))
        if frame >= length:
            continue
        b = refine_beat(energy_cs, floor, frame, length)
        if not beats or b > beats[-1]:
            beats.append(b)
    # The loop plays the first beat after the last one: a last beat less
    # than half a beat before the next pass's first beat is not a beat.
    if len(beats) > 2:
        half = 0.5 * float(np.median(np.diff(beats)))
        while len(beats) > 2 and length + beats[0] - beats[-1] < half:
            beats.pop()
    return beats, onset


# ── Downbeats ─────────────────────────────────────────────────────────────


def chroma_frames(x: np.ndarray) -> np.ndarray:
    mag = spectra(x, CHROMA_WIN, CHROMA_HOP)
    freqs = np.fft.rfftfreq(CHROMA_WIN, 1.0 / RATE)
    use = (freqs >= 55.0) & (freqs <= 4000.0)
    pitch = np.round(12.0 * np.log2(freqs[use] / 440.0)).astype(int) % 12
    onehot = np.zeros((use.sum(), 12))
    onehot[np.arange(use.sum()), pitch] = 1.0
    return (mag[:, use] ** 2) @ onehot


def beat_chroma(chroma: np.ndarray, beats: list[int], length: int) -> np.ndarray:
    out = np.zeros((len(beats), 12))
    centres = np.arange(len(chroma)) * CHROMA_HOP
    for i, b in enumerate(beats):
        end = beats[i + 1] if i + 1 < len(beats) else length
        sel = (centres >= b) & (centres < end)
        if sel.any():
            v = chroma[sel].mean(axis=0)
            norm = np.linalg.norm(v)
            out[i] = v / norm if norm > 0 else v
    return out


def zscore(v: np.ndarray) -> np.ndarray:
    sd = v.std()
    return (v - v.mean()) / sd if sd > 0 else v - v.mean()


def find_meter(beats: list[int], harmonic: np.ndarray, onset: np.ndarray, length: int) -> tuple[int, int]:
    """Beats per bar (4 or 3) and the index of the first downbeat."""
    chroma = beat_chroma(chroma_frames(harmonic), beats, length)
    change = 1.0 - np.sum(chroma * np.roll(chroma, 1, axis=0), axis=1)
    accent = np.array([
        onset[max(0, int(round(b / ONSET_HOP)) - 2):int(round(b / ONSET_HOP)) + 3].max(initial=0.0)
        for b in beats
    ])
    feature = zscore(change) + 0.5 * zscore(accent)
    best = (-math.inf, 4, 0)
    for meter, weight in ((4, 1.0), (3, 0.9)):
        if len(beats) < 2 * meter:
            continue
        for phase in range(meter):
            on = np.zeros(len(beats), dtype=bool)
            on[phase::meter] = True
            score = weight * (feature[on].mean() - feature[~on].mean())
            if score > best[0]:
                best = (score, meter, phase)
    return best[1], best[2]


# ── Envelopes ─────────────────────────────────────────────────────────────


def envelope(x: np.ndarray | None, length: int) -> np.ndarray:
    """RMS over a 1/10 s window centred on each 10 Hz point, in dB mapped to 0..1."""
    n = envelope_points(length)
    if x is None:
        return np.zeros(n)
    x2 = x * x
    pad = ENVELOPE_HOP // 2
    ext = np.concatenate([x2[length - pad:], x2, x2[:ENVELOPE_HOP]])
    cs = np.concatenate([[0.0], np.cumsum(ext)])
    starts = np.arange(n) * ENVELOPE_HOP
    rms = np.sqrt((cs[starts + ENVELOPE_HOP] - cs[starts]) / ENVELOPE_HOP)
    if rms.max() < 1e-6:
        return np.zeros(n)
    db = 20.0 * np.log10(rms + 1e-12)
    return np.clip((db - db.max() + ENVELOPE_RANGE_DB) / ENVELOPE_RANGE_DB, 0.0, 1.0)


def to_bytes(v: np.ndarray) -> list[int]:
    return [int(b) for b in np.round(np.clip(v, 0.0, 1.0) * 255.0)]


# ── Sections ──────────────────────────────────────────────────────────────


def phrase_mood(rel: float, rise: float, drop: float) -> str:
    if rel >= 0.9:
        return "climax"
    if rise >= 0.1:
        return "building"
    if rel >= 0.65:
        return "soaring"
    if drop >= 0.3:
        return "breath"
    return "calm"


def find_sections(downbeats: list[int], mix_level: np.ndarray, length: int) -> list[Section]:
    points = np.arange(len(mix_level)) * ENVELOPE_HOP
    # A phrase that holds no envelope point, such as a part bar at the end
    # of the loop, stays in the phrase before it.
    starts = [0] + [d for d in downbeats[::PHRASE_BARS][1:] if np.any((points >= d) & (points < length))]
    bounds = starts + [length]
    energy, rise = [], []
    for a, b in zip(bounds[:-1], bounds[1:]):
        v = mix_level[(points >= a) & (points < b)]
        half = len(v) // 2
        energy.append(v.mean())
        rise.append(v[half:].mean() - v[:half].mean() if half > 0 else 0.0)
    energy = np.array(energy)
    span = energy.max() - energy.min()
    rel = (energy - energy.min()) / span if span > 0 else np.zeros(len(energy))
    sections: list[Section] = []
    for i, a in enumerate(bounds[:-1]):
        drop = rel[i - 1] - rel[i] if i > 0 else 0.0
        mood = phrase_mood(rel[i], rise[i], drop)
        if not sections or sections[-1].mood != mood:
            sections.append(Section(start=a, mood=mood))
    return sections


# ── Stage ─────────────────────────────────────────────────────────────────


def analyze_stage(name: str, stems: StageStems) -> RhythmTrack:
    length = stems.length
    drums = stems.group(PULSE_ROLES)
    mix_rms = math.sqrt(float(np.mean(stems.mix ** 2)))
    rhythmic = drums is not None and math.sqrt(float(np.mean(drums ** 2))) > RHYTHMIC_RMS_RATIO * mix_rms
    if rhythmic:
        source = stems.group(PULSE_ROLES + ("bass",))
        beat_source = "drums, percussion and bass"
    elif stems.group(DRUMLESS_BEAT_ROLES) is not None:
        source = stems.group(DRUMLESS_BEAT_ROLES)
        beat_source = "guitar and strings"
    else:
        source = stems.mix
        beat_source = "full mix"
    beats, onset = find_beats(source, length)
    if len(beats) < 2:
        raise StemError(f"{name}: found {len(beats)} beats")
    harmonic_roles = [r for r in stems.roles if r not in PULSE_ROLES + ("mix",)]
    harmonic = stems.group(harmonic_roles) if harmonic_roles else stems.mix
    meter, phase = find_meter(beats, harmonic, onset, length)
    downbeats = beats[phase::meter]
    mix_level = envelope(stems.mix, length)
    brass = envelope(stems.group(("brass",)), length)
    climax = np.maximum(brass * mix_level, np.clip((mix_level - 0.75) / 0.25, 0.0, 1.0))
    bpm = 60.0 * RATE / float(np.median(np.diff(beats)))
    return RhythmTrack(
        name=name,
        analyzed=True,
        rate=RATE,
        length=length,
        bpm=round(bpm, 3),
        beats_per_bar=meter,
        beats=beats,
        downbeats=downbeats,
        sections=find_sections(downbeats, mix_level, length),
        pulse=to_bytes(envelope(drums if rhythmic else None, length)),
        swell=to_bytes(envelope(stems.group(SWELL_ROLES), length)),
        climax=to_bytes(climax),
        beat_source=beat_source,
    )


def placeholder_track(stage: int) -> RhythmTrack:
    bpm, drums = PLACEHOLDER_GRIDS[stage]
    beats_per_bar = 4
    beat = 60.0 * RATE / bpm
    count = len(PLACEHOLDER_PHRASES) * PHRASE_BARS * beats_per_bar
    length = int(round(count * beat))
    beats = [int(round(i * beat)) for i in range(count)]
    downbeats = beats[::beats_per_bar]
    phrase_starts = downbeats[::PHRASE_BARS]
    sections: list[Section] = []
    for start, mood in zip(phrase_starts, PLACEHOLDER_PHRASES):
        if not sections or sections[-1].mood != mood:
            sections.append(Section(start=start, mood=mood))
    n = envelope_points(length)
    levels = np.zeros((n, 3))
    for k in range(n):
        at = k * ENVELOPE_HOP
        mood = [s.mood for s in sections if s.start <= at][-1]
        levels[k] = PLACEHOLDER_LEVELS[mood]
    if not drums:
        levels[:, 0] = 0.0
    return RhythmTrack(
        name=STAGES[stage],
        analyzed=False,
        rate=RATE,
        length=length,
        bpm=bpm,
        beats_per_bar=beats_per_bar,
        beats=beats,
        downbeats=downbeats,
        sections=sections,
        pulse=to_bytes(levels[:, 0]),
        swell=to_bytes(levels[:, 1]),
        climax=to_bytes(levels[:, 2]),
    )


def check_track(t: RhythmTrack) -> None:
    """Raises StemError when `t` breaks an invariant that the queries of rhythm_meta.sx rely on."""
    def fail(what: str):
        raise StemError(f"{t.name}: {what}")

    if not 0 < t.length < 2 ** 32:
        fail(f"length {t.length} is not in 1..2^32-1")
    for label, frames in (("beats", t.beats), ("downbeats", t.downbeats)):
        if not frames:
            fail(f"no {label}")
        if any(b < 0 or b >= t.length for b in frames):
            fail(f"a frame of {label} is outside the loop")
        if any(a >= b for a, b in zip(frames, frames[1:])):
            fail(f"{label} do not ascend")
    if not set(t.downbeats) <= set(t.beats):
        fail("a downbeat is not a beat")
    if not t.sections or t.sections[0].start != 0:
        fail("the first section does not start at frame 0")
    if any(a.start >= b.start for a, b in zip(t.sections, t.sections[1:])):
        fail("sections do not ascend")
    if any(s.mood not in MOODS for s in t.sections):
        fail("a section has an unknown mood")
    n = envelope_points(t.length)
    for label, env in (("pulse", t.pulse), ("swell", t.swell), ("climax", t.climax)):
        if len(env) != n:
            fail(f"{label} has {len(env)} points, not {n}")
        if any(v < 0 or v > 255 for v in env):
            fail(f"a {label} point is outside 0..255")


# ── sx ────────────────────────────────────────────────────────────────────


def sx_list(values: list[int], per_line: int, indent: str) -> str:
    lines = []
    for at in range(0, len(values), per_line):
        lines.append(indent + ", ".join(str(v) for v in values[at:at + per_line]) + ",")
    return "\n".join(lines)


def emit_sx(tracks: list[RhythmTrack]) -> str:
    out = [
        "// Generated by tools/audio_rhythm/analyze_stems.py: run the tool on the",
        "// stage stems to write it again.",
        "",
        '@import "audio_mixer.sx";',
        '@import "rhythm_meta.sx";',
        "",
        "RHYTHM_TRACKS : [MUSIC_TRACK_COUNT]RhythmTrack : .[",
    ]
    for t in tracks:
        check_track(t)
        out += [
            "    .{",
            f'        name = "{t.name}",',
            f"        analyzed = {'true' if t.analyzed else 'false'},",
            f"        rate = {t.rate},",
            f"        length = {t.length},",
            f"        bpm = {float(t.bpm)!r},",
            f"        beats_per_bar = {t.beats_per_bar},",
            "        beats = .[",
            sx_list(t.beats, 12, "            "),
            "        ],",
            "        downbeats = .[",
            sx_list(t.downbeats, 12, "            "),
            "        ],",
            "        sections = .[",
        ]
        out += [f"            .{{ start = {s.start}, mood = .{s.mood} }}," for s in t.sections]
        out.append("        ],")
        for label, env in (("pulse", t.pulse), ("swell", t.swell), ("climax", t.climax)):
            out += [f"        {label} = .[", sx_list(env, 24, "            "), "        ],"]
        out.append("    },")
    out += ["];", ""]
    return "\n".join(out)


def build_tracks(stems_dir: Path | None, log=print) -> list[RhythmTrack]:
    tracks = []
    for stage, name in enumerate(STAGES):
        folder = stems_dir / name if stems_dir is not None else None
        if folder is None or not folder.is_dir():
            tracks.append(placeholder_track(stage))
            log(f"stage{stage + 1} {name}: placeholder grid")
            continue
        t = analyze_stage(name, load_stage(folder))
        log(f"stage{stage + 1} {name}: {len(t.beats)} beats from {t.beat_source}, "
            f"{t.bpm:.2f} bpm, {t.beats_per_bar} beats a bar, "
            f"sections {' '.join(s.mood for s in t.sections)}")
        tracks.append(t)
    return tracks


def main(argv: list[str]) -> int:
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--stems", type=Path, help="folder that holds one stem folder for each stage")
    parser.add_argument("--out", type=Path, default=root / "src" / "audio" / "rhythm_tables.sx")
    args = parser.parse_args(argv)
    if args.stems is not None and not args.stems.is_dir():
        print(f"error: {args.stems} is not a folder", file=sys.stderr)
        return 2
    try:
        tracks = build_tracks(args.stems)
        text = emit_sx(tracks)
    except StemError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    args.out.write_text(text)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
