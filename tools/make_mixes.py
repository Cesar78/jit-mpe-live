#!/usr/bin/env python3
"""Mixes GuitarSet recordings with a synthetic band, to test the chord detection on more than a solo guitar.

For every SONG_mic.wav with a SONG.jams beside it, writes a backing that follows the song's own annotations: the
beat grid the player recorded to, the lead-sheet chords (the ones the chords are scored against) and the key. The
backing is MIDI rendered with a General MIDI SoundFont (FluidR3_GM, MIT licence). Four levels, each adding a harder
kind of interference:

  drums      kick, snare, hi-hat or ride in a pattern for the style: no notes, only noise and attacks
  bassroot   + bass on the chord's root only (it also helps the detector's root-in-the-bass bonus)
  bass       + bass with fifths, chord tones and approach notes (walking in jazz)
  band       + keys playing voicings with extensions (7ths, 9ths) and a melody that uses notes outside the chord

each at a few guitar-to-backing levels (RMS, dB). Every condition gets its own folder, OUT/LEVEL_GAINdB/, holding
SONG_mic.wav and a link to SONG.jams, so tools/evaluate_chords.py scores it unchanged. OUT/clean/ links the
original recordings. The labels are the original ones. A fixed seed per song makes every mix reproducible.

Needs numpy and pyfluidsynth (pip install numpy pyfluidsynth; it uses the system libfluidsynth) and a GM SoundFont.

  python3 tools/make_mixes.py songs songs/mixes --pattern '04_*'
"""

import argparse
import json
import math
import os
import random
import sys
import wave
from pathlib import Path

RATE = 44100
ROOTS = {'C': 0, 'D': 2, 'E': 4, 'F': 5, 'G': 7, 'A': 9, 'B': 11}
LEVELS = ['drums', 'bassroot', 'bass', 'band']
PARTS = {'drums': ['drums'], 'bassroot': ['drums', 'bassroot'], 'bass': ['drums', 'bass'],
         'band': ['drums', 'bass', 'keys', 'melody']}

# Chord tones (semitones over the root) and the extensions the keys add
TONES = {'maj': [0, 4, 7], 'min': [0, 3, 7], '7': [0, 4, 7, 10], 'hdim7': [0, 3, 6, 10]}
VOICINGS = {'maj': [4, 7, 11, 14], 'min': [3, 7, 10, 14], '7': [4, 10, 14, 21], 'hdim7': [3, 6, 10, 17]}
MAJOR = [0, 2, 4, 5, 7, 9, 11]
MINOR = [0, 2, 3, 5, 7, 8, 10]

# General MIDI programs (0-based) for bass, keys and melody
PROGRAMS = {
    'BN': (32, 0, 73),     # acoustic bass, piano, flute
    'Jazz': (32, 0, 65),   # acoustic bass, piano, alto sax
    'Funk': (36, 4, 81),   # slap bass, electric piano, saw lead
    'Rock': (33, 18, 81),  # finger bass, rock organ, saw lead
    'SS': (33, 0, 53),     # finger bass, piano, voice oohs
}
KICK, SIDESTICK, SNARE, HAT, PEDAL_HAT, OPEN_HAT, RIDE = 36, 37, 38, 42, 44, 46, 51


def root_of(name):
    """'C#' -> 1, 'Bb' -> 10"""
    return (ROOTS[name[0]] + name.count('#') - name[1:].count('b')) % 12


def parse_chord(label):
    """'F#:7' -> (6, '7')"""
    name, quality = label.split(':')
    return root_of(name), quality


def style_of(song):
    """'04_Jazz2-110-Bb_comp' -> 'Jazz'"""
    part = song.split('_')[1]
    for style in PROGRAMS:
        if part.startswith(style):
            return style
    raise ValueError(f'unknown style in {song}')


def read_song(path):
    """Beat times (with one extrapolated beat after the last), lead-sheet chords, key root and scale, duration"""
    jams = json.loads(path.read_text(encoding='utf-8'))
    beats, chords, key = [], None, (0, MAJOR)
    for a in jams['annotations']:
        if a['namespace'] == 'beat_position' and not beats:
            beats = [(d['time'], d['value']['position']) for d in a['data']]
        elif a['namespace'] == 'chord' and chords is None:  # the first is the lead sheet
            chords = [(d['time'], d['time'] + d['duration'], parse_chord(d['value'])) for d in a['data']]
        elif a['namespace'] == 'key_mode':
            name, mode = a['data'][0]['value'].split(':')
            key = (root_of(name), MINOR if mode == 'minor' else MAJOR)
    if len(beats) < 2 or not chords:
        raise ValueError(f'{path}: no beats or chords')
    beats.append((2 * beats[-1][0] - beats[-2][0], beats[-1][1] % 4 + 1))
    return beats, chords, key, jams['file_metadata']['duration']


def chord_at(chords, t):
    for start, end, chord in chords:
        if start <= t < end:
            return chord
    return chords[-1][2] if t >= chords[-1][0] else chords[0][2]


def at(beats, i, fraction):
    """Time of beat i plus a fraction of the way to beat i + 1"""
    return beats[i][0] + fraction * (beats[i + 1][0] - beats[i][0])


def note_near(pitch_class, low):
    """The MIDI note of a pitch class in [low, low + 12)"""
    return low + (pitch_class - low) % 12


# ------------------------------------------------------------------------------------------------------------------
# Parts: lists of (start, end, midi, velocity); drums have zero length


def drum_part(beats, style, rng):
    notes = []
    swing = 2 / 3  # the second eighth of a swung beat
    for i in range(len(beats) - 1):
        pos = beats[i][1]  # 1-4

        def hit(fraction, midi, velocity):
            notes.append((at(beats, i, fraction), None, midi, velocity + rng.randint(-8, 8)))

        if style == 'Rock':
            hit(0, HAT, 85), hit(0.5, HAT, 70)
            if pos in (1, 3):
                hit(0, KICK, 110)
            if pos == 3:
                hit(0.5, KICK, 95)
            if pos in (2, 4):
                hit(0, SNARE, 110)
        elif style == 'Funk':
            for f in (0, 0.25, 0.5, 0.75):
                hit(f, HAT, 80 if f == 0 else 60)
            if pos == 1:
                hit(0, KICK, 110), hit(0.75, KICK, 95)
            if pos == 3:
                hit(0.5, KICK, 100)
            if pos in (2, 4):
                hit(0, SNARE, 112)
            else:
                hit(0.75, SNARE, 45)  # ghost note
        elif style == 'BN':
            hit(0, HAT, 60), hit(0.5, HAT, 50)
            if pos in (1, 3):
                hit(0, KICK, 90)
            else:
                hit(0.5, KICK, 80)
            # 3-2 bossa clave on the side stick, over two bars
            bar = (i // 4) % 2
            clave = {0: [(1, 0), (2, 0.5), (4, 0)], 1: [(2, 0), (3, 0.5)]}[bar]
            for p, f in clave:
                if pos == p:
                    hit(f, SIDESTICK, 85)
        elif style == 'Jazz':
            hit(0, RIDE, 85)
            if pos in (2, 4):
                hit(swing, RIDE, 70), hit(0, PEDAL_HAT, 70)
            if pos == 1 and rng.random() < 0.5:
                hit(0, KICK, 60)
        else:  # SS
            hit(0, HAT, 70), hit(0.5, HAT, 55)
            if pos in (1, 3):
                hit(0, KICK, 95)
            if pos in (2, 4):
                hit(0, SNARE, 90)
    return notes


def bass_part(beats, chords, style, rng, root_only):
    """Root only: the root on beats 1 and 3. Otherwise a line for the style that ends each chord with a note that
    leads to the next root."""
    notes = []
    low = 28  # E1
    for i in range(len(beats) - 1):
        pos, t = beats[i][1], beats[i][0]
        root, quality = chord_at(chords, t + 0.01)
        nxt = chord_at(chords, beats[i + 1][0] + 0.01)[0]
        changes = nxt != root or beats[i + 1][1] == 1
        r = note_near(root, low)
        fifth = r + 7
        tones = [r + s for s in TONES[quality]]
        if root_only:
            if pos in (1, 3):  # a half note, cut at a chord change
                end = min(beats[min(i + 2, len(beats) - 1)][0], next_change(chords, t + 0.01))
                notes.append((t, end - 0.02, r, 100))
            continue
        approach = note_near(nxt, low) + rng.choice([-1, 1])  # a half step from the next root
        if approach < low:
            approach += 2
        if style == 'Jazz':  # walking quarters
            midi = r if pos == 1 else approach if pos == 4 and changes else rng.choice(tones[1:] + [r + 12])
            notes.append((t, beats[i + 1][0] - 0.03, midi, 95))
        elif style == 'BN':  # root on 1, fifth on the and of 2, fifth on 3, root on the and of 4
            pattern = {1: [(0, 1.5, r)], 2: [(0.5, 1.5, fifth)], 3: [(0, 1.0, fifth)], 4: [(0.5, 0.5, r)]}[pos]
            for f, length, midi in pattern:
                notes.append((at(beats, i, f), at(beats, i, f) + length * (beats[i + 1][0] - t) - 0.03, midi, 95))
        elif style == 'Funk':  # sixteenths with octaves and the seventh
            for f in (0, 0.5, 0.75):
                if rng.random() < (1.0 if f == 0 and pos == 1 else 0.6):
                    midi = rng.choice([r, r, r + 12, r + 10, fifth])
                    notes.append((at(beats, i, f), at(beats, i, f + 0.2), midi, 105))
        else:  # Rock, SS: eighths on the root, the fifth now and then, an approach before a change
            for f in (0, 0.5):
                midi = approach if f == 0.5 and pos == 4 and changes else (fifth if rng.random() < 0.15 else r)
                notes.append((at(beats, i, f), at(beats, i, f + 0.45), midi, 95))
    return notes


def keys_part(beats, chords, style, rng):
    """Voicings with extensions between C4 and C6, in a rhythm for the style"""
    notes = []
    rhythm = {
        'BN': {1: [(0, 1.0)], 2: [(0.5, 0.5)], 3: [], 4: [(0, 0.5), (0.5, 1.0)]},
        'Jazz': {1: [(0, 0.6)], 2: [(2 / 3, 0.8)], 3: [], 4: []},  # Charleston
        'Funk': {1: [(0.25, 0.2)], 2: [(0.5, 0.2)], 3: [(0.25, 0.2), (0.75, 0.2)], 4: [(0.5, 0.2)]},
        'Rock': {1: [(0, 3.9)], 2: [], 3: [], 4: []},  # organ, held for the bar
        'SS': {1: [(0, 1.9)], 2: [], 3: [(0, 1.9)], 4: []},
    }[style]
    for i in range(len(beats) - 1):
        pos, t = beats[i][1], beats[i][0]
        for f, length in rhythm[pos]:
            start = at(beats, i, f)
            root, quality = chord_at(chords, start + 0.01)
            end = min(start + length * (beats[i + 1][0] - t), next_change(chords, start)) - 0.02
            base = note_near(root, 48)  # C3-B3, voiced upwards
            for s in VOICINGS[quality]:
                midi = base + s
                while midi < 60:
                    midi += 12
                notes.append((start, end, midi, 70 + rng.randint(-6, 6)))
    return notes


def next_change(chords, t):
    for start, end, _ in chords:
        if start <= t < end:
            return end
    return t + 10.0


def melody_part(beats, chords, key, rng):
    """One note per beat or two, between G4 and C6: a chord tone on beats 1 and 3, any note of the key elsewhere
    (often outside the chord), and rests"""
    notes = []
    key_root, scale = key
    pitch = 72
    i = 0
    while i < len(beats) - 2:
        pos, t = beats[i][1], beats[i][0]
        length = rng.choice([1, 1, 2])
        if rng.random() < 0.2:  # rest
            i += length
            continue
        root, quality = chord_at(chords, t + 0.01)
        if pos in (1, 3):
            classes = [(root + s) % 12 for s in TONES[quality]]
        else:
            classes = [(key_root + s) % 12 for s in scale]
        candidates = [m for m in range(67, 85) if m % 12 in classes]
        pitch = min(candidates, key=lambda m: abs(m - pitch) + rng.random() * 4)
        end = beats[min(i + length, len(beats) - 1)][0] - 0.04
        notes.append((t, end, pitch, 85 + rng.randint(-8, 8)))
        i += length
    return notes


def parts(beats, chords, key, style, seed):
    rng = random.Random(seed)
    return {
        'drums': drum_part(beats, style, rng),
        'bassroot': bass_part(beats, chords, style, rng, root_only=True),
        'bass': bass_part(beats, chords, style, rng, root_only=False),
        'keys': keys_part(beats, chords, style, rng),
        'melody': melody_part(beats, chords, key, rng),
    }


# ------------------------------------------------------------------------------------------------------------------
# Rendering and mixing (numpy and pyfluidsynth)


def render(notes, part, style, soundfont, samples):
    """One part, mono float"""
    import fluidsynth
    import numpy as np

    synth = fluidsynth.Synth(samplerate=float(RATE))
    font = synth.sfload(str(soundfont))
    channel = 9 if part == 'drums' else 0
    bass, keys, lead = PROGRAMS[style]
    program = {'drums': 0, 'bass': bass, 'bassroot': bass, 'keys': keys, 'melody': lead}[part]
    synth.program_select(channel, font, 128 if part == 'drums' else 0, program)
    events = []
    for start, end, midi, velocity in notes:
        events.append((start, 1, midi, max(1, min(127, velocity))))
        if end is not None:
            events.append((end, 0, midi, 0))
    events.sort()
    out, done = [], 0
    for t, on, midi, velocity in events:
        n = min(int(round(t * RATE)), samples) - done
        if n > 0:
            out.append(synth.get_samples(n))
            done += n
        if on:
            synth.noteon(channel, midi, velocity)
        else:
            synth.noteoff(channel, midi)
    if samples > done:
        out.append(synth.get_samples(samples - done))
    synth.delete()
    stereo = np.concatenate(out).astype(np.float32).reshape(-1, 2) / 32768.0
    return stereo.mean(axis=1)[:samples]


def rms(x):
    import numpy as np
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64)))) if len(x) else 0.0


def mix(guitar, backing, gain_db):
    """The guitar as recorded plus the backing scaled so that guitar RMS / backing RMS = gain_db. Scaled down
    together only if it would clip; returns the mix and that scale."""
    import numpy as np
    level = rms(guitar) / (rms(backing) * 10 ** (gain_db / 20)) if rms(backing) > 0 else 0.0
    out = guitar + level * backing
    peak = float(np.max(np.abs(out))) if len(out) else 0.0
    scale = 0.99 / peak if peak > 0.99 else 1.0
    return out * scale, scale


def read_wav(path):
    import numpy as np
    with wave.open(str(path)) as w:
        if w.getsampwidth() != 2 or w.getframerate() != RATE:
            raise ValueError(f'{path}: expected 16-bit {RATE} Hz')
        x = np.frombuffer(w.readframes(w.getnframes()), dtype='<i2').astype(np.float32) / 32768.0
        return x.reshape(-1, w.getnchannels()).mean(axis=1)


def write_wav(path, x):
    import numpy as np
    with wave.open(str(path), 'wb') as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype('<i2').tobytes())


def link(target, path):
    if path.is_symlink() or path.exists():
        path.unlink()
    path.symlink_to(os.path.relpath(target, path.parent))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('songs', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--pattern', default='*', help="recordings to use, e.g. '04_*'")
    p.add_argument('--levels', nargs='+', default=LEVELS, choices=LEVELS)
    p.add_argument('--gains', type=float, nargs='+', default=[0.0, -6.0], help='guitar over backing, dB RMS')
    p.add_argument('--soundfont', type=Path, default=Path('/usr/share/sounds/sf2/FluidR3_GM.sf2'))
    a = p.parse_args()
    wavs = sorted(w for w in a.songs.glob(a.pattern + '_mic.wav') if w.with_name(w.name[:-8] + '.jams').exists())
    if not wavs:
        sys.exit(f'no SONG_mic.wav with a SONG.jams in {a.songs}')
    if not a.soundfont.exists():
        sys.exit(f'no SoundFont at {a.soundfont} (Debian/Ubuntu: apt install fluid-soundfont-gm)')
    (a.out / 'clean').mkdir(parents=True, exist_ok=True)
    for wav in wavs:
        song = wav.name[:-8]
        jams = wav.with_name(song + '.jams')
        link(wav, a.out / 'clean' / wav.name)
        link(jams, a.out / 'clean' / jams.name)
        beats, chords, key, _ = read_song(jams)
        style = style_of(song)
        guitar = read_wav(wav)
        notes = parts(beats, chords, key, style, seed=song)
        needed = sorted({part for level in a.levels for part in PARTS[level]})
        stems = {part: render(notes[part], part, style, a.soundfont, len(guitar)) for part in needed}
        scales = []
        for level in a.levels:
            backing = sum(stems[part] for part in PARTS[level])
            for gain in a.gains:
                folder = a.out / f'{level}_{gain:+g}dB'
                folder.mkdir(exist_ok=True)
                out, scale = mix(guitar, backing, gain)
                write_wav(folder / wav.name, out)
                link(jams, folder / jams.name)
                scales.append(scale)
        print(f'{song}: {style}, {len(beats) - 1} beats, {len(chords)} chords'
              + (f', scaled down to {min(scales):.2f} to avoid clipping' if min(scales) < 1 else ''), flush=True)


if __name__ == '__main__':
    main()
