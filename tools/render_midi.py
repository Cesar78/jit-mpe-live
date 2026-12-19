#!/usr/bin/env python3
"""Render a piano MIDI file (e.g. MAESTRO) with the Salamander Grand Piano samples.

The point is exact onset ground truth for latency measurements: every note's sample is
placed so that its onset (first point at -20 dB of the sample's peak) falls exactly on the
MIDI note-on time. The quieter attack transient before that point is kept.

Simplified SFZ playback of "Salamander Grand Piano V3" (natural tuning):
  - 16 velocity layers, samples every 3 semitones; neighbouring keys by resampling
    (linear interpolation, at most one semitone of shift)
  - note-off, or pedal-up while the key is up: exponential release to -60 dB in
    `ampeg_release` (1 s, or 3-4 s for the undamped top keys, as in the SFZ)
  - sustain pedal (CC64 >= 64) holds released notes
  - re-striking a sounding key fades the old voice out in 0.5 s (note_polyphony=1)
  - not modelled: release/hammer/pedal noise samples, string resonance, soft and
    sostenuto pedals, velocity tracking inside a layer

Writes a mono 48 kHz WAV and a CSV of notes:
  onset_s, offset_s (key up), offset_pedal_s (key up extended by the sustain pedal),
  midi, velocity

Usage:
  render_midi.py <in.midi> <out.wav> [--salamander DIR] [--labels out.csv]
"""

import argparse
import csv
import os
import re
import sys

import mido
import numpy as np
import soundfile as sf

FS = 48000
ONSET_DB = -20.0
DAMPED_RELEASE_S = 1.0  # SFZ default: ampeg_release_oncc72=2 at cc72 = 0.5
RESTRIKE_FADE_S = 0.5   # SFZ off_time
PEDAL_THRESHOLD = 64


def parse_salamander(root):
    """Regions (lokey, hikey, keycenter, sample stem, release) and velocity layers."""
    regions = []
    with open(os.path.join(root, "Data", "region.txt")) as f:
        for line in f:
            m = re.search(r"lokey=(\d+) hikey=(\d+) pitch_keycenter=(\d+) sample=(\S+?)\$VEL", line)
            if not m:
                continue
            release = re.search(r"ampeg_release=(\d+(?:\.\d+)?)", line)
            regions.append((int(m[1]), int(m[2]), int(m[3]), m[4],
                            float(release[1]) if release else DAMPED_RELEASE_S))
    layers = []
    with open(os.path.join(root, "Data", "notes.txt")) as f:
        for line in f:
            m = re.search(r"vel_(\d+)\.txt\" lovel=(\d+) hivel=(\d+)", line)
            if m:
                layers.append((int(m[2]), int(m[3]), int(m[1])))
    if len(regions) != 30 or len(layers) != 16:
        sys.exit(f"unexpected Salamander layout: {len(regions)} regions, {len(layers)} layers")
    return regions, layers


def read_notes(path):
    """Notes from a MIDI file, with key-up and pedal-extended offsets, in seconds."""
    events = []  # (time, kind, a, b)
    t = 0.0
    for msg in mido.MidiFile(path):
        t += msg.time
        if msg.type == "note_on" and msg.velocity > 0:
            events.append((t, "on", msg.note, msg.velocity))
        elif msg.type in ("note_off", "note_on"):
            events.append((t, "off", msg.note, 0))
        elif msg.type == "control_change" and msg.control == 64:
            events.append((t, "pedal", msg.value >= PEDAL_THRESHOLD, 0))

    notes = []
    sounding = {}  # key -> note dict (only the latest strike of a key)
    pedal = False
    for t, kind, a, b in events:
        if kind == "on":
            if a in sounding:  # re-strike: the old note ends now
                old = sounding.pop(a)
                old["offset_pedal"] = t
                old.setdefault("offset", t)
            note = {"onset": t, "midi": a, "velocity": b}
            notes.append(note)
            sounding[a] = note
        elif kind == "off":
            note = sounding.get(a)
            if note is not None and "offset" not in note:
                note["offset"] = t
                if not pedal:
                    note["offset_pedal"] = t
                    del sounding[a]
        else:
            pedal = a
            if not pedal:  # pedal up: every released note now ends
                for key in [k for k, n in sounding.items() if "offset" in n]:
                    sounding.pop(key)["offset_pedal"] = t
    for note in sounding.values():  # still sounding at the end
        note.setdefault("offset", t)
        note["offset_pedal"] = t
    return notes


class Sampler:
    def __init__(self, root):
        self.root = root
        self.regions, self.layers = parse_salamander(root)
        self._cache = {}

    def region_for(self, key):
        for lo, hi, center, stem, release in self.regions:
            if lo <= key <= hi:
                return center, stem, release
        return None

    def layer_for(self, velocity):
        for lo, hi, layer in self.layers:
            if lo <= velocity <= hi:
                return layer
        return self.layers[-1][2]

    def voice(self, key, velocity):
        """(mono sample shifted to key, onset index, release seconds), cached."""
        region = self.region_for(key)
        if region is None:
            return None
        center, stem, release = region
        layer = self.layer_for(velocity)
        cache_key = (key, layer)
        if cache_key not in self._cache:
            x, fs = sf.read(os.path.join(self.root, "Samples", f"{stem}v{layer}.flac"), dtype="float32")
            if fs != FS:
                sys.exit(f"sample rate {fs} != {FS}")
            x = x.mean(axis=1) if x.ndim > 1 else x
            ratio = 2.0 ** ((key - center) / 12.0)  # read speed
            if ratio != 1.0:
                pos = np.arange(0, len(x) - 1, ratio)
                x = np.interp(pos, np.arange(len(x)), x).astype(np.float32)
            peak = float(np.abs(x).max())
            onset = int(np.argmax(np.abs(x) > peak * 10 ** (ONSET_DB / 20)))
            self._cache[cache_key] = (x, onset, release)
        return self._cache[cache_key]


def render(notes, sampler, tail_s=2.0):
    end = max(n["offset_pedal"] for n in notes) + tail_s + 5.0
    out = np.zeros(int(end * FS) + FS, dtype=np.float32)
    # Next strike of the same key, for the re-strike fade
    next_strike = {}
    for note in sorted(notes, key=lambda n: n["onset"], reverse=True):
        note["next_strike"] = next_strike.get(note["midi"])
        next_strike[note["midi"]] = note["onset"]

    skipped = 0
    for note in notes:
        v = sampler.voice(note["midi"], note["velocity"])
        if v is None:
            skipped += 1
            continue
        x, onset_index, release = v
        start = int(round(note["onset"] * FS)) - onset_index  # onset lands on note-on
        stop_t = note["offset_pedal"]
        fade = release
        if note["next_strike"] is not None and note["next_strike"] <= stop_t:
            stop_t, fade = note["next_strike"], RESTRIKE_FADE_S
        stop = int(round(stop_t * FS)) - start  # release start, in sample positions
        length = min(len(x), stop + int(fade * FS))
        seg = x[:length].copy()
        if stop < length:  # exponential release to -60 dB in `fade` seconds
            n = np.arange(length - max(stop, 0))
            seg[max(stop, 0):] *= np.exp(-n * np.log(1000.0) / (fade * FS)).astype(np.float32)
        a = max(start, 0)
        seg = seg[a - start:]
        out[a:a + len(seg)] += seg[:len(out) - a]

    last = np.nonzero(np.abs(out) > 1e-6)[0]
    out = out[: (last[-1] + 1 if len(last) else 0)]
    return out, skipped


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("midi")
    parser.add_argument("wav")
    parser.add_argument("--salamander", default=os.path.expanduser("~/datasets/SalamanderGrandPiano"))
    parser.add_argument("--labels", help="CSV of notes (default: <wav>.notes.csv)")
    args = parser.parse_args()

    notes = read_notes(args.midi)
    audio, skipped = render(notes, Sampler(args.salamander))
    gain = 0.89 / max(float(np.abs(audio).max()), 1e-9)  # peak at -1 dBFS
    sf.write(args.wav, audio * gain, FS, subtype="PCM_24")

    labels = args.labels or os.path.splitext(args.wav)[0] + ".notes.csv"
    with open(labels, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["onset_s", "offset_s", "offset_pedal_s", "midi", "velocity"])
        for n in sorted(notes, key=lambda n: (n["onset"], n["midi"])):
            w.writerow([f"{n['onset']:.6f}", f"{n['offset']:.6f}", f"{n['offset_pedal']:.6f}",
                        n["midi"], n["velocity"]])
    print(f"{os.path.basename(args.midi)}: {len(notes)} notes ({skipped} outside the piano range), "
          f"{len(audio) / FS:.1f} s, gain {20 * np.log10(gain):+.1f} dB -> {args.wav}")


if __name__ == "__main__":
    main()
