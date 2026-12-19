#!/usr/bin/env python3
"""Make the sample bank of the GUI's piano (core/PianoSynth) from the Salamander Grand Piano V3 samples.

Keeps what render_midi.py uses, reduced so that the app loads it in a moment and holds it in memory:
  - the 30 regions (a sample every 3 semitones; neighbouring keys by resampling), mono, 48 kHz;
  - every other velocity layer (2, 4, ..., 16; each covering its own and the layer below's velocities);
  - each sample cut at --seconds (default 6) with a 0.5 s fade, stored as 16-bit integers;
  - per sample the onset index (first point at -20 dB of the peak, as in render_midi.py).

Format (OUT, e.g. models/piano.bank): the line "HSPIANO 1", "rate 48000", then "region LOKEY HIKEY CENTER
RELEASE_S" per region, "layer LOVEL HIVEL" per layer, then per region and layer the line
"sample REGION LAYER ONSET LENGTH" followed by LENGTH int16 little-endian values, then "end".

Usage: make_piano_bank.py OUT [--salamander DIR] [--seconds 6]
"""
import argparse
import os
import sys

import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from render_midi import FS, ONSET_DB, parse_salamander  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('out')
    p.add_argument('--salamander', default=os.path.expanduser('~/datasets/SalamanderGrandPiano'))
    p.add_argument('--seconds', type=float, default=6.0)
    a = p.parse_args()

    regions, layers = parse_salamander(a.salamander)
    layers = sorted(layers)  # (lovel, hivel, layer number)
    kept = []  # (lovel, hivel, layer number): layer 2k covers layers 2k-1 and 2k
    for i in range(1, len(layers), 2):
        kept.append((layers[i - 1][0], layers[i][1], layers[i][2]))
    length_max = int(a.seconds * FS)
    fade = int(0.5 * FS)
    with open(a.out, 'wb') as f:
        f.write(b'HSPIANO 1\n')
        f.write(f'rate {FS}\n'.encode())
        for lo, hi, center, _, release in regions:
            f.write(f'region {lo} {hi} {center} {release}\n'.encode())
        for lo, hi, _ in kept:
            f.write(f'layer {lo} {hi}\n'.encode())
        total = 0
        for r, (_, _, _, stem, _) in enumerate(regions):
            for l, (_, _, number) in enumerate(kept):
                x, fs = sf.read(os.path.join(a.salamander, 'Samples', f'{stem}v{number}.flac'), dtype='float32')
                if fs != FS:
                    sys.exit(f'sample rate {fs} != {FS}')
                x = x.mean(axis=1) if x.ndim > 1 else x
                peak = float(np.abs(x).max())
                onset = int(np.argmax(np.abs(x) > peak * 10 ** (ONSET_DB / 20)))
                x = x[:length_max].copy()
                if len(x) == length_max:
                    x[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
                q = np.clip(np.round(x * 32767.0), -32768, 32767).astype('<i2')
                f.write(f'sample {r} {l} {onset} {len(q)}\n'.encode())
                f.write(q.tobytes())
                total += len(q)
        f.write(b'end\n')
    print(f'{a.out}: {len(regions)} regions x {len(kept)} layers, {total * 2 / 1e6:.0f} MB of samples')


if __name__ == '__main__':
    sys.exit(main())
