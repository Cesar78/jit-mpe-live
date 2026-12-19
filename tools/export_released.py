#!/usr/bin/env python3
"""Export JIT-MPE's released model S (github.com/Frieve-A/jit-mpe, weights/S-s<k>.safetensors) for the C++ app,
and optionally a reference computed with JIT-MPE's own Python code for tests/jit_test.cpp.

Weights file (OUT_DIR/S-s<k>.hsnet): the line "HSNET 1", then per tensor a line "name ndim d0 d1 ..." followed by
its float32 little-endian data, then the line "end". It holds the stage-2 state dict without the unused auxiliary
head: the presence part and the onset heads (onset_weight [88, 64, 3], onset_bias [88, 3]; the paper uses them only
as a training aid, but on piano they find note starts best; see README.md),
the model's fixed index tables (meta.harmonic_bands, meta.offsets, meta.dilations, meta.delays, meta.onset_delays)
and the released decision biases meta.bias [88, heads] (jit_mpe.weights.bias_matrix: a note is on when
logit + bias >= 0). --no-onsets leaves the onset heads out (the earlier files).

Reference (--reference AUDIO): the audio read as jit_mpe.infer.read_audio does (mono, resampled to 44.1 kHz with
soxr), cut to --seconds, and with JIT-MPE's code:
  PREFIX.audio.npy     float32 [S]            the 44.1 kHz input
  PREFIX.features.npy  float32 [T, 4, 300]    Frontend().clip(audio): row t ends at sample (t + 1) * 882
  PREFIX.silent.npy    uint8   [T]            deadline.analyse's silence flags (short-window variance < FLOOR)
  PREFIX.logits.npy    float32 [T, 88, heads] the presence logits of model(features) (causal, zero initial state)
  PREFIX.onset_logits.npy float32 [T, 88, 3]  its onset logits
  PREFIX.onsets.npy    float32 [N, 3]         note starts picked from them (head index, frame of the peak, note) with
                                              causal peak picking (peaks() below) at threshold 0.5
  PREFIX.input.npy     float32 [S']           the file's own samples (mono, same length in seconds), for the live
                                              path's test (C++ resampler instead of soxr); its rate in
                                              PREFIX.input_rate.txt

Usage: export_released.py OUT_DIR [--seeds 1 3 5] [--reference AUDIO --seconds 20 --prefix OUT_DIR/ref]
"""
import argparse
import os
import sys

import numpy as np
import torch

from jit_mpe.eval import deadline
from jit_mpe.frontend import Frontend
from jit_mpe.infer import read_audio
from jit_mpe.models import ONSET_DELAYS, HarmonicEncoder
from jit_mpe.weights import load


def write(path, tensors):
    with open(path, 'wb') as f:
        f.write(b'HSNET 1\n')
        for name, t in tensors.items():
            a = np.ascontiguousarray(np.asarray(t, dtype='<f4'))
            f.write(f'{name} {a.ndim} {" ".join(str(d) for d in a.shape)}\n'.encode())
            f.write(a.tobytes())
        f.write(b'end\n')


def peaks(probability, threshold=0.5, refractory=3):
    """Causal peak picking (no burn-in): frames r >= 1 with p[r] >= threshold, p[r] >= p[r - 1],
    p[r] > p[r + 1], more than `refractory` frames after the previous start of the note -> [(r, note)]."""
    out = []
    for n in range(probability.shape[1]):
        x, last = probability[:, n], -1000
        for r in range(1, len(x) - 1):
            if x[r] >= threshold and x[r] >= x[r - 1] and x[r] > x[r + 1] and r - last > refractory:
                out.append((r, n))
                last = r
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('out_dir')
    p.add_argument('--seeds', type=int, nargs='+', default=[1, 3, 5])
    p.add_argument('--reference', help='audio file for the test reference (seed: the first of --seeds)')
    p.add_argument('--seconds', type=float, default=20.0)
    p.add_argument('--prefix', help='reference output prefix (default OUT_DIR/ref)')
    p.add_argument('--no-onsets', action='store_true', help='leave the onset heads out')
    a = p.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    for seed in a.seeds:
        system = load('S', seed)
        model = system.model
        if tuple(model.channels) != (2, 3):
            sys.exit(f'model S reads channels {model.channels}, expected (2, 3)')
        enc = model.encoder
        tensors = {k: v.detach().numpy() for k, v in model.state_dict().items()
                   if 'unused' not in k and not (a.no_onsets and k.startswith('onset'))}
        if not a.no_onsets:
            tensors['meta.onset_delays'] = np.array(ONSET_DELAYS, np.float32)
        tensors['meta.harmonic_bands'] = np.array(enc.harmonic_bands, np.float32)
        tensors['meta.offsets'] = np.array(HarmonicEncoder.OFFSETS, np.float32)
        tensors['meta.dilations'] = np.array(HarmonicEncoder.DILATIONS, np.float32)
        tensors['meta.delays'] = np.array(model.delays, np.float32)
        tensors['meta.bias'] = system.bias.numpy().astype(np.float32)
        path = os.path.join(a.out_dir, f'S-s{seed}.hsnet')
        write(path, tensors)
        print(f'{path}: {len(tensors)} tensors, {sum(np.asarray(t).size for t in tensors.values())} values')

    if a.reference:
        prefix = a.prefix or os.path.join(a.out_dir, 'ref')
        system = load('S', a.seeds[0])
        audio = read_audio(a.reference)[:int(a.seconds * 44100)].astype(np.float32)
        frontend = Frontend()
        with torch.no_grad():
            x, _, silent = deadline.analyse(audio, frontend)
            presence, onset = system.model(torch.from_numpy(x)[None])
        np.save(prefix + '.audio.npy', audio)
        np.save(prefix + '.features.npy', x.astype(np.float32))
        np.save(prefix + '.silent.npy', silent.astype(np.uint8))
        np.save(prefix + '.logits.npy', presence[0].numpy().astype(np.float32))
        onset = onset[0].numpy().astype(np.float32)
        np.save(prefix + '.onset_logits.npy', onset)
        picked = [(k, r, n) for k in range(onset.shape[2]) for r, n in peaks(1 / (1 + np.exp(-onset[:, :, k])))]
        np.save(prefix + '.onsets.npy', np.array(picked, np.float32).reshape(-1, 3))
        import soundfile
        raw, rate = soundfile.read(a.reference, dtype='float32', always_2d=True)
        np.save(prefix + '.input.npy', raw.mean(1)[:int(a.seconds * rate)].astype(np.float32))
        with open(prefix + '.input_rate.txt', 'w') as f:
            f.write(f'{rate}\n')
        print(f'reference: {len(audio)} samples, {len(x)} frames ({silent.sum()} silent), {len(picked)} onsets '
              f'-> {prefix}.*.npy')


if __name__ == '__main__':
    sys.exit(main())
