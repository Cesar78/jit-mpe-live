#!/usr/bin/env python3
"""Writes 12 s of synthetic plucked chords (48 kHz WAV) to compare the C++ port with JIT-MPE's Python code on, so that
the comparison (tools/export_released.py --reference, then jit_test) needs no recording.

Usage: make_reference_audio.py OUT.wav
"""
import sys

import numpy as np
import soundfile

RATE = 48000

rng = np.random.default_rng(0)
audio = np.zeros(RATE * 12)
t = np.arange(int(RATE * 1.2)) / RATE
for k in range(22):
    start = int((0.5 + 0.5 * k) * RATE)
    for midi in rng.choice(np.arange(36, 84), 3, replace=False):
        f0 = 440 * 2 ** ((midi - 69) / 12)
        note = sum(np.sin(2 * np.pi * f0 * h * t) / h ** 1.5 for h in range(1, 9) if f0 * h < RATE / 2)
        note = 0.08 * note * np.exp(-3 * t) * np.minimum(1, t / 0.004)
        audio[start:start + len(note)] += note[:len(audio) - start]
soundfile.write(sys.argv[1], audio, RATE, subtype='PCM_16')
