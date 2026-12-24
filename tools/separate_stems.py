#!/usr/bin/env python3
"""Splits mixes with Demucs htdemucs_6s (MIT; its stems: drums, bass, other, vocals, guitar, piano) and keeps some.

--keep guitar (the default) writes the guitar stem; --drop drums writes the sum of every stem but the drums (the
chords the whole band plays, without the drums' noise and attacks). For every FOLDER given, writes FOLDER_SUFFIX/
(_guitar, _nodrums...) with the result for each SONG_mic.wav (mono, 16-bit, the file's rate) and a link to each
SONG.jams, so tools/evaluate_chords.py scores it unchanged. Prints how long the separation took against the audio.

Needs PyTorch and Demucs (pip install torch demucs); the weights (~80 MB) download on first use.

  python3 tools/separate_stems.py songs/mixes/band_+0dB --drop drums
"""

import argparse
import os
import sys
import time
import wave
from pathlib import Path


def read_wav(path):
    import numpy as np
    with wave.open(str(path)) as w:
        if w.getsampwidth() != 2:
            raise ValueError(f'{path}: expected 16-bit')
        x = np.frombuffer(w.readframes(w.getnframes()), dtype='<i2').astype(np.float32) / 32768.0
        return x.reshape(-1, w.getnchannels()).mean(axis=1), w.getframerate()


def write_wav(path, x, rate):
    import numpy as np
    with wave.open(str(path), 'wb') as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype('<i2').tobytes())


def separate(model, x, rate, stems):
    """Mono float at rate -> the sum of the stems, mono float at rate. Normalised as demucs.separate does."""
    import torch
    import torchaudio.functional as F
    from demucs.apply import apply_model

    wav = torch.from_numpy(x)[None]
    if rate != model.samplerate:
        wav = F.resample(wav, rate, model.samplerate)
    wav = wav.expand(model.audio_channels, -1)
    ref = wav.mean(0)
    mean, std = ref.mean(), ref.std() + 1e-8
    with torch.no_grad():
        out = apply_model(model, ((wav - mean) / std)[None], shifts=0, split=True, overlap=0.25, progress=False)[0]
    y = sum(out[model.sources.index(stem)] for stem in stems) * std + mean
    y = y.mean(0)
    if rate != model.samplerate:
        y = F.resample(y[None], model.samplerate, rate)[0]
    return y.numpy()[:len(x)]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('folders', type=Path, nargs='+')
    which = p.add_mutually_exclusive_group()
    which.add_argument('--keep', nargs='+', metavar='STEM', help='stems to write, summed (default: guitar)')
    which.add_argument('--drop', nargs='+', metavar='STEM', help='stems to leave out of the sum')
    p.add_argument('--model', default='htdemucs_6s')
    p.add_argument('--threads', type=int, default=0, help='PyTorch threads (0: its default)')
    a = p.parse_args()
    import torch
    from demucs.pretrained import get_model

    if a.threads:
        torch.set_num_threads(a.threads)
    model = get_model(a.model)
    model.eval()
    asked = a.keep or a.drop or ['guitar']
    unknown = [s for s in asked if s not in model.sources]
    if unknown:
        sys.exit(f'{a.model} has no {", ".join(unknown)} stem: {model.sources}')
    stems = [s for s in model.sources if s not in a.drop] if a.drop else asked
    suffix = '_no' + '_no'.join(a.drop) if a.drop else '_' + '_'.join(asked)
    audio = busy = 0.0
    for folder in a.folders:
        out = folder.with_name(folder.name + suffix)
        out.mkdir(exist_ok=True)
        for wav in sorted(folder.glob('*_mic.wav')):
            jams = wav.with_name(wav.name[:-8] + '.jams')
            x, rate = read_wav(wav)
            start = time.perf_counter()
            y = separate(model, x, rate, stems)
            took = time.perf_counter() - start
            write_wav(out / wav.name, y, rate)
            if jams.exists():
                link = out / jams.name
                if link.is_symlink() or link.exists():
                    link.unlink()
                link.symlink_to(os.path.relpath(jams.resolve(), out))
            audio += len(x) / rate
            busy += took
            print(f'{out.name}/{wav.name}: {len(x) / rate:.1f} s of audio in {took:.1f} s', flush=True)
    if audio:
        print(f'total: {audio:.0f} s of audio in {busy:.0f} s ({busy / audio:.2f} x real time)')


if __name__ == '__main__':
    main()
