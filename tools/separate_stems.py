#!/usr/bin/env python3
"""Splits mixes with Demucs htdemucs_6s (MIT; its stems: drums, bass, other, vocals, guitar, piano) and keeps some.

--keep guitar (the default) writes the guitar stem; --drop drums writes the sum of every stem but the drums (the
chords the whole band plays, without the drums' noise and attacks). For every FOLDER given, writes FOLDER_SUFFIX/
(_guitar, _nodrums...) with the result for each SONG_mic.wav (mono, 16-bit, the file's rate) and a link to each
SONG.jams, so tools/evaluate_chords.py scores it unchanged. Prints how long the separation took against the audio.

With --output, the input is one WAV file and the result goes to OUTPUT (written to OUTPUT.part, then renamed, so an
interrupted run leaves no OUTPUT). The app's Remove drums option runs it this way.

Needs PyTorch and Demucs (pip install torch demucs); the weights (~80 MB) download on first use.

  python3 tools/separate_stems.py songs/mixes/band_+0dB --drop drums
  python3 tools/separate_stems.py song.wav --drop drums --output song-nodrums.wav --threads 6 --nice 10
"""

import argparse
import os
import sys
import time
import wave
from pathlib import Path


def read_wav(path):
    """Mono float and the rate, from 16-, 24- or 32-bit PCM or 32- or 64-bit float WAV (channels averaged)"""
    import numpy as np
    data = Path(path).read_bytes()
    if data[:4] != b'RIFF' or data[8:12] != b'WAVE':
        raise ValueError(f'{path}: not a WAV file')
    fmt = samples = None
    i = 12
    while i + 8 <= len(data):
        tag, size = data[i:i + 4], int.from_bytes(data[i + 4:i + 8], 'little')
        body = data[i + 8:i + 8 + size]
        if tag == b'fmt ':
            fmt = body
        elif tag == b'data':
            samples = body
        i += 8 + size + (size & 1)
    if fmt is None or samples is None:
        raise ValueError(f'{path}: no format or data')
    kind, channels = int.from_bytes(fmt[0:2], 'little'), int.from_bytes(fmt[2:4], 'little')
    rate, bits = int.from_bytes(fmt[4:8], 'little'), int.from_bytes(fmt[14:16], 'little')
    if kind == 0xFFFE and len(fmt) >= 26:  # WAVE_FORMAT_EXTENSIBLE: the real format is in the sub-format
        kind = int.from_bytes(fmt[24:26], 'little')
    usable = len(samples) // (channels * bits // 8) * channels * bits // 8
    samples = samples[:usable]
    if kind == 1 and bits == 16:
        x = np.frombuffer(samples, dtype='<i2').astype(np.float32) / 32768.0
    elif kind == 1 and bits == 24:
        b = np.frombuffer(samples, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        x = ((b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)) << 8 >> 8).astype(np.float32) / 8388608.0
    elif kind == 1 and bits == 32:
        x = np.frombuffer(samples, dtype='<i4').astype(np.float32) / 2147483648.0
    elif kind == 3 and bits in (32, 64):
        x = np.frombuffer(samples, dtype='<f4' if bits == 32 else '<f8').astype(np.float32)
    else:
        raise ValueError(f'{path}: unsupported WAV format {kind}, {bits} bits')
    return x.reshape(-1, channels).mean(axis=1), rate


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
    p.add_argument('folders', type=Path, nargs='+', help='folders of SONG_mic.wav files, or one WAV file with --output')
    which = p.add_mutually_exclusive_group()
    which.add_argument('--keep', nargs='+', metavar='STEM', help='stems to write, summed (default: guitar)')
    which.add_argument('--drop', nargs='+', metavar='STEM', help='stems to leave out of the sum')
    p.add_argument('--model', default='htdemucs_6s')
    p.add_argument('--threads', type=int, default=0, help='PyTorch threads (0: its default)')
    p.add_argument('--nice', type=int, default=0, help='lower the priority by this much (POSIX), e.g. 10')
    p.add_argument('--output', type=Path, help='with one WAV file as input: where to write the result')
    a = p.parse_args()
    if a.output and (len(a.folders) != 1 or not a.folders[0].is_file()):
        p.error('--output needs one WAV file as input')
    if a.nice and hasattr(os, 'nice'):
        os.nice(a.nice)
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
    if a.output:
        x, rate = read_wav(a.folders[0])
        start = time.perf_counter()
        y = separate(model, x, rate, stems)
        part = a.output.with_name(a.output.name + '.part')
        write_wav(part, y, rate)
        os.replace(part, a.output)
        print(f'{a.output}: {len(x) / rate:.1f} s of audio in {time.perf_counter() - start:.1f} s', flush=True)
        return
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
