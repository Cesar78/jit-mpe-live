#!/usr/bin/env python3
"""Chord accuracy of the app on GuitarSet recordings.

For every SONG_mic.wav with a SONG.jams beside it, runs build/chord_timeline (the app's own engine and default
settings) and compares what the app would show, when it would show it, with GuitarSet's chords. No latency is
subtracted: while the old chord is still on screen after a change, the app counts as wrong.

  right chord  share of the time the right major or minor chord is shown, against the lead sheet the player was given.
               A seventh counts as its major chord. Half-diminished chords are left out: the app cannot name them.
  root         share of the time with the right root, all chords included
  found        share of the lead sheet's chords (major or minor) shown at some point while they last
  delay        median time from a chord's start until it is shown, over the chords found
  changes      chord changes shown / chord changes in the lead sheet
Three methods:
  app          the app
  true notes   the app's chord choice, given GuitarSet's annotated notes in place of the detected ones
  one chord    the best single chord shown throughout: what a useless but lucky display would get

Accuracies over a set are weighted by duration. The interval is a 95% bootstrap over recordings.

Usage: evaluate_chords.py SONGS_DIR [--models models/S-s1.hsnet ...] [--tool build/chord_timeline] [--jobs 4]
                          [--pattern '04_*'] [--markdown]
Needs only Python's standard library.
"""
import argparse
import json
import os
import random
import statistics
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOTS = {'C': 0, 'D': 2, 'E': 4, 'F': 5, 'G': 7, 'A': 9, 'B': 11}


def root_of(name):
    """'C#' -> 1, 'Bb' -> 10"""
    return (ROOTS[name[0]] + name.count('#') - name[1:].count('b')) % 12


def reference_chord(label):
    """'F#:7' -> (6, 'maj'); a quality the app cannot name gives (root, None)"""
    name, quality = label.split(':')
    return root_of(name), {'maj': 'maj', '7': 'maj', 'min': 'min'}.get(quality)


def shown_chord(name):
    """'F#m' -> (6, 'min')"""
    minor = name.endswith('m')
    return root_of(name.rstrip('m7')), 'min' if minor else 'maj'


def read_jams(path):
    jams = json.loads(path.read_text(encoding='utf-8'))
    notes, chords = [], None
    for a in jams['annotations']:
        if a['namespace'] == 'note_midi':
            notes += [(d['time'], d['time'] + d['duration'], round(d['value'])) for d in a['data']]
        elif a['namespace'] == 'chord' and chords is None:  # the first is the lead sheet, the second as performed
            chords = [(d['time'], d['time'] + d['duration'], reference_chord(d['value'])) for d in a['data']]
    return chords, sorted(notes), jams['file_metadata']['duration']


def timeline(command):
    """The chords shown: [(time, chord)]"""
    run = subprocess.run([str(c) for c in command], capture_output=True, text=True)
    if run.returncode:
        raise RuntimeError(f'{command}: {run.stderr.strip()}')
    return [(float(t), shown_chord(name)) for t, name, _ in (line.split('\t') for line in run.stdout.splitlines())]


def merged(segments):
    """Neighbouring segments with the same chord joined (the lead sheet repeats some)"""
    out = []
    for start, end, chord in segments:
        if out and out[-1][2] == chord and abs(out[-1][1] - start) < 0.01:
            out[-1] = (out[-1][0], end, chord)
        else:
            out.append((start, end, chord))
    return out


def score(chords, shown):
    """Seconds right and judged, per measure, and the chords' delays"""
    chords = merged(chords)
    stop = chords[-1][1]
    spans = [(t, min(shown[i + 1][0] if i + 1 < len(shown) else stop, stop), c) for i, (t, c) in enumerate(shown)]
    spans = merged([s for s in spans if s[0] < s[1]])
    r = dict(right=0.0, judged=0.0, root=0.0, total=0.0, delays=[], chords=0,
             changes=max(0, len(spans) - 1), real=len(chords) - 1)
    for start, end, chord in chords:
        r['total'] += end - start
        first = None
        for a, b, c in spans:
            overlap = min(b, end) - max(a, start)
            if overlap <= 0:
                continue
            r['root'] += overlap * (c[0] == chord[0])
            if chord[1] and c == chord:
                r['right'] += overlap
                first = max(a, start) - start if first is None else first
        if chord[1]:
            r['judged'] += end - start
            r['chords'] += 1
            if first is not None:
                r['delays'].append(first)
    return r


def one_chord(chords):
    candidates = {c for _, _, c in chords if c[1]}
    return max((score(chords, [(0.0, c)]) for c in candidates), key=lambda r: r['right'])


def summary(results):
    total = {k: sum(r[k] for r in results) for k in ('right', 'judged', 'root', 'total', 'chords', 'changes', 'real')}
    delays = [d for r in results for d in r['delays']]
    return dict(right=100 * total['right'] / total['judged'], root=100 * total['root'] / total['total'],
                found=100 * len(delays) / total['chords'], delay=statistics.median(delays) if delays else float('nan'),
                changes=total['changes'], real=total['real'])


def interval(results, draws=5000):
    rng = random.Random(1)
    values = sorted(summary([rng.choice(results) for _ in results])['right'] for _ in range(draws))
    return values[int(0.025 * draws)], values[int(0.975 * draws)]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('songs', type=Path)
    p.add_argument('--models', type=Path, nargs='+', default=[Path('models/S-s1.hsnet')])
    p.add_argument('--tool', type=Path, default=Path('build/chord_timeline'))
    p.add_argument('--jobs', type=int, default=4)
    p.add_argument('--pattern', default='*', help="recordings to use, e.g. '04_*'")
    p.add_argument('--markdown', action='store_true', help='print the table per recording as Markdown')
    a = p.parse_args()

    wavs = sorted(w for w in a.songs.glob(a.pattern + '_mic.wav') if w.with_name(w.name[:-8] + '.jams').exists())
    if not wavs:
        sys.exit(f'no SONG_mic.wav with a SONG.jams in {a.songs}')
    names = [w.name[:-8] for w in wavs]
    truth = [read_jams(w.with_name(n + '.jams')) for w, n in zip(wavs, names)]

    methods = {}
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(a.jobs) as pool:
        def run_notes(i):
            path = os.path.join(tmp, f'{i}.txt')
            with open(path, 'w') as f:
                f.writelines(f'{s} {e} {m}\n' for s, e, m in truth[i][1])
            return score(truth[i][0], timeline([a.tool, '--notes', path, truth[i][2]]))

        for model in a.models:
            methods[f'app, {model.stem}'] = list(
                pool.map(lambda i: score(truth[i][0], timeline([a.tool, model, wavs[i]])), range(len(wavs))))
        methods['true notes'] = list(pool.map(run_notes, range(len(wavs))))
    methods['one chord'] = [one_chord(t[0]) for t in truth]

    line = '| {} | {} | {} | {} | {} | {} |' if a.markdown else '{:30}{:>16}{:>8}{:>8}{:>9}{:>12}'

    def row(name, results, ci=False):
        s = summary(results)
        right = f"{s['right']:.0f}%" + (' ({:.0f}-{:.0f})'.format(*interval(results)) if ci else '')
        print(line.format(name, right, f"{s['root']:.0f}%", f"{s['found']:.0f}%", f"{s['delay']:.2f} s",
                          f"{s['changes']} / {s['real']}"))

    def header(first):
        print(line.format(first, 'right chord', 'root', 'found', 'delay', 'changes'))
        if a.markdown:
            print('|---' * 6 + '|')

    header(f'{len(wavs)} recordings')
    for name, results in methods.items():
        row(name, results, ci=True)
    print()
    first = f'app, {a.models[0].stem}'
    header(first)
    for i in sorted(range(len(wavs)), key=lambda i: -summary([methods[first][i]])['right']):
        row(names[i], [methods[first][i]])


if __name__ == '__main__':
    main()
