# jit-mpe-live

[![CI](https://github.com/Cesar78/jit-mpe-live/actions/workflows/ci.yml/badge.svg)](https://github.com/Cesar78/jit-mpe-live/actions/workflows/ci.yml)

**Live guitar chord diagrams from audio.** Play a guitar into the microphone, or open a WAV file, and the app shows
which chord is sounding and how to finger it, while it sounds. It is written in C++ and runs a neural network on the
CPU in real time.

![The spectrogram, the detected notes on the keyboard and the chord diagram, following a guitar recording](docs/demo.gif)

*The app following a GuitarSet recording (no sound here). Orange: notes detected at that moment.*

1. **Listen:** audio from the microphone or a file, resampled to 44.1 kHz; a spectrogram column every 10 ms.
2. **Find the notes:** a small network (103,000 values, 2 ms per 20 ms frame) says which of the 88 piano notes sound.
3. **Choose the chord:** the major, minor or seventh chord that fits those notes best, as an open shape or a barre
   chord.

It can also play the detected notes on a sampled piano, about 15 ms of output latency after they are found
(given a low-latency audio output; see the PulseAudio note under [Build and run](#build-and-run)).

**How well does it work?** On 20 guitar recordings it was not tuned on, the right chord is on screen **65%** of the time,
with a median delay of 0.38 s: 83% on the rock pieces, 27% on the funk ones. See [Chord accuracy](#chord-accuracy).

**What is new here, and what is JIT-MPE's?** The front end's design, the network and its weights come from JIT-MPE
(Kobayashi 2026, [github.com/Frieve-A/jit-mpe](https://github.com/Frieve-A/jit-mpe), MIT licence), which is a Python
research project. This repo adds its streaming C++ port, checked against the original on every push; the app; the live
note decisions; the piano; the chord detection; and the chord evaluation.

## What is in the repo

| part | what it is |
|---|---|
| `core/JitFrontend.*` | C++ port of `jit_mpe/frontend.py` (four windows, 300 bands) and the silence flag of `jit_mpe/eval/deadline.py` |
| `core/JitModel.*` | C++ port of model S's streaming forward: presence heads with the released weights and decision biases, and the stage-2 onset heads |
| `core/OnsetPicker.h` | causal peak picking on an onset head |
| `core/Resampler.*` | streaming resampling to 44.1 kHz with scipy's `resample_poly` filter (JIT-MPE's file reader uses soxr) |
| `core/GuitarChords.*` | the guitar chord shapes, and a simple chord detector on the notes |
| `core/SongPlayer.*`, `WavReader.*` | a WAV file as the input, clocked by the audio output that plays it, with an optional analysis track (e.g. without the drums) |
| `core/AudioInput.*`, `PianoSynth.*`, `WavWriter.*` | microphone input and sampled-piano output (RtAudio), WAV recording |
| `app/` | the engine (worker thread: front end every 10 ms, model every 20 ms) and the Qt GUI |
| `tools/export_released.py` | converts the released weights for the C++ code, and writes a reference computed with JIT-MPE's own Python code |
| `tools/make_piano_bank.py`, `render_midi.py` | the piano's sample bank; rendering MIDI files (e.g. MAESTRO) with exact onset times, for tests |
| `tools/chord_timeline.cpp` | prints the chords the app would show for a WAV file, with their times (no GUI or audio device) |
| `tools/evaluate_chords.py` | chord accuracy on GuitarSet recordings |
| `tools/make_mixes.py` | GuitarSet recordings mixed with a synthetic band that follows their beats, chords and key |
| `tools/separate_stems.py` | splits songs with Demucs (e.g. everything but the drums), for the chord evaluation and for Remove drums |
| `tests/chord_test.cpp` | the chord shapes and detector, and the song input (needs no model files; `ctest --test-dir build`) |
| `tests/evaluate_chords_test.py` | the scoring of the chord evaluation |
| `tests/make_mixes_test.py` | the synthetic band's notes |
| `tests/separate_stems_test.py` | reading WAV files in `separate_stems.py` (16/24/32-bit PCM, float) |
| `tests/jit_test.cpp` | the C++ port against JIT-MPE's Python code |
| `.github/workflows/ci.yml` | builds on Ubuntu 22.04 and 24.04, the tests, and the comparison with JIT-MPE's Python code |
| `external/jit-mpe` | JIT-MPE itself, as a git submodule pinned at commit 08bbd5a (weights and reference code; not compiled into the app) |

## Build and run

On Ubuntu or Debian:

```bash
sudo apt install cmake ninja-build g++ qtbase5-dev librtaudio-dev libfftw3-dev
git clone https://github.com/Cesar78/jit-mpe-live && cd jit-mpe-live
cmake -S . -B build -G Ninja && cmake --build build

# The network's weights (1.2 MB), from this repo's release:
gh release download v0.1.0 --repo Cesar78/jit-mpe-live --dir models --pattern '*.hsnet'

./build/jit_spectrogram          # [--song SONG.wav] [--device N] [--list-devices] [--net-model FILE.hsnet] [--piano-bank FILE] [--python PYTHON]
```

Without the GitHub command-line tool, download the three `.hsnet` files from the
[release page](https://github.com/Cesar78/jit-mpe-live/releases/tag/v0.1.0) into `models/`.

**If the sound lags the display** (PulseAudio): some built-in sound cards run with a fixed output buffer of about
150 ms, so every app is that late. Check with `pactl list sinks` (`Latency:` of your output). A per-user
`~/.config/pulse/daemon.conf` (a copy of `/etc/pulse/daemon.conf`) with `default-fragments = 2` and
`default-fragment-size-msec = 5`, then `systemctl --user restart pulseaudio`, brought it to about 4 ms on the laptop
this was developed on (a total of 12 ms with the app's own buffer). If the sound crackles, try larger fragments.

Then press **Listen from mic** or **Listen from file**. If `songs/04_BN3-119-G_comp_mic.wav` (a GuitarSet recording) is
there, it is open at the start, and **Play** plays it.

Only for **Remove drums** (Python 3.10+; about 1 GB with CPU PyTorch, and Demucs downloads its weights, 80 MB, on
first use). The app runs `--python`'s interpreter, else `$JIT_PYTHON`, else `.venv/bin/python` next to the build
directory, else `python3`:

```bash
python3 -m venv .venv
.venv/bin/pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install demucs
```

Only for **Play piano**, and for development (Python 3.10+ with PyTorch):

```bash
# The piano's samples, from the Salamander Grand Piano V3 (download it first):
python tools/make_piano_bank.py models/piano.bank --salamander PATH/TO/SalamanderGrandPiano

# The weights exported again from JIT-MPE's, and a reference for jit_test:
git submodule update --init && pip install -e external/jit-mpe
python tests/make_reference_audio.py reference.wav
python tools/export_released.py models --reference reference.wav --seconds 12 --prefix models/ref
./build/jit_test models/S-s1.hsnet models/ref
```

`models/` is not versioned. Recordings (`input.wav` and `rendered.wav`) go to the working directory.

## Controls

![The whole window](docs/window.png)

*A GuitarSet guitar with a synthetic band (`tools/make_mixes.py`, band at 0 dB), played with Remove drums on: the bass and the keys stay, and the chord shown is F.*

| control | what it does |
|---|---|
| Play / Stop | starts or stops the selected input; a file plays from its start |
| Listen from file | plays the open WAV file from its start and analyses it; asks for a file if none is open |
| Listen from mic | analyses the microphone (default input, or `--device`) |
| Open file... | chooses the WAV file and selects it as the input, without starting it |
| Hear song | sounds the song. With Play piano on too, both are mixed; with this off, only the piano is heard. The song is analysed either way. Its slider sets the song's volume (what is heard only, not what is analysed). |
| Remove drums | you hear and the network analyses the song without its drums. Demucs (`htdemucs_6s`) separates them in a background Python process (`tools/separate_stems.py`), at lower priority and with two threads fewer than the machine has: about half the song's length the first time (the box counts the seconds), then from a cache (`~/.cache/jit-mpe-live/stems`). Until it is ready you hear and analyse the whole song; then both switch over at the same position. Demucs's output lines up with the song to the sample, so the spectrogram, the chords and the piano keep the same timing. With a band, removing the drums wins back most of what they cost the chords (see [With a band](#with-a-band)). Files only: Demucs needs seconds of audio at a time, too late for the microphone. |
| Record | writes `input.wav` (the input) and `rendered.wav` (the piano) until pressed again; each recording overwrites both |
| Lowest, Highest | the note range shown. The front end and the network always cover MIDI 21–108. |
| Window | which of JIT-MPE's four windows is shown (see below); model S reads the two asymmetric ones |
| Second view | a second window with another of the four (default: the 85 ms asymmetric window) |
| Network | note detection with model S; its notes are orange on the piano, and in Onsets mode each note start is an orange dot on the spectrogram, at its pitch and the time it describes |
| seed 1 / 3 / 5 | released weights of the three training seeds (`models/S-s<k>.hsnet`) |
| Onsets / Presence | how notes are found (see below) |
| Head | how far the output trails the moment it describes. Presence: 20 d − 10 ms for delay d = 0, 1, 2, 4, 8. Onsets: 30, 50, 90 ms for the onset heads d = 1, 2, 4 (a start is known one frame after its peak, so 20 (d + 1) − 10 ms). |
| Calibrated | JIT-MPE's decision rule for presence: a note is on when logit + bias ≥ 0, with one released bias per head and register (MIDI 21–47, 48–71, 72–91, 92–108). In Onsets mode it applies to the presence head that holds struck notes. |
| threshold slider | Presence, when not calibrated: one probability threshold for every note. Onsets: the onset threshold, the smallest peak that counts as a start (default 0.50). |
| off slider | hysteresis (not part of JIT-MPE): a note that is on stays on until its presence probability falls below min(off, its on threshold). 0.95 means no hysteresis. |
| Play piano | sounds the notes on the sampled piano. Presence: velocity 127 × probability at the rising edge, a note-off when the note turns off. Onsets: a note-on at every start (re-striking a sounding note), velocity 127 × the peak's probability, a note-off when the note is released. Its slider sets the piano's volume; Record writes the piano at full volume. |

### Onsets and presence

JIT-MPE trains two kinds of output. **Presence heads** answer "is this pitch sounding?" and are what the paper
evaluates. **Onset heads** (stage 2, delays d = 1, 2, 4) answer "did this pitch start here?" against a triangle of
±40 ms around every note-on. The paper uses them only as a training aid, but on piano they are the model's best
note-start detector. On 8 rendered MAESTRO pieces (9,301 notes, a start within ±50 ms):

| note starts from | precision | recall | F1 | median note-on → decision |
|---|---|---|---|---|
| onset head d = 4 (90 ms) | 93% | 86% | 89.5 | 80 ms |
| onset head d = 2 (50 ms) | 91% | 78% | 84.1 | 63 ms |
| onset head d = 1 (30 ms) | 85% | 69% | 75.9 | 59 ms |
| rising edges of the 70 ms presence head | 83% | 74% | 78.5 | 88 ms |

- **Onsets mode:** a note is struck at a peak of the chosen onset head (`OnsetPicker`: probability ≥
  the onset threshold, a local maximum, reported one frame later), never from a silent frame. A struck note sounds
  for at least 100 ms, and after that for as long as the 70 ms presence head keeps it on.
- **Presence mode** (the default): a note sounds while the chosen presence head says it is on. A note struck again while still on
  is missed, and a probability that wobbles adds false starts.

### Chords

With Network on, a diagram shows the chord that fits the notes best, among the 36 major, minor and (dominant)
seventh chords:

- **Shape:** a chord that can be played in the first four frets has that shape (the open chords, and the E and A
  shapes barred at fret 1 or 2). Any other (e.g. Cm, G#) is the E or A shape moved up the neck, whichever is closer to
  the pitches detected.
- **Choice:** each shape is scored by how well the pitch classes sounding match the chord's, in any octave, plus a
  small bonus for notes at exactly the shape's pitches and for the root in the bass. Activities are smoothed (60 ms
  up, 200 ms down), and a new chord must win by a margin for 60 ms.
- **Orange:** that string's exact pitch is detected now. **Faded:** too few notes sound; the last chord is kept.

The default note settings were chosen on one GuitarSet recording, `05_SS3-98-C_comp` (39 s, 16 chords), by trying every
setting the controls reach. The default finds all 16 chords with each of the three released networks:

| settings | changes shown (16 would be perfect) | right chord on screen | median delay | notes: precision / recall (frames) |
|---|---|---|---|---|
| Presence, 70 ms, on 0.90, off 0.20 (default) | 26 | 85% | 0.42 s | 84% / 82% |
| Presence, 150 ms, on 0.90, off 0.90 (fewest changes) | 22 | 78% | 0.51 s | 97% / 35% |
| Onsets, 90 ms, calibrated, threshold 0.50, off 0.40 | 36 | 82% | 0.36 s | 84% / 81% |

### The front end's four windows

From `jit_mpe/frontend.py`. Each is causal, ends at the current sample, is divided by its sum, and goes through an
FFT zero-padded to a power of two:

| channel | window | length | read by |
|---|---|---|---|
| 0 | Hann | 85.3 ms (3763 samples) | JIT-MPE's other systems |
| 1 | Hann | 341.3 ms (15053) | JIT-MPE's other systems |
| 2 | asymmetric, 10 ms fall | 85.3 ms | model S |
| 3 | asymmetric, 20 ms fall | 341.3 ms | model S |

Bands: 300, centred on MIDI 20⅔ + k/3 (26.7 Hz to 8.5 kHz). Values are log(1 + 10⁴·a), shown as dBFS. The display
gets a column every 10 ms; the network takes every second one (its 20 ms frames). If the frame a head describes is
silent (short-window variance below −96 dBFS), no note is on, as in JIT-MPE.

## Chord accuracy

Measured on 20 accompaniment recordings by one GuitarSet player (`04`, microphone, 11 min in all): 13 with chords struck
together, 6 arpeggios and a single-note riff. None was used to choose a setting here. The test runs the app's own
engine and counts what is on screen, when it is on screen, so its delay costs accuracy.

| 20 recordings | right chord (95% interval) | right root | chords found | median delay | chord changes shown / real |
|---|---|---|---|---|---|
| **the app** (network seed 1) | **65%** (55-74) | 65% | 92% | 0.38 s | 567 / 216 |
| seed 3 | 64% (54-73) | 64% | 90% | 0.42 s | 568 / 216 |
| seed 5 | 63% (53-73) | 63% | 91% | 0.42 s | 529 / 216 |
| the same chord choice, given the true notes | 73% (64-81) | 73% | 94% | 0.20 s | 562 / 216 |
| the best single chord, always shown | 39% (32-48) | 38% | 27% | - | 0 / 216 |

| style (seed 1) | recordings | right chord |
|---|---|---|
| Rock | 4 | 83% |
| Singer-songwriter | 6 | 76% |
| Bossa nova | 3 | 67% |
| Jazz | 3 | 61% |
| Funk | 4 | 27% |

- **The chord choice is the main limit, not the notes.** Even with the annotated notes it reaches only 73%. The chords
  are judged against the lead sheet, but players add sevenths, ninths and suspensions: Cmaj7 without its root *is* Em,
  and the detector looks only at the notes of the moment, with no idea of key or of which chords tend to follow.
- **It still flickers:** 2.6 times as many changes as there are chords, with the true notes too.
- **Funk is the worst case:** GuitarSet annotates these as played with sevenths and ninths, some without their root,
  and one piece is a single-note riff (15%).
- **It does worse than on the song it was tuned on** (86% by this measure), as expected.

How to read the numbers: a seventh counts as its major chord, and half-diminished chords are left out of "right chord",
as the app cannot name them (they do count for the root). "Found" means shown at some point while the chord lasts. The
root and the right-chord scores equal `mir_eval`'s `root` and `majmin` on every recording. It is only one
player. JIT-MPE's authors used four of these recordings (Rock2-142, Rock2-85, Rock3-117, SS1-100) to develop the network, and
trained it on other players' versions of some of the pieces; without those four the app scores 60%, though that also
leaves mostly the harder styles.

To repeat it, put GuitarSet's `*_comp_mic.wav` and `.jams` files ([Zenodo](https://zenodo.org/records/3371780)) together
in a folder (here `songs/`):

```bash
python3 tools/evaluate_chords.py songs --pattern '04_*' --models models/S-s1.hsnet models/S-s3.hsnet models/S-s5.hsnet
```

<details><summary>Every recording</summary>

| recording | right chord | root | found | delay | changes shown / real |
|---|---|---|---|---|---|
| `04_Rock2-142-D_comp` | 91% | 80% | 100% | 0.13 s | 20 / 13 |
| `04_SS1-100-C#_comp` | 89% | 89% | 100% | 0.63 s | 5 / 5 |
| `04_Rock3-117-Bb_comp` | 87% | 87% | 100% | 0.22 s | 17 / 15 |
| `04_SS1-68-E_comp` | 85% | 85% | 83% | 0.22 s | 6 / 5 |
| `04_Rock1-90-C#_comp` | 80% | 88% | 100% | 0.20 s | 25 / 5 |
| `04_SS3-84-Bb_comp` | 80% | 81% | 100% | 0.54 s | 17 / 15 |
| `04_SS3-98-C_comp` | 78% | 78% | 100% | 0.32 s | 22 / 15 |
| `04_Rock2-85-F_comp` | 77% | 80% | 100% | 0.85 s | 24 / 13 |
| `04_BN1-147-Gb_comp` | 76% | 76% | 100% | 0.19 s | 24 / 5 |
| `04_BN3-119-G_comp` | 70% | 70% | 100% | 0.44 s | 22 / 15 |
| `04_SS2-88-F_comp` | 70% | 64% | 92% | 0.64 s | 28 / 13 |
| `04_Jazz2-110-Bb_comp` | 66% | 64% | 92% | 0.17 s | 33 / 13 |
| `04_Jazz3-137-Eb_comp` | 59% | 59% | 94% | 0.34 s | 42 / 15 |
| `04_Jazz1-130-D_comp` | 58% | 58% | 100% | 0.54 s | 35 / 5 |
| `04_BN2-131-B_comp` | 56% | 55% | 92% | 0.19 s | 30 / 13 |
| `04_Funk1-114-Ab_comp` | 55% | 57% | 100% | 1.01 s | 34 / 5 |
| `04_SS2-107-Ab_comp` | 52% | 50% | 92% | 0.24 s | 43 / 13 |
| `04_Funk3-98-A_comp` | 24% | 25% | 69% | 0.46 s | 58 / 15 |
| `04_Funk2-119-G_comp` | 21% | 24% | 75% | 1.59 s | 58 / 13 |
| `04_Funk1-97-C_comp` | 15% | 15% | 50% | 3.44 s | 24 / 5 |

</details>

### With a band

GuitarSet is solo guitar. To see what a band does to the chords, `tools/make_mixes.py` adds a backing to the same 20
recordings. The backing follows each recording's own beat grid, lead-sheet chords and key, and is rendered with the
FluidR3 General MIDI SoundFont. There are four levels, each adding a harder kind of interference: drums; drums and a
bass on the roots; drums and a bass line (fifths, chord tones, approach notes, walking in jazz); and the whole band
(drums, bass line, keys with sevenths and ninths, and a melody that also plays notes outside the chord). Each level is
mixed with the guitar as loud as the backing (0 dB) and with the backing twice as loud (-6 dB, RMS).

`tools/separate_stems.py` then splits each mix with [Demucs](https://github.com/facebookresearch/demucs) `htdemucs_6s`
(MIT), which has a guitar stem, in two ways: the guitar stem alone, and everything but the drums.

| 20 recordings, right chord (seed 1) | the mix | guitar stem | **all but the drums** | chord changes shown, mix / all but the drums (real: 216) |
|---|---|---|---|---|
| guitar alone | 65% | 65% | 65% | 567 / 574 |
| + drums, 0 dB | 55% | 63% | **64%** | 488 / 545 |
| + drums, -6 dB | 52% | 59% | **60%** | 390 / 529 |
| + bass on the roots, 0 dB | 77% | 58% | 79% | 481 / 465 |
| + bass on the roots, -6 dB | 76% | 56% | 78% | 453 / 464 |
| + bass line, 0 dB | 65% | 59% | 65% | 712 / 713 |
| + bass line, -6 dB | 62% | 56% | 62% | 726 / 724 |
| whole band, 0 dB | 56% | 48% | 58% | 843 / 832 |
| whole band, -6 dB | 53% | 40% | 54% | 866 / 844 |

All but the drums against the mix, recording by recording (paired bootstrap):

| | difference | 95% interval | recordings better / worse |
|---|---|---|---|
| + drums, 0 dB | +10.2 points | +4.3 to +17.1 | 15 / 5 |
| + drums, -6 dB | +8.9 points | +2.2 to +16.2 | 15 / 5 |
| + bass line, 0 dB | -1.2 points | -4.5 to +1.6 | 9 / 9 |
| whole band, 0 dB | +2.5 points | -0.1 to +5.5 | 13 / 5 |
| whole band, -6 dB | +1.1 points | -1.7 to +4.0 | 9 / 7 |

- **Drums cost about 10 points, and removing them wins nearly all of it back.**
- **The guitar stem alone is worse than the mix** whenever other instruments play notes. Demucs puts much of the keys and
  the melody into its guitar stem, and takes away the bass, which helps: a bass on the roots *raises* the score to 77%
  (it does the detector's root-in-the-bass work). For playing a song on the guitar, the chord the whole band sounds is
  what matters, so the app's option keeps everything but the drums.
- **With a whole band, removing the drums helps little** (+2.5 points, not clearly more than chance). The other pitched
  parts are the problem: their sevenths, ninths and passing notes make the diagram change about 840 times for 216
  chords. That is the chord detector's job, not the separation's.
- **Limits:** General MIDI instruments are cleaner and more regular than real players, and the backing has no room or
  effects, so real recordings may differ either way. Demucs's training data is not fully public. It is one player.

Demucs separates at 0.45 times real time on an 8-thread laptop CPU, using 1.3 GB of memory. To repeat it (Python with
numpy, `pyfluidsynth` and the system libfluidsynth, a General MIDI SoundFont such as Debian's `fluid-soundfont-gm`,
PyTorch and Demucs):

```bash
python3 tools/make_mixes.py songs songs/mixes --pattern '04_*'
python3 tools/separate_stems.py songs/mixes/clean songs/mixes/*dB --drop drums   # or --keep guitar
python3 tools/evaluate_chords.py songs/mixes/band_+0dB_nodrums
```

## Differences from JIT-MPE's Python inference

- **Resampling:** `Resampler` uses scipy's `resample_poly` filter (0.23 ms delay at 48 kHz), where JIT-MPE uses soxr
  on whole files. On a 20 s piece at 48 kHz, 0.25% of the calibrated "on" decisions differ (`jit_test`, part 4).
- **Live output:** the display always shows the newest frame of the chosen head. JIT-MPE's publication clocks
  (`scheduled`, `scheduled_stale_hold`) are an evaluation device and are not used.
- **Fine pitch offsets** (20-cent cells) are not computed yet. The piano plays 12-TET keys.
- **Hysteresis** (the off slider) and **Onsets mode** are additions.

## Verification

`tools/export_released.py models --reference AUDIO` writes a reference computed with JIT-MPE's own code
(`Frontend.clip`, `deadline.analyse`, the model's forward), and `build/jit_test models/S-s1.hsnet models/ref`
compares the C++ port with it. On the first 20 s of a rendered MAESTRO piece:

| check | result |
|---|---|
| front end, all four channels | max difference 6 × 10⁻⁶ (features up to about 8); silence flags identical |
| model logits (C++ features) | max difference 1.4 × 10⁻⁵; calibrated decisions differing 0 of 440,000 |
| onset heads; `OnsetPicker` against the Python peak picking | max logit difference 1.3 × 10⁻⁵; 222 starts, none missing or extra |
| live path from 48 kHz (C++ resampler) | max logit difference 1.16; 38 decisions differing, 0.25% of those on |
| resampler, 1 kHz sine | −63.6 dB error, the same as scipy's `resample_poly` |
| cost | front end 0.3 ms per 10 ms column (3% of a core); model 1.9 ms per 20 ms frame (9.5%) |

## History

This project began as a private prototype in October 2026: first a real-time spectrogram, then the sampled piano and the
C++ port of JIT-MPE in late November. That code moved here on 19 December 2026, so its earlier commits are not in this
history. The prototype stays private because it also contains other, confidential work. The guitar chord detection and
the song input were developed here.

## Roadmap

- **Chord detection:** use the key and the chords before (e.g. a hidden Markov model), weight newly struck notes more
  than ringing ones, and compare with an existing open-source detector. Tune on other recordings than those above.
- **Plugin:** a VST3/AU/CLAP plugin around the same core that shows the chord diagram on a track as it plays.
- **MIDI output:** note-on/off with velocity, and per-note pitch bend from JIT-MPE's fine pitch offsets (MPE).
- **Note tracking:** a tested module from model outputs to note events, separate from the GUI.
- **Latency:** earlier note starts (the 0 ms head, an onset trigger) with later correction, measured against F1.
- **Evaluation bench:** note and chord accuracy and latency per instrument (rendered piano, guitar, strings, organ;
  GuitarSet; live recordings), from the same C++ core run offline.
- **Separation in C++:** Demucs through ONNX Runtime or demucs.cpp, behind an interface the engine uses, with a parity
  test against Python like `jit_test`, instead of a Python process.
- **Front ends:** other front ends behind `ColumnFrontend` (e.g. a causal constant-Q transform).
- **Portability:** replace FFTW (GPL) with a permissively licensed FFT; macOS and Windows builds.

## Licences

This project's code is under the MIT licence (`LICENSE`). JIT-MPE and its weights are MIT (`external/jit-mpe`).
The app links Qt 5 (LGPL), RtAudio (MIT-style) and FFTW 3 (GPL v2 or later): binaries built with FFTW fall under
the GPL. The Salamander Grand Piano V3 samples (Alexander Holm, CC BY 3.0) are not included; `make_piano_bank.py`
builds the bank from your own download. The tools for the band mixes use the FluidR3 General MIDI SoundFont (MIT,
not included) and Demucs (MIT, weights downloaded by Demucs itself).

The demo and the test recordings are from GuitarSet (Qingyang Xi, Rachel M. Bittner, Johan Pauwels, Xuzhou Ye and Juan
Pablo Bello, [Zenodo](https://zenodo.org/records/3371780), CC BY 4.0). The audio is not included.
