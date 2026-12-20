# jit-mpe-live

Real-time note detection from a live instrument, built on JIT-MPE (Kobayashi 2026,
[github.com/Frieve-A/jit-mpe](https://github.com/Frieve-A/jit-mpe), MIT licence): a C++ port of its front end and
released model S, with a live spectrogram, the detected notes on a piano roll, and a sampled piano that plays them.

The goal is an audio-to-MIDI instrument: play a guitar, keyboard or voice into it and get MIDI notes and a
synthesised sound in real time (see [Roadmap](#roadmap)).

- **Display:** JIT-MPE's 300-band front end (1/3 semitone, MIDI 20⅔–120), scrolling, with a piano keyboard.
- **Notes:** from the released model S: its presence heads, with a threshold or its calibrated biases, or its onset
  heads.
- **Chords:** the major, minor or seventh chord that fits the notes best, as a live guitar chord diagram.
- **Input:** the microphone, or a WAV file that is played and analysed at the same time.
- **Sound:** the notes play on a sampled piano (Salamander Grand Piano) with about 15 ms of output latency.

| part | what it is |
|---|---|
| `core/JitFrontend.*` | C++ port of `jit_mpe/frontend.py` (four windows, 300 bands) and the silence flag of `jit_mpe/eval/deadline.py` |
| `core/JitModel.*` | C++ port of model S's streaming forward: presence heads with the released weights and decision biases, and the stage-2 onset heads |
| `core/OnsetPicker.h` | causal peak picking on an onset head |
| `core/Resampler.*` | streaming resampling to 44.1 kHz with scipy's `resample_poly` filter (JIT-MPE's file reader uses soxr) |
| `core/GuitarChords.*` | the guitar chord shapes, and a simple chord detector on the notes |
| `core/SongPlayer.*`, `WavReader.*` | a WAV file as the input, clocked by the audio output that plays it |
| `core/AudioInput.*`, `PianoSynth.*`, `WavWriter.*` | microphone input and sampled-piano output (RtAudio), WAV recording |
| `app/` | the engine (worker thread: front end every 10 ms, model every 20 ms) and the Qt GUI |
| `tools/export_released.py` | converts the released weights for the C++ code, and writes a reference computed with JIT-MPE's own Python code |
| `tools/make_piano_bank.py`, `render_midi.py` | the piano's sample bank; rendering MIDI files (e.g. MAESTRO) with exact onset times, for tests |
| `tools/chord_timeline.cpp` | prints the chords the app would show for a WAV file, with their times (no GUI or audio device) |
| `tests/chord_test.cpp` | the chord shapes and detector, and the song input (needs no model files; `ctest --test-dir build`) |
| `tests/jit_test.cpp` | the C++ port against JIT-MPE's Python code |
| `external/jit-mpe` | JIT-MPE itself, as a git submodule pinned at commit 08bbd5a (weights and reference code; not compiled into the app) |

## Build and run

Needs a C++17 compiler, CMake, Qt 5, RtAudio and FFTW 3 (Debian/Ubuntu: `qtbase5-dev librtaudio-dev libfftw3-dev`),
and for the tools Python 3.10+ with PyTorch.

```bash
git clone --recursive <this repo> && cd jit-mpe-live
cmake -S . -B build -G Ninja && cmake --build build

# Released weights (and the test reference), from the submodule:
pip install -e external/jit-mpe
python tools/export_released.py models --reference SOME_AUDIO.wav --seconds 20 --prefix models/ref

# The piano's samples, from the Salamander Grand Piano V3 (download it first):
python tools/make_piano_bank.py models/piano.bank --salamander PATH/TO/SalamanderGrandPiano

./build/jit_spectrogram          # [--song SONG.wav] [--device N] [--list-devices] [--net-model FILE.hsnet] [--piano-bank FILE]
```

`models/` is not versioned. Recordings (`input.wav` and `rendered.wav`) go to the working directory.

## Controls

| control | what it does |
|---|---|
| Play / Stop | starts or stops the selected input; a file plays from its start |
| Listen from file | plays the open WAV file from its start and analyses it; asks for a file if none is open |
| Listen from mic | analyses the microphone (default input, or `--device`) |
| Open file... | chooses the WAV file and selects it as the input, without starting it |
| Hear song | sounds the song. With Play piano on too, both are mixed; with this off, only the piano is heard. The song is analysed either way. |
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
| Play piano | sounds the notes on the sampled piano. Presence: velocity 127 × probability at the rising edge, a note-off when the note turns off. Onsets: a note-on at every start (re-striking a sounding note), velocity 127 × the peak's probability, a note-off when the note is released. |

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

First test, one GuitarSet recording (`05_SS3-98-C_comp`, microphone, 39 s, a player and progression that JIT-MPE did
not train on; CC BY 4.0). Every note setting the controls reach was tried on this recording; all of these find its
16 chords (16 changes would be perfect):

| settings | changes shown | right chord on screen | median delay | notes: precision / recall (frames) |
|---|---|---|---|---|
| Presence, 70 ms, on 0.90, off 0.20 (default) | 26 | 85% | 0.42 s | 84% / 82% |
| Presence, 150 ms, on 0.90, off 0.90 (fewest changes) | 22 | 78% | 0.51 s | 97% / 35% |
| Onsets, 90 ms, calibrated, threshold 0.50, off 0.40 | 36 | 82% | 0.36 s | 84% / 81% |

The default is not the one with the fewest changes, which misses most notes and, with seed 3, three of the chords. The
default finds all 16 with each seed (26, 33 and 31 changes with seeds 1, 3 and 5). It was chosen on this one song, so
nothing here says how it does on other music.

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

- **Plugin:** a VST3/AU/CLAP plugin and standalone app around the same core, with a built-in synth.
- **MIDI output:** note-on/off with velocity, and per-note pitch bend from JIT-MPE's fine pitch offsets (MPE).
- **Note tracking:** a tested module from model outputs to note events, separate from the GUI.
- **Latency:** earlier note starts (the 0 ms head, an onset trigger) with later correction, measured against F1.
- **Evaluation bench:** note and chord accuracy and latency per instrument (rendered piano, guitar, strings, organ;
  GuitarSet; live recordings), from the same C++ core run offline.
- **Chord detection:** steadier at chord changes, evaluated on many recordings and compared with an existing
  open-source detector.
- **Front ends:** other front ends behind `ColumnFrontend` (e.g. a causal constant-Q transform).
- **Portability:** replace FFTW (GPL) with a permissively licensed FFT, CI builds on Linux, macOS and Windows,
  unit tests that need no model files.

## Licences

This project's code is under the MIT licence (`LICENSE`). JIT-MPE and its weights are MIT (`external/jit-mpe`).
The app links Qt 5 (LGPL), RtAudio (MIT-style) and FFTW 3 (GPL v2 or later): binaries built with FFTW fall under
the GPL. The Salamander Grand Piano V3 samples (Alexander Holm, CC BY 3.0) are not included; `make_piano_bank.py`
builds the bank from your own download.
