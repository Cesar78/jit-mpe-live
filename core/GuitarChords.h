#pragma once

#include <array>
#include <bitset>
#include <string>
#include <vector>

// A chord shape on a guitar in standard tuning (E2 A2 D3 G3 B3 E4)
struct GuitarChord {
    enum Quality { Major, Minor, Seventh }; // seventh: the dominant seventh (C7 = C E G Bb)
    static constexpr int kStrings = 6;
    static constexpr std::array<int, kStrings> kTuning{40, 45, 50, 55, 59, 64}; // MIDI, low E first

    int root = 0; // pitch class, C = 0
    Quality quality = Major;
    std::array<int, kStrings> frets{}; // low E first; 0: open, -1: not played
    int barre = 0;                     // fret of the index finger laid across the strings, or 0
    int barreString = 0;               // the lowest string it covers (it reaches the high E)

    std::string name() const;
    int midi(int string) const { return frets[string] < 0 ? -1 : kTuning[string] + frets[string]; }
    int maxFret() const;
};

// Every shape the detector chooses from: the 36 major, minor and seventh chords.
//   - A chord with a shape within the first four frets has that one: the open shapes, and the E and A shapes barred
//     at fret 1 or 2 (e.g. F 133211, Bm x24432).
//   - Any other chord (e.g. Cm, G#) has two: the open E and the open A shape of its quality moved up the neck and
//     barred at the fret that gives its root (G#: 466544 and x11 13 13 13 11), the lower one first.
const std::vector<GuitarChord>& guitarChords();

// A simple real-time chord guess from the notes sounding.
//
// Every frame each note's activity follows its on / off state smoothly (kRise, kFall), so that a strum counts as one
// chord and a brief passing or false note counts little. Each shape is then scored:
//     the cosine between the 12 pitch classes' activities (the strongest octave of each) and the chord's notes
//   + kExact x the overlap (Dice coefficient) of the activity with exactly the pitches the shape plays
//   + kBass if the lowest note sounding is the root.
// The first term ignores octaves and dominates, so notes outside the shape still find the chord that fits best; the
// second prefers the shape that was really played, and picks between the E and A shapes. The shown chord changes when
// another has scored better by kMargin (kShapeMargin for another shape of the same chord) for kConfirm frames, and stays through silence and single notes.
class ChordDetector {
public:
    static constexpr float kRise = 0.28f;   // per 20 ms frame: 60 ms time constant
    static constexpr float kFall = 0.095f;  // 200 ms
    static constexpr float kExact = 0.10f;
    static constexpr float kBass = 0.05f;
    static constexpr float kMargin = 0.04f;
    static constexpr float kShapeMargin = 0.005f;
    static constexpr int kConfirm = 3;      // frames
    static constexpr float kSounding = 0.3f; // activity from which a note counts as sounding

    ChordDetector();
    void reset();
    // One 20 ms frame: the notes on (MIDI 21..108)
    void step(const std::bitset<88>& on);

    // The current chord, or nullptr before the first one
    const GuitarChord* chord() const { return current_ < 0 ? nullptr : &guitarChords()[current_]; }
    // Enough notes are sounding now to judge a chord (otherwise chord() is the last one found)
    bool active() const { return active_; }

private:
    std::array<float, 88> activity_{};
    std::vector<float> scores_;
    int current_ = -1;
    int candidate_ = -1;
    int confirmed_ = 0;
    bool active_ = false;
};
