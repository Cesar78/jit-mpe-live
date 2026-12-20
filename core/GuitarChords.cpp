#include "GuitarChords.h"

#include <algorithm>
#include <cmath>

namespace {

using Frets = std::array<int, GuitarChord::kStrings>;
constexpr int X = -1;

struct Open {
    int root;
    GuitarChord::Quality quality;
    Frets frets;
};

// The open shapes; those of E and A are the movable ones below at fret 0
const Open kOpen[] = {
    {0, GuitarChord::Major, {X, 3, 2, 0, 1, 0}},   // C
    {2, GuitarChord::Major, {X, X, 0, 2, 3, 2}},   // D
    {7, GuitarChord::Major, {3, 2, 0, 0, 0, 3}},   // G
    {2, GuitarChord::Minor, {X, X, 0, 2, 3, 1}},   // Dm
    {0, GuitarChord::Seventh, {X, 3, 2, 3, 1, 0}}, // C7
    {2, GuitarChord::Seventh, {X, X, 0, 2, 1, 2}}, // D7
    {7, GuitarChord::Seventh, {3, 2, 0, 0, 0, 1}}, // G7
    {11, GuitarChord::Seventh, {X, 2, 1, 2, 0, 2}}, // B7
};

// By quality: major, minor, seventh
const Frets kEShape[] = {{0, 2, 2, 1, 0, 0}, {0, 2, 2, 0, 0, 0}, {0, 2, 0, 1, 0, 0}};
const Frets kAShape[] = {{X, 0, 2, 2, 2, 0}, {X, 0, 2, 2, 1, 0}, {X, 0, 2, 0, 2, 0}};
constexpr int kFirstFrets = 4;

GuitarChord moved(int root, GuitarChord::Quality quality, bool eShape)
{
    GuitarChord c;
    c.root = root;
    c.quality = quality;
    c.frets = eShape ? kEShape[quality] : kAShape[quality];
    c.barre = (root - (eShape ? 4 : 9) + 12) % 12;
    c.barreString = eShape ? 0 : 1;
    for (int& f : c.frets) {
        if (f >= 0) {
            f += c.barre;
        }
    }
    return c;
}

std::vector<GuitarChord> build()
{
    std::vector<GuitarChord> out;
    for (const auto quality : {GuitarChord::Major, GuitarChord::Minor, GuitarChord::Seventh}) {
        for (int root = 0; root < 12; ++root) {
            const auto open = std::find_if(std::begin(kOpen), std::end(kOpen), [&](const Open& o) {
                return o.root == root && o.quality == quality;
            });
            if (open != std::end(kOpen)) {
                GuitarChord c;
                c.root = root;
                c.quality = quality;
                c.frets = open->frets;
                out.push_back(c);
                continue;
            }
            GuitarChord low = moved(root, quality, true), high = moved(root, quality, false);
            if (high.maxFret() < low.maxFret()) {
                std::swap(low, high);
            }
            out.push_back(low);
            if (low.maxFret() > kFirstFrets) {
                out.push_back(high);
            }
        }
    }
    return out;
}

} // namespace

std::string GuitarChord::name() const
{
    static const char* const roots[] = {"C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"};
    static const char* const suffixes[] = {"", "m", "7"};
    return std::string(roots[root]) + suffixes[quality];
}

int GuitarChord::maxFret() const
{
    return *std::max_element(frets.begin(), frets.end());
}

const std::vector<GuitarChord>& guitarChords()
{
    static const std::vector<GuitarChord> chords = build();
    return chords;
}

ChordDetector::ChordDetector()
    : scores_(guitarChords().size())
{
}

void ChordDetector::reset()
{
    activity_.fill(0.0f);
    current_ = candidate_ = -1;
    confirmed_ = 0;
    active_ = false;
}

void ChordDetector::step(const std::bitset<88>& on)
{
    std::array<float, 12> chroma{};
    float total = 0.0f;
    int lowest = -1;
    for (int i = 0; i < 88; ++i) {
        const float target = on[i] ? 1.0f : 0.0f;
        activity_[i] += (on[i] ? kRise : kFall) * (target - activity_[i]);
        const int midi = 21 + i;
        chroma[midi % 12] = std::max(chroma[midi % 12], activity_[i]);
        total += activity_[i];
        if (lowest < 0 && activity_[i] >= kSounding) {
            lowest = midi;
        }
    }
    active_ = std::count_if(chroma.begin(), chroma.end(), [](float c) { return c >= kSounding; }) >= 2;
    if (!active_) {
        candidate_ = -1;
        confirmed_ = 0;
        return;
    }
    float norm = 0.0f;
    for (float c : chroma) {
        norm += c * c;
    }
    norm = std::sqrt(norm);

    const std::vector<GuitarChord>& chords = guitarChords();
    for (std::size_t k = 0; k < chords.size(); ++k) {
        const GuitarChord& chord = chords[k];
        static constexpr int third[] = {4, 3, 4};
        const int r = chord.root;
        float sum = chroma[r] + chroma[(r + third[chord.quality]) % 12] + chroma[(r + 7) % 12];
        int tones = 3;
        if (chord.quality == GuitarChord::Seventh) {
            sum += chroma[(r + 10) % 12];
            tones = 4;
        }
        float exact = 0.0f;
        int played = 0;
        for (int s = 0; s < GuitarChord::kStrings; ++s) {
            const int midi = chord.midi(s);
            bool repeated = false; // two strings on the same pitch count once
            for (int t = 0; t < s; ++t) {
                repeated = repeated || chord.midi(t) == midi;
            }
            if (midi >= 0 && !repeated) {
                exact += activity_[midi - 21];
                ++played;
            }
        }
        scores_[k] = sum / (norm * std::sqrt(static_cast<float>(tones))) + kExact * 2.0f * exact / (total + played)
                     + (lowest % 12 == r ? kBass : 0.0f);
    }
    const int best = static_cast<int>(std::max_element(scores_.begin(), scores_.end()) - scores_.begin());
    float margin = 0.0f;
    if (current_ >= 0) {
        const GuitarChord &a = chords[best], &b = chords[current_];
        margin = a.root == b.root && a.quality == b.quality ? kShapeMargin : kMargin;
    }
    if (best == current_ || (current_ >= 0 && scores_[best] < scores_[current_] + margin)) {
        candidate_ = -1;
        confirmed_ = 0;
        return;
    }
    confirmed_ = best == candidate_ ? confirmed_ + 1 : 1;
    candidate_ = best;
    if (confirmed_ >= kConfirm) {
        current_ = best;
        candidate_ = -1;
        confirmed_ = 0;
    }
}
