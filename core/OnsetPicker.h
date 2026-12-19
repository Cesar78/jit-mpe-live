#pragma once

#include <array>
#include <bitset>
#include <cstdint>

// Causal peak picking on one onset head's probabilities (the same rule as the Python scoring of the onset heads,
// tools/export_released.py --reference): at frame t, frame t - 1 is a note start of a pitch if its probability is
// >= the threshold, >= frame t - 2's and > frame t's, and the pitch had no start in the 3 frames before it.
// A start found at frame t is reported one frame after its peak, so it describes the frame t - 1 - d of an onset
// head with delay d.
class OnsetPicker {
public:
    static constexpr int kNotes = 88;
    static constexpr int kRefractory = 3; // frames

    void reset()
    {
        frame_ = 0;
        prev_.fill(0.0f);
        prev2_.fill(0.0f);
        last_.fill(-1000);
    }

    // One frame of probabilities (MIDI 21..108); returns the pitches whose start peaked at the previous frame and,
    // in peak, their peak probabilities
    std::bitset<kNotes> step(const float* probability, float threshold, std::array<float, kNotes>& peak)
    {
        std::bitset<kNotes> starts;
        const int64_t candidate = frame_ - 1;
        for (int p = 0; p < kNotes; ++p) {
            const float c = prev_[p];
            if (frame_ >= 2 && c >= threshold && c >= prev2_[p] && c > probability[p]
                && candidate - last_[p] > kRefractory) {
                starts[p] = true;
                peak[p] = c;
                last_[p] = candidate;
            }
            prev2_[p] = prev_[p];
            prev_[p] = probability[p];
        }
        ++frame_;
        return starts;
    }

private:
    int64_t frame_ = 0;
    std::array<float, kNotes> prev_{}, prev2_{};
    std::array<int64_t, kNotes> last_{};

public:
    OnsetPicker() { reset(); }
};
