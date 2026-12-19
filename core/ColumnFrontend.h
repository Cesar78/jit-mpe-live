#pragma once

#include "Resampler.h"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

// One front-end column: four channels of 300 bands at one instant
struct JitColumn {
    static constexpr int kBands = 300;
    static constexpr int kChannels = 4;
    int64_t end = 0;          // 44.1 kHz samples since the start: the windows end here (exclusive)
    int64_t inputSample = 0;  // input samples received when the column was computed
    bool netFrame = false;    // on the network's 20 ms grid (end a multiple of 882)
    bool silent = false;      // short-window variance below JIT-MPE's silence floor (-96 dBFS)
    // log(1 + 1e4 a), channel-major: [ch0 300 | ch1 300 | ch2 300 | ch3 300]; JIT-MPE's model S reads channels 2, 3
    std::array<float, kChannels * kBands> features{};
};

// A front end that turns input samples into JitColumns: every 10 ms (441 samples at 44.1 kHz) a column of four
// channels of 300 bands centred on MIDI 20 2/3 + k / 3, scaled as JIT-MPE's (a sine of amplitude A reads
// log(1 + 1e4 A / 2)). Implementation: JitFrontend (JIT-MPE's FFT front end). Other front ends (e.g. a constant-Q
// transform) can be added behind this interface and compared on the same model and display.
class ColumnFrontend {
public:
    static constexpr int kRate = 44100;
    static constexpr int kHop = 882;     // network frame, 20 ms
    static constexpr int kColumn = 441;  // display column, 10 ms
    static constexpr int kBands = JitColumn::kBands;
    static constexpr int kChannels = JitColumn::kChannels;
    // Band k's centre in MIDI (20 2/3 + k / 3)
    static double bandMidi(int band) { return 21.0 + (band - 1) / 3.0; }

    virtual ~ColumnFrontend() = default;
    // Appends every column completed by these input samples
    virtual void process(const float* samples, std::size_t count, std::vector<JitColumn>& columns) = 0;
    virtual const Resampler& resampler() const = 0;
    // Window length of a channel in 44.1 kHz samples, its centre of mass behind the window end in seconds
    virtual int length(int channel) const = 0;
    virtual double centreSeconds(int channel) const = 0;
    virtual std::string name(int channel) const = 0;
    virtual std::string describe() const = 0;
};
