#pragma once

#include "ColumnFrontend.h"
#include "Resampler.h"

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

// JIT-MPE's front end (jit_mpe/frontend.py, deadline.analyse), live:
//   - the input resampled to 44.1 kHz (Resampler; JIT-MPE's file reader uses soxr);
//   - four causal windows ending at the current sample (oldest first), each divided by its sum:
//       channel 0: Hann 85.3 ms (3763 samples)      channel 1: Hann 341.3 ms (15053)
//       channel 2: asymmetric 85.3 ms, 10 ms fall   channel 3: asymmetric 341.3 ms, 20 ms fall
//     (asymmetric: a half-cosine rise over all but the newest F samples, then a half-cosine fall over them);
//     model S reads channels 2 and 3;
//   - |rfft| zero-padded to 4096 / 16384 points, projected onto 300 bands centred on MIDI 20 2/3 + k / 3
//     (triangles over +-1/3 semitone normalised to sum 1 where a band is wider than the bin spacing, else linear
//     interpolation between the two nearest bins), then log(1 + 1e4 x);
//   - silence: population variance of the newest 3763 samples below 2.5119e-10.
// Before the start the samples read zero, as in Frontend.clip. A column is computed every 10 ms (441 samples);
// every second one (the windows ending at a multiple of 882 samples, 20 ms) is a network frame.
class JitFrontend : public ColumnFrontend {
public:
    explicit JitFrontend(int inputRate);
    ~JitFrontend();
    JitFrontend(const JitFrontend&) = delete;
    JitFrontend& operator=(const JitFrontend&) = delete;

    // Appends every column completed by these input samples
    void process(const float* samples, std::size_t count, std::vector<JitColumn>& columns) override;
    const Resampler& resampler() const override { return resampler_; }
    // Window lengths in samples at 44.1 kHz and their centre of mass behind the window end, in seconds
    int length(int channel) const override { return static_cast<int>(windows_[channel].size()); }
    double centreSeconds(int channel) const override;
    static const char* channelName(int channel);
    std::string name(int channel) const override { return channelName(channel); }
    std::string describe() const override;

private:
    struct Fft;
    struct BandWeights {
        std::vector<int> start;          // first FFT bin of each band
        std::vector<std::vector<float>> w;
    };
    void compute(int64_t end, JitColumn& column);

    Resampler resampler_;
    std::vector<std::vector<double>> windows_; // per channel, divided by its sum
    std::vector<int> nfft_;
    std::vector<std::unique_ptr<Fft>> ffts_;   // per channel
    std::vector<BandWeights> bands_;           // per channel
    std::vector<float> resampled_;
    std::vector<float> history_;               // the last samples; history_[0] is sample historyStart_
    int64_t historyStart_ = 0;
    int64_t total_ = 0;                        // 44.1 kHz samples received
    int64_t inputCount_ = 0;
    int64_t nextEnd_ = kColumn;
    int maxLength_ = 0;
};
