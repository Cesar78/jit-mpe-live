#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

// Streaming rational resampler (polyphase FIR), with the filter of scipy.signal.resample_poly: up L, down M
// (L / M = output rate / input rate in lowest terms), a Kaiser (beta 5) windowed sinc of 20 max(L, M) + 1 taps
// with cutoff 1 / max(L, M), gain L. Causal: the output lags by the filter's half length, 10 max(L, M) samples
// of the upsampled rate L * input rate (0.23 ms for 48 -> 44.1 kHz).
// JIT-MPE reads 44.1 kHz audio; this brings the input device's rate there. Equal rates pass the samples through.
class Resampler {
public:
    Resampler(int inputRate, int outputRate);

    // Appends the output samples that these input samples complete
    void process(const float* in, std::size_t count, std::vector<float>& out);
    int up() const { return L_; }
    int down() const { return M_; }
    bool passthrough() const { return L_ == M_; }
    // Filter delay in seconds
    double delaySeconds() const;

private:
    int L_ = 1, M_ = 1;
    int half_ = 0;
    std::vector<std::vector<float>> phases_; // phases_[r][j] = h[r + j L]
    std::vector<float> history_;             // input samples, absolute index = historyStart_ + i
    int64_t historyStart_ = 0;
    int64_t inputCount_ = 0;
    int64_t nextOutput_ = 0;                 // output index m, at upsampled position m M
    int inputRate_ = 1;
};
