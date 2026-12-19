#include "Resampler.h"

#include <algorithm>
#include <cmath>
#include <numeric>

namespace {

double besselI0(double x)
{
    double sum = 1.0, term = 1.0;
    for (int k = 1; k < 200; ++k) {
        term *= (x / (2.0 * k)) * (x / (2.0 * k));
        sum += term;
        if (term < 1e-17 * sum) {
            break;
        }
    }
    return sum;
}

} // namespace

Resampler::Resampler(int inputRate, int outputRate)
    : inputRate_(inputRate)
{
    const int g = std::gcd(inputRate, outputRate);
    L_ = outputRate / g;
    M_ = inputRate / g;
    if (L_ == M_) {
        return;
    }
    // scipy.signal.resample_poly: firwin(2 half + 1, 1 / max(L, M), window=('kaiser', 5.0)) * L
    const int maxLM = std::max(L_, M_);
    half_ = 10 * maxLM;
    const int n = 2 * half_ + 1;
    const double cutoff = 1.0 / maxLM;
    const double beta = 5.0;
    std::vector<double> h(n);
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        const double x = cutoff * (i - half_);
        const double sinc = x == 0.0 ? 1.0 : std::sin(M_PI * x) / (M_PI * x);
        const double r = 2.0 * i / (n - 1) - 1.0;
        const double kaiser = besselI0(beta * std::sqrt(std::max(0.0, 1.0 - r * r))) / besselI0(beta);
        h[i] = cutoff * sinc * kaiser;
        sum += h[i];
    }
    phases_.assign(L_, {});
    for (int i = 0; i < n; ++i) {
        phases_[i % L_].push_back(static_cast<float>(h[i] / sum * L_));
    }
}

double Resampler::delaySeconds() const
{
    return passthrough() ? 0.0 : static_cast<double>(half_) / (static_cast<double>(L_) * inputRate_);
}

void Resampler::process(const float* in, std::size_t count, std::vector<float>& out)
{
    if (passthrough()) {
        out.insert(out.end(), in, in + count);
        return;
    }
    history_.insert(history_.end(), in, in + count);
    inputCount_ += static_cast<int64_t>(count);
    // y[m] = sum_i h[i] xup[m M - i], xup[k] = x[k / L] where L divides k: i = r + j L with r = (m M) mod L, input
    // index (m M - r) / L - j. Output m needs input floor(m M / L).
    while (true) {
        const int64_t position = nextOutput_ * M_;
        const int64_t newest = position / L_;
        if (newest >= inputCount_) {
            break;
        }
        const int r = static_cast<int>(position % L_);
        const std::vector<float>& taps = phases_[r];
        double acc = 0.0;
        for (std::size_t j = 0; j < taps.size(); ++j) {
            const int64_t index = newest - static_cast<int64_t>(j);
            if (index < historyStart_) {
                break; // before the stream start (or already discarded): zero
            }
            acc += taps[j] * history_[static_cast<std::size_t>(index - historyStart_)];
        }
        out.push_back(static_cast<float>(acc));
        ++nextOutput_;
    }
    // Keep what the next outputs can still reach
    const int64_t keepFrom = (nextOutput_ * M_) / L_ - static_cast<int64_t>(phases_[0].size()) - 1;
    if (keepFrom > historyStart_) {
        const std::size_t drop = static_cast<std::size_t>(std::min<int64_t>(keepFrom - historyStart_,
                                                                            static_cast<int64_t>(history_.size())));
        history_.erase(history_.begin(), history_.begin() + static_cast<std::ptrdiff_t>(drop));
        historyStart_ += static_cast<int64_t>(drop);
    }
}
