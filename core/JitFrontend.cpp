#include "JitFrontend.h"

#include <fftw3.h>

#include <algorithm>
#include <cmath>
#include <mutex>

namespace {

constexpr double kGain = 1e4;
constexpr double kSilenceFloor = 2.511886431509582e-10; // jit_mpe.eval.deadline.FLOOR
constexpr int kLowestMidi = 21;
constexpr int kBinsPerSemitone = 3;

std::mutex& planMutex()
{
    static std::mutex m; // FFTW planning is not thread-safe
    return m;
}

double midiHz(double m)
{
    return 440.0 * std::pow(2.0, (m - 69.0) / 12.0);
}

struct WindowSpec {
    bool asym;
    double ms;
    double fallMs;
};
// jit_mpe.frontend.WINDOWS
const WindowSpec kWindows[4] = {
    {false, 4096.0 / 48.0, 0.0},
    {false, 16384.0 / 48.0, 0.0},
    {true, 4096.0 / 48.0, 10.0},
    {true, 16384.0 / 48.0, 20.0},
};

std::vector<double> makeWindow(const WindowSpec& spec)
{
    const int n = static_cast<int>(std::lround(spec.ms * JitFrontend::kRate / 1000.0));
    std::vector<double> w(n);
    if (!spec.asym) {
        for (int i = 0; i < n; ++i) {
            w[i] = 0.5 * (1.0 - std::cos(2.0 * M_PI * i / n)); // periodic Hann
        }
    } else {
        const int nf = static_cast<int>(std::lround(spec.fallMs * JitFrontend::kRate / 1000.0));
        const int nr = n - nf;
        for (int i = 0; i < nr; ++i) {
            w[i] = 0.5 * (1.0 - std::cos(M_PI * (i + 0.5) / nr));
        }
        for (int i = 0; i < nf; ++i) {
            w[nr + i] = 0.5 * (1.0 + std::cos(M_PI * (i + 0.5) / nf));
        }
    }
    double sum = 0.0;
    for (double v : w) {
        sum += v;
    }
    for (double& v : w) {
        v /= sum;
    }
    return w;
}

} // namespace

struct JitFrontend::Fft {
    int n = 0;
    double* in = nullptr;
    fftw_complex* out = nullptr;
    fftw_plan plan = nullptr;
    explicit Fft(int size)
        : n(size)
    {
        std::lock_guard<std::mutex> lock(planMutex());
        in = fftw_alloc_real(static_cast<std::size_t>(n));
        out = fftw_alloc_complex(static_cast<std::size_t>(n / 2 + 1));
        plan = fftw_plan_dft_r2c_1d(n, in, out, FFTW_ESTIMATE);
    }
    ~Fft()
    {
        std::lock_guard<std::mutex> lock(planMutex());
        fftw_destroy_plan(plan);
        fftw_free(in);
        fftw_free(out);
    }
};

JitFrontend::JitFrontend(int inputRate)
    : resampler_(inputRate, kRate)
{
    for (const WindowSpec& spec : kWindows) {
        windows_.push_back(makeWindow(spec));
        const int n = static_cast<int>(windows_.back().size());
        int nfft = 1;
        while (nfft < n) {
            nfft <<= 1;
        }
        nfft_.push_back(nfft);
        ffts_.push_back(std::make_unique<Fft>(nfft));
        maxLength_ = std::max(maxLength_, n);

        // jit_mpe.frontend.logfreq_matrix(nfft)
        BandWeights bw;
        const double df = static_cast<double>(kRate) / nfft;
        const int bins = nfft / 2 + 1;
        for (int k = 0; k < kBands; ++k) {
            const double centre = kLowestMidi + (k - (kBinsPerSemitone - 1) / 2.0) / kBinsPerSemitone;
            const double fc = midiHz(centre);
            const double fl = midiHz(centre - 1.0 / kBinsPerSemitone);
            const double fh = midiHz(centre + 1.0 / kBinsPerSemitone);
            std::vector<double> tri;
            int first = -1;
            double sum = 0.0;
            for (int j = 0; j < bins; ++j) {
                const double fb = j * df;
                const double t = std::max(0.0, std::min((fb - fl) / (fc - fl), (fh - fb) / (fh - fc)));
                if (t > 0.0) {
                    if (first < 0) {
                        first = j;
                    }
                    tri.resize(static_cast<std::size_t>(j - first + 1), 0.0);
                    tri.back() = t;
                    sum += t;
                }
            }
            std::vector<float> w;
            if ((fh - fl) / 2.0 > df && sum > 0.0) {
                for (double t : tri) {
                    w.push_back(static_cast<float>(t / sum));
                }
            } else {
                const double j = fc / df;
                first = static_cast<int>(std::floor(j));
                w = {static_cast<float>(1.0 - (j - first)), static_cast<float>(j - first)};
            }
            bw.start.push_back(first);
            bw.w.push_back(std::move(w));
        }
        bands_.push_back(std::move(bw));
    }
    history_.assign(static_cast<std::size_t>(maxLength_), 0.0f); // samples before the start read zero
    historyStart_ = -maxLength_;
}

JitFrontend::~JitFrontend() = default;

const char* JitFrontend::channelName(int channel)
{
    static const char* names[4] = {"Hann 85 ms", "Hann 341 ms", "asymmetric 85 ms (10 ms fall)",
                                   "asymmetric 341 ms (20 ms fall)"};
    return channel >= 0 && channel < 4 ? names[channel] : "?";
}

std::string JitFrontend::describe() const
{
    return "JIT-MPE front end: |FFT| of 4 windows (Hann and asymmetric, 85 / 341 ms), 300 bands";
}

double JitFrontend::centreSeconds(int channel) const
{
    const std::vector<double>& w = windows_[channel];
    const int n = static_cast<int>(w.size());
    double moment = 0.0;
    for (int i = 0; i < n; ++i) {
        moment += w[i] * (n - i); // sample i (oldest first) is n - i samples behind the window end
    }
    return moment / kRate; // the window sums to 1
}

void JitFrontend::process(const float* samples, std::size_t count, std::vector<JitColumn>& columns)
{
    inputCount_ += static_cast<int64_t>(count);
    resampled_.clear();
    resampler_.process(samples, count, resampled_);
    history_.insert(history_.end(), resampled_.begin(), resampled_.end());
    total_ += static_cast<int64_t>(resampled_.size());
    while (nextEnd_ <= total_) {
        JitColumn column;
        column.end = nextEnd_;
        column.inputSample = inputCount_;
        column.netFrame = nextEnd_ % kHop == 0;
        compute(nextEnd_, column);
        columns.push_back(column);
        nextEnd_ += kColumn;
    }
    // Keep the samples the next column's longest window reaches
    const int64_t keepFrom = nextEnd_ - maxLength_;
    if (keepFrom > historyStart_) {
        const auto drop = static_cast<std::ptrdiff_t>(keepFrom - historyStart_);
        history_.erase(history_.begin(), history_.begin() + drop);
        historyStart_ = keepFrom;
    }
}

void JitFrontend::compute(int64_t end, JitColumn& column)
{
    for (int c = 0; c < kChannels; ++c) {
        const std::vector<double>& w = windows_[c];
        const int n = static_cast<int>(w.size());
        Fft& fft = *ffts_[c];
        const float* x = history_.data() + (end - n - historyStart_);
        for (int i = 0; i < n; ++i) {
            fft.in[i] = x[i] * w[i];
        }
        std::fill(fft.in + n, fft.in + fft.n, 0.0);
        fftw_execute(fft.plan);
        const BandWeights& bw = bands_[c];
        float* out = column.features.data() + c * kBands;
        for (int k = 0; k < kBands; ++k) {
            const std::vector<float>& wk = bw.w[k];
            double v = 0.0;
            for (std::size_t j = 0; j < wk.size(); ++j) {
                const fftw_complex& z = fft.out[bw.start[k] + static_cast<int>(j)];
                v += wk[j] * std::hypot(z[0], z[1]);
            }
            out[k] = static_cast<float>(std::log1p(kGain * v));
        }
    }
    // Silence: the newest 3763 samples (channel 0's length), population variance
    const int n0 = static_cast<int>(windows_[0].size());
    const float* x = history_.data() + (end - n0 - historyStart_);
    double mean = 0.0;
    for (int i = 0; i < n0; ++i) {
        mean += x[i];
    }
    mean /= n0;
    double var = 0.0;
    for (int i = 0; i < n0; ++i) {
        var += (x[i] - mean) * (x[i] - mean);
    }
    column.silent = var / n0 < kSilenceFloor;
}
