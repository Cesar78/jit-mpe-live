// Checks the C++ port against JIT-MPE's own Python code.
//
//   jit_test MODEL.hsnet REF_PREFIX
//       REF_PREFIX.{audio,features,silent,logits}.npy from tools/export_released.py --reference:
//       1. JitFrontend fed with the 44.1 kHz audio in 512-sample blocks: its network frames against
//          Frontend.clip's features (all four channels) and deadline.analyse's silence flags;
//       2. JitModel over the C++ features (channels 2, 3) against model(features)'s presence logits, and the
//          calibrated decisions (logit + bias >= 0) that differ;
//       2b. if the model has onset heads and REF_PREFIX.onset_logits.npy exists: its onset logits against PyTorch's,
//          and OnsetPicker on PyTorch's onset probabilities against the starts picked in Python (REF_PREFIX.onsets.npy);
//       3. Resampler 48 -> 44.1 kHz on a 1 kHz sine against the exact sine (after the filter delay); scipy's
//          resample_poly, whose filter it uses, has the same error (-63.6 dB);
//       4. if REF_PREFIX.input.npy exists (the file at its own rate): the live path, Resampler + JitFrontend +
//          JitModel, against JIT-MPE on soxr-resampled audio (calibrated decisions differing: at most 1% of those on).
#include "JitFrontend.h"
#include "JitModel.h"
#include "OnsetPicker.h"
#include "Resampler.h"

#include <algorithm>
#include <array>
#include <bitset>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace {

[[noreturn]] void fail(const std::string& message)
{
    std::fprintf(stderr, "jit_test: %s\n", message.c_str());
    std::exit(2);
}

// .npy reader: little-endian float32 ('<f4') or uint8 ('|u1'), C order; returns float values
std::vector<float> readNpy(const std::string& path, std::vector<std::size_t>& shape)
{
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        fail("cannot open " + path);
    }
    char magic[8];
    in.read(magic, 8);
    if (!in || std::memcmp(magic, "\x93NUMPY", 6) != 0) {
        fail(path + " is not an .npy file");
    }
    std::size_t headerLength = 0;
    if (magic[6] == 1) {
        unsigned char b[2];
        in.read(reinterpret_cast<char*>(b), 2);
        headerLength = b[0] | (b[1] << 8);
    } else {
        unsigned char b[4];
        in.read(reinterpret_cast<char*>(b), 4);
        headerLength = b[0] | (b[1] << 8) | (b[2] << 16) | (static_cast<std::size_t>(b[3]) << 24);
    }
    std::string header(headerLength, ' ');
    in.read(&header[0], static_cast<std::streamsize>(headerLength));
    const bool f4 = header.find("'<f4'") != std::string::npos;
    const bool u1 = header.find("'|u1'") != std::string::npos;
    if ((!f4 && !u1) || header.find("'fortran_order': False") == std::string::npos) {
        fail(path + ": expected float32 or uint8 in C order");
    }
    shape.clear();
    const std::size_t open = header.find('(', header.find("'shape'"));
    const std::size_t close = header.find(')', open);
    std::size_t count = 1;
    for (std::size_t i = open + 1; i < close;) {
        while (i < close && (header[i] == ' ' || header[i] == ',')) {
            ++i;
        }
        if (i >= close) {
            break;
        }
        const std::size_t d = std::strtoull(header.c_str() + i, nullptr, 10);
        shape.push_back(d);
        count *= d;
        while (i < close && header[i] != ',') {
            ++i;
        }
    }
    std::vector<float> out(count);
    if (f4) {
        in.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(count * 4));
    } else {
        std::vector<uint8_t> raw(count);
        in.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(count));
        for (std::size_t i = 0; i < count; ++i) {
            out[i] = raw[i];
        }
    }
    if (!in) {
        fail(path + ": truncated");
    }
    return out;
}

bool testResampler()
{
    const int inRate = 48000, outRate = 44100;
    const double f = 1000.0;
    std::vector<float> in(inRate);
    for (std::size_t i = 0; i < in.size(); ++i) {
        in[i] = static_cast<float>(0.5 * std::sin(2.0 * M_PI * f * i / inRate));
    }
    Resampler r(inRate, outRate);
    std::vector<float> out;
    for (std::size_t i = 0; i < in.size(); i += 480) {
        r.process(in.data() + i, std::min<std::size_t>(480, in.size() - i), out);
    }
    const double delay = r.delaySeconds();
    double err = 0.0, ref = 0.0;
    for (std::size_t m = outRate / 10; m + outRate / 10 < out.size(); ++m) {
        const double want = 0.5 * std::sin(2.0 * M_PI * f * (m / static_cast<double>(outRate) - delay));
        err += (out[m] - want) * (out[m] - want);
        ref += want * want;
    }
    // scipy.signal.resample_poly(x, 147, 160) gives -63.6 dB on this sine too (the Kaiser beta 5 filter's ripple)
    const double db = 10.0 * std::log10(err / ref);
    const bool ok = db < -60.0;
    std::printf("Resampler 48 -> 44.1 kHz (L %d, M %d, delay %.3f ms): 1 kHz sine, error %.1f dB  [%s]\n", r.up(),
                r.down(), 1e3 * delay, db, ok ? " ok " : "FAIL");
    return ok;
}

} // namespace

int main(int argc, char* argv[])
{
    if (argc != 3) {
        std::fprintf(stderr, "usage: jit_test MODEL.hsnet REF_PREFIX\n");
        return 2;
    }
    const std::string ref = argv[2];
    std::vector<std::size_t> aShape, fShape, sShape, lShape;
    const std::vector<float> audio = readNpy(ref + ".audio.npy", aShape);
    const std::vector<float> features = readNpy(ref + ".features.npy", fShape);
    const std::vector<float> silent = readNpy(ref + ".silent.npy", sShape);
    const std::vector<float> logits = readNpy(ref + ".logits.npy", lShape);
    const std::size_t T = fShape[0];
    const std::size_t B = JitFrontend::kBands;
    if (fShape.size() != 3 || fShape[1] != 4 || fShape[2] != B || sShape[0] != T || lShape[0] != T) {
        fail("reference shapes do not match");
    }
    bool ok = true;

    // 1. Front end
    JitFrontend frontend(JitFrontend::kRate);
    std::vector<JitColumn> columns, frames;
    const auto t0 = std::chrono::steady_clock::now();
    for (std::size_t i = 0; i < audio.size(); i += 512) {
        columns.clear();
        frontend.process(audio.data() + i, std::min<std::size_t>(512, audio.size() - i), columns);
        for (const JitColumn& c : columns) {
            if (c.netFrame) {
                frames.push_back(c);
            }
        }
    }
    const double frontSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (frames.size() < T) {
        fail("the front end produced " + std::to_string(frames.size()) + " frames, expected " + std::to_string(T));
    }
    double maxDiff[4] = {0, 0, 0, 0};
    std::size_t silentDiff = 0;
    for (std::size_t t = 0; t < T; ++t) {
        if (frames[t].end != static_cast<int64_t>((t + 1) * JitFrontend::kHop)) {
            fail("frame " + std::to_string(t) + " ends at " + std::to_string(frames[t].end));
        }
        for (int c = 0; c < 4; ++c) {
            for (std::size_t k = 0; k < B; ++k) {
                const double d = std::abs(frames[t].features[c * B + k] - features[(t * 4 + c) * B + k]);
                maxDiff[c] = std::max(maxDiff[c], d);
            }
        }
        silentDiff += frames[t].silent != (silent[t] != 0.0f);
    }
    const double worst = *std::max_element(maxDiff, maxDiff + 4);
    const bool frontOk = worst < 2e-3 && silentDiff == 0;
    ok = ok && frontOk;
    std::printf("JitFrontend vs Frontend.clip: %zu frames, max |difference| per channel %.1e %.1e %.1e %.1e "
                "(features up to about 8), silence flags differing %zu of %zu  [%s]\n",
                T, maxDiff[0], maxDiff[1], maxDiff[2], maxDiff[3], silentDiff, T, frontOk ? " ok " : "FAIL");
    std::printf("  front end: %.3f ms per 10 ms column (4 windows): %.1f%% of one core\n",
                1e3 * frontSeconds / (2.0 * T), 100.0 * frontSeconds / (T * 0.020));

    // 2. Model on the C++ features
    JitModel model;
    std::string error;
    if (!model.load(argv[1], error)) {
        fail(error);
    }
    const int heads = model.heads();
    if (lShape[1] != JitModel::kNotes || lShape[2] != static_cast<std::size_t>(heads)) {
        fail("reference logits do not match the model's heads");
    }
    const std::vector<float>& bias = model.bias();
    if (bias.empty()) {
        fail("the model has no calibration biases (meta.bias)");
    }
    const std::size_t perFrame = JitModel::kNotes * heads;
    std::vector<float> out(perFrame);
    double maxLogit = 0.0, maxAbs = 0.0;
    std::size_t flips = 0, positives = 0;
    const auto t1 = std::chrono::steady_clock::now();
    for (std::size_t t = 0; t < T; ++t) {
        model.step(frames[t].features.data() + 2 * B, out.data()); // channels 2, 3
        for (std::size_t i = 0; i < perFrame; ++i) {
            const float want = logits[t * perFrame + i];
            maxLogit = std::max(maxLogit, static_cast<double>(std::abs(out[i] - want)));
            maxAbs = std::max(maxAbs, static_cast<double>(std::abs(want)));
            flips += (out[i] + bias[i] >= 0.0f) != (want + bias[i] >= 0.0f);
            positives += want + bias[i] >= 0.0f;
        }
    }
    const double modelSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
    const bool modelOk = maxLogit < 1e-2 && flips <= T * perFrame / 10000;
    ok = ok && modelOk;
    std::printf("JitModel (on the C++ features) vs PyTorch: %zu frames, %d heads: max |logit difference| %.1e "
                "(logits up to %.1f), calibrated decisions differing %zu of %zu (%zu on)  [%s]\n",
                T, heads, maxLogit, maxAbs, flips, T * perFrame, positives, modelOk ? " ok " : "FAIL");
    std::printf("  model: %.3f ms per 20 ms frame: %.1f%% of one core\n", 1e3 * modelSeconds / T,
                100.0 * modelSeconds / (T * 0.020));

    // 2b. Onset heads
    if (model.hasOnsets() && std::ifstream(ref + ".onset_logits.npy")) {
        std::vector<std::size_t> oShape, pShape;
        const std::vector<float> onsetRef = readNpy(ref + ".onset_logits.npy", oShape);
        const std::vector<float> picked = readNpy(ref + ".onsets.npy", pShape);
        const int k = model.onsetHeads();
        if (oShape.size() != 3 || oShape[0] != T || oShape[2] != static_cast<std::size_t>(k)) {
            fail("reference onset logits do not match the model's onset heads");
        }
        JitModel m2;
        if (!m2.load(argv[1], error)) {
            fail(error);
        }
        std::vector<float> onsetOut(JitModel::kNotes * k);
        double maxOnset = 0.0;
        for (std::size_t t = 0; t < T; ++t) {
            m2.step(frames[t].features.data() + 2 * B, out.data(), onsetOut.data());
            for (std::size_t i = 0; i < onsetOut.size(); ++i) {
                maxOnset = std::max(maxOnset, static_cast<double>(std::abs(onsetOut[i] - onsetRef[t * onsetOut.size() + i])));
            }
        }
        // The picker on PyTorch's probabilities must reproduce Python's starts exactly
        std::vector<std::vector<char>> want(k, std::vector<char>(T * JitModel::kNotes, 0));
        const std::size_t n = pShape.empty() ? 0 : pShape[0];
        for (std::size_t i = 0; i < n; ++i) {
            want[static_cast<int>(picked[3 * i])][static_cast<std::size_t>(picked[3 * i + 1]) * JitModel::kNotes
                                                  + static_cast<std::size_t>(picked[3 * i + 2])] = 1;
        }
        std::size_t found = 0, missing = 0, extra = 0;
        for (int h = 0; h < k; ++h) {
            OnsetPicker picker;
            std::array<float, JitModel::kNotes> probability{}, peak{};
            for (std::size_t t = 0; t < T; ++t) {
                for (int p = 0; p < JitModel::kNotes; ++p) {
                    probability[p] = 1.0f / (1.0f + std::exp(-onsetRef[(t * JitModel::kNotes + p) * k + h]));
                }
                const std::bitset<JitModel::kNotes> s = picker.step(probability.data(), 0.5f, peak);
                if (t == 0) {
                    continue;
                }
                for (int p = 0; p < JitModel::kNotes; ++p) {
                    const bool w = want[h][(t - 1) * JitModel::kNotes + p] != 0; // a start found at t peaked at t - 1
                    found += s[p] && w;
                    extra += s[p] && !w;
                    missing += !s[p] && w;
                }
            }
        }
        const bool onsetOk = maxOnset < 1e-2 && missing == 0 && extra == 0;
        ok = ok && onsetOk;
        std::printf("Onset heads (C++ features) vs PyTorch: %d heads, max |logit difference| %.1e; OnsetPicker vs "
                    "Python: %zu starts, %zu missing, %zu extra  [%s]\n",
                    k, maxOnset, found, missing, extra, onsetOk ? " ok " : "FAIL");
    } else {
        std::printf("Onset heads: not in the model or no reference (skipped)\n");
    }

    // 4. The live path: the file's own samples (e.g. 48 kHz) through Resampler + JitFrontend + JitModel, against
    // JIT-MPE on soxr-resampled audio. The resamplers differ (scipy's filter, 0.23 ms delay), so a few decisions
    // near the threshold may too.
    std::ifstream rateFile(ref + ".input_rate.txt");
    int inputRate = 0;
    if (rateFile >> inputRate && inputRate > 0) {
        std::vector<std::size_t> iShape;
        const std::vector<float> input = readNpy(ref + ".input.npy", iShape);
        JitFrontend live(inputRate);
        JitModel liveModel;
        if (!liveModel.load(argv[1], error)) {
            fail(error);
        }
        std::vector<JitColumn> liveColumns;
        std::size_t t = 0, liveFlips = 0, livePositives = 0;
        double liveMax = 0.0;
        for (std::size_t i = 0; i < input.size() && t < T; i += 480) {
            liveColumns.clear();
            live.process(input.data() + i, std::min<std::size_t>(480, input.size() - i), liveColumns);
            for (const JitColumn& c : liveColumns) {
                if (!c.netFrame || t >= T) {
                    continue;
                }
                liveModel.step(c.features.data() + 2 * B, out.data());
                for (std::size_t k = 0; k < perFrame; ++k) {
                    const float want = logits[t * perFrame + k];
                    liveMax = std::max(liveMax, static_cast<double>(std::abs(out[k] - want)));
                    liveFlips += (out[k] + bias[k] >= 0.0f) != (want + bias[k] >= 0.0f);
                    livePositives += want + bias[k] >= 0.0f;
                }
                ++t;
            }
        }
        const bool liveOk = t == T && liveFlips <= livePositives / 100;
        ok = ok && liveOk;
        std::printf("Live path (%d Hz input, C++ resampler) vs JIT-MPE (soxr): %zu frames: max |logit difference| "
                    "%.2f, calibrated decisions differing %zu (%.2f%% of the %zu on)  [%s]\n",
                    inputRate, t, liveMax, liveFlips, 100.0 * liveFlips / std::max<std::size_t>(1, livePositives),
                    livePositives, liveOk ? " ok " : "FAIL");
    }

    // 3. Resampler
    ok = testResampler() && ok;
    return ok ? 0 : 1;
}
