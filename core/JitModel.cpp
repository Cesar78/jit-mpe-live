#include "JitModel.h"

#include <cmath>
#include <cstring>
#include <fstream>
#include <sstream>

namespace {

float sigmoid(float x)
{
    return 1.0f / (1.0f + std::exp(-x));
}

std::string shapeText(const std::vector<int>& shape)
{
    std::string s = "[";
    for (std::size_t i = 0; i < shape.size(); ++i) {
        s += (i ? ", " : "") + std::to_string(shape[i]);
    }
    return s + "]";
}

} // namespace

const JitModel::Tensor* JitModel::find(const std::string& name, const std::vector<int>& shape,
                                       std::string& error) const
{
    const auto it = tensors_.find(name);
    if (it == tensors_.end()) {
        error = "missing tensor " + name;
        return nullptr;
    }
    if (!shape.empty() && it->second.shape != shape) {
        error = name + " has shape " + shapeText(it->second.shape) + ", expected " + shapeText(shape);
        return nullptr;
    }
    return &it->second;
}

bool JitModel::load(const std::string& path, std::string& error)
{
    loaded_ = false;
    tensors_.clear();
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        error = "cannot open " + path;
        return false;
    }
    std::string line;
    if (!std::getline(in, line) || line != "HSNET 1") {
        error = path + " is not an .hsnet file";
        return false;
    }
    while (std::getline(in, line) && line != "end") {
        std::istringstream header(line);
        std::string name;
        int ndim = 0;
        header >> name >> ndim;
        Tensor t;
        std::size_t count = 1;
        for (int i = 0; i < ndim; ++i) {
            int d = 0;
            header >> d;
            t.shape.push_back(d);
            count *= static_cast<std::size_t>(d);
        }
        if (!header || name.empty()) {
            error = "bad tensor header: " + line;
            return false;
        }
        t.data.resize(count);
        in.read(reinterpret_cast<char*>(t.data.data()), static_cast<std::streamsize>(count * sizeof(float)));
        if (!in) {
            error = "truncated tensor " + name;
            return false;
        }
        tensors_[name] = std::move(t);
    }
    if (line != "end") {
        error = path + ": missing end marker";
        return false;
    }

    auto ints = [&](const std::string& name, std::vector<int>& out) {
        const Tensor* t = find(name, {}, error);
        if (!t) {
            return false;
        }
        out.clear();
        for (float v : t->data) {
            out.push_back(static_cast<int>(std::lround(v)));
        }
        return true;
    };
    if (!ints("meta.harmonic_bands", harmonicBands_) || !ints("meta.offsets", offsets_)
        || !ints("meta.dilations", dilations_) || !ints("meta.delays", delays_)) {
        return false;
    }
    const Tensor* gather = find("encoder.gather_weight", {}, error);
    const Tensor* interval = find("encoder.interval_weight", {}, error);
    const Tensor* whh = find("gru.weight_hh_l0", {}, error);
    if (!gather || !interval || !whh || gather->shape.size() != 3 || interval->shape.size() != 3) {
        return false;
    }
    C_ = gather->shape[1];
    D_ = gather->shape[2];
    R_ = interval->shape[2];
    H_ = whh->shape[1];
    const int K = static_cast<int>(harmonicBands_.size());
    const int O = static_cast<int>(offsets_.size());
    const int L = static_cast<int>(dilations_.size());
    const int heads = static_cast<int>(delays_.size());

    struct Want {
        const float** target;
        std::string name;
        std::vector<int> shape;
    };
    std::vector<Want> wants = {
        {&mean_, "encoder.affine.mean", {2, kBands}},
        {&std_, "encoder.affine.std", {2, kBands}},
        {&conv0W_, "encoder.layers.0.weight", {C_, 2, 3, 7}},
        {&conv0B_, "encoder.layers.0.bias", {C_}},
        {&gatherW_, "encoder.gather_weight", {K, C_, D_}},
        {&gatherB_, "encoder.gather_bias", {D_}},
        {&noteB_, "encoder.note_bias", {kNotes, D_}},
        {&intervalW_, "encoder.interval_weight", {O, D_, R_}},
        {&intervalB_, "encoder.interval_bias", {R_}},
        {&outW_, "encoder.interval_out.weight", {D_, R_}},
        {&outB_, "encoder.interval_out.bias", {D_}},
        {&normW_, "encoder.norm.weight", {D_}},
        {&normB_, "encoder.norm.bias", {D_}},
        {&wih_, "gru.weight_ih_l0", {3 * H_, D_}},
        {&whh_, "gru.weight_hh_l0", {3 * H_, H_}},
        {&bih_, "gru.bias_ih_l0", {3 * H_}},
        {&bhh_, "gru.bias_hh_l0", {3 * H_}},
        {&presW_, "presence.weight", {heads, H_}},
        {&presB_, "presence.bias", {heads}},
        {&presNoteB_, "presence_bias", {kNotes, heads}},
    };
    dwW_.assign(L, nullptr);
    dwB_.assign(L, nullptr);
    pwW_.assign(L, nullptr);
    pwB_.assign(L, nullptr);
    for (int l = 1; l < L; ++l) {
        const std::string p = "encoder.layers." + std::to_string(l);
        wants.push_back({&dwW_[l], p + ".dw.weight", {C_, 1, 3, 7}});
        wants.push_back({&dwB_[l], p + ".dw.bias", {C_}});
        wants.push_back({&pwW_[l], p + ".pw.weight", {C_, C_, 1, 1}});
        wants.push_back({&pwB_[l], p + ".pw.bias", {C_}});
    }
    for (const Want& w : wants) {
        const Tensor* t = find(w.name, w.shape, error);
        if (!t) {
            return false;
        }
        *w.target = t->data.data();
    }
    if (dilations_.empty() || dilations_[0] != 1) {
        error = "the first layer must have dilation 1";
        return false;
    }

    onsetDelays_.clear();
    onsetW_ = onsetB_ = nullptr;
    if (tensors_.count("onset_weight")) {
        std::vector<int> onsetDelays;
        if (!ints("meta.onset_delays", onsetDelays)) {
            return false;
        }
        const int k = static_cast<int>(onsetDelays.size());
        const Tensor* w = find("onset_weight", {kNotes, H_, k}, error);
        const Tensor* b = find("onset_bias", {kNotes, k}, error);
        if (!w || !b) {
            return false;
        }
        onsetW_ = w->data.data();
        onsetB_ = b->data.data();
        onsetDelays_ = onsetDelays;
    }

    bias_.clear();
    const auto bias = tensors_.find("meta.bias");
    if (bias != tensors_.end()) {
        if (bias->second.shape != std::vector<int>{kNotes, heads}) {
            error = "meta.bias has shape " + shapeText(bias->second.shape);
            return false;
        }
        bias_ = bias->second.data;
    }

    x_.assign(2 * kBands, 0.0f);
    h_.assign(C_ * kBands, 0.0f);
    y_.assign(C_ * kBands, 0.0f);
    u_.assign(kBands * C_, 0.0f);
    v_.assign(kNotes * D_, 0.0f);
    m_.assign(kNotes * R_, 0.0f);
    gi_.assign(3 * H_, 0.0f);
    gh_.assign(3 * H_, 0.0f);
    loaded_ = true;
    reset();
    return true;
}

void JitModel::reset()
{
    cache_.assign(dilations_.size(), {});
    for (std::size_t l = 0; l < dilations_.size(); ++l) {
        cache_[l].assign(2 * (l == 0 ? 2 : C_) * kBands, 0.0f);
    }
    gruH_.assign(kNotes * H_, 0.0f);
}

void JitModel::step(const float* features, float* logits, float* onsetLogits)
{
    const int F = kBands;
    const int C = C_;

    // Standardise
    for (int i = 0; i < 2 * F; ++i) {
        x_[i] = (features[i] - mean_[i]) / std_[i];
    }

    // Layers: out(t) = conv over the frames t-2, t-1, t (kernel time index 0, 1, 2), zero beyond the band edges.
    // Layer 0: h = relu(conv(x)); layers >= 1: h += relu(pw(dw(h))).
    const int L = static_cast<int>(dilations_.size());
    for (int l = 0; l < L; ++l) {
        const int cin = l == 0 ? 2 : C;
        const float* cur = l == 0 ? x_.data() : h_.data();
        std::vector<float>& cache = cache_[l];
        const float* frames[3] = {cache.data(), cache.data() + cin * F, cur};
        const int d = dilations_[l];
        if (l == 0) {
            for (int o = 0; o < C; ++o) {
                float* out = y_.data() + o * F;
                for (int f = 0; f < F; ++f) {
                    out[f] = conv0B_[o];
                }
                for (int c = 0; c < cin; ++c) {
                    for (int dt = 0; dt < 3; ++dt) {
                        const float* src = frames[dt] + c * F;
                        for (int j = 0; j < 7; ++j) {
                            const float w = conv0W_[((o * cin + c) * 3 + dt) * 7 + j];
                            const int shift = (j - 3) * d;
                            const int f0 = std::max(0, -shift), f1 = std::min(F, F - shift);
                            for (int f = f0; f < f1; ++f) {
                                out[f] += w * src[f + shift];
                            }
                        }
                    }
                }
            }
        } else {
            // Depthwise into u_ (as scratch, channel-major), then pointwise into y_
            float* dw = u_.data();
            for (int c = 0; c < C; ++c) {
                float* out = dw + c * F;
                for (int f = 0; f < F; ++f) {
                    out[f] = dwB_[l][c];
                }
                for (int dt = 0; dt < 3; ++dt) {
                    const float* src = frames[dt] + c * F;
                    for (int j = 0; j < 7; ++j) {
                        const float w = dwW_[l][(c * 3 + dt) * 7 + j];
                        const int shift = (j - 3) * d;
                        const int f0 = std::max(0, -shift), f1 = std::min(F, F - shift);
                        for (int f = f0; f < f1; ++f) {
                            out[f] += w * src[f + shift];
                        }
                    }
                }
            }
            for (int o = 0; o < C; ++o) {
                float* out = y_.data() + o * F;
                for (int f = 0; f < F; ++f) {
                    out[f] = pwB_[l][o];
                }
                for (int c = 0; c < C; ++c) {
                    const float w = pwW_[l][o * C + c];
                    const float* src = dw + c * F;
                    for (int f = 0; f < F; ++f) {
                        out[f] += w * src[f];
                    }
                }
            }
        }
        // Shift the cache: drop t-2, keep t-1, append the current input
        std::memmove(cache.data(), cache.data() + cin * F, sizeof(float) * cin * F);
        std::memcpy(cache.data() + cin * F, cur, sizeof(float) * cin * F);
        for (int i = 0; i < C * F; ++i) {
            const float r = y_[i] > 0.0f ? y_[i] : 0.0f;
            h_[i] = l == 0 ? r : h_[i] + r;
        }
    }

    // Band-major copy u[band][c]
    for (int c = 0; c < C; ++c) {
        for (int f = 0; f < F; ++f) {
            u_[f * C + c] = h_[c * F + f];
        }
    }

    // Harmonic gather: v[p] = relu(sum_k u[band_k + 3 p] W[k] + b + noteBias[p])
    const int K = static_cast<int>(harmonicBands_.size());
    const int D = D_;
    for (int p = 0; p < kNotes; ++p) {
        float* out = v_.data() + p * D;
        for (int e = 0; e < D; ++e) {
            out[e] = gatherB_[e] + noteB_[p * D + e];
        }
        for (int k = 0; k < K; ++k) {
            const int band = harmonicBands_[k] + 3 * p;
            if (band < 0 || band >= F) {
                continue;
            }
            const float* src = u_.data() + band * C;
            const float* w = gatherW_ + k * C * D;
            for (int c = 0; c < C; ++c) {
                const float s = src[c];
                const float* wr = w + c * D;
                for (int e = 0; e < D; ++e) {
                    out[e] += s * wr[e];
                }
            }
        }
        for (int e = 0; e < D; ++e) {
            out[e] = out[e] > 0.0f ? out[e] : 0.0f;
        }
    }

    // Interval aggregation: m[p] = relu(sum_o v[p + offset_o] W[o] + b); v += out(m); LayerNorm
    const int O = static_cast<int>(offsets_.size());
    const int R = R_;
    for (int p = 0; p < kNotes; ++p) {
        float* out = m_.data() + p * R;
        for (int r = 0; r < R; ++r) {
            out[r] = intervalB_[r];
        }
        for (int o = 0; o < O; ++o) {
            const int q = p + offsets_[o];
            if (q < 0 || q >= kNotes) {
                continue;
            }
            const float* src = v_.data() + q * D;
            const float* w = intervalW_ + o * D * R;
            for (int e = 0; e < D; ++e) {
                const float s = src[e];
                const float* wr = w + e * R;
                for (int r = 0; r < R; ++r) {
                    out[r] += s * wr[r];
                }
            }
        }
        for (int r = 0; r < R; ++r) {
            out[r] = out[r] > 0.0f ? out[r] : 0.0f;
        }
    }
    for (int p = 0; p < kNotes; ++p) {
        float* vp = v_.data() + p * D;
        const float* mp = m_.data() + p * R;
        double mean = 0.0;
        for (int e = 0; e < D; ++e) {
            float s = outB_[e];
            for (int r = 0; r < R; ++r) {
                s += outW_[e * R + r] * mp[r];
            }
            vp[e] += s;
            mean += vp[e];
        }
        mean /= D;
        double var = 0.0;
        for (int e = 0; e < D; ++e) {
            const double z = vp[e] - mean;
            var += z * z;
        }
        const float inv = static_cast<float>(1.0 / std::sqrt(var / D + 1e-5));
        for (int e = 0; e < D; ++e) {
            vp[e] = static_cast<float>(vp[e] - mean) * inv * normW_[e] + normB_[e];
        }
    }

    // GRU per note (PyTorch gate order r, z, n), then the heads
    const int H = H_;
    const int heads = this->heads();
    for (int p = 0; p < kNotes; ++p) {
        const float* xp = v_.data() + p * D;
        float* hp = gruH_.data() + p * H;
        for (int g = 0; g < 3 * H; ++g) {
            float si = bih_[g], sh = bhh_[g];
            const float* wi = wih_ + g * D;
            const float* wh = whh_ + g * H;
            for (int e = 0; e < D; ++e) {
                si += wi[e] * xp[e];
            }
            for (int e = 0; e < H; ++e) {
                sh += wh[e] * hp[e];
            }
            gi_[g] = si;
            gh_[g] = sh;
        }
        for (int e = 0; e < H; ++e) {
            const float r = sigmoid(gi_[e] + gh_[e]);
            const float z = sigmoid(gi_[H + e] + gh_[H + e]);
            const float n = std::tanh(gi_[2 * H + e] + r * gh_[2 * H + e]);
            hp[e] = (1.0f - z) * n + z * hp[e];
        }
        for (int j = 0; j < heads; ++j) {
            float s = presB_[j] + presNoteB_[p * heads + j];
            for (int e = 0; e < H; ++e) {
                s += presW_[j * H + e] * hp[e];
            }
            logits[p * heads + j] = s;
        }
        if (onsetLogits && onsetW_) {
            const int k = onsetHeads();
            const float* w = onsetW_ + p * H * k;
            for (int j = 0; j < k; ++j) {
                float s = onsetB_[p * k + j];
                for (int e = 0; e < H; ++e) {
                    s += w[e * k + j] * hp[e];
                }
                onsetLogits[p * k + j] = s;
            }
        }
    }
}
