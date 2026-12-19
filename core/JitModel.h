#pragma once

#include <map>
#include <string>
#include <vector>

// Streaming inference of JIT-MPE's model S (Kobayashi 2026, github.com/Frieve-A/jit-mpe, MIT licence): the
// released system (stage 2 checkpoint), exported by tools/export_released.py. Besides the presence heads it computes
// the stage-2 onset heads when the file has them (onset_weight, onset_bias, meta.onset_delays): the paper uses them
// only as a training aid, but on piano they detect note starts much better than rising edges of presence (onset F1
// 89.5 against 78.5 at the 70 ms heads, on 8 rendered MAESTRO pieces; see README.md). Plain C++, one 20 ms frame
// at a time, equal to the model's causal forward() in PyTorch (tests/jit_test.cpp).
//
// Per frame: input [2 x 300] (JIT-MPE's front end channels 2 and 3: the 85 ms and 341 ms asymmetric windows,
// bands at 1/3 semitone from MIDI 20 2/3; see JitFrontend), output presence logits [88 x heads] for MIDI
// 21..108, and optionally onset logits [88 x onset heads]. Head j, with delay delays()[j] (onsetDelays()[j]) frames,
// describes the frame t - d. Onset heads: logit = onset_weight[note] . gru state + onset_bias[note], per note.
//
// Network: per-band standardisation; a 3 x 7 convolution and seven residual depthwise-separable convolutions
// over (time, band) with frequency dilations 1..64, each seeing the current and two previous frames (cached);
// a harmonic gather from 300 bands to 64 features per note (harmonics 0.5, 1, 1.5, 2..16); an interval
// aggregation over fixed pitch offsets; LayerNorm; one GRU per note (64 units, weights shared); linear heads.
//
// The released calibration (a note is on when logit + bias >= 0, one bias per register and head) comes with the
// model as the tensor meta.bias [88 x heads]; bias() is empty if the file has none.
class JitModel {
public:
    static constexpr int kBands = 300;
    static constexpr int kNotes = 88;

    // Reads an .hsnet file; false with a message on any mismatch
    bool load(const std::string& path, std::string& error);
    bool loaded() const { return loaded_; }
    // Zero state: the convolution caches hold the feature mean, the GRU state is zero
    void reset();
    // One frame: features [2 * 300] (channel-major) -> logits [88 * heads] (note-major) and, if onsetLogits is not
    // null and the model has onset heads, onset logits [88 * onsetHeads()] (note-major)
    void step(const float* features, float* logits, float* onsetLogits = nullptr);

    int heads() const { return static_cast<int>(delays_.size()); }
    const std::vector<int>& delays() const { return delays_; }
    // Calibrated decision biases [88 * heads] (note-major), or empty
    const std::vector<float>& bias() const { return bias_; }
    // Onset heads (empty if the file has none, e.g. exported before they were kept)
    bool hasOnsets() const { return !onsetDelays_.empty(); }
    int onsetHeads() const { return static_cast<int>(onsetDelays_.size()); }
    const std::vector<int>& onsetDelays() const { return onsetDelays_; }

private:
    struct Tensor {
        std::vector<int> shape;
        std::vector<float> data;
    };
    const Tensor* find(const std::string& name, const std::vector<int>& shape, std::string& error) const;

    std::map<std::string, Tensor> tensors_;
    bool loaded_ = false;
    int C_ = 0, D_ = 0, R_ = 0, H_ = 0;
    std::vector<int> harmonicBands_, offsets_, dilations_, delays_, onsetDelays_;
    std::vector<float> bias_;

    // Weights (pointers into tensors_)
    const float *mean_ = nullptr, *std_ = nullptr;
    const float *conv0W_ = nullptr, *conv0B_ = nullptr;
    std::vector<const float*> dwW_, dwB_, pwW_, pwB_;
    const float *gatherW_ = nullptr, *gatherB_ = nullptr, *noteB_ = nullptr;
    const float *intervalW_ = nullptr, *intervalB_ = nullptr, *outW_ = nullptr, *outB_ = nullptr;
    const float *normW_ = nullptr, *normB_ = nullptr;
    const float *wih_ = nullptr, *whh_ = nullptr, *bih_ = nullptr, *bhh_ = nullptr;
    const float *presW_ = nullptr, *presB_ = nullptr, *presNoteB_ = nullptr;
    const float *onsetW_ = nullptr, *onsetB_ = nullptr; // [88][H][onset heads], [88][onset heads]

    // State: per layer, the inputs of the two previous frames [2][channels][300]; GRU state [88][H]
    std::vector<std::vector<float>> cache_;
    std::vector<float> gruH_;
    // Work buffers
    std::vector<float> x_, h_, y_, u_, v_, m_, gi_, gh_;
};
