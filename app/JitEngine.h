#pragma once

#include "AudioInput.h"
#include "ColumnFrontend.h"
#include "JitModel.h"
#include "OnsetPicker.h"
#include "WavWriter.h"

#include <array>
#include <atomic>
#include <bitset>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

// Network output for one 20 ms frame, for the chosen head
struct JitNotes {
    int64_t sample = 0;                  // input samples received when the frame's windows ended
    int64_t end = 0;                     // the frame's end in 44.1 kHz samples since the start (JitColumn::end)
    int delay = 0;                       // the presence head's delay d in frames: it describes the frame d earlier
    bool silent = false;                 // the described frame was silent (all notes off, as in JIT-MPE)
    std::array<float, 88> probability{}; // presence, MIDI 21..108
    std::bitset<88> on;                  // notes sounding (see JitEngine: presence or onset detection)
    // Onset detection only
    bool onsetMode = false;
    int startDelay = 0;                  // the starts describe the frame startDelay frames before this one
    std::bitset<88> starts;              // notes struck (a peak of the onset head)
    std::array<float, 88> startProbability{}; // their peak probabilities
};

// Input (microphone or any InputSource) -> front end (JitFrontend, every 10 ms) -> JitModel (every 20 ms) on one worker thread.
//
// Two ways to detect notes:
//   - onsets (when the model has onset heads): a note is struck at a peak of the chosen onset head
//     (OnsetPicker: probability >= the onset threshold, a local maximum, reported one frame later, so onset head d
//     describes the frame d + 1 back), unless that frame is silent. It then sounds for at least kMinHoldFrames
//     (100 ms) and for as long after as the 70 ms presence head (d = 4) keeps it on, with the presence decisions
//     below. Presence alone never starts a note, and a new peak re-strikes a sounding one;
//   - presence (default): a note sounds while the chosen presence head says it is on.
//
// Presence decisions, per note and frame of a head:
//   - calibrated: on when logit + bias >= 0, with the released bias of the note's register and the head
//     (MIDI 21-47, 48-71, 72-91, and one for 92-108), i.e. probability >= sigmoid(-bias);
//   - otherwise (default): probability >= the threshold;
//   - hysteresis: a note that is on stays on while its probability is >= min(off threshold, its on threshold);
//   - silence: if the frame the head describes is silent (short-window variance below -96 dBFS), no note is on.
class JitEngine {
public:
    explicit JitEngine(int device);
    ~JitEngine();

    bool start(std::string& error);
    void stop();
    bool running() const { return running_; }
    // The input used by the next start() (not owned; must outlive the engine's use of it); nullptr: the microphone
    void setSource(InputSource* source) { source_ = source ? source : &audio_; }

    // Loads a model (.hsnet) for the network; may be called while running. Empty path: no network.
    bool setModel(const std::string& path, std::string& error);
    void setNetEnabled(bool enabled);
    bool netEnabled() const { return netEnabled_; }
    bool modelLoaded() const;
    std::vector<int> delays() const;
    bool hasCalibration() const;

    enum class Detect { Presence, Onsets };
    void setDetect(Detect detect);
    Detect detect() const { return detect_; }
    bool hasOnsets() const;
    std::vector<int> onsetDelays() const;
    void setOnsetHead(int index) { onsetHead_ = index; }
    void setOnsetThreshold(float probability) { onsetThreshold_ = probability; }
    float onsetThreshold() const { return onsetThreshold_; }
    static constexpr int kMinHoldFrames = 5;
    static constexpr int kHoldDelay = 4; // the presence head that holds struck notes

    void setHead(int index) { head_ = index; }
    void setCalibrated(bool calibrated) { calibrated_ = calibrated; }
    void setThreshold(float probability) { threshold_ = probability; }
    void setOffThreshold(float probability) { offThreshold_ = probability; }
    bool calibrated() const { return calibrated_; }
    float threshold() const { return threshold_; }
    float offThreshold() const { return offThreshold_; }
    // The calibrated on threshold (probability) range of the current head, for the status line
    void calibratedRange(float& low, float& high) const;

    // Called on the worker thread with every frame's notes (set before start)
    void setListener(std::function<void(const JitNotes&)> listener) { listener_ = std::move(listener); }

    // Move all columns / notes produced since the last call
    void takeColumns(std::vector<JitColumn>& columns);
    void takeNotes(std::vector<JitNotes>& notes);

    // Writes the input samples (mono, the input rate) to a WAV file, overwriting it; needs a running stream
    bool startRecording(const std::string& path, std::string& error);
    void stopRecording();
    bool recording() const { return recording_; }
    int64_t recordedSamples() const { return recorded_.load(); }

    const InputSource& input() const { return *source_; }
    const ColumnFrontend* frontend() const { return frontend_.get(); }
    // Fraction of real time spent in the front end and in the network (smoothed); model time per frame
    double frontendLoad() const { return frontLoad_.load(); }
    double netLoad() const { return netLoad_.load(); }
    double modelMilliseconds() const { return modelMs_.load(); }

private:
    void run();
    void decide(const JitColumn& frame, const std::vector<float>& logits, int heads,
                const std::vector<float>& onsetLogits, JitNotes& notes);

    AudioInput audio_;
    InputSource* source_ = &audio_;
    std::unique_ptr<ColumnFrontend> frontend_;
    std::thread worker_;
    std::atomic<bool> running_{false};

    mutable std::mutex modelMutex_;
    std::unique_ptr<JitModel> model_;
    bool resetModel_ = true;
    std::atomic<bool> netEnabled_{false};
    // Defaults: little chord flicker without losing notes on the first GuitarSet test song (README, Chords)
    std::atomic<int> head_{3};
    std::atomic<bool> calibrated_{false};
    std::atomic<float> threshold_{0.9f};
    std::atomic<float> offThreshold_{0.2f};
    std::atomic<Detect> detect_{Detect::Presence};
    std::atomic<int> onsetHead_{2};
    std::atomic<float> onsetThreshold_{0.5f};
    std::vector<OnsetPicker> pickers_; // one per onset head, all run every frame
    std::array<int, 88> hold_{};       // frames of minimum hold left
    std::function<void(const JitNotes&)> listener_;
    std::bitset<88> held_;
    std::vector<bool> silentHistory_; // the newest frame last

    std::mutex recordMutex_;
    WavWriter recorder_;
    std::atomic<bool> recording_{false};
    std::atomic<int64_t> recorded_{0};

    std::atomic<double> frontLoad_{0.0};
    std::atomic<double> netLoad_{0.0};
    std::atomic<double> modelMs_{0.0};

    std::mutex outMutex_;
    std::vector<JitColumn> columns_;
    std::vector<JitNotes> notes_;
};
