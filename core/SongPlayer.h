#pragma once

#include "InputSource.h"

#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

// A WAV file as the engine's input. The audio output's callback calls render(), which mixes the song into the output
// (unless muted) and at the same moment pushes the same samples into the ring the engine reads: the analysis runs on
// exactly what is heard, at the speed it is heard, and needs no microphone.
//
// Use: load(), prepare(the output's rate), then start() / stop() (through the engine). It plays once from the
// beginning, followed by kTailSeconds of silence so that the last notes' outputs come out; then finished() is true.
class SongPlayer : public InputSource {
public:
    static constexpr double kTailSeconds = 0.5;

    SongPlayer();

    // Reads a file, replacing the current one; false with a message (and the current one kept). Not while playing.
    bool load(const std::string& path, std::string& error);
    bool loaded() const { return !original_.empty(); }
    int fileRate() const { return fileRate_; }
    // Resamples the song to the output's rate if it differs. Not while playing.
    void prepare(int outputRate);

    bool start(std::string& error) override;
    void stop() override;
    double sampleRate() const override { return rate_; }
    const std::string& name() const override { return name_; }
    SampleRing& ring() override { return ring_; }
    std::size_t droppedSamples() const override { return dropped_.load(); }

    void setAudible(bool audible) { audible_ = audible; }
    // Gain of the song in the output (0-1); the engine always gets the song as it is in the file
    void setVolume(float gain) { volume_ = gain; }
    bool finished() const { return finished_; }
    double positionSeconds() const { return rate_ > 0 ? static_cast<double>(position_.load()) / rate_ : 0.0; }
    double durationSeconds() const { return fileRate_ > 0 ? static_cast<double>(original_.size()) / fileRate_ : 0.0; }

    // Audio callback: adds the next frames to out (clipped to +-1) and passes them on to the engine
    void render(float* out, unsigned int frames);

private:
    std::string name_;
    std::vector<float> original_; // at the file's rate
    int fileRate_ = 0;
    std::vector<float> samples_;  // at rate_
    int rate_ = 0;

    std::mutex mutex_; // the callback only tries it: start, stop and prepare never make it wait
    bool playing_ = false;
    std::atomic<std::size_t> position_{0};
    std::atomic<bool> finished_{false};
    std::atomic<bool> audible_{true};
    std::atomic<float> volume_{1.0f};
    SampleRing ring_;
    std::atomic<std::size_t> dropped_{0};
};
