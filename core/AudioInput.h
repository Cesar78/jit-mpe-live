#pragma once

#include <atomic>
#include <cstddef>
#include <memory>
#include <string>
#include <vector>

class RtAudio;

// Single-producer / single-consumer ring of float samples: the audio callback
// pushes, the analysis thread pops, no locks.
class SampleRing {
public:
    explicit SampleRing(std::size_t capacityPow2);
    // Returns the number of samples that did not fit (dropped)
    std::size_t push(const float* x, std::size_t n);
    std::size_t pop(float* out, std::size_t maxSamples);
    void clear();

private:
    std::vector<float> buffer_;
    std::size_t mask_;
    std::atomic<std::size_t> head_{0}; // written by the producer
    std::atomic<std::size_t> tail_{0}; // written by the consumer
};

// Default microphone through RtAudio, mono float samples into a SampleRing.
class AudioInput {
public:
    AudioInput();
    ~AudioInput();

    // device < 0: default input device
    bool start(std::string& error, int device = -1);
    void stop();
    bool running() const;

    double sampleRate() const { return sampleRate_; }
    const std::string& deviceName() const { return deviceName_; }
    SampleRing& ring() { return ring_; }
    std::size_t droppedSamples() const { return dropped_.load(); }

    // Prints the input devices to stdout (used by --list-devices)
    static void listDevices();

private:
    static int callback(void* output, void* input, unsigned int frames, double streamTime,
                        unsigned int status, void* user);

    std::unique_ptr<RtAudio> audio_;
    SampleRing ring_;
    std::atomic<std::size_t> dropped_{0};
    double sampleRate_ = 0.0;
    std::string deviceName_;
};
