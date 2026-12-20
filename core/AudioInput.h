#pragma once

#include "InputSource.h"

#include <atomic>
#include <cstddef>
#include <memory>
#include <string>

class RtAudio;

// Default microphone through RtAudio, mono float samples into a SampleRing.
class AudioInput : public InputSource {
public:
    AudioInput();
    ~AudioInput() override;

    // device < 0: default input device; used by the next start()
    void setDevice(int device) { device_ = device; }
    bool start(std::string& error) override;
    void stop() override;
    bool running() const;

    double sampleRate() const override { return sampleRate_; }
    const std::string& name() const override { return deviceName_; }
    SampleRing& ring() override { return ring_; }
    std::size_t droppedSamples() const override { return dropped_.load(); }

    // Prints the input devices to stdout (used by --list-devices)
    static void listDevices();

private:
    static int callback(void* output, void* input, unsigned int frames, double streamTime,
                        unsigned int status, void* user);

    int device_ = -1;
    std::unique_ptr<RtAudio> audio_;
    SampleRing ring_;
    std::atomic<std::size_t> dropped_{0};
    double sampleRate_ = 0.0;
    std::string deviceName_;
};
