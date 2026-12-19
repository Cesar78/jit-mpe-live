#include "AudioInput.h"

#include <RtAudio.h>

#include <algorithm>
#include <cstdio>

SampleRing::SampleRing(std::size_t capacityPow2)
    : buffer_(capacityPow2), mask_(capacityPow2 - 1)
{
}

std::size_t SampleRing::push(const float* x, std::size_t n)
{
    const std::size_t head = head_.load(std::memory_order_relaxed);
    const std::size_t tail = tail_.load(std::memory_order_acquire);
    const std::size_t space = buffer_.size() - (head - tail);
    const std::size_t count = std::min(n, space);
    for (std::size_t i = 0; i < count; ++i) {
        buffer_[(head + i) & mask_] = x[i];
    }
    head_.store(head + count, std::memory_order_release);
    return n - count;
}

std::size_t SampleRing::pop(float* out, std::size_t maxSamples)
{
    const std::size_t tail = tail_.load(std::memory_order_relaxed);
    const std::size_t head = head_.load(std::memory_order_acquire);
    const std::size_t count = std::min(maxSamples, head - tail);
    for (std::size_t i = 0; i < count; ++i) {
        out[i] = buffer_[(tail + i) & mask_];
    }
    tail_.store(tail + count, std::memory_order_release);
    return count;
}

void SampleRing::clear()
{
    tail_.store(head_.load(std::memory_order_acquire), std::memory_order_release);
}

AudioInput::AudioInput()
    : ring_(1 << 18)
{
}

AudioInput::~AudioInput()
{
    stop();
}

bool AudioInput::running() const
{
    return audio_ && audio_->isStreamRunning();
}

bool AudioInput::start(std::string& error, int requestedDevice)
{
    stop();
    try {
        audio_ = std::make_unique<RtAudio>();
        if (audio_->getDeviceCount() == 0) {
            error = "No audio devices found";
            return false;
        }
        if (requestedDevice >= static_cast<int>(audio_->getDeviceCount())) {
            error = "No audio device " + std::to_string(requestedDevice);
            return false;
        }
        const unsigned int device = requestedDevice >= 0 ? static_cast<unsigned int>(requestedDevice)
                                                         : audio_->getDefaultInputDevice();
        const RtAudio::DeviceInfo info = audio_->getDeviceInfo(device);
        if (info.inputChannels == 0) {
            error = "Device " + info.name + " has no input channels";
            return false;
        }

        // Prefer 48 kHz, then the device's preferred rate
        unsigned int rate = info.preferredSampleRate;
        if (std::find(info.sampleRates.begin(), info.sampleRates.end(), 48000u) != info.sampleRates.end()) {
            rate = 48000;
        }
        if (rate == 0 && !info.sampleRates.empty()) {
            rate = info.sampleRates.back();
        }

        RtAudio::StreamParameters params;
        params.deviceId = device;
        params.nChannels = 1;
        unsigned int frames = 256;
        ring_.clear();
        dropped_ = 0;
        audio_->openStream(nullptr, &params, RTAUDIO_FLOAT32, rate, &frames, &AudioInput::callback, this);
        audio_->startStream();
        sampleRate_ = rate;
        deviceName_ = info.name;
        return true;
    } catch (const RtAudioError& e) {
        error = e.getMessage();
        audio_.reset();
        return false;
    }
}

void AudioInput::stop()
{
    if (!audio_) {
        return;
    }
    try {
        if (audio_->isStreamRunning()) {
            audio_->stopStream();
        }
        if (audio_->isStreamOpen()) {
            audio_->closeStream();
        }
    } catch (const RtAudioError& e) {
        std::fprintf(stderr, "RtAudio: %s\n", e.getMessage().c_str());
    }
    audio_.reset();
}

int AudioInput::callback(void*, void* input, unsigned int frames, double, unsigned int, void* user)
{
    auto* self = static_cast<AudioInput*>(user);
    if (input) {
        self->dropped_ += self->ring_.push(static_cast<const float*>(input), frames);
    }
    return 0;
}

void AudioInput::listDevices()
{
    try {
        RtAudio audio;
        const unsigned int count = audio.getDeviceCount();
        const unsigned int defaultInput = count ? audio.getDefaultInputDevice() : 0;
        std::printf("%u audio device(s)\n", count);
        for (unsigned int d = 0; d < count; ++d) {
            const RtAudio::DeviceInfo info = audio.getDeviceInfo(d);
            if (!info.probed || info.inputChannels == 0) {
                continue;
            }
            std::printf("  [%u]%s %s: %u input channel(s), preferred %u Hz\n", d,
                        d == defaultInput ? " (default)" : "", info.name.c_str(), info.inputChannels,
                        info.preferredSampleRate);
        }
    } catch (const RtAudioError& e) {
        std::printf("RtAudio: %s\n", e.getMessage().c_str());
    }
}
