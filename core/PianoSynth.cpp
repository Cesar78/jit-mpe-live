#include "PianoSynth.h"

#include "SongPlayer.h"

#include <RtAudio.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>

namespace {
constexpr float kMasterGain = 0.5f;
constexpr double kPreOnsetSeconds = 0.003;
constexpr double kRestrikeFadeSeconds = 0.05;
} // namespace

PianoSynth::PianoSynth() = default;

PianoSynth::~PianoSynth()
{
    stop();
}

bool PianoSynth::load(const std::string& path, std::string& error)
{
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        error = "cannot open " + path;
        return false;
    }
    std::string line;
    if (!std::getline(in, line) || line != "HSPIANO 1") {
        error = path + " is not a piano bank";
        return false;
    }
    std::vector<Region> regions;
    std::vector<Layer> layers;
    std::vector<Sample> samples;
    while (std::getline(in, line) && line != "end") {
        std::istringstream s(line);
        std::string kind;
        s >> kind;
        if (kind == "rate") {
            s >> bankRate_;
        } else if (kind == "region") {
            Region r{};
            s >> r.lowKey >> r.highKey >> r.centre >> r.release;
            regions.push_back(r);
        } else if (kind == "layer") {
            Layer l{};
            s >> l.lowVelocity >> l.highVelocity;
            layers.push_back(l);
        } else if (kind == "sample") {
            if (samples.empty()) {
                samples.resize(regions.size() * layers.size());
            }
            int region = 0, layer = 0, onset = 0;
            std::size_t length = 0;
            s >> region >> layer >> onset >> length;
            if (!s || region < 0 || layer < 0 || region >= static_cast<int>(regions.size())
                || layer >= static_cast<int>(layers.size())) {
                error = "bad sample header: " + line;
                return false;
            }
            Sample& sample = samples[region * layers.size() + layer];
            sample.onset = onset;
            sample.data.resize(length);
            in.read(reinterpret_cast<char*>(sample.data.data()), static_cast<std::streamsize>(length * 2));
            if (!in) {
                error = "truncated sample in " + path;
                return false;
            }
        } else {
            error = "unknown line in " + path + ": " + line;
            return false;
        }
    }
    if (regions.empty() || layers.empty() || samples.size() != regions.size() * layers.size()) {
        error = path + ": incomplete bank";
        return false;
    }
    for (const Sample& sample : samples) {
        if (sample.data.empty()) {
            error = path + ": a sample is missing";
            return false;
        }
    }
    regions_ = std::move(regions);
    layers_ = std::move(layers);
    samples_ = std::move(samples);
    return true;
}

bool PianoSynth::start(std::string& error, int requestedDevice, int preferredRate)
{
    stop();
    if (!loaded() && !song_) {
        error = "no piano samples loaded";
        return false;
    }
    try {
        audio_ = std::make_unique<RtAudio>();
        if (audio_->getDeviceCount() == 0) {
            error = "No audio devices found";
            audio_.reset();
            return false;
        }
        const unsigned int device = requestedDevice >= 0 ? static_cast<unsigned int>(requestedDevice)
                                                         : audio_->getDefaultOutputDevice();
        const RtAudio::DeviceInfo info = audio_->getDeviceInfo(device);
        if (info.outputChannels == 0) {
            error = "Device " + info.name + " has no output channels";
            audio_.reset();
            return false;
        }
        unsigned int rate = info.preferredSampleRate;
        if (std::find(info.sampleRates.begin(), info.sampleRates.end(), 48000u) != info.sampleRates.end()) {
            rate = 48000;
        }
        if (std::find(info.sampleRates.begin(), info.sampleRates.end(), static_cast<unsigned int>(preferredRate))
            != info.sampleRates.end()) {
            rate = static_cast<unsigned int>(preferredRate);
        }
        RtAudio::StreamParameters params;
        params.deviceId = device;
        params.nChannels = std::min(2u, info.outputChannels);
        unsigned int frames = 256;
        RtAudio::StreamOptions options;
        options.flags = RTAUDIO_MINIMIZE_LATENCY;
        {
            std::lock_guard<std::mutex> lock(eventMutex_);
            events_.clear();
            sounding_.reset();
        }
        for (Voice& v : voices_) {
            v.active = false;
        }
        outputRate_ = rate;
        channels_ = params.nChannels;
        audio_->openStream(&params, nullptr, RTAUDIO_FLOAT32, rate, &frames, &PianoSynth::callback, this, &options);
        audio_->startStream();
        deviceName_ = info.name;
        return true;
    } catch (const RtAudioError& e) {
        error = e.getMessage();
        audio_.reset();
        return false;
    }
}

void PianoSynth::stop()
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

bool PianoSynth::running() const
{
    return audio_ && audio_->isStreamRunning();
}

bool PianoSynth::startRecording(const std::string& path, std::string& error)
{
    stopRecording();
    if (!recorder_.open(path, static_cast<int>(outputRate_), error)) {
        return false;
    }
    std::vector<float> discard(4096);
    while (recordRing_.pop(discard.data(), discard.size()) > 0) {
    }
    recording_ = true;
    return true;
}

void PianoSynth::drainRecording()
{
    if (!recorder_.isOpen()) {
        return;
    }
    std::vector<float> block(4096);
    std::size_t n;
    while ((n = recordRing_.pop(block.data(), block.size())) > 0) {
        recorder_.write(block.data(), n);
    }
}

void PianoSynth::padRecording(int64_t totalSamples)
{
    if (recorder_.isOpen() && !running() && totalSamples > recorder_.samples()) {
        recorder_.writeSilence(static_cast<std::size_t>(totalSamples - recorder_.samples()));
    }
}

void PianoSynth::stopRecording()
{
    recording_ = false;
    drainRecording();
    recorder_.close();
}

void PianoSynth::play(const std::bitset<88>& on, const std::array<float, 88>& probability)
{
    std::lock_guard<std::mutex> lock(eventMutex_);
    const std::bitset<88> changed = on ^ sounding_;
    for (int i = 0; i < 88; ++i) {
        if (!changed[i]) {
            continue;
        }
        if (on[i]) {
            const int velocity = std::clamp(static_cast<int>(std::lround(127.0f * probability[i])), 1, 127);
            events_.push_back({21 + i, velocity});
        } else {
            events_.push_back({21 + i, 0});
        }
    }
    sounding_ = on;
}

void PianoSynth::strike(const std::bitset<88>& on, const std::bitset<88>& starts,
                        const std::array<float, 88>& probability)
{
    std::lock_guard<std::mutex> lock(eventMutex_);
    for (int i = 0; i < 88; ++i) {
        if (starts[i]) {
            const int velocity = std::clamp(static_cast<int>(std::lround(127.0f * probability[i])), 1, 127);
            events_.push_back({21 + i, velocity});
            sounding_[i] = true;
        } else if (sounding_[i] && !on[i]) {
            events_.push_back({21 + i, 0});
            sounding_[i] = false;
        }
    }
}

void PianoSynth::noteOn(int midi, int velocity)
{
    std::lock_guard<std::mutex> lock(eventMutex_);
    events_.push_back({midi, std::clamp(velocity, 1, 127)});
}

void PianoSynth::noteOff(int midi)
{
    std::lock_guard<std::mutex> lock(eventMutex_);
    events_.push_back({midi, 0});
}

void PianoSynth::allNotesOff()
{
    std::lock_guard<std::mutex> lock(eventMutex_);
    events_.push_back({0, -1});
    sounding_.reset();
}

void PianoSynth::apply(const Event& e)
{
    auto release = [&](Voice& v, double seconds) {
        v.releasing = true;
        v.releaseFactor = static_cast<float>(std::exp(-std::log(1000.0) / (seconds * outputRate_)));
    };
    if (e.velocity < 0) {
        for (Voice& v : voices_) {
            if (v.active && !v.releasing) {
                release(v, 0.3);
            }
        }
        return;
    }
    const Region* region = nullptr;
    int regionIndex = 0;
    for (std::size_t r = 0; r < regions_.size(); ++r) {
        if (regions_[r].lowKey <= e.midi && e.midi <= regions_[r].highKey) {
            region = &regions_[r];
            regionIndex = static_cast<int>(r);
            break;
        }
    }
    if (!region) {
        return;
    }
    if (e.velocity == 0) {
        for (Voice& v : voices_) {
            if (v.active && !v.releasing && v.midi == e.midi) {
                release(v, region->release);
            }
        }
        return;
    }
    // Note-on: a sounding voice of the same key fades out quickly
    for (Voice& v : voices_) {
        if (v.active && v.midi == e.midi) {
            release(v, kRestrikeFadeSeconds);
        }
    }
    int layer = static_cast<int>(layers_.size()) - 1;
    for (std::size_t l = 0; l < layers_.size(); ++l) {
        if (e.velocity <= layers_[l].highVelocity) {
            layer = static_cast<int>(l);
            break;
        }
    }
    // A free voice, else the one that started first
    Voice* voice = &voices_[0];
    for (Voice& v : voices_) {
        if (!v.active) {
            voice = &v;
            break;
        }
        if (v.started < voice->started) {
            voice = &v;
        }
    }
    const Sample& sample = samples_[regionIndex * layers_.size() + layer];
    voice->active = true;
    voice->releasing = false;
    voice->midi = e.midi;
    voice->sample = &sample;
    voice->position = std::max(0.0, sample.onset - kPreOnsetSeconds * bankRate_);
    voice->step = std::pow(2.0, (e.midi - region->centre) / 12.0) * bankRate_ / outputRate_;
    voice->gain = kMasterGain / 32768.0f;
    voice->envelope = 1.0f;
    voice->started = ++voiceCounter_;
    ++played_;
    lastVelocity_ = e.velocity;
}

void PianoSynth::render(float* out, unsigned int frames)
{
    std::vector<Event> pending;
    {
        std::unique_lock<std::mutex> lock(eventMutex_, std::try_to_lock);
        if (lock.owns_lock()) {
            pending.swap(events_);
        }
    }
    for (const Event& e : pending) {
        apply(e);
    }
    std::fill(out, out + frames, 0.0f);
    for (Voice& v : voices_) {
        if (!v.active) {
            continue;
        }
        const int16_t* data = v.sample->data.data();
        const double last = static_cast<double>(v.sample->data.size() - 1);
        for (unsigned int i = 0; i < frames; ++i) {
            if (v.position >= last || v.envelope < 1e-3f) {
                v.active = false;
                break;
            }
            const std::size_t k = static_cast<std::size_t>(v.position);
            const float frac = static_cast<float>(v.position - k);
            const float x = data[k] + frac * (data[k + 1] - data[k]);
            out[i] += v.gain * v.envelope * x;
            v.position += v.step;
            if (v.releasing) {
                v.envelope *= v.releaseFactor;
            }
        }
    }
    for (unsigned int i = 0; i < frames; ++i) {
        out[i] = std::clamp(out[i], -1.0f, 1.0f);
    }
}

int PianoSynth::callback(void* output, void*, unsigned int frames, double, unsigned int, void* user)
{
    auto* self = static_cast<PianoSynth*>(user);
    float* out = static_cast<float*>(output);
    thread_local std::vector<float> mono;
    mono.resize(frames);
    self->render(mono.data(), frames);
    if (self->recording_.load(std::memory_order_relaxed)) {
        self->recordRing_.push(mono.data(), frames);
    }
    const float volume = self->volume_.load(std::memory_order_relaxed);
    if (volume != 1.0f) {
        for (unsigned int i = 0; i < frames; ++i) {
            mono[i] *= volume;
        }
    }
    if (self->song_) {
        self->song_->render(mono.data(), frames);
    }
    // Interleaved output, the same signal on every channel
    const unsigned int channels = self->channels_;
    for (unsigned int i = 0; i < frames; ++i) {
        for (unsigned int c = 0; c < channels; ++c) {
            out[channels * i + c] = mono[i];
        }
    }
    return 0;
}
