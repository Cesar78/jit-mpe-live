#include "SongPlayer.h"

#include "Resampler.h"
#include "WavReader.h"

#include <algorithm>

SongPlayer::SongPlayer()
    : ring_(1 << 18)
{
}

bool SongPlayer::load(const std::string& path, std::string& error)
{
    std::vector<float> samples;
    int rate = 0;
    if (!readWav(path, samples, rate, error)) {
        return false;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    original_ = std::move(samples);
    fileRate_ = rate;
    samples_.clear();
    rate_ = 0;
    position_ = 0;
    name_ = path.substr(path.find_last_of("/\\") + 1);
    return true;
}

void SongPlayer::prepare(int outputRate)
{
    if (rate_ == outputRate && !samples_.empty()) {
        return;
    }
    std::vector<float> samples;
    if (outputRate == fileRate_) {
        samples = original_;
    } else {
        Resampler resampler(fileRate_, outputRate);
        resampler.process(original_.data(), original_.size(), samples);
    }
    samples.resize(samples.size() + static_cast<std::size_t>(kTailSeconds * outputRate), 0.0f);
    std::lock_guard<std::mutex> lock(mutex_);
    samples_ = std::move(samples);
    rate_ = outputRate;
}

bool SongPlayer::start(std::string& error)
{
    std::lock_guard<std::mutex> lock(mutex_);
    if (samples_.empty()) {
        error = "no song loaded";
        return false;
    }
    ring_.clear();
    dropped_ = 0;
    position_ = 0;
    finished_ = false;
    playing_ = true;
    return true;
}

void SongPlayer::stop()
{
    std::lock_guard<std::mutex> lock(mutex_);
    playing_ = false;
}

void SongPlayer::render(float* out, unsigned int frames)
{
    std::unique_lock<std::mutex> lock(mutex_, std::try_to_lock);
    if (!lock.owns_lock() || !playing_) {
        return;
    }
    const std::size_t position = position_;
    const std::size_t n = std::min<std::size_t>(frames, samples_.size() - position);
    const float* song = samples_.data() + position;
    dropped_ += ring_.push(song, n);
    const float volume = volume_;
    if (audible_ && volume > 0.0f) {
        for (std::size_t i = 0; i < n; ++i) {
            out[i] = std::clamp(out[i] + volume * song[i], -1.0f, 1.0f);
        }
    }
    position_ = position + n;
    if (position + n == samples_.size()) {
        playing_ = false;
        finished_ = true;
    }
}
