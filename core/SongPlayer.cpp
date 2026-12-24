#include "SongPlayer.h"

#include "Resampler.h"
#include "WavReader.h"

#include <algorithm>
#include <cmath>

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
    analysisOriginal_.clear();
    analysis_.clear();
    hasAnalysis_ = false;
    position_ = 0;
    name_ = path.substr(path.find_last_of("/\\") + 1);
    return true;
}

std::vector<float> SongPlayer::atRate(const std::vector<float>& x, int rate) const
{
    std::vector<float> out;
    if (rate == fileRate_) {
        out = x;
    } else {
        Resampler resampler(fileRate_, rate);
        resampler.process(x.data(), x.size(), out);
    }
    out.resize(out.size() + static_cast<std::size_t>(kTailSeconds * rate), 0.0f);
    return out;
}

void SongPlayer::prepare(int outputRate)
{
    if (rate_ == outputRate && !samples_.empty() && analysis_.empty() == analysisOriginal_.empty()) {
        return;
    }
    std::vector<float> samples = atRate(original_, outputRate);
    std::vector<float> analysis;
    if (!analysisOriginal_.empty()) {
        analysis = atRate(analysisOriginal_, outputRate);
    }
    analysis.resize(analysis.empty() ? 0 : samples.size(), 0.0f);
    std::lock_guard<std::mutex> lock(mutex_);
    samples_ = std::move(samples);
    analysis_ = std::move(analysis);
    rate_ = outputRate;
}

bool SongPlayer::loadAnalysis(const std::string& path, std::string& error)
{
    std::vector<float> track;
    int rate = 0;
    if (!readWav(path, track, rate, error)) {
        return false;
    }
    if (!loaded() || rate != fileRate_) {
        error = "the analysis track's rate differs from the song's";
        return false;
    }
    const double off = std::abs(static_cast<double>(track.size()) - static_cast<double>(original_.size())) / rate;
    if (off > 0.1) {
        error = "the analysis track's length differs from the song's";
        return false;
    }
    track.resize(original_.size(), 0.0f);
    // Resampled outside the lock: the audio callback only tries it
    std::vector<float> atOutput;
    if (rate_ > 0) {
        atOutput = atRate(track, rate_);
        atOutput.resize(samples_.size(), 0.0f);
    }
    std::lock_guard<std::mutex> lock(mutex_);
    analysisOriginal_ = std::move(track);
    analysis_ = std::move(atOutput);
    hasAnalysis_ = true;
    return true;
}

void SongPlayer::clearAnalysis()
{
    std::lock_guard<std::mutex> lock(mutex_);
    analysisOriginal_.clear();
    analysis_.clear();
    hasAnalysis_ = false;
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
    // The analysis track when there is one (empty until prepared at this rate): heard and analysed alike, so the
    // spectrogram, the notes and the piano keep the same timing as with the song
    const bool analysis = analysis_.size() == samples_.size();
    const float* song = (analysis ? analysis_.data() : samples_.data()) + position;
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
