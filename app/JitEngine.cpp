#include "JitEngine.h"

#include "JitFrontend.h"

#include <algorithm>
#include <chrono>
#include <cmath>

namespace {

float sigmoid(float x)
{
    return 1.0f / (1.0f + std::exp(-x));
}

constexpr std::size_t kMaxQueuedColumns = 2000; // 20 s, if the GUI stops collecting

} // namespace

JitEngine::JitEngine(int device)
{
    audio_.setDevice(device);
}

JitEngine::~JitEngine()
{
    stop();
}

bool JitEngine::start(std::string& error)
{
    stop();
    if (!source_->start(error)) {
        return false;
    }
    const double rate = source_->sampleRate();
    if (rate != std::floor(rate) || rate < 8000.0) {
        source_->stop();
        error = "unsupported input rate " + std::to_string(rate);
        return false;
    }
    frontend_ = std::make_unique<JitFrontend>(static_cast<int>(rate));
    {
        std::lock_guard<std::mutex> lock(modelMutex_);
        resetModel_ = true;
    }
    {
        std::lock_guard<std::mutex> lock(outMutex_);
        columns_.clear();
        notes_.clear();
    }
    frontLoad_ = 0.0;
    netLoad_ = 0.0;
    running_ = true;
    worker_ = std::thread(&JitEngine::run, this);
    return true;
}

void JitEngine::stop()
{
    running_ = false;
    if (worker_.joinable()) {
        worker_.join();
    }
    source_->stop();
}

bool JitEngine::setModel(const std::string& path, std::string& error)
{
    std::unique_ptr<JitModel> model;
    if (!path.empty()) {
        model = std::make_unique<JitModel>();
        if (!model->load(path, error)) {
            return false;
        }
        if (model->heads() < 1) {
            error = "the model has no heads";
            return false;
        }
    }
    std::lock_guard<std::mutex> lock(modelMutex_);
    model_ = std::move(model);
    resetModel_ = true;
    return true;
}

void JitEngine::setNetEnabled(bool enabled)
{
    std::lock_guard<std::mutex> lock(modelMutex_);
    if (enabled && !netEnabled_) {
        resetModel_ = true; // start from a zero state, as the model does at the start of a clip
    }
    netEnabled_ = enabled;
}

bool JitEngine::modelLoaded() const
{
    std::lock_guard<std::mutex> lock(modelMutex_);
    return model_ != nullptr;
}

void JitEngine::setDetect(Detect detect)
{
    std::lock_guard<std::mutex> lock(modelMutex_);
    if (detect != detect_) {
        held_.reset();
        hold_.fill(0);
    }
    detect_ = detect;
}

bool JitEngine::hasOnsets() const
{
    std::lock_guard<std::mutex> lock(modelMutex_);
    return model_ && model_->hasOnsets();
}

std::vector<int> JitEngine::onsetDelays() const
{
    std::lock_guard<std::mutex> lock(modelMutex_);
    return model_ ? model_->onsetDelays() : std::vector<int>{};
}

std::vector<int> JitEngine::delays() const
{
    std::lock_guard<std::mutex> lock(modelMutex_);
    return model_ ? model_->delays() : std::vector<int>{};
}

bool JitEngine::hasCalibration() const
{
    std::lock_guard<std::mutex> lock(modelMutex_);
    return model_ && !model_->bias().empty();
}

void JitEngine::calibratedRange(float& low, float& high) const
{
    std::lock_guard<std::mutex> lock(modelMutex_);
    low = high = 0.5f;
    if (!model_ || model_->bias().empty()) {
        return;
    }
    const int heads = model_->heads();
    const int j = std::clamp(head_.load(), 0, heads - 1);
    low = 1.0f;
    high = 0.0f;
    for (int p = 0; p < JitModel::kNotes; ++p) {
        const float t = sigmoid(-model_->bias()[p * heads + j]);
        low = std::min(low, t);
        high = std::max(high, t);
    }
}

bool JitEngine::startRecording(const std::string& path, std::string& error)
{
    if (!running_) {
        error = "the input is not running";
        return false;
    }
    std::lock_guard<std::mutex> lock(recordMutex_);
    if (!recorder_.open(path, static_cast<int>(source_->sampleRate()), error)) {
        return false;
    }
    recorded_ = 0;
    recording_ = true;
    return true;
}

void JitEngine::stopRecording()
{
    std::lock_guard<std::mutex> lock(recordMutex_);
    recording_ = false;
    recorder_.close();
}

void JitEngine::takeColumns(std::vector<JitColumn>& columns)
{
    std::lock_guard<std::mutex> lock(outMutex_);
    columns.insert(columns.end(), columns_.begin(), columns_.end());
    columns_.clear();
}

void JitEngine::takeNotes(std::vector<JitNotes>& notes)
{
    std::lock_guard<std::mutex> lock(outMutex_);
    notes.insert(notes.end(), notes_.begin(), notes_.end());
    notes_.clear();
}

void JitEngine::decide(const JitColumn& frame, const std::vector<float>& logits, int heads,
                       const std::vector<float>& onsetLogits, JitNotes& n)
{
    // The onset pickers run every frame, whatever is shown, so that switching heads or modes is seamless
    std::bitset<88> starts;
    std::array<float, 88> peak{};
    int startDelay = 0;
    if (model_->hasOnsets()) {
        const int k = model_->onsetHeads();
        const int chosen = std::clamp(onsetHead_.load(), 0, k - 1);
        pickers_.resize(static_cast<std::size_t>(k));
        std::array<float, 88> probability{}, peaks{};
        for (int i = 0; i < k; ++i) {
            for (int p = 0; p < JitModel::kNotes; ++p) {
                probability[p] = sigmoid(onsetLogits[p * k + i]);
            }
            const std::bitset<88> s = pickers_[i].step(probability.data(), onsetThreshold_.load(), peaks);
            if (i == chosen) {
                starts = s;
                peak = peaks;
            }
        }
        startDelay = model_->onsetDelays()[chosen] + 1;
    }
    const bool onsets = detect_ == Detect::Onsets && model_->hasOnsets();

    int j = std::clamp(head_.load(), 0, heads - 1);
    if (onsets) {
        const auto& delays = model_->delays();
        const auto it = std::find(delays.begin(), delays.end(), kHoldDelay);
        j = it != delays.end() ? static_cast<int>(it - delays.begin()) : heads - 1;
    }
    const int d = model_->delays()[j];
    const bool calibrated = calibrated_ && !model_->bias().empty();
    const float threshold = threshold_.load();
    const float off = offThreshold_.load();
    // The frame head d describes is d frames back
    const std::size_t h = silentHistory_.size();
    n.silent = h > static_cast<std::size_t>(d) ? silentHistory_[h - 1 - d] : true;
    n.sample = frame.inputSample;
    n.end = frame.end;
    n.delay = d;
    for (int p = 0; p < JitModel::kNotes; ++p) {
        const float logit = logits[p * heads + j];
        n.probability[p] = sigmoid(logit);
        const float onThreshold = calibrated ? sigmoid(-model_->bias()[p * heads + j]) : threshold;
        const float keep = std::min(off, onThreshold);
        n.on[p] = !n.silent && n.probability[p] >= (held_[p] ? keep : onThreshold);
    }
    if (onsets) {
        const std::bitset<88> present = n.on;
        const bool startSilent = h > static_cast<std::size_t>(startDelay) ? silentHistory_[h - 1 - startDelay] : true;
        n.onsetMode = true;
        n.startDelay = startDelay;
        for (int p = 0; p < JitModel::kNotes; ++p) {
            if (starts[p] && !startSilent) {
                n.starts[p] = true;
                n.startProbability[p] = peak[p];
                hold_[p] = kMinHoldFrames;
            } else if (hold_[p] > 0) {
                --hold_[p];
            }
            n.on[p] = n.starts[p] || hold_[p] > 0 || (held_[p] && present[p]);
        }
    }
    held_ = n.on;
}

void JitEngine::run()
{
    std::vector<float> block(4096);
    std::vector<JitColumn> columns;
    std::vector<float> logits, onsetLogits;
    std::vector<JitNotes> notes;
    double smoothedFront = 0.0, smoothedNet = 0.0, smoothedMs = 0.0;
    const double rate = source_->sampleRate();

    while (running_) {
        const std::size_t n = source_->ring().pop(block.data(), block.size());
        if (n == 0) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
            continue;
        }
        if (recording_) {
            std::lock_guard<std::mutex> lock(recordMutex_);
            recorder_.write(block.data(), n);
            recorded_ = recorder_.samples();
        }
        const double audioSeconds = n / rate;
        const auto t0 = std::chrono::steady_clock::now();
        columns.clear();
        frontend_->process(block.data(), n, columns);
        const auto t1 = std::chrono::steady_clock::now();
        smoothedFront = 0.95 * smoothedFront + 0.05 * std::chrono::duration<double>(t1 - t0).count() / audioSeconds;
        frontLoad_ = smoothedFront;

        notes.clear();
        double netSeconds = 0.0;
        for (const JitColumn& c : columns) {
            if (!c.netFrame) {
                continue;
            }
            silentHistory_.push_back(c.silent);
            if (silentHistory_.size() > 16) {
                silentHistory_.erase(silentHistory_.begin());
            }
            std::lock_guard<std::mutex> lock(modelMutex_);
            if (!netEnabled_ || !model_) {
                held_.reset();
                continue;
            }
            if (resetModel_) {
                model_->reset();
                held_.reset();
                hold_.fill(0);
                pickers_.assign(static_cast<std::size_t>(model_->onsetHeads()), OnsetPicker());
                resetModel_ = false;
            }
            const int heads = model_->heads();
            logits.resize(static_cast<std::size_t>(JitModel::kNotes * heads));
            onsetLogits.resize(static_cast<std::size_t>(JitModel::kNotes * model_->onsetHeads()));
            const auto s0 = std::chrono::steady_clock::now();
            model_->step(c.features.data() + 2 * JitColumn::kBands, logits.data(),
                         model_->hasOnsets() ? onsetLogits.data() : nullptr); // channels 2, 3
            const double ms = 1e3 * std::chrono::duration<double>(std::chrono::steady_clock::now() - s0).count();
            netSeconds += ms / 1e3;
            smoothedMs = 0.95 * smoothedMs + 0.05 * ms;
            JitNotes out;
            decide(c, logits, heads, onsetLogits, out);
            if (listener_) {
                listener_(out);
            }
            notes.push_back(out);
        }
        modelMs_ = smoothedMs;
        smoothedNet = 0.95 * smoothedNet + 0.05 * netSeconds / audioSeconds;
        netLoad_ = smoothedNet;

        std::lock_guard<std::mutex> lock(outMutex_);
        columns_.insert(columns_.end(), columns.begin(), columns.end());
        if (columns_.size() > kMaxQueuedColumns) {
            columns_.erase(columns_.begin(), columns_.end() - kMaxQueuedColumns);
        }
        notes_.insert(notes_.end(), notes.begin(), notes.end());
        if (notes_.size() > kMaxQueuedColumns) {
            notes_.erase(notes_.begin(), notes_.end() - kMaxQueuedColumns);
        }
    }
}
