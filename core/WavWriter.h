#pragma once

#include <cstdint>
#include <cstdio>
#include <string>

// Mono 32-bit float WAV file, written incrementally; close() (or the destructor) fills in the sizes.
class WavWriter {
public:
    WavWriter() = default;
    ~WavWriter();
    WavWriter(const WavWriter&) = delete;
    WavWriter& operator=(const WavWriter&) = delete;

    // Creates (overwrites) path
    bool open(const std::string& path, int sampleRate, std::string& error);
    void write(const float* samples, std::size_t count);
    void writeSilence(std::size_t count);
    void close();
    bool isOpen() const { return file_ != nullptr; }
    int64_t samples() const { return samples_; }
    int sampleRate() const { return rate_; }

private:
    std::FILE* file_ = nullptr;
    int64_t samples_ = 0;
    int rate_ = 0;
};
