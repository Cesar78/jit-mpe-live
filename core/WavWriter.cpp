#include "WavWriter.h"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <vector>

namespace {
void put32(std::FILE* f, uint32_t v)
{
    const unsigned char b[4] = {static_cast<unsigned char>(v), static_cast<unsigned char>(v >> 8),
                                static_cast<unsigned char>(v >> 16), static_cast<unsigned char>(v >> 24)};
    std::fwrite(b, 1, 4, f);
}
void put16(std::FILE* f, uint16_t v)
{
    const unsigned char b[2] = {static_cast<unsigned char>(v), static_cast<unsigned char>(v >> 8)};
    std::fwrite(b, 1, 2, f);
}
void header(std::FILE* f, int rate, int64_t samples)
{
    const uint32_t data = static_cast<uint32_t>(samples * 4);
    std::fwrite("RIFF", 1, 4, f);
    put32(f, 36 + data);
    std::fwrite("WAVEfmt ", 1, 8, f);
    put32(f, 16);
    put16(f, 3); // IEEE float
    put16(f, 1); // mono
    put32(f, static_cast<uint32_t>(rate));
    put32(f, static_cast<uint32_t>(rate) * 4);
    put16(f, 4);
    put16(f, 32);
    std::fwrite("data", 1, 4, f);
    put32(f, data);
}
} // namespace

WavWriter::~WavWriter()
{
    close();
}

bool WavWriter::open(const std::string& path, int sampleRate, std::string& error)
{
    close();
    file_ = std::fopen(path.c_str(), "wb");
    if (!file_) {
        error = "cannot write " + path + ": " + std::strerror(errno);
        return false;
    }
    rate_ = sampleRate;
    samples_ = 0;
    header(file_, rate_, 0);
    return true;
}

void WavWriter::write(const float* samples, std::size_t count)
{
    if (!file_ || count == 0) {
        return;
    }
    // Little-endian float32 (the platforms we build on are little-endian)
    std::fwrite(samples, sizeof(float), count, file_);
    samples_ += static_cast<int64_t>(count);
}

void WavWriter::writeSilence(std::size_t count)
{
    static const std::vector<float> zeros(4096, 0.0f);
    while (count > 0) {
        const std::size_t n = std::min(count, zeros.size());
        write(zeros.data(), n);
        count -= n;
    }
}

void WavWriter::close()
{
    if (!file_) {
        return;
    }
    std::fseek(file_, 0, SEEK_SET);
    header(file_, rate_, samples_);
    std::fclose(file_);
    file_ = nullptr;
}
