#include "WavReader.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iterator>

namespace {

uint32_t le(const unsigned char* p, int bytes)
{
    uint32_t v = 0;
    for (int i = 0; i < bytes; ++i) {
        v |= static_cast<uint32_t>(p[i]) << (8 * i);
    }
    return v;
}

} // namespace

bool readWav(const std::string& path, std::vector<float>& samples, int& sampleRate, std::string& error)
{
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        error = "cannot open " + path;
        return false;
    }
    const std::vector<unsigned char> file((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    if (file.size() < 12 || std::memcmp(file.data(), "RIFF", 4) != 0 || std::memcmp(&file[8], "WAVE", 4) != 0) {
        error = path + " is not a WAV file";
        return false;
    }
    uint32_t format = 0, channels = 0, rate = 0, bits = 0;
    const unsigned char* data = nullptr;
    std::size_t dataSize = 0;
    for (std::size_t pos = 12; pos + 8 <= file.size() && !data;) {
        const unsigned char* chunk = &file[pos];
        const std::size_t available = file.size() - pos - 8;
        const std::size_t size = std::min<std::size_t>(le(chunk + 4, 4), available);
        if (std::memcmp(chunk, "fmt ", 4) == 0 && size >= 16) {
            format = le(chunk + 8, 2);
            channels = le(chunk + 10, 2);
            rate = le(chunk + 12, 4);
            bits = le(chunk + 22, 2);
            if (format == 0xFFFE && size >= 26) {
                format = le(chunk + 32, 2); // WAVE_FORMAT_EXTENSIBLE: the sub-format
            }
        } else if (std::memcmp(chunk, "data", 4) == 0) {
            data = chunk + 8;
            dataSize = size;
        }
        pos += 8 + size + (size & 1);
    }
    const bool pcm = format == 1 && (bits == 16 || bits == 24 || bits == 32);
    const bool real = format == 3 && bits == 32;
    if (!data || channels == 0 || rate < 8000 || rate > 384000 || !(pcm || real)) {
        error = path + ": expected a PCM (16, 24, 32 bits) or 32-bit float WAV file";
        return false;
    }
    const std::size_t width = bits / 8;
    const std::size_t frames = dataSize / (width * channels);
    if (frames == 0) {
        error = path + " has no samples";
        return false;
    }
    samples.assign(frames, 0.0f);
    for (std::size_t i = 0; i < frames; ++i) {
        float sum = 0.0f;
        for (std::size_t c = 0; c < channels; ++c) {
            const uint32_t raw = le(data + (i * channels + c) * width, static_cast<int>(width));
            if (real) {
                float x;
                std::memcpy(&x, &raw, 4);
                sum += x;
            } else {
                // Left-aligned in 32 bits, so every width has the same scale and sign handling
                sum += static_cast<float>(static_cast<int32_t>(raw << (32 - bits)) / 2147483648.0);
            }
        }
        samples[i] = sum / static_cast<float>(channels);
    }
    sampleRate = static_cast<int>(rate);
    return true;
}
