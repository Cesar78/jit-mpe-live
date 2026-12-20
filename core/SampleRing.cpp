#include "SampleRing.h"

#include <algorithm>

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
