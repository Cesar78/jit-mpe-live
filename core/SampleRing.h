#pragma once

#include <atomic>
#include <cstddef>
#include <vector>

// Single-producer / single-consumer ring of float samples: the audio callback
// pushes, the analysis thread pops, no locks.
class SampleRing {
public:
    explicit SampleRing(std::size_t capacityPow2);
    // Returns the number of samples that did not fit (dropped)
    std::size_t push(const float* x, std::size_t n);
    std::size_t pop(float* out, std::size_t maxSamples);
    void clear();

private:
    std::vector<float> buffer_;
    std::size_t mask_;
    std::atomic<std::size_t> head_{0}; // written by the producer
    std::atomic<std::size_t> tail_{0}; // written by the consumer
};
