#pragma once

#include "SampleRing.h"

#include <cstddef>
#include <string>

// Where the engine's samples come from: mono float samples pushed into a ring in real time by an audio callback.
// Implementations: AudioInput (microphone) and SongPlayer (a file, clocked by the audio output that plays it).
class InputSource {
public:
    virtual ~InputSource() = default;
    virtual bool start(std::string& error) = 0;
    virtual void stop() = 0;
    virtual double sampleRate() const = 0; // valid once started
    virtual const std::string& name() const = 0;
    virtual SampleRing& ring() = 0;
    virtual std::size_t droppedSamples() const = 0;
};
