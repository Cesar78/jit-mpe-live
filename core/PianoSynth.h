#pragma once

#include "AudioInput.h"
#include "WavWriter.h"

#include <array>
#include <atomic>
#include <bitset>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

class RtAudio;
class SongPlayer;

// A small sample-playback piano on an audio output (RtAudio), for sounding the network detector's notes.
//
// Samples: a bank written by tools/make_piano_bank.py from the Salamander Grand Piano V3 (a sample every 3
// semitones, neighbouring keys by resampling with linear interpolation, 8 velocity layers, 6 s per sample).
// A note starts 3 ms before its sample's onset (the quiet part of the attack is skipped to save latency),
// and on note-off releases exponentially to -60 dB in the region's release time (1 s; 3-4 s at the top).
//
// play() takes the detector's notes of one frame and turns rising edges into note-ons, with velocity
// 127 * probability, and falling edges into note-offs. It may be called from any one thread; the audio
// callback picks the events up.
class PianoSynth {
public:
    PianoSynth();
    ~PianoSynth();

    bool load(const std::string& path, std::string& error);
    bool loaded() const { return !samples_.empty(); }
    // device < 0: default output device. preferredRate: used if the device has it (0, or not: 48 kHz). Needs samples
    // or a song to play.
    bool start(std::string& error, int device = -1, int preferredRate = 0);
    // A song mixed into the output by the audio callback (not owned; set while the output is stopped). It is not
    // part of the recording, which holds the piano alone.
    void setSong(SongPlayer* song) { song_ = song; }
    // Gain of the piano in the output (0-1). The recording holds the piano at full volume.
    void setVolume(float gain) { volume_ = gain; }
    void stop();
    bool running() const;
    const std::string& deviceName() const { return deviceName_; }

    // One frame of detector output: note-on for notes that turned on, note-off for notes that turned off
    void play(const std::bitset<88>& on, const std::array<float, 88>& probability);
    // One frame of onset detection: a note-on (re-strike if sounding) for every start, with velocity
    // 127 * its peak probability, and a note-off for every sounding note that is no longer on
    void strike(const std::bitset<88>& on, const std::bitset<88>& starts, const std::array<float, 88>& probability);
    void noteOn(int midi, int velocity);
    void noteOff(int midi);
    void allNotesOff();

    // Writes the rendered output (mono, the output rate) to a WAV file, overwriting it. The audio callback queues
    // its samples; drainRecording() (any one non-audio thread, regularly) writes them, and padRecording() adds
    // silence up to a length while the output is not running, to keep the file in step with the input.
    bool startRecording(const std::string& path, std::string& error);
    void drainRecording();
    void padRecording(int64_t totalSamples);
    void stopRecording();
    bool recording() const { return recording_; }
    int64_t recordedSamples() const { return recorder_.samples(); }
    double outputRate() const { return outputRate_; }

    // Notes started so far (for the status line)
    int64_t notesPlayed() const { return played_.load(); }
    int lastVelocity() const { return lastVelocity_.load(); }

private:
    struct Region {
        int lowKey, highKey, centre;
        float release;
    };
    struct Layer {
        int lowVelocity, highVelocity;
    };
    struct Sample {
        int onset = 0;
        std::vector<int16_t> data;
    };
    struct Voice {
        bool active = false;
        bool releasing = false;
        int midi = 0;
        const Sample* sample = nullptr;
        double position = 0.0;
        double step = 1.0;
        float gain = 1.0f;
        float envelope = 1.0f;
        float releaseFactor = 1.0f; // per output sample while releasing
        uint64_t started = 0;
    };
    struct Event {
        int midi;
        int velocity; // 0: note-off; -1: all notes off
    };

    static int callback(void* output, void* input, unsigned int frames, double streamTime, unsigned int status,
                        void* user);
    void render(float* out, unsigned int frames);
    void apply(const Event& e);

    int bankRate_ = 48000;
    std::vector<Region> regions_;
    std::vector<Layer> layers_;
    std::vector<Sample> samples_; // region-major: samples_[region * layers + layer]

    SongPlayer* song_ = nullptr;
    std::atomic<float> volume_{1.0f};
    std::unique_ptr<RtAudio> audio_;
    double outputRate_ = 48000.0;
    unsigned int channels_ = 2;
    std::string deviceName_;

    std::mutex eventMutex_;
    std::vector<Event> events_;
    std::bitset<88> sounding_; // play()'s view of which notes are on

    std::atomic<bool> recording_{false};
    SampleRing recordRing_{1 << 19}; // ~11 s at 48 kHz
    WavWriter recorder_;

    std::array<Voice, 48> voices_{};
    uint64_t voiceCounter_ = 0;
    std::atomic<int64_t> played_{0};
    std::atomic<int> lastVelocity_{0};
};
