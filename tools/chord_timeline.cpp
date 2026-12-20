// The chords the app shows for a WAV file, as text, without a GUI or an audio device:
//   chord_timeline MODEL.hsnet SONG.wav
// prints "time<TAB>chord<TAB>frets" at every change, with the time (seconds into the song) at which the app would
// show it. It runs the app's own engine (default settings: Presence, 70 ms head, on threshold 0.90, off 0.20) and
// ChordDetector.
//   chord_timeline --notes NOTES.txt SECONDS
// does the same from known notes instead (lines "start end midi", times in seconds), given to ChordDetector with the
// engine's 70 ms delay: what the chord choice alone would do with perfect note detection.
#include "GuitarChords.h"
#include "JitEngine.h"
#include "WavReader.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

namespace {

// The whole file as fast as the engine takes it: at most half a second ahead
class FastFile : public InputSource {
public:
    std::vector<float> samples;
    int rate = 0;
    std::string label = "file";

    bool start(std::string&) override { return true; }
    void stop() override {}
    double sampleRate() const override { return rate; }
    const std::string& name() const override { return label; }
    SampleRing& ring() override { return ring_; }
    std::size_t droppedSamples() const override { return 0; }

private:
    SampleRing ring_{1 << 18};
};

// Prints the detector's chord if it is not the one printed last
void printChange(const ChordDetector& detector, const GuitarChord*& shown, double seconds)
{
    if (detector.chord() == shown) {
        return;
    }
    shown = detector.chord();
    std::string frets;
    for (int f : shown->frets) {
        frets += (frets.empty() ? "" : " ") + (f < 0 ? std::string("x") : std::to_string(f));
    }
    std::printf("%.2f\t%s\t%s\n", seconds, shown->name().c_str(), frets.c_str());
}

int fromNotes(const char* path, double seconds)
{
    struct Note {
        double start, end;
        int midi;
    };
    std::ifstream in(path);
    if (!in) {
        std::fprintf(stderr, "cannot read %s\n", path);
        return 1;
    }
    std::vector<Note> notes;
    for (Note n; in >> n.start >> n.end >> n.midi;) {
        if (n.midi >= 21 && n.midi <= 108) {
            notes.push_back(n);
        }
    }
    ChordDetector detector;
    const GuitarChord* shown = nullptr;
    for (int k = 1; k * 0.02 <= seconds; ++k) {
        const double described = k * 0.02 - 0.07;
        std::bitset<88> on;
        for (const Note& n : notes) {
            if (n.start <= described && described < n.end) {
                on[n.midi - 21] = true;
            }
        }
        detector.step(on);
        printChange(detector, shown, k * 0.02);
    }
    return 0;
}

} // namespace

int main(int argc, char* argv[])
{
    if (argc == 4 && std::strcmp(argv[1], "--notes") == 0) {
        return fromNotes(argv[2], std::atof(argv[3]));
    }
    if (argc != 3) {
        std::fprintf(stderr, "usage: chord_timeline MODEL.hsnet SONG.wav\n"
                             "       chord_timeline --notes NOTES.txt SECONDS\n");
        return 2;
    }
    FastFile file;
    std::string error;
    JitEngine engine(-1);
    if (!readWav(argv[2], file.samples, file.rate, error) || !engine.setModel(argv[1], error)) {
        std::fprintf(stderr, "%s\n", error.c_str());
        return 1;
    }
    engine.setSource(&file);
    engine.setNetEnabled(true);
    if (!engine.start(error)) {
        std::fprintf(stderr, "%s\n", error.c_str());
        return 1;
    }
    ChordDetector detector;
    const GuitarChord* shown = nullptr;
    const int64_t wanted = static_cast<int64_t>(file.samples.size() * 44100.0 / file.rate) / ColumnFrontend::kHop - 1;
    int64_t frames = 0;
    std::size_t sent = 0;
    auto progress = std::chrono::steady_clock::now();
    std::vector<JitNotes> notes;
    std::vector<JitColumn> columns;
    while (frames < wanted) {
        const std::size_t allowed = static_cast<std::size_t>((frames * 0.02 + 0.5) * file.rate);
        const std::size_t end = std::min(file.samples.size(), allowed);
        if (end > sent) {
            file.ring().push(&file.samples[sent], end - sent);
            sent = end;
        }
        notes.clear();
        columns.clear();
        engine.takeNotes(notes);
        engine.takeColumns(columns);
        for (const JitNotes& n : notes) {
            detector.step(n.on);
            printChange(detector, shown, n.end / 44100.0);
        }
        frames += static_cast<int64_t>(notes.size());
        const auto now = std::chrono::steady_clock::now();
        if (!notes.empty()) {
            progress = now;
        } else if (now - progress > std::chrono::seconds(10)) {
            std::fprintf(stderr, "the engine stopped after %lld frames\n", static_cast<long long>(frames));
            return 1;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    engine.stop();
    return 0;
}
