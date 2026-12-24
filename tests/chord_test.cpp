// The chord shapes, the chord detector and the song input, without model files or an audio device.
#include "GuitarChords.h"
#include "SongPlayer.h"
#include "WavReader.h"
#include "WavWriter.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace {

int failures = 0;

void check(bool ok, const std::string& what)
{
    if (!ok) {
        std::printf("FAIL: %s\n", what.c_str());
        ++failures;
    }
}

std::string tab(const GuitarChord& c)
{
    std::string out;
    for (int f : c.frets) {
        out += (out.empty() ? "" : " ") + (f < 0 ? std::string("x") : std::to_string(f));
    }
    return out;
}

std::bitset<88> notes(const std::vector<int>& midi)
{
    std::bitset<88> on;
    for (int m : midi) {
        on[m - 21] = true;
    }
    return on;
}

std::vector<int> pitches(const GuitarChord& c)
{
    std::vector<int> out;
    for (int s = 0; s < GuitarChord::kStrings; ++s) {
        if (c.frets[s] >= 0) {
            out.push_back(c.midi(s));
        }
    }
    return out;
}

void run(ChordDetector& d, const std::vector<int>& midi, int frames = 25)
{
    for (int i = 0; i < frames; ++i) {
        d.step(notes(midi));
    }
}

std::string found(const ChordDetector& d)
{
    return d.chord() ? d.chord()->name() + " " + tab(*d.chord()) : "none";
}

void shapes()
{
    std::map<std::string, std::vector<std::string>> tabs;
    for (const GuitarChord& c : guitarChords()) {
        tabs[c.name()].push_back(tab(c));
        std::set<int> want{c.root, (c.root + (c.quality == GuitarChord::Minor ? 3 : 4)) % 12, (c.root + 7) % 12};
        if (c.quality == GuitarChord::Seventh) {
            want.insert((c.root + 10) % 12);
        }
        std::set<int> got;
        for (int m : pitches(c)) {
            got.insert(m % 12);
        }
        if (c.name() == "C7") {
            want.erase(7); // the usual open C7 leaves the fifth out
        }
        check(got == want, c.name() + " " + tab(c) + " has the wrong notes");
        check(pitches(c).front() % 12 == c.root, c.name() + " " + tab(c) + " does not have its root in the bass");
    }
    check(tabs.size() == 36, "expected 36 chords, got " + std::to_string(tabs.size()));
    const std::map<std::string, std::vector<std::string>> expected{
        {"C", {"x 3 2 0 1 0"}},   {"E", {"0 2 2 1 0 0"}},  {"Am", {"x 0 2 2 1 0"}},
        {"F", {"1 3 3 2 1 1"}},   {"Bm", {"x 2 4 4 3 2"}}, {"B7", {"x 2 1 2 0 2"}},
        {"F#7", {"2 4 2 3 2 2"}}, {"Cm", {"x 3 5 5 4 3", "8 10 10 8 8 8"}},
        {"G#", {"4 6 6 5 4 4", "x 11 13 13 13 11"}},       {"Gm", {"3 5 5 3 3 3", "x 10 12 12 11 10"}}};
    for (const auto& [name, want] : expected) {
        check(tabs[name] == want, name + " has unexpected shapes, first " + (tabs[name].empty() ? "none" : tabs[name][0]));
    }
}

void detection()
{
    for (const GuitarChord& c : guitarChords()) {
        const std::string want = c.name() + " " + tab(c);
        ChordDetector d;
        run(d, pitches(c));
        check(found(d) == want, want + " strummed gives " + found(d));
        // After another chord
        ChordDetector e;
        run(e, pitches(guitarChords()[(&c - guitarChords().data() + 7) % guitarChords().size()]));
        run(e, pitches(c), 50);
        check(found(e) == want, want + " after another chord gives " + found(e));
        // The chord's notes in a high octave, where no shape plays them: the chord itself still fits best
        std::vector<int> high;
        for (int m : pitches(c)) {
            high.push_back(84 + m % 12);
        }
        ChordDetector h;
        run(h, high);
        check(h.chord() && h.chord()->name() == c.name(), c.name() + " in octave 6 gives " + found(h));
    }
    ChordDetector d;
    d.step({});
    check(!d.chord() && !d.active(), "silence must give no chord");
    run(d, {48, 52, 55});
    check(d.chord() && d.chord()->name() == "C", "C E G gives " + found(d));
    run(d, {48, 52, 55, 66}, 2); // a 40 ms false note
    run(d, {48, 52, 55}, 25);
    check(d.chord()->name() == "C", "a brief false note changed the chord to " + found(d));
    run(d, {}, 100);
    check(d.chord() && d.chord()->name() == "C" && !d.active(), "the last chord must stay, inactive, in silence");
    run(d, {62}, 50);
    check(d.chord()->name() == "C", "a single note changed the chord to " + found(d));
}

void song(const std::string& path)
{
    std::string error;
    std::vector<float> x(1000);
    for (std::size_t i = 0; i < x.size(); ++i) {
        x[i] = 0.5f * std::sin(0.05f * i);
    }
    {
        WavWriter w;
        check(w.open(path, 44100, error), error);
        w.write(x.data(), x.size());
    }
    std::vector<float> read;
    int rate = 0;
    check(readWav(path, read, rate, error) && rate == 44100 && read == x, "float WAV round trip");

    SongPlayer p;
    check(!p.start(error), "an empty player must not start");
    check(p.load(path, error), error);
    p.prepare(44100);
    check(p.start(error), error);
    // What is heard (over what else sounds) and what the engine gets are the same samples
    std::vector<float> heard, analysed(1 << 16);
    for (int i = 0; i < 200 && !p.finished(); ++i) {
        std::vector<float> block(256, 0.25f);
        p.render(block.data(), 256);
        heard.insert(heard.end(), block.begin(), block.end());
    }
    analysed.resize(p.ring().pop(analysed.data(), analysed.size()));
    check(p.finished(), "the song does not finish");
    check(analysed.size() == x.size() + 22050, "the engine got " + std::to_string(analysed.size()) + " samples");
    bool same = true;
    for (std::size_t i = 0; i < x.size(); ++i) {
        same = same && analysed[i] == x[i] && std::abs(heard[i] - x[i] - 0.25f) < 1e-6f;
    }
    check(same, "heard and analysed samples differ from the file");
    // Muted: still analysed, not heard
    p.setAudible(false);
    check(p.start(error), error);
    std::vector<float> block(256, 0.0f);
    p.render(block.data(), 256);
    check(block == std::vector<float>(256, 0.0f) && p.ring().pop(analysed.data(), 1000) == 256, "muted song");
    // At a quarter volume: heard quieter, analysed as in the file
    p.setAudible(true);
    p.setVolume(0.25f);
    check(p.start(error), error);
    p.render(block.data(), 256);
    analysed.resize(256);
    p.ring().pop(analysed.data(), 256);
    same = true;
    for (std::size_t i = 0; i < 256; ++i) {
        same = same && std::abs(block[i] - 0.25f * x[i]) < 1e-6f && analysed[i] == x[i];
    }
    check(same, "song volume");
    p.stop();
    p.setVolume(1.0f);

    // An analysis track (here the song upside down) replaces the song, heard and analysed alike. Set while playing, it
    // takes over at the same sample in both, and clearing it goes back to the song.
    const std::string trackPath = path + ".analysis.wav";
    std::vector<float> track(x.size() - 10); // a little shorter: padded
    for (std::size_t i = 0; i < track.size(); ++i) {
        track[i] = -x[i];
    }
    {
        WavWriter w;
        check(w.open(trackPath, 44100, error), error);
        w.write(track.data(), track.size());
    }
    check(p.start(error), error);
    p.render(block.data(), 256);
    check(p.loadAnalysis(trackPath, error) && p.hasAnalysis(), "analysis track: " + error);
    std::fill(block.begin(), block.end(), 0.0f);
    p.render(block.data(), 256);
    analysed.assign(512, 0.0f);
    check(p.ring().pop(analysed.data(), 512) == 512, "analysis track: samples");
    same = true;
    for (std::size_t i = 0; i < 256; ++i) {
        same = same && analysed[i] == x[i] && analysed[256 + i] == -x[256 + i] && block[i] == -x[256 + i];
    }
    check(same, "analysis track: heard and analysed");
    p.clearAnalysis();
    std::fill(block.begin(), block.end(), 0.0f);
    p.render(block.data(), 256);
    check(p.ring().pop(analysed.data(), 256) == 256 && analysed[0] == x[512] && block[0] == x[512] && !p.hasAnalysis(),
          "analysis cleared");
    p.stop();
    // Prepared at another rate after loading: as long as the song. A track of another length is refused.
    p.prepare(48000);
    check(p.start(error), error);
    std::vector<float> song48(1024, 0.0f);
    p.render(song48.data(), song48.size());
    p.stop();
    p.ring().clear();
    p.prepare(44100);
    check(p.loadAnalysis(trackPath, error), error);
    p.prepare(48000);
    check(p.start(error), error);
    std::vector<float> heard48(1024, 0.0f);
    p.render(heard48.data(), heard48.size());
    analysed.assign(1024, 0.0f);
    same = p.ring().pop(analysed.data(), 1024) == 1024;
    for (std::size_t i = 0; i < 1000; ++i) { // the track is the song upside down, resampled the same way
        same = same && analysed[i] == heard48[i] && std::abs(heard48[i] + song48[i]) < 1e-6f;
    }
    check(same, "analysis track at 48 kHz");
    p.stop();
    track.resize(x.size() + 44100);
    {
        WavWriter w;
        check(w.open(trackPath, 44100, error), error);
        w.write(track.data(), track.size());
    }
    check(!p.loadAnalysis(trackPath, error), "a track 1 s longer must be refused");
    p.load(path, error);
    check(!p.hasAnalysis(), "a new song must clear the analysis track");
    std::remove(trackPath.c_str());
    p.prepare(44100);
    // Another output rate
    p.prepare(48000);
    check(p.sampleRate() == 48000 && std::abs(p.durationSeconds() - 1000 / 44100.0) < 1e-9, "48 kHz output");

    // 16-bit stereo, averaged
    {
        std::ofstream f(path, std::ios::binary);
        const unsigned char bytes[] = {'R', 'I', 'F', 'F', 40, 0, 0, 0, 'W', 'A', 'V', 'E', 'f', 'm', 't', ' ', 16, 0, 0, 0,
                                       1, 0, 2, 0, 0x44, 0xAC, 0, 0, 0x10, 0xB1, 2, 0, 4, 0, 16, 0,
                                       'd', 'a', 't', 'a', 4, 0, 0, 0, 0x00, 0x40, 0x00, 0xE0}; // 0.5, -0.25
        f.write(reinterpret_cast<const char*>(bytes), sizeof bytes);
    }
    check(readWav(path, read, rate, error) && read == std::vector<float>{0.125f}, "16-bit stereo WAV");
    {
        std::ofstream f(path, std::ios::binary);
        f << "RIFFxxxxWAVEfmt ";
    }
    check(!readWav(path, read, rate, error), "a truncated file must fail");
    std::remove(path.c_str());
}

} // namespace

int main()
{
    shapes();
    detection();
    song("chord_test.tmp.wav");
    std::printf(failures ? "chord_test: %d failures\n" : "chord_test: ok\n", failures);
    return failures ? 1 : 0;
}
