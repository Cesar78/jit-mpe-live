#pragma once

#include "ColumnFrontend.h"

#include <QImage>
#include <QString>
#include <QStringList>
#include <QWidget>

#include <bitset>
#include <cstdint>
#include <deque>
#include <vector>

// Scrolling log-frequency spectrogram of one JIT-MPE front-end channel: 300 bands at 1/3 semitone (band k
// centred on MIDI 20 2/3 + k / 3), one column per 10 ms, shown as dBFS (a sine of amplitude A reads 20 log10 A).
// Every band gets the same whole number of pixels. Left axis: Hz. Right of the newest column: a vertical piano
// with every key of the shown range at its F0 band and its name; the keys of the network's notes are orange,
// with a count of its notes outside the range. Note starts found by the onset heads are orange dots on the
// spectrogram, at their pitch's F0 band and the time they describe.
class SpectrogramWidget : public QWidget {
    Q_OBJECT

public:
    explicit SpectrogramWidget(QWidget* parent = nullptr);

    // Shows MIDI lowMidi..highMidi (plus one band below and above); clears the picture
    void configure(int lowMidi, int highMidi, double secondsShown);
    // Front-end channel to draw (0..3); clears the picture
    void setChannel(int channel);
    int channel() const { return channel_; }
    // Names of the four channels (the title shows the current one's)
    void setChannelNames(const QStringList& names);
    void addColumns(const std::vector<JitColumn>& columns);
    // Notes of the network (MIDI 21..108); shown = false hides them
    void setNetNotes(const std::bitset<88>& on, bool shown);
    // Note starts (MIDI 21..108) at a time in 44.1 kHz samples since the start (JitColumn::end's clock)
    void addStarts(int64_t time, const std::bitset<88>& starts);
    void clearStarts();

    static QString noteName(int midi);

protected:
    void paintEvent(QPaintEvent* event) override;

private:
    QRect plotRect() const;
    double yOfBin(double binPos, const QRect& plot) const;
    double binPosOf(double frequency) const;
    void drawPiano(QPainter& painter, const QRect& plot) const;

    QImage image_;
    int writeX_ = 0;
    int channel_ = 3;
    QStringList channelNames_;
    double columnRate_ = 100.0;
    double secondsShown_ = 6.0;
    double dbRange_ = 60.0;
    double topDb_ = -40.0; // auto-ranging top of the colour scale

    int firstBand_ = 0;    // band shown in image row 0 (the bottom)
    int lowOffset_ = 0;    // image row of lowMidi's band
    int lowMidi_ = 21;
    int highMidi_ = 108;
    std::bitset<88> netNotes_;
    bool netShown_ = false;
    struct Start {
        int64_t time;
        int midi;
    };
    std::deque<Start> starts_;
    int64_t lastEnd_ = 0; // end of the newest column
};
