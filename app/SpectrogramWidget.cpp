#include "SpectrogramWidget.h"

#include "JitFrontend.h"

#include <QPainter>

#include <algorithm>
#include <cmath>

namespace {

// Polynomial fit of the viridis colour map, t in [0, 1]
QRgb viridis(double t)
{
    t = std::clamp(t, 0.0, 1.0);
    const double c[7][3] = {
        {0.2777273272234177, 0.005407344544966578, 0.3340998053353061},
        {0.1050930431085774, 1.404613529898575, 1.384590162594685},
        {-0.3308618287255563, 0.214847559468213, 0.09509516302823659},
        {-4.634230498983486, -5.799100973351585, -19.33244095627987},
        {6.228269936347081, 14.17993336680509, 56.69055260068105},
        {4.776384997670288, -13.74514537774601, -65.35303263337234},
        {-5.435455855934631, 4.645852612178535, 26.3124352495832}};
    double rgb[3];
    for (int i = 0; i < 3; ++i) {
        double v = c[6][i];
        for (int k = 5; k >= 0; --k) {
            v = c[k][i] + t * v;
        }
        rgb[i] = std::clamp(v, 0.0, 1.0);
    }
    return qRgb(static_cast<int>(255 * rgb[0]), static_cast<int>(255 * rgb[1]), static_cast<int>(255 * rgb[2]));
}

bool isSharp(int midi)
{
    const int pitchClass = ((midi % 12) + 12) % 12;
    return pitchClass == 1 || pitchClass == 3 || pitchClass == 6 || pitchClass == 8 || pitchClass == 10;
}

constexpr int kBandsPerSemitone = 3;
constexpr double kBandCents = 100.0 / kBandsPerSemitone;
constexpr int kLeftMargin = 50;   // Hz labels
constexpr int kBottomMargin = 24; // time labels
constexpr int kTopMargin = 22;    // header line
constexpr int kPianoWidth = 34;
constexpr int kLabelColumn = 32;  // name columns: naturals A, naturals B, sharps
constexpr int kRightMargin = kPianoWidth + 6 + 3 * kLabelColumn;

// Band of a MIDI note's F0 (band k is centred on MIDI 20 2/3 + k / 3)
int bandOf(int midi)
{
    return kBandsPerSemitone * midi - 62;
}

} // namespace

QString SpectrogramWidget::noteName(int midi)
{
    static const char* names[12] = {"C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"};
    return QString("%1%2").arg(names[((midi % 12) + 12) % 12]).arg(midi / 12 - 1);
}

SpectrogramWidget::SpectrogramWidget(QWidget* parent)
    : QWidget(parent)
{
    setMinimumSize(640, 460);
    setAutoFillBackground(true);
    QPalette p = palette();
    p.setColor(QPalette::Window, QColor(30, 30, 30));
    setPalette(p);
}

void SpectrogramWidget::configure(int lowMidi, int highMidi, double secondsShown)
{
    lowMidi_ = lowMidi;
    highMidi_ = highMidi;
    secondsShown_ = secondsShown;
    columnRate_ = static_cast<double>(ColumnFrontend::kRate) / ColumnFrontend::kColumn;
    firstBand_ = std::max(0, bandOf(lowMidi) - 1);
    const int lastBand = std::min(ColumnFrontend::kBands - 1, bandOf(highMidi) + 1);
    lowOffset_ = bandOf(lowMidi) - firstBand_;

    const int width = std::max(1, static_cast<int>(std::lround(secondsShown_ * columnRate_)));
    image_ = QImage(width, lastBand - firstBand_ + 1, QImage::Format_RGB32);
    image_.fill(viridis(0.0));
    writeX_ = 0;
    topDb_ = -40.0;
    starts_.clear();
    update();
}

void SpectrogramWidget::setChannelNames(const QStringList& names)
{
    channelNames_ = names;
    update();
}

void SpectrogramWidget::setChannel(int channel)
{
    channel_ = std::clamp(channel, 0, ColumnFrontend::kChannels - 1);
    if (!image_.isNull()) {
        image_.fill(viridis(0.0));
        writeX_ = 0;
        topDb_ = -40.0;
        update();
    }
}

void SpectrogramWidget::addColumns(const std::vector<JitColumn>& columns)
{
    if (image_.isNull()) {
        return;
    }
    const int bins = image_.height();
    // The top of the scale follows the loudest band, falling back at 6 dB/s
    const double decayPerColumn = 6.0 / columnRate_;
    std::vector<double> db(static_cast<std::size_t>(bins));
    for (const JitColumn& c : columns) {
        const float* f = c.features.data() + channel_ * ColumnFrontend::kBands + firstBand_;
        double columnMax = -200.0;
        for (int b = 0; b < bins; ++b) {
            // Feature log(1 + 1e4 a), a = half the amplitude of a sine (window divided by its sum)
            const double a = std::expm1(static_cast<double>(f[b])) / 1e4;
            db[b] = 20.0 * std::log10(std::max(2.0 * a, 1e-10));
            columnMax = std::max(columnMax, db[b]);
        }
        topDb_ = std::max({columnMax, topDb_ - decayPerColumn, -80.0});
        for (int b = 0; b < bins; ++b) {
            QRgb* pixel = reinterpret_cast<QRgb*>(image_.scanLine(bins - 1 - b)) + writeX_;
            *pixel = viridis((db[b] - (topDb_ - dbRange_)) / dbRange_);
        }
        writeX_ = (writeX_ + 1) % image_.width();
        lastEnd_ = c.end;
    }
    const int64_t shown = static_cast<int64_t>(secondsShown_ * ColumnFrontend::kRate);
    while (!starts_.empty() && starts_.front().time < lastEnd_ - shown) {
        starts_.pop_front();
    }
    update();
}

void SpectrogramWidget::addStarts(int64_t time, const std::bitset<88>& starts)
{
    for (int i = 0; i < 88; ++i) {
        if (starts[i]) {
            starts_.push_back({time, 21 + i});
        }
    }
}

void SpectrogramWidget::clearStarts()
{
    starts_.clear();
    update();
}

QRect SpectrogramWidget::plotRect() const
{
    // Every band gets the same whole number of pixels; leftover pixels go above the plot
    const int available = height() - kTopMargin - kBottomMargin;
    const int bins = std::max(1, image_.height());
    const int plotHeight = bins <= available ? (available / bins) * bins : available;
    return QRect(kLeftMargin, kTopMargin + available - plotHeight, width() - kLeftMargin - kRightMargin,
                 plotHeight);
}

double SpectrogramWidget::binPosOf(double frequency) const
{
    // Lower edge of image row 0: half a band below its centre
    const double lowEdgeMidi = ColumnFrontend::bandMidi(firstBand_) - 0.5 / kBandsPerSemitone;
    const double fMin = 440.0 * std::pow(2.0, (lowEdgeMidi - 69.0) / 12.0);
    return 1200.0 * std::log2(frequency / fMin) / kBandCents;
}

double SpectrogramWidget::yOfBin(double binPos, const QRect& plot) const
{
    return plot.top() + plot.height() - binPos * plot.height() / image_.height();
}

void SpectrogramWidget::drawPiano(QPainter& painter, const QRect& plot) const
{
    // One key per semitone, centred on the note's F0 band and one semitone tall
    const int x0 = plot.right() + 2;
    const double semitonePixels = kBandsPerSemitone * static_cast<double>(plot.height()) / image_.height();

    QFont font = painter.font();
    font.setPixelSize(std::clamp(static_cast<int>(2.0 * semitonePixels) - 1, 7, 12));
    painter.setFont(font);
    const QFontMetrics metrics(font);
    const int labelX = x0 + kPianoWidth + 6;
    int naturalIndex = 0;

    for (int midi = lowMidi_; midi <= highMidi_; ++midi) {
        const double centre = lowOffset_ + (midi - lowMidi_) * kBandsPerSemitone + 0.5;
        const double top = yOfBin(centre + kBandsPerSemitone / 2.0, plot);
        const double bottom = yOfBin(centre - kBandsPerSemitone / 2.0, plot);
        const QRectF key(x0, top, kPianoWidth, bottom - top);
        const bool sharp = isSharp(midi);

        painter.setPen(QColor(120, 120, 120));
        const bool net = netShown_ && midi >= 21 && midi <= 108 && netNotes_[midi - 21];
        if (net) {
            painter.setBrush(QColor(235, 140, 40));
            painter.drawRect(key);
        } else {
            painter.setBrush(QColor(235, 235, 235));
            painter.drawRect(key);
            if (sharp) {
                painter.setBrush(QColor(20, 20, 20));
                painter.drawRect(QRectF(x0, top, kPianoWidth * 0.62, bottom - top));
            }
        }

        const int column = sharp ? 2 : (naturalIndex++ % 2);
        const double yCentre = (top + bottom) / 2.0;
        const double x = labelX + column * kLabelColumn;
        painter.setPen(QColor(90, 90, 90));
        painter.drawLine(QPointF(x0 + kPianoWidth, yCentre), QPointF(x - 2, yCentre));
        painter.setPen(sharp ? QColor(170, 170, 170) : QColor(235, 235, 235));
        painter.drawText(QPointF(x, yCentre + (metrics.ascent() - metrics.descent()) / 2.0), noteName(midi));
    }
}

void SpectrogramWidget::paintEvent(QPaintEvent*)
{
    QPainter painter(this);
    const QRect plot = plotRect();
    if (image_.isNull() || plot.width() <= 0 || plot.height() <= 0) {
        return;
    }

    // Oldest columns (right of the write position) first, newest at the right edge
    const int w = image_.width();
    const int older = w - writeX_;
    const double scaleX = static_cast<double>(plot.width()) / w;
    painter.drawImage(QRectF(plot.left(), plot.top(), older * scaleX, plot.height()), image_,
                      QRectF(writeX_, 0, older, image_.height()));
    painter.drawImage(QRectF(plot.left() + older * scaleX, plot.top(), writeX_ * scaleX, plot.height()), image_,
                      QRectF(0, 0, writeX_, image_.height()));

    painter.setPen(QColor(220, 220, 220));
    const QFontMetrics metrics(painter.font());

    for (double f : {50.0, 100.0, 200.0, 500.0, 1000.0, 2000.0, 5000.0, 10000.0}) {
        const double binPos = binPosOf(f);
        if (binPos < 0.0 || binPos > image_.height()) {
            continue;
        }
        const int y = static_cast<int>(std::lround(yOfBin(binPos, plot)));
        painter.drawLine(plot.left() - 4, y, plot.left(), y);
        const QString label = f >= 1000.0 ? QString("%1k").arg(f / 1000.0) : QString::number(f);
        painter.drawText(plot.left() - 7 - metrics.horizontalAdvance(label), y + metrics.ascent() / 2, label);
    }

    for (int s = 0; s <= static_cast<int>(secondsShown_); ++s) {
        const int x = plot.right() - static_cast<int>(std::lround(s / secondsShown_ * plot.width()));
        painter.drawLine(x, plot.bottom(), x, plot.bottom() + 4);
        const QString label = s == 0 ? QString("now") : QString("-%1 s").arg(s);
        painter.drawText(x - metrics.horizontalAdvance(label) / 2, plot.bottom() + 4 + metrics.ascent(), label);
    }

    painter.drawText(plot.left(), plot.top() - 6,
                     QString("%1   Hz (left)   notes at F0 (right)   colour: %2 to %3 dBFS")
                         .arg(channelNames_.value(channel_, QString::fromUtf8(JitFrontend::channelName(channel_))))
                         .arg(topDb_ - dbRange_, 0, 'f', 0)
                         .arg(topDb_, 0, 'f', 0));

    // Note starts: a dot at the F0 band and the time described (the newest column ends at the right edge)
    painter.save();
    painter.setRenderHint(QPainter::Antialiasing);
    painter.setPen(QPen(QColor(20, 20, 20), 1.0));
    painter.setBrush(QColor(255, 150, 40));
    const double columnPixels = static_cast<double>(plot.width()) / w;
    const double radius = std::clamp(columnPixels * 1.5, 2.5, 4.0);
    for (const Start& s : starts_) {
        if (s.midi < lowMidi_ || s.midi > highMidi_) {
            continue;
        }
        const double x = plot.right() - static_cast<double>(lastEnd_ - s.time) / ColumnFrontend::kColumn * columnPixels;
        if (x < plot.left()) {
            continue;
        }
        const double y = yOfBin(lowOffset_ + (s.midi - lowMidi_) * kBandsPerSemitone + 0.5, plot);
        painter.drawEllipse(QPointF(x, y), radius, radius);
    }
    painter.restore();

    drawPiano(painter, plot);

    if (netShown_) {
        int below = 0, above = 0;
        for (int i = 0; i < 88; ++i) {
            if (netNotes_[i]) {
                below += 21 + i < lowMidi_;
                above += 21 + i > highMidi_;
            }
        }
        painter.setPen(QColor(235, 140, 40));
        const int x = plot.right() + 2;
        if (above) {
            painter.drawText(x, plot.top() - 6, QString("+%1 above").arg(above));
        }
        if (below) {
            painter.drawText(x, plot.bottom() + 4 + metrics.ascent(), QString("+%1 below").arg(below));
        }
    }
}

void SpectrogramWidget::setNetNotes(const std::bitset<88>& on, bool shown)
{
    if (on != netNotes_ || shown != netShown_) {
        netNotes_ = on;
        netShown_ = shown;
        update();
    }
}
