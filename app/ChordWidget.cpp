#include "ChordWidget.h"

#include <QPainter>

#include <algorithm>

namespace {
constexpr int kFretsShown = 4;
const QColor kBackground(24, 24, 28);
const QColor kLine(150, 150, 158);
const QColor kDot(235, 235, 240);
const QColor kSoundingDot(255, 150, 30); // the orange of the notes on the piano
} // namespace

ChordWidget::ChordWidget(QWidget* parent)
    : QWidget(parent)
{
    setMinimumSize(200, 300);
    setSizePolicy(QSizePolicy::Fixed, QSizePolicy::Expanding);
}

void ChordWidget::setChord(const GuitarChord* chord, bool active, const std::bitset<88>& on)
{
    if (chord == chord_ && active == active_ && on == on_) {
        return;
    }
    chord_ = chord;
    active_ = active;
    on_ = on;
    update();
}

void ChordWidget::setMessage(const QString& message)
{
    message_ = message;
    update();
}

void ChordWidget::paintEvent(QPaintEvent*)
{
    QPainter p(this);
    p.setRenderHint(QPainter::Antialiasing);
    p.fillRect(rect(), kBackground);
    QFont font = p.font();
    if (!chord_) {
        p.setPen(kLine);
        p.drawText(rect().adjusted(16, 16, -16, -16), Qt::AlignCenter | Qt::TextWordWrap, message_);
        return;
    }
    p.setOpacity(active_ ? 1.0 : 0.45);

    // A fixed-proportion diagram centred in the widget
    const double gap = std::min((width() - 70) / 5.0, (height() - 150) / (kFretsShown * 1.25));
    const double fret = 1.25 * gap;
    const double left = (width() - 5 * gap) / 2.0;
    const double top = std::max(110.0, (height() - kFretsShown * fret) / 2.0 + 20.0);
    const double radius = 0.34 * gap;
    auto x = [&](int string) { return left + string * gap; };

    font.setPixelSize(54);
    font.setBold(true);
    p.setFont(font);
    p.setPen(kDot);
    p.drawText(QRectF(0, top - 110, width(), 64), Qt::AlignCenter, QString::fromStdString(chord_->name()));

    // The first fret drawn: 1 (with the nut) if the shape fits in the first four, else its lowest one
    int first = 1;
    if (chord_->maxFret() > kFretsShown) {
        first = chord_->maxFret();
        for (int f : chord_->frets) {
            if (f > 0) {
                first = std::min(first, f);
            }
        }
    }
    font.setPixelSize(16);
    p.setFont(font);
    p.setPen(QPen(kLine, 1.5));
    for (int s = 0; s < GuitarChord::kStrings; ++s) {
        p.drawLine(QPointF(x(s), top), QPointF(x(s), top + kFretsShown * fret));
    }
    for (int f = 0; f <= kFretsShown; ++f) {
        p.setPen(QPen(kLine, f == 0 && first == 1 ? 6.0 : 1.5));
        p.drawLine(QPointF(x(0), top + f * fret), QPointF(x(5), top + f * fret));
    }
    if (first > 1) {
        p.setPen(kDot);
        p.drawText(QRectF(0, top, left - radius - 2, fret), Qt::AlignRight | Qt::AlignVCenter, QString::number(first));
    }

    auto y = [&](int f) { return top + (f - first + 0.5) * fret; };
    if (chord_->barre > 0) {
        p.setPen(Qt::NoPen);
        p.setBrush(kLine);
        p.drawRoundedRect(QRectF(QPointF(x(chord_->barreString), y(chord_->barre) - 0.6 * radius),
                                 QPointF(x(5), y(chord_->barre) + 0.6 * radius)),
                          0.6 * radius, 0.6 * radius);
    }
    static const char* const names[] = {"E", "A", "D", "G", "B", "E"};
    for (int s = 0; s < GuitarChord::kStrings; ++s) {
        const int f = chord_->frets[s];
        const bool sounding = f >= 0 && on_[chord_->midi(s) - 21];
        const QColor colour = sounding ? kSoundingDot : kDot;
        if (f > 0) {
            p.setPen(Qt::NoPen);
            p.setBrush(colour);
            p.drawEllipse(QPointF(x(s), y(f)), radius, radius);
        } else {
            const double r = 0.55 * radius;
            const QPointF c(x(s), top - 16);
            p.setPen(QPen(f == 0 ? colour : kLine, 2.0));
            p.setBrush(Qt::NoBrush);
            if (f == 0) {
                p.drawEllipse(c, r, r);
            } else {
                p.drawLine(c + QPointF(-r, -r), c + QPointF(r, r));
                p.drawLine(c + QPointF(-r, r), c + QPointF(r, -r));
            }
        }
        p.setPen(kLine);
        p.drawText(QRectF(x(s) - gap / 2, top + kFretsShown * fret + 6, gap, 20), Qt::AlignCenter, names[s]);
    }
}
