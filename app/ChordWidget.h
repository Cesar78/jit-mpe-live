#pragma once

#include "GuitarChords.h"

#include <QString>
#include <QWidget>

#include <bitset>

// Chord diagram: the chord's name over a fretboard seen from the front (low E on the left), with dots where the
// fingers press, a bar for a barre, o / x above the open and the unplayed strings, and the first fret's number when
// the shape is up the neck. A dot (or o) is orange while its exact pitch is among the notes detected.
class ChordWidget : public QWidget {
    Q_OBJECT

public:
    explicit ChordWidget(QWidget* parent = nullptr);

    // chord: nullptr for none (message is shown instead). active: enough notes sound now; otherwise it is drawn faded,
    // as the last chord found. on: the notes detected, MIDI 21..108
    void setChord(const GuitarChord* chord, bool active, const std::bitset<88>& on);
    void setMessage(const QString& message);

    QSize sizeHint() const override { return {230, 360}; }

protected:
    void paintEvent(QPaintEvent* event) override;

private:
    const GuitarChord* chord_ = nullptr; // one of guitarChords()
    bool active_ = false;
    std::bitset<88> on_;
    QString message_;
};
