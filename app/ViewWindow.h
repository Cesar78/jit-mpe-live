#pragma once

#include "JitEngine.h"

#include <QStringList>
#include <QWidget>

class QComboBox;
class QLabel;
class SpectrogramWidget;

// Second top-level window with a spectrogram of another front-end window (default: the 85 ms asymmetric
// window, channel 2: faster, less frequency resolution).
class ViewWindow : public QWidget {
    Q_OBJECT

public:
    explicit ViewWindow(int channel, QWidget* parent = nullptr);

    SpectrogramWidget* spectrogram() const { return spectrogram_; }
    void setStatus(const QString& text);

signals:
    void closed();

protected:
    void closeEvent(QCloseEvent* event) override;

private:
    SpectrogramWidget* spectrogram_ = nullptr;
    QComboBox* window_ = nullptr;
    QLabel* status_ = nullptr;
};

// The front end's four channels' names
QStringList windowNames();
// Fills a combo box (emptied first, signals blocked) with the front end's four channels (item data = channel) and
// tooltips, and selects `current`
void setWindowChoices(QComboBox* box, int current);
