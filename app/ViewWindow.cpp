#include "ViewWindow.h"

#include "JitFrontend.h"
#include "SpectrogramWidget.h"

#include <QCloseEvent>
#include <QComboBox>
#include <QHBoxLayout>
#include <QLabel>
#include <QSignalBlocker>
#include <QVBoxLayout>

QStringList windowNames()
{
    QStringList names;
    for (int c = 0; c < ColumnFrontend::kChannels; ++c) {
        names << QString::fromUtf8(JitFrontend::channelName(c));
    }
    return names;
}

void setWindowChoices(QComboBox* box, int current)
{
    static const char* tips[4] = {
        "Hann 85.3 ms (channel 0): read by JIT-MPE's other systems, not by model S",
        "Hann 341.3 ms (channel 1): read by JIT-MPE's other systems, not by model S",
        "Asymmetric 85.3 ms, 10 ms fall (channel 2): model S's short window. Newest samples weigh most, so onsets\n"
        "show within about 10 ms; separates semitones only above about 400 Hz",
        "Asymmetric 341.3 ms, 20 ms fall (channel 3): model S's long window. Separates semitones above about\n"
        "100 Hz and still reacts within about 20 ms"};
    const QSignalBlocker blocker(box);
    box->clear();
    const QStringList names = windowNames();
    for (int c = 0; c < ColumnFrontend::kChannels; ++c) {
        box->addItem(names[c], c);
        box->setItemData(c, tips[c], Qt::ToolTipRole);
    }
    box->setCurrentIndex(current);
}

ViewWindow::ViewWindow(int channel, QWidget* parent)
    : QWidget(parent, Qt::Window)
{
    setWindowTitle("JIT-MPE spectrogram: second view");
    auto* layout = new QVBoxLayout(this);
    auto* controls = new QHBoxLayout;
    controls->addWidget(new QLabel("Window:", this));
    window_ = new QComboBox(this);
    setWindowChoices(window_, channel);
    controls->addWidget(window_);
    controls->addStretch(1);
    layout->addLayout(controls);
    status_ = new QLabel("Stopped", this);
    status_->setWordWrap(true);
    layout->addWidget(status_);
    spectrogram_ = new SpectrogramWidget(this);
    spectrogram_->setChannel(channel);
    spectrogram_->setChannelNames(windowNames());
    layout->addWidget(spectrogram_, 1);
    resize(1000, 600);
    connect(window_, QOverload<int>::of(&QComboBox::currentIndexChanged), this,
            [this](int index) { spectrogram_->setChannel(window_->itemData(index).toInt()); });
}

void ViewWindow::setStatus(const QString& text)
{
    status_->setText(text);
}

void ViewWindow::closeEvent(QCloseEvent* event)
{
    emit closed();
    event->accept();
}
