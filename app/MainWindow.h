#pragma once

#include "JitEngine.h"
#include "PianoSynth.h"

#include <atomic>

#include <QMainWindow>
#include <QString>

class QCheckBox;
class QComboBox;
class QLabel;
class QPushButton;
class QSlider;
class QTimer;
class SpectrogramWidget;
class ViewWindow;

class MainWindow : public QMainWindow {
    Q_OBJECT

public:
    // device < 0: default input device. netModel: an .hsnet file (empty: models/S-s<seed>.hsnet next to the build
    // directory or in the working directory). pianoBank: the piano's sample bank (empty: models/piano.bank
    // next to the build directory or in the working directory).
    explicit MainWindow(int device = -1, const QString& netModel = QString(), const QString& pianoBank = QString(),
                        QWidget* parent = nullptr);
    ~MainWindow() override;

private:
    void togglePlay();
    void refresh();
    void rangeChanged(QSlider* moved);
    void configureViews();
    void setSecondView(bool enabled);
    void setNet(bool enabled);
    bool loadModel();
    QString modelPath() const;
    void setPiano(bool enabled);
    void setRecording(bool enabled);
    void applyDecision();
    bool onsetMode() const;
    void fillHeads();
    void setDetect();
    QString windowText(int channel) const;

    JitEngine engine_;
    SpectrogramWidget* spectrogram_ = nullptr;
    ViewWindow* viewWindow_ = nullptr;
    QPushButton* playButton_ = nullptr;
    QPushButton* recordButton_ = nullptr;
    QString recordDir_;
    QSlider* lowSlider_ = nullptr;
    QSlider* highSlider_ = nullptr;
    QLabel* lowLabel_ = nullptr;
    QLabel* highLabel_ = nullptr;
    QComboBox* window_ = nullptr;
    QCheckBox* viewBox_ = nullptr;
    QLabel* status_ = nullptr;

    QCheckBox* netBox_ = nullptr;
    QComboBox* seed_ = nullptr;
    QComboBox* detect_ = nullptr;
    QComboBox* netHead_ = nullptr;
    int presenceHead_ = 2; // current index of the presence head (30 ms) and of the onset head (90 ms)
    int onsetHead_ = 2;
    int64_t startsSeen_ = 0;
    QCheckBox* calibrated_ = nullptr;
    QSlider* netThreshold_ = nullptr;
    QLabel* netThresholdLabel_ = nullptr;
    QSlider* netOff_ = nullptr;
    QLabel* netOffLabel_ = nullptr;
    QLabel* netStatus_ = nullptr;
    QString netModel_;    // explicit model file (--net-model), or empty
    QString modelDir_;    // folder of the released models
    QString loadedModel_; // the file the engine holds

    QCheckBox* pianoBox_ = nullptr;
    QString pianoBank_;
    PianoSynth piano_;
    std::atomic<bool> pianoOn_{false};
    QTimer* timer_ = nullptr;
};
