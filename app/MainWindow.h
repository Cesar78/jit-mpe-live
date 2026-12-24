#pragma once

#include "GuitarChords.h"
#include "JitEngine.h"
#include "PianoSynth.h"
#include "SongPlayer.h"

#include <atomic>

#include <QElapsedTimer>
#include <QMainWindow>
#include <QString>

class ChordWidget;
class QCheckBox;
class QProcess;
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
    // next to the build directory or in the working directory). song: a WAV file to use as the input (empty:
    // songs/04_BN3-119-G_comp_mic.wav next to the build directory or in the working directory if it is there, or else
    // the microphone). python: the interpreter that runs tools/separate_stems.py for Remove drums (empty: $JIT_PYTHON,
    // else .venv/bin/python next to the build directory, else python3).
    explicit MainWindow(int device = -1, const QString& netModel = QString(), const QString& pianoBank = QString(),
                        const QString& song = QString(), const QString& python = QString(), QWidget* parent = nullptr);
    ~MainWindow() override;

private:
    void togglePlay();
    bool startInput(std::string& error);
    void listen(bool file);
    void selectInput(bool file);
    bool chooseSong();
    bool openSong(const QString& path);
    void resetChord();
    void setRemoveDrums(bool enabled);
    void startSeparation();
    void stopSeparation();
    void separationFinished(int exitCode);
    QString stemPath() const;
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

    SongPlayer song_; // outlives the engine and the output, which use it
    JitEngine engine_;
    SpectrogramWidget* spectrogram_ = nullptr;
    ViewWindow* viewWindow_ = nullptr;
    QPushButton* playButton_ = nullptr;
    QPushButton* recordButton_ = nullptr;
    QString recordDir_;
    bool fromFile_ = false; // the selected input: the song or the microphone
    QPushButton* fileButton_ = nullptr;
    QPushButton* micButton_ = nullptr;
    QPushButton* openButton_ = nullptr;
    QLabel* fileLabel_ = nullptr;
    QString songDir_; // where Open file starts
    QCheckBox* songBox_ = nullptr;
    QString songPath_; // the open song
    // Remove drums: the engine analyses the song without its drums, separated by Demucs in a Python process and cached
    QCheckBox* drumsBox_ = nullptr;
    QProcess* separator_ = nullptr;
    QString python_;
    QString separatorScript_;
    QString separatorOutput_; // the cache file the running process writes
    QElapsedTimer separationClock_;
    QTimer* separationTimer_ = nullptr;
    QSlider* songVolume_ = nullptr;
    QLabel* songVolumeLabel_ = nullptr;
    ChordDetector chords_;
    ChordWidget* chordWidget_ = nullptr;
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
    int presenceHead_ = 3; // current index of the presence head (70 ms) and of the onset head (90 ms)
    int onsetHead_ = 2;
    int64_t startsSeen_ = 0;
    QCheckBox* calibrated_ = nullptr;
    QSlider* netThreshold_ = nullptr;
    QLabel* netThresholdLabel_ = nullptr;
    QSlider* netOff_ = nullptr;
    // Calibrated and the two sliders (in steps of 0.05), remembered for each way to detect notes. The presence values,
    // with the 70 ms head, gave little chord flicker without losing notes on the first GuitarSet test song (README,
    // Chords).
    struct Decision {
        bool calibrated;
        int threshold, off;
    };
    Decision presenceDecision_{false, 18, 4};
    Decision onsetDecision_{true, 10, 8};
    QLabel* netOffLabel_ = nullptr;
    QLabel* netStatus_ = nullptr;
    QString netModel_;    // explicit model file (--net-model), or empty
    QString modelDir_;    // folder of the released models
    QString loadedModel_; // the file the engine holds

    QCheckBox* pianoBox_ = nullptr;
    QSlider* pianoVolume_ = nullptr;
    QLabel* pianoVolumeLabel_ = nullptr;
    QString pianoBank_;
    PianoSynth piano_;
    std::atomic<bool> pianoOn_{false};
    QTimer* timer_ = nullptr;
};
