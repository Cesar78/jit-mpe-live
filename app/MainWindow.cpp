#include "MainWindow.h"

#include "ChordWidget.h"
#include "SpectrogramWidget.h"
#include "ViewWindow.h"

#include <QCheckBox>
#include <QComboBox>
#include <QCoreApplication>
#include <QCryptographicHash>
#include <QDateTime>
#include <QDir>
#include <QFileDialog>
#include <QFileInfo>
#include <QHBoxLayout>
#include <QLabel>
#include <QMessageBox>
#include <QProcess>
#include <QProcessEnvironment>
#include <QPushButton>
#include <QSignalBlocker>
#include <QSlider>
#include <QStandardPaths>
#include <QThread>
#include <QTimer>
#include <QVBoxLayout>

#include <algorithm>
#include <cmath>

namespace {

constexpr double kSecondsShown = 6.0;
constexpr int kMinMidi = 21;  // A0
constexpr int kMaxMidi = 108; // C8
const QString kDefaultSong = "04_BN3-119-G_comp_mic.wav";

QSlider* makeNoteSlider(int value, QWidget* parent)
{
    auto* slider = new QSlider(Qt::Horizontal, parent);
    slider->setRange(kMinMidi, kMaxMidi);
    slider->setValue(value);
    slider->setPageStep(12);
    slider->setMinimumWidth(110);
    return slider;
}

// 0-100 %, 100 at the start
QSlider* makeVolumeSlider(QWidget* parent)
{
    auto* slider = new QSlider(Qt::Horizontal, parent);
    slider->setRange(0, 100);
    slider->setValue(100);
    slider->setPageStep(10);
    slider->setFixedWidth(90);
    return slider;
}

// Slider position to gain: squared, so that equal steps sound roughly equal (50 % is about -12 dB)
float volumeGain(int percent)
{
    const float x = static_cast<float>(percent) / 100.0f;
    return x * x;
}

QString firstExisting(const QStringList& candidates)
{
    for (const QString& c : candidates) {
        if (QFileInfo::exists(c)) {
            return QFileInfo(c).canonicalFilePath();
        }
    }
    return QString();
}

} // namespace

MainWindow::MainWindow(int device, const QString& netModel, const QString& pianoBank, const QString& song,
                       const QString& python, QWidget* parent)
    : QMainWindow(parent), engine_(device), netModel_(netModel), pianoBank_(pianoBank), python_(python)
{
    const QString app = QCoreApplication::applicationDirPath();
    if (python_.isEmpty()) {
        python_ = QProcessEnvironment::systemEnvironment().value("JIT_PYTHON");
    }
    if (python_.isEmpty()) {
        python_ = firstExisting({app + "/../.venv/bin/python", ".venv/bin/python"});
    }
    if (python_.isEmpty()) {
        python_ = "python3";
    }
    separatorScript_ = firstExisting({app + "/../tools/separate_stems.py", "tools/separate_stems.py"});
    if (pianoBank_.isEmpty()) {
        // tools/make_piano_bank.py makes it
        pianoBank_ = firstExisting({app + "/../models/piano.bank", "models/piano.bank"});
    }
    modelDir_ = netModel_.isEmpty()
                    ? QFileInfo(firstExisting({app + "/../models/S-s1.hsnet", "models/S-s1.hsnet"}))
                          .absolutePath()
                    : QFileInfo(netModel_).absolutePath();
    piano_.setSong(&song_);
    engine_.setListener([this](const JitNotes& notes) {
        if (pianoOn_) {
            if (notes.onsetMode) {
                piano_.strike(notes.on, notes.starts, notes.startProbability);
            } else {
                piano_.play(notes.on, notes.probability);
            }
        }
    });

    auto* central = new QWidget(this);
    auto* layout = new QVBoxLayout(central);
    auto* inputs = new QHBoxLayout;   // what is listened to
    auto* controls = new QHBoxLayout; // what is shown
    auto* analysis = new QHBoxLayout; // the network

    playButton_ = new QPushButton("Play", central);
    playButton_->setMinimumWidth(90);
    recordButton_ = new QPushButton("Record", central);
    recordButton_->setCheckable(true);
    recordButton_->setMinimumWidth(90);
    recordButton_->setToolTip("Writes the input to input.wav and the piano's output (silence while it is off) to\n"
                              "rendered.wav in the working directory, until pressed again. Each recording overwrites\n"
                              "both files. Needs the input running (Play).");
    playButton_->setToolTip("Starts or stops the selected input");
    fileButton_ = new QPushButton("Listen from file", central);
    fileButton_->setCheckable(true);
    fileButton_->setToolTip("Plays the open file from its start and analyses it (asks for a file if none is open).\n"
                            "Stops the microphone and turns Network on.");
    micButton_ = new QPushButton("Listen from mic", central);
    micButton_->setCheckable(true);
    micButton_->setToolTip("Analyses the microphone (the default input, or --device).\n"
                           "Stops the file and turns Network on.");
    openButton_ = new QPushButton("Open file...", central);
    openButton_->setToolTip("Chooses the WAV file to listen from and selects it. Play or Listen from file starts it.");
    fileLabel_ = new QLabel("No file open", central);
    songBox_ = new QCheckBox("Hear song", central);
    songBox_->setChecked(true);
    songBox_->setEnabled(false);
    songBox_->setToolTip("Sounds the song on the default output. With Play piano on as well, both are mixed; with this\n"
                         "off, only the detected notes are heard. The song is analysed either way.");
    drumsBox_ = new QCheckBox("Remove drums", central);
    drumsBox_->setEnabled(false);
    drumsBox_->setToolTip("Plays and analyses the song without its drums. Demucs (htdemucs_6s) separates the drums\n"
                          "in a Python process: about half the song's length the first time, then cached.\n"
                          "Until it is ready you hear and analyse the whole song; then both switch at the same\n"
                          "position, with the same timing. With a band, it wins back most of what the\n"
                          "drums cost the chords (README, Chord accuracy). While it separates, the box counts the\n"
                          "seconds. Needs Python with PyTorch and Demucs.");
    separationTimer_ = new QTimer(this);
    separationTimer_->setInterval(500);
    songVolume_ = makeVolumeSlider(central);
    songVolume_->setEnabled(false);
    songVolume_->setToolTip("Volume of the song on the output. The network always analyses the song as it is in the\n"
                            "file, whatever the volume. The microphone is not sounded.");
    songVolumeLabel_ = new QLabel("100%", central);
    songVolumeLabel_->setMinimumWidth(36);
    lowSlider_ = makeNoteSlider(kMinMidi, central);
    highSlider_ = makeNoteSlider(kMaxMidi, central);
    lowSlider_->setToolTip("Lowest note shown (the front end and the network always cover MIDI 21-108)");
    highSlider_->setToolTip("Highest note shown");
    lowLabel_ = new QLabel(central);
    highLabel_ = new QLabel(central);
    lowLabel_->setMinimumWidth(32);
    highLabel_->setMinimumWidth(32);
    window_ = new QComboBox(central);
    window_->setToolTip("Front-end window shown. JIT-MPE computes four (two lengths, Hann or asymmetric);\n"
                        "model S reads the two asymmetric ones.");
    viewBox_ = new QCheckBox("Second view", central);
    viewBox_->setToolTip("A second window with another front-end window, by default the 85 ms asymmetric one\n"
                         "(faster, less frequency resolution).");

    inputs->addWidget(playButton_);
    inputs->addWidget(recordButton_);
    inputs->addSpacing(12);
    inputs->addWidget(fileButton_);
    inputs->addWidget(micButton_);
    inputs->addWidget(openButton_);
    inputs->addWidget(fileLabel_);
    inputs->addWidget(songBox_);
    inputs->addWidget(songVolume_);
    inputs->addWidget(songVolumeLabel_);
    inputs->addWidget(drumsBox_);
    inputs->addStretch(1);
    controls->addWidget(new QLabel("Lowest", central));
    controls->addWidget(lowSlider_);
    controls->addWidget(lowLabel_);
    controls->addWidget(new QLabel("Highest", central));
    controls->addWidget(highSlider_);
    controls->addWidget(highLabel_);
    controls->addSpacing(12);
    controls->addWidget(new QLabel("Window", central));
    controls->addWidget(window_);
    controls->addSpacing(12);
    controls->addWidget(viewBox_);
    controls->addStretch(1);

    netBox_ = new QCheckBox("Network", central);
    netBox_->setToolTip("Polyphonic note detection with JIT-MPE's released model S (Kobayashi 2026, stage 2,\n"
                        "trained by its authors on mixed ensembles), on JIT-MPE's own front end. Detected notes\n"
                        "are drawn orange on the piano.");
    seed_ = new QComboBox(central);
    for (int s : {1, 3, 5}) {
        seed_->addItem(QString("seed %1").arg(s), s);
    }
    seed_->setToolTip("Released weights: JIT-MPE trained model S with seeds 1, 3 and 5 (the paper reports their mean)");
    if (!netModel_.isEmpty()) {
        seed_->addItem(QFileInfo(netModel_).fileName(), 0);
        seed_->setCurrentIndex(seed_->count() - 1);
    }
    detect_ = new QComboBox(central);
    detect_->addItem("Onsets");
    detect_->addItem("Presence");
    detect_->setCurrentIndex(1);
    detect_->setToolTip("How notes are found.\n"
                        "Onsets: a note is struck at a peak of an onset head (JIT-MPE's stage-2 onset heads, which the\n"
                        "paper uses only for training), sounds for at least 100 ms and then while the 70 ms presence\n"
                        "head keeps it on. On rendered piano: 93% of the starts found are real, 86% of the notes are\n"
                        "found (the 90 ms onset head, d = 4; 8 rendered MAESTRO pieces).\n"
                        "Presence: a note sounds while a presence head says it is on; its starts are the rising edges\n"
                        "(83% / 74% on the same test: held notes struck again are missed, wobbles add false starts).\n"
                        "Needs a model exported with its onset heads (tools/export_released.py).");
    netHead_ = new QComboBox(central);
    netHead_->setToolTip("Output head: how far its output trails the moment it describes.\n"
                         "Presence head d describes the frame d x 20 ms back; labels refer to frame ends + 10 ms, so\n"
                         "20 d - 10 ms. JIT-MPE's head selection: deadline 0 ms -> -10 ms head, 20 -> 10 ms, 40-60 ->\n"
                         "30 ms, 80-140 -> 70 ms, 160-200 -> 150 ms.\n"
                         "Onset head d (d = 1, 2, 4): a start is known one frame after its peak, so 20 (d + 1) - 10 ms:\n"
                         "30, 50, 90 ms; measured median from note-on to decision 59, 63, 80 ms, onset F1 76, 84, 89.5.\n"
                         "Shorter: earlier, less accurate.");
    calibrated_ = new QCheckBox("Calibrated", central);
    calibrated_->setChecked(presenceDecision_.calibrated);
    calibrated_->setToolTip("JIT-MPE's released decision biases: a note is on when logit + bias >= 0, with one bias per\n"
                            "head and register (MIDI 21-47, 48-71, 72-91, 92-108), tuned by its authors. Off: one\n"
                            "probability threshold for every note (the slider).");
    netThreshold_ = new QSlider(Qt::Horizontal, central);
    netThreshold_->setRange(6, 19); // 0.30 ... 0.95
    netThreshold_->setValue(presenceDecision_.threshold);
    netThreshold_->setMinimumWidth(80);
    netThreshold_->setToolTip("Probability at which a note turns on (when not calibrated). Higher: fewer false notes,\n"
                              "more missed ones.");
    netThreshold_->setToolTip("Presence: probability at which a note turns on (when not calibrated).\n"
                              "Onsets: the onset threshold, the smallest peak that counts as a start (0.50, chosen on\n"
                              "training pieces; also the best on the validation pieces). Higher: fewer false notes,\n"
                              "more missed ones.");
    netThresholdLabel_ = new QLabel("0.50", central);
    netThresholdLabel_->setMinimumWidth(72);
    netOff_ = new QSlider(Qt::Horizontal, central);
    netOff_->setRange(1, 19); // 0.05 ... 0.95
    netOff_->setValue(presenceDecision_.off);
    netOff_->setMinimumWidth(60);
    netOff_->setToolTip("Off threshold (hysteresis, not part of JIT-MPE): a note that is on stays on until its\n"
                        "probability falls below this value (or its on threshold, if lower). Stops a held note\n"
                        "from being re-struck when its probability wobbles around the threshold. 0.95: none.");
    netOffLabel_ = new QLabel("off 0.40", central);
    netOffLabel_->setMinimumWidth(52);
    pianoBox_ = new QCheckBox("Play piano", central);
    pianoBox_->setToolTip("Sounds the network's notes on a sampled piano (Salamander Grand Piano) on the default\n"
                          "output: a note starts when the network turns it on, with velocity 127 x its probability,\n"
                          "and stops when it turns off. Use headphones: if the input hears the piano, the notes\n"
                          "feed back.");
    pianoVolume_ = makeVolumeSlider(central);
    pianoVolume_->setToolTip("Volume of the piano on the output. Record writes the piano at full volume.");
    pianoVolumeLabel_ = new QLabel("100%", central);
    pianoVolumeLabel_->setMinimumWidth(36);

    analysis->addWidget(netBox_);
    analysis->addWidget(seed_);
    analysis->addWidget(detect_);
    analysis->addWidget(new QLabel("Head", central));
    analysis->addWidget(netHead_);
    analysis->addSpacing(12);
    analysis->addWidget(calibrated_);
    analysis->addWidget(netThreshold_);
    analysis->addWidget(netThresholdLabel_);
    analysis->addWidget(netOff_);
    analysis->addWidget(netOffLabel_);
    analysis->addSpacing(12);
    analysis->addWidget(pianoBox_);
    analysis->addWidget(pianoVolume_);
    analysis->addWidget(pianoVolumeLabel_);
    analysis->addStretch(1);

    status_ = new QLabel("Stopped", central);
    status_->setWordWrap(true);
    netStatus_ = new QLabel(central);
    netStatus_->setWordWrap(true);
    netStatus_->hide();
    spectrogram_ = new SpectrogramWidget(central);
    spectrogram_->setChannel(3);
    setWindowChoices(window_, 3);
    spectrogram_->setChannelNames(windowNames());
    setWindowTitle("JIT-MPE spectrogram");
    layout->addLayout(inputs);
    layout->addLayout(controls);
    layout->addLayout(analysis);
    layout->addWidget(status_);
    layout->addWidget(netStatus_);
    chordWidget_ = new ChordWidget(central);
    chordWidget_->setToolTip("The major, minor or seventh chord that fits the detected notes best, as a shape in the first\n"
                             "four frets, or else as a barre chord from the E or A shape. Orange: that exact note is\n"
                             "detected now. Faded: too few notes sound, so this is the last chord found.");
    auto* views = new QHBoxLayout;
    views->addWidget(spectrogram_, 1);
    views->addWidget(chordWidget_);
    layout->addLayout(views, 1);
    setCentralWidget(central);
    resize(1400, 840); // room for the spectrogram at two pixels per band
    rangeChanged(nullptr);
    fillHeads();
    applyDecision();

    timer_ = new QTimer(this);
    timer_->setInterval(30);
    connect(timer_, &QTimer::timeout, this, &MainWindow::refresh);
    connect(playButton_, &QPushButton::clicked, this, &MainWindow::togglePlay);
    connect(recordButton_, &QPushButton::toggled, this, &MainWindow::setRecording);
    connect(fileButton_, &QPushButton::clicked, this, [this] { listen(true); });
    connect(micButton_, &QPushButton::clicked, this, [this] { listen(false); });
    connect(openButton_, &QPushButton::clicked, this, &MainWindow::chooseSong);
    connect(songBox_, &QCheckBox::toggled, this, [this](bool audible) {
        song_.setAudible(audible);
        songVolume_->setEnabled(audible && songBox_->isEnabled());
    });
    connect(drumsBox_, &QCheckBox::toggled, this, &MainWindow::setRemoveDrums);
    connect(separationTimer_, &QTimer::timeout, this, [this] {
        drumsBox_->setText(QString("Remove drums: %1 s").arg(separationClock_.elapsed() / 1000));
    });
    connect(songVolume_, &QSlider::valueChanged, this, [this](int percent) {
        song_.setVolume(volumeGain(percent));
        songVolumeLabel_->setText(QString("%1%").arg(percent));
    });
    connect(pianoVolume_, &QSlider::valueChanged, this, [this](int percent) {
        piano_.setVolume(volumeGain(percent));
        pianoVolumeLabel_->setText(QString("%1%").arg(percent));
    });
    connect(lowSlider_, &QSlider::valueChanged, this, [this] { rangeChanged(lowSlider_); });
    connect(highSlider_, &QSlider::valueChanged, this, [this] { rangeChanged(highSlider_); });
    connect(window_, QOverload<int>::of(&QComboBox::currentIndexChanged), this,
            [this](int index) { spectrogram_->setChannel(window_->itemData(index).toInt()); });
    connect(viewBox_, &QCheckBox::toggled, this, &MainWindow::setSecondView);
    connect(netBox_, &QCheckBox::toggled, this, &MainWindow::setNet);
    connect(seed_, QOverload<int>::of(&QComboBox::currentIndexChanged), this, [this] {
        if (netBox_->isChecked() && !loadModel()) {
            netBox_->setChecked(false);
        }
    });
    connect(netHead_, QOverload<int>::of(&QComboBox::currentIndexChanged), this, [this](int index) {
        if (index < 0) {
            return;
        }
        if (onsetMode()) {
            onsetHead_ = index;
            engine_.setOnsetHead(index);
        } else {
            presenceHead_ = index;
            engine_.setHead(index);
        }
    });
    connect(detect_, QOverload<int>::of(&QComboBox::currentIndexChanged), this, [this] { setDetect(); });
    connect(calibrated_, &QCheckBox::toggled, this, &MainWindow::applyDecision);
    connect(netThreshold_, &QSlider::valueChanged, this, &MainWindow::applyDecision);
    connect(netOff_, &QSlider::valueChanged, this, &MainWindow::applyDecision);
    connect(pianoBox_, &QCheckBox::toggled, this, &MainWindow::setPiano);
    selectInput(false);
    resetChord();
    // Without --song, a GuitarSet recording the chords work well on, if it is there (songs/ is not versioned)
    const QString start = song.isEmpty() ? firstExisting({app + "/../songs/" + kDefaultSong, "songs/" + kDefaultSong})
                                         : song;
    if (!start.isEmpty()) {
        openSong(start);
    }
}

MainWindow::~MainWindow()
{
    stopSeparation();
    pianoOn_ = false;
    engine_.stopRecording();
    piano_.stopRecording();
    engine_.stop();
    piano_.stop();
}

void MainWindow::selectInput(bool file)
{
    fromFile_ = file;
    fileButton_->setChecked(file);
    micButton_->setChecked(!file);
    songBox_->setEnabled(file);
    songVolume_->setEnabled(file && songBox_->isChecked());
}

void MainWindow::listen(bool file)
{
    if (engine_.running() && file == fromFile_) {
        selectInput(file); // already listening to it: undo the click's toggle
        return;
    }
    if (file && !song_.loaded() && !chooseSong()) {
        selectInput(fromFile_);
        return;
    }
    if (engine_.running()) {
        togglePlay();
    }
    selectInput(file);
    netBox_->setChecked(true); // the notes and the chords need it
    togglePlay();
}

bool MainWindow::chooseSong()
{
    const QString path = QFileDialog::getOpenFileName(this, "Open file", songDir_, "WAV files (*.wav *.WAV)");
    return !path.isEmpty() && openSong(path);
}

bool MainWindow::openSong(const QString& path)
{
    if (engine_.running()) {
        togglePlay();
    }
    std::string error;
    if (!song_.load(path.toStdString(), error)) {
        QMessageBox::warning(this, "Open file", QString::fromStdString(error));
        return false;
    }
    const QFileInfo info(path);
    songPath_ = info.absoluteFilePath();
    songDir_ = info.absolutePath();
    drumsBox_->setEnabled(true);
    stopSeparation();
    if (drumsBox_->isChecked()) {
        startSeparation();
    } else {
        drumsBox_->setText("Remove drums");
    }
    fileLabel_->setText(fileLabel_->fontMetrics().elidedText(info.fileName(), Qt::ElideMiddle, 280));
    fileLabel_->setToolTip(info.absoluteFilePath());
    selectInput(true);
    netBox_->setChecked(true); // the notes and the chords need it
    return true;
}

// The cache file for the open song without its drums: named after the file, its size and its modification time
QString MainWindow::stemPath() const
{
    const QFileInfo info(songPath_);
    const QByteArray key = (info.absoluteFilePath() + '|' + QString::number(info.size()) + '|'
                            + QString::number(info.lastModified().toMSecsSinceEpoch()))
                               .toUtf8();
    const QString hash = QCryptographicHash::hash(key, QCryptographicHash::Sha1).toHex().left(12);
    const QString dir =
        QStandardPaths::writableLocation(QStandardPaths::GenericCacheLocation) + "/jit-mpe-live/stems";
    return dir + "/" + info.completeBaseName() + "-" + hash + "-nodrums.wav";
}

void MainWindow::setRemoveDrums(bool enabled)
{
    if (!enabled) {
        stopSeparation();
        song_.clearAnalysis();
        drumsBox_->setText("Remove drums");
        return;
    }
    if (!song_.loaded()) {
        return;
    }
    startSeparation();
}

void MainWindow::startSeparation()
{
    const QString cached = stemPath();
    std::string error;
    if (QFileInfo::exists(cached)) {
        if (song_.loadAnalysis(cached.toStdString(), error)) {
            drumsBox_->setText("Remove drums");
            return;
        }
        QFile::remove(cached); // stale or broken: separate again
    }
    if (separatorScript_.isEmpty()) {
        QMessageBox::warning(this, "Remove drums", "tools/separate_stems.py was not found next to the build directory "
                                                   "or in the working directory.");
        const QSignalBlocker block(drumsBox_);
        drumsBox_->setChecked(false);
        return;
    }
    QDir().mkpath(QFileInfo(cached).absolutePath());
    separatorOutput_ = cached;
    separator_ = new QProcess(this);
    separator_->setProcessChannelMode(QProcess::MergedChannels);
    // Leave room for the engine and the audio: fewer threads, lower priority
    const int threads = std::max(1, QThread::idealThreadCount() - 2);
    connect(separator_, QOverload<int, QProcess::ExitStatus>::of(&QProcess::finished), this,
            [this](int code, QProcess::ExitStatus status) {
                separationFinished(status == QProcess::NormalExit ? code : -1);
            });
    connect(separator_, &QProcess::errorOccurred, this, [this](QProcess::ProcessError e) {
        if (e == QProcess::FailedToStart) {
            separationFinished(-2);
        }
    });
    separator_->start(python_, {separatorScript_, songPath_, "--drop", "drums", "--output", cached, "--threads",
                                QString::number(threads), "--nice", "10"});
    separationClock_.start();
    separationTimer_->start();
    drumsBox_->setText("Remove drums: 0 s");
}

void MainWindow::separationFinished(int exitCode)
{
    if (!separator_) {
        return;
    }
    QProcess* process = separator_;
    separator_ = nullptr;
    separationTimer_->stop();
    const QString output = QString::fromLocal8Bit(process->readAll()).trimmed();
    process->deleteLater();
    std::string error;
    if (exitCode == 0 && song_.loadAnalysis(separatorOutput_.toStdString(), error)) {
        drumsBox_->setText("Remove drums");
        return;
    }
    QString why;
    if (exitCode == -2) {
        why = QString("Could not start %1.").arg(python_);
    } else if (!error.empty()) {
        why = QString::fromStdString(error);
    } else {
        // The last lines say why (e.g. no module named torch)
        why = output.split('\n').mid(std::max(0, static_cast<int>(output.count('\n')) - 3)).join('\n');
    }
    drumsBox_->setText("Remove drums");
    const QSignalBlocker block(drumsBox_);
    drumsBox_->setChecked(false);
    QMessageBox::warning(this, "Remove drums",
                         QString("Removing the drums failed:\n\n%1\n\nIt needs Python with PyTorch and Demucs, e.g. "
                                 "a .venv next to the build directory (README), or --python PATH.")
                             .arg(why));
}

void MainWindow::stopSeparation()
{
    if (!separator_) {
        return;
    }
    QProcess* process = separator_;
    separator_ = nullptr; // finished() now changes nothing
    separationTimer_->stop();
    process->disconnect(this);
    process->kill();
    process->waitForFinished(2000);
    process->deleteLater();
    QFile::remove(separatorOutput_ + ".part");
    drumsBox_->setText("Remove drums");
}

void MainWindow::resetChord()
{
    chords_.reset();
    chordWidget_->setMessage(netBox_->isChecked() ? "No chord yet" : "Turn on Network to see the chords");
    chordWidget_->setChord(nullptr, false, {});
}

void MainWindow::rangeChanged(QSlider* moved)
{
    if (lowSlider_->value() >= highSlider_->value()) {
        if (moved == lowSlider_) {
            highSlider_->setValue(lowSlider_->value() + 1);
        } else {
            lowSlider_->setValue(highSlider_->value() - 1);
        }
    }
    lowLabel_->setText(SpectrogramWidget::noteName(lowSlider_->value()));
    highLabel_->setText(SpectrogramWidget::noteName(highSlider_->value()));
    configureViews();
}

void MainWindow::configureViews()
{
    spectrogram_->configure(lowSlider_->value(), highSlider_->value(), kSecondsShown);
    if (viewWindow_) {
        viewWindow_->spectrogram()->configure(lowSlider_->value(), highSlider_->value(), kSecondsShown);
    }
}

void MainWindow::setSecondView(bool enabled)
{
    if (enabled && !viewWindow_) {
        viewWindow_ = new ViewWindow(2, this);
        connect(viewWindow_, &ViewWindow::closed, this, [this] { viewBox_->setChecked(false); });
        viewWindow_->spectrogram()->configure(lowSlider_->value(), highSlider_->value(), kSecondsShown);
    }
    if (enabled) {
        viewWindow_->show();
        viewWindow_->raise();
    } else if (viewWindow_) {
        viewWindow_->hide();
    }
}

QString MainWindow::modelPath() const
{
    const int seed = seed_->currentData().toInt();
    return seed == 0 ? netModel_ : modelDir_ + QString("/S-s%1.hsnet").arg(seed);
}

bool MainWindow::loadModel()
{
    QString path = modelPath();
    if (!QFileInfo::exists(path)) {
        path = QFileDialog::getOpenFileName(this, "JIT-MPE model (tools/export_released.py)", modelDir_,
                                            "Network models (*.hsnet)");
        if (path.isEmpty()) {
            return false;
        }
        modelDir_ = QFileInfo(path).absolutePath();
    }
    std::string error;
    if (!engine_.setModel(path.toStdString(), error)) {
        QMessageBox::warning(this, "Network", QString::fromStdString(error));
        return false;
    }
    loadedModel_ = path;
    engine_.setHead(presenceHead_);
    engine_.setOnsetHead(onsetHead_);
    calibrated_->setEnabled(engine_.hasCalibration());
    detect_->setEnabled(engine_.hasOnsets());
    setDetect();
    return true;
}

bool MainWindow::onsetMode() const
{
    return detect_->currentIndex() == 0 && engine_.hasOnsets();
}

void MainWindow::fillHeads()
{
    const QSignalBlocker block(netHead_);
    netHead_->clear();
    if (onsetMode()) {
        for (int d : engine_.onsetDelays()) {
            netHead_->addItem(QString("%1 ms").arg(20 * (d + 1) - 10));
        }
        onsetHead_ = std::clamp(onsetHead_, 0, netHead_->count() - 1);
        netHead_->setCurrentIndex(onsetHead_);
        return;
    }
    std::vector<int> delays = engine_.delays();
    if (delays.empty()) {
        delays = {0, 1, 2, 4, 8};
    }
    for (int d : delays) {
        netHead_->addItem(QString("%1 ms").arg(20 * d - 10));
    }
    presenceHead_ = std::clamp(presenceHead_, 0, netHead_->count() - 1);
    netHead_->setCurrentIndex(presenceHead_);
}

void MainWindow::setDetect()
{
    piano_.allNotesOff();
    engine_.setDetect(onsetMode() ? JitEngine::Detect::Onsets : JitEngine::Detect::Presence);
    fillHeads();
    {
        const QSignalBlocker a(calibrated_), b(netThreshold_), c(netOff_);
        const Decision& d = onsetMode() ? onsetDecision_ : presenceDecision_;
        calibrated_->setChecked(d.calibrated);
        netThreshold_->setValue(d.threshold);
        netOff_->setValue(d.off);
    }
    applyDecision();
    spectrogram_->clearStarts();
    if (viewWindow_) {
        viewWindow_->spectrogram()->clearStarts();
    }
}

void MainWindow::setNet(bool enabled)
{
    piano_.allNotesOff();
    if (enabled && !loadModel()) {
        const QSignalBlocker block(netBox_);
        netBox_->setChecked(false);
        enabled = false;
    }
    engine_.setNetEnabled(enabled);
    resetChord();
    netStatus_->setVisible(enabled);
    spectrogram_->setNetNotes({}, false);
    spectrogram_->clearStarts();
    if (viewWindow_) {
        viewWindow_->spectrogram()->setNetNotes({}, false);
        viewWindow_->spectrogram()->clearStarts();
    }
}

void MainWindow::applyDecision()
{
    const bool onsets = onsetMode();
    (onsets ? onsetDecision_ : presenceDecision_) = Decision{calibrated_->isChecked(), netThreshold_->value(), netOff_->value()};
    const bool calibrated = calibrated_->isChecked() && calibrated_->isEnabled();
    netThreshold_->setEnabled(onsets || !calibrated);
    const double threshold = 0.05 * netThreshold_->value();
    netThresholdLabel_->setText(onsets       ? QString("onset %1").arg(threshold, 0, 'f', 2)
                                : calibrated ? QString("calib.")
                                             : QString::number(threshold, 'f', 2));
    engine_.setOnsetThreshold(static_cast<float>(threshold));
    netOffLabel_->setText(QString("off %1").arg(0.05 * netOff_->value(), 0, 'f', 2));
    engine_.setCalibrated(calibrated_->isChecked());
    engine_.setThreshold(static_cast<float>(threshold));
    engine_.setOffThreshold(static_cast<float>(0.05 * netOff_->value()));
}

void MainWindow::setPiano(bool enabled)
{
    if (!enabled) {
        pianoOn_ = false;
        piano_.allNotesOff();
        if (!(engine_.running() && fromFile_)) { // else the output goes on with the song
            piano_.stop();
        }
        return;
    }
    std::string error;
    if (!piano_.loaded()) {
        if (!QFileInfo::exists(pianoBank_)) {
            pianoBank_ = QFileDialog::getOpenFileName(this, "Piano samples (tools/make_piano_bank.py)", QString(),
                                                      "Piano banks (*.bank)");
        }
        if (pianoBank_.isEmpty() || !piano_.load(pianoBank_.toStdString(), error)) {
            if (!error.empty()) {
                QMessageBox::warning(this, "Piano", QString::fromStdString(error));
            }
            const QSignalBlocker block(pianoBox_);
            pianoBox_->setChecked(false);
            return;
        }
    }
    if (!piano_.running() && !piano_.start(error)) {
        QMessageBox::warning(this, "Piano", QString::fromStdString(error));
        const QSignalBlocker block(pianoBox_);
        pianoBox_->setChecked(false);
        return;
    }
    pianoOn_ = true;
}

void MainWindow::setRecording(bool enabled)
{
    if (!enabled) {
        if (engine_.recording()) {
            const double seconds = engine_.recordedSamples() / engine_.input().sampleRate();
            engine_.stopRecording();
            piano_.padRecording(static_cast<int64_t>(seconds * piano_.outputRate()));
            piano_.stopRecording();
            status_->setText(QString("Recorded %1 s to %2/input.wav and rendered.wav")
                                 .arg(seconds, 0, 'f', 1)
                                 .arg(recordDir_));
        }
        recordButton_->setText("Record");
        return;
    }
    std::string error;
    recordDir_ = QDir::currentPath();
    if (!engine_.running()) {
        error = "Press Play first: the recording needs the input running.";
    } else if (engine_.startRecording((recordDir_ + "/input.wav").toStdString(), error)) {
        if (!piano_.startRecording((recordDir_ + "/rendered.wav").toStdString(), error)) {
            engine_.stopRecording();
        }
    }
    if (!error.empty()) {
        QMessageBox::warning(this, "Record", QString::fromStdString(error));
        const QSignalBlocker block(recordButton_);
        recordButton_->setChecked(false);
        return;
    }
    recordButton_->setText("Stop recording");
}

bool MainWindow::startInput(std::string& error)
{
    if (!fromFile_) {
        engine_.setSource(nullptr);
        return engine_.start(error);
    }
    // The output's callback is the song's clock, so the output runs even if nothing is to be heard. At the song's own
    // rate, if the device has it, the engine gets the file's samples unchanged.
    if (!piano_.start(error, -1, song_.fileRate())) {
        return false;
    }
    song_.prepare(static_cast<int>(piano_.outputRate()));
    engine_.setSource(&song_);
    if (!engine_.start(error)) {
        if (!pianoOn_) {
            piano_.stop();
        }
        return false;
    }
    return true;
}

void MainWindow::togglePlay()
{
    if (engine_.running()) {
        if (recordButton_->isChecked()) {
            recordButton_->setChecked(false); // stops the recording (before the input stops)
        }
        engine_.stop();
        timer_->stop();
        playButton_->setText("Play");
        status_->setText("Stopped");
        if (viewWindow_) {
            viewWindow_->setStatus("Stopped");
        }
        spectrogram_->setNetNotes({}, false);
        chordWidget_->setChord(chords_.chord(), false, {});
        piano_.allNotesOff();
        if (!pianoOn_) {
            piano_.stop(); // it was playing the song
        }
        return;
    }
    std::string error;
    if (!startInput(error)) {
        QMessageBox::warning(this, fromFile_ ? "Song" : "Microphone", QString::fromStdString(error));
        return;
    }
    resetChord();
    configureViews();
    playButton_->setText("Stop");
    timer_->start();
    refresh();
}

QString MainWindow::windowText(int channel) const
{
    const ColumnFrontend* f = engine_.frontend();
    if (!f) {
        return QString();
    }
    return QString("%1: %2 samples, centre %3 ms behind")
        .arg(QString::fromStdString(f->name(channel)))
        .arg(f->length(channel))
        .arg(1000.0 * f->centreSeconds(channel), 0, 'f', 1);
}

void MainWindow::refresh()
{
    std::vector<JitColumn> columns;
    engine_.takeColumns(columns);
    spectrogram_->addColumns(columns);
    if (viewWindow_ && viewWindow_->isVisible()) {
        viewWindow_->spectrogram()->addColumns(columns);
        viewWindow_->setStatus(windowText(viewWindow_->spectrogram()->channel()) + " | 100 columns/s");
    }

    const ColumnFrontend* f = engine_.frontend();
    const Resampler& r = f->resampler();
    const QString resampling = r.passthrough()
                                   ? QString("no resampling")
                                   : QString("resampled to 44100 Hz (%1/%2, %3 ms)")
                                         .arg(r.up())
                                         .arg(r.down())
                                         .arg(1000.0 * r.delaySeconds(), 0, 'f', 2);
    status_->setText(QString("%1 | %2 Hz, %3 | %4; 300 bands (MIDI 20 2/3-120 1/3), "
                             "10 ms columns, network every 20 ms | %5 | load %6% | dropped %7")
                         .arg(QString::fromStdString(engine_.input().name()))
                         .arg(engine_.input().sampleRate(), 0, 'f', 0)
                         .arg(resampling)
                         .arg(QString::fromStdString(f->describe()))
                         .arg(windowText(spectrogram_->channel()))
                         .arg(100.0 * engine_.frontendLoad(), 0, 'f', 1)
                         .arg(engine_.input().droppedSamples()));
    if (engine_.recording()) {
        const double seconds = engine_.recordedSamples() / engine_.input().sampleRate();
        piano_.drainRecording();
        piano_.padRecording(static_cast<int64_t>(seconds * piano_.outputRate()));
        status_->setText(status_->text() + QString(" | ● recording %1 s").arg(seconds, 0, 'f', 1));
    }

    if (fromFile_) {
        status_->setText(QString("%1 / %2 s | ")
                             .arg(std::min(song_.positionSeconds(), song_.durationSeconds()), 0, 'f', 1)
                             .arg(song_.durationSeconds(), 0, 'f', 1)
                         + status_->text());
        if (song_.finished()) {
            QTimer::singleShot(0, this, [this] { // after this refresh
                if (engine_.running() && song_.finished()) {
                    togglePlay();
                }
            });
        }
    }

    if (!engine_.netEnabled()) {
        return;
    }
    std::vector<JitNotes> notes;
    engine_.takeNotes(notes);
    if (notes.empty()) {
        return;
    }
    for (const JitNotes& n : notes) {
        chords_.step(n.on);
        if (n.onsetMode && n.starts.any()) {
            // The starts describe the frame startDelay frames back; its label time is its end + 10 ms
            const int64_t time = n.end - static_cast<int64_t>(n.startDelay) * ColumnFrontend::kHop + ColumnFrontend::kHop / 2;
            spectrogram_->addStarts(time, n.starts);
            if (viewWindow_) {
                viewWindow_->spectrogram()->addStarts(time, n.starts);
            }
            startsSeen_ += static_cast<int64_t>(n.starts.count());
        }
    }
    const JitNotes& latest = notes.back();
    chordWidget_->setChord(chords_.chord(), chords_.active(), latest.on);
    spectrogram_->setNetNotes(latest.on, true);
    if (viewWindow_) {
        viewWindow_->spectrogram()->setNetNotes(latest.on, true);
    }
    QString names;
    for (int i = 0; i < 88; ++i) {
        if (latest.on[i]) {
            names += (names.isEmpty() ? "" : " ") + SpectrogramWidget::noteName(21 + i);
        }
    }
    QString decision;
    if (engine_.calibrated() && engine_.hasCalibration()) {
        float low = 0.5f, high = 0.5f;
        engine_.calibratedRange(low, high);
        decision = QString("calibrated (on at probability %1-%2 by register)").arg(low, 0, 'f', 2).arg(high, 0, 'f', 2);
    } else {
        decision = QString("threshold %1").arg(engine_.threshold(), 0, 'f', 2);
    }
    const QString detection =
        latest.onsetMode
            ? QString("onset head %1 ms, threshold %2, %3 starts | held 100 ms, then while the %4 ms presence head: %5")
                  .arg(20 * latest.startDelay - 10)
                  .arg(engine_.onsetThreshold(), 0, 'f', 2)
                  .arg(startsSeen_)
                  .arg(20 * latest.delay - 10)
                  .arg(decision)
            : QString("head %1 ms | %2").arg(20 * latest.delay - 10).arg(decision);
    netStatus_->setText(QString("Network: %1 | %2 | %3, off %4 | model %5 ms per frame, load %6%%7")
                            .arg(names.isEmpty() ? QString(latest.silent ? "- (silence)" : "-") : names)
                            .arg(QFileInfo(loadedModel_).fileName())
                            .arg(detection)
                            .arg(engine_.offThreshold(), 0, 'f', 2)
                            .arg(engine_.modelMilliseconds(), 0, 'f', 2)
                            .arg(100.0 * engine_.netLoad(), 0, 'f', 1)
                            .arg(pianoOn_ ? QString(" | piano: %1 notes, last velocity %2")
                                                .arg(piano_.notesPlayed())
                                                .arg(piano_.lastVelocity())
                                          : QString()));
}
