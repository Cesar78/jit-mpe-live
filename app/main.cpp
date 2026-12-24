#include "AudioInput.h"
#include "MainWindow.h"

#include <QApplication>

#include <cstdio>
#include <cstdlib>
#include <cstring>

int main(int argc, char* argv[])
{
    // RtAudio's PulseAudio back end gives no buffer sizes for playback, so PulseAudio picks its default of about
    // 130-140 ms and the piano sounds that much late. Ask for a 15 ms stream latency instead (measured: 10.5 ms
    // playback buffer). An explicit PULSE_LATENCY_MSEC in the environment wins.
    setenv("PULSE_LATENCY_MSEC", "15", 0);
    int device = -1;
    QString netModel;
    QString pianoBank;
    QString song;
    QString python;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--list-devices") == 0) {
            AudioInput::listDevices();
            return 0;
        }
        if (std::strcmp(argv[i], "--device") == 0 && i + 1 < argc) {
            device = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--net-model") == 0 && i + 1 < argc) {
            netModel = QString::fromLocal8Bit(argv[++i]);
        } else if (std::strcmp(argv[i], "--piano-bank") == 0 && i + 1 < argc) {
            pianoBank = QString::fromLocal8Bit(argv[++i]);
        } else if (std::strcmp(argv[i], "--song") == 0 && i + 1 < argc) {
            song = QString::fromLocal8Bit(argv[++i]);
        } else if (std::strcmp(argv[i], "--python") == 0 && i + 1 < argc) {
            python = QString::fromLocal8Bit(argv[++i]);
        } else if (std::strcmp(argv[i], "--help") == 0) {
            std::printf("Usage: %s [--song SONG.wav] [--list-devices] [--device N] [--net-model MODEL.hsnet]\n"
                        "       [--piano-bank piano.bank] [--python PYTHON (for Remove drums)]\n",
                        argv[0]);
            return 0;
        }
    }

    QApplication app(argc, argv);
    MainWindow window(device, netModel, pianoBank, song, python);
    window.show();
    return app.exec();
}
