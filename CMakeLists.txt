cmake_minimum_required(VERSION 3.16)
project(jit_mpe_live LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

option(JIT_NATIVE "Optimise for the build machine (-march=native)" ON)
option(JIT_GUI "Build the Qt microphone GUI" ON)

find_package(Threads REQUIRED)
find_package(PkgConfig REQUIRED)
pkg_check_modules(FFTW3 REQUIRED IMPORTED_TARGET fftw3)

# jit_core: JIT-MPE's front end and model S in plain C++ (no Qt or audio dependencies), the streaming resampler,
# the onset peak picking, the chord detector, and songs from WAV files
add_library(jit_core STATIC core/Resampler.cpp core/JitFrontend.cpp core/JitModel.cpp
    core/GuitarChords.cpp core/SampleRing.cpp core/SongPlayer.cpp core/WavReader.cpp core/WavWriter.cpp)
target_include_directories(jit_core PUBLIC core)
target_link_libraries(jit_core PUBLIC PkgConfig::FFTW3 Threads::Threads)
target_compile_options(jit_core PRIVATE -O3 $<$<BOOL:${JIT_NATIVE}>:-march=native>)

add_executable(jit_test tests/jit_test.cpp)
target_link_libraries(jit_test PRIVATE jit_core)

enable_testing()
add_executable(chord_test tests/chord_test.cpp)
target_link_libraries(chord_test PRIVATE jit_core)
add_test(NAME chord_test COMMAND chord_test)

if(JIT_GUI)
    set(CMAKE_AUTOMOC ON)
    find_package(Qt5 COMPONENTS Widgets REQUIRED)
    pkg_check_modules(RTAUDIO REQUIRED IMPORTED_TARGET rtaudio)

    add_executable(jit_spectrogram
        app/main.cpp
        app/MainWindow.cpp
        app/SpectrogramWidget.cpp
        app/ViewWindow.cpp
        app/ChordWidget.cpp
        app/JitEngine.cpp
        core/AudioInput.cpp
        core/PianoSynth.cpp)
    target_link_libraries(jit_spectrogram PRIVATE jit_core Qt5::Widgets PkgConfig::RTAUDIO Threads::Threads)

    add_executable(chord_timeline tools/chord_timeline.cpp app/JitEngine.cpp core/AudioInput.cpp)
    target_include_directories(chord_timeline PRIVATE app)
    target_link_libraries(chord_timeline PRIVATE jit_core PkgConfig::RTAUDIO Threads::Threads)
endif()
