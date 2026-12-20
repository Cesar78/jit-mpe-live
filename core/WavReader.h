#pragma once

#include <string>
#include <vector>

// Reads a WAV file (PCM 16, 24 or 32 bits, or 32-bit float; any channel count, averaged to mono).
// False with a message if the file is missing, damaged or in another format.
bool readWav(const std::string& path, std::vector<float>& samples, int& sampleRate, std::string& error);
