cmake_minimum_required(VERSION 3.16)
project(jit_mpe_live LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

option(JIT_NATIVE "Optimise for the build machine (-march=native)" ON)

find_package(Threads REQUIRED)
find_package(PkgConfig REQUIRED)
pkg_check_modules(FFTW3 REQUIRED IMPORTED_TARGET fftw3)

# jit_core: JIT-MPE's front end and model S in plain C++ (no Qt or audio dependencies), the streaming resampler and
# the onset peak picking
add_library(jit_core STATIC core/Resampler.cpp core/JitFrontend.cpp core/JitModel.cpp)
target_include_directories(jit_core PUBLIC core)
target_link_libraries(jit_core PUBLIC PkgConfig::FFTW3 Threads::Threads)
target_compile_options(jit_core PRIVATE -O3 $<$<BOOL:${JIT_NATIVE}>:-march=native>)

add_executable(jit_test tests/jit_test.cpp)
target_link_libraries(jit_test PRIVATE jit_core)

