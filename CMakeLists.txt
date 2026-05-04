cmake_minimum_required(VERSION 3.20)
project(large_deviations_theory LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

add_executable(bench
    benchmark/main.cpp
)
target_include_directories(bench PRIVATE benchmark)

if(MSVC)
    target_compile_options(bench PRIVATE /O2 /arch:AVX2 /W3 /permissive-)
else()
    target_compile_options(bench PRIVATE -O2 -march=native -Wall -Wextra)
endif()

if(WIN32)
    # Static-link libgcc / libstdc++ / winpthread when using GCC/clang on Windows
    # so bench.exe runs without ucrt64/bin on PATH.
    if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" OR CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
        target_link_options(bench PRIVATE -static -static-libgcc -static-libstdc++)
    endif()
elseif(UNIX AND NOT APPLE)
    target_link_libraries(bench PRIVATE pthread rt)
endif()
