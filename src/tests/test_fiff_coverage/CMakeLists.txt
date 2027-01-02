# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>

cmake_minimum_required(VERSION 3.21)
project(test_fiff_coverage LANGUAGES CXX)

set(SOURCES test_fiff_coverage.cpp)

add_executable(${PROJECT_NAME} ${SOURCES})

target_link_libraries(${PROJECT_NAME} PRIVATE
    mne_math
    mne_base
    mne_core
    mne_io
    Eigen3::Eigen
)

if(WITH_CODE_COV)
    target_compile_options(${PROJECT_NAME} PRIVATE --coverage -O1 -g)
    target_link_options(${PROJECT_NAME} PRIVATE --coverage)
endif()

# Register with CTest
enable_testing()
mne_add_test(${PROJECT_NAME}
    LABELS integration
    TIMEOUT 60
    REQUIRES_DATA
        mne-cpp-test-data/MEG/sample
        mne-cpp-test-data/Result)
