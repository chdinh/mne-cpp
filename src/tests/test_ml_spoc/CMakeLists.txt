# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>

cmake_minimum_required(VERSION 3.14)
project(test_ml_spoc LANGUAGES CXX)

set(SOURCES test_ml_spoc.cpp)

add_executable(${PROJECT_NAME} ${SOURCES})

target_link_libraries(${PROJECT_NAME} PRIVATE
    Eigen3::Eigen
    mne_base
    mne_ml
    mne_pybridge)

mne_add_test(${PROJECT_NAME}
    LABELS unit
    TIMEOUT 60)
