# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>

cmake_minimum_required(VERSION 3.14)
project(test_mne_projections LANGUAGES CXX)

find_package(Eigen3 REQUIRED)

add_executable(${PROJECT_NAME} test_mne_projections.cpp)

target_link_libraries(${PROJECT_NAME} PRIVATE
    Eigen3::Eigen
    mne_math
    mne_base
    mne_core
    mne_fs
    mne_fwd
    mne_inv
    mne_io
    mne_mri
)

mne_add_test(${PROJECT_NAME}
    LABELS integration
    TIMEOUT 60
    REQUIRES_DATA
        mne-cpp-test-data/MEG/sample)
