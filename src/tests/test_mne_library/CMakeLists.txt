# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>

cmake_minimum_required(VERSION 3.14)
project(test_mne_library LANGUAGES CXX)

add_executable(test_mne_library test_mne_library.cpp)

# Register with CTest
enable_testing()
mne_add_test(${PROJECT_NAME}
    LABELS integration
    TIMEOUT 300
    REQUIRES_DATA
        mne-cpp-test-data/MEG/sample
        mne-cpp-test-data/Result
        mne-cpp-test-data/subjects/sample)
if(NOT BUILD_SHARED_LIBS)
    target_compile_definitions(test_mne_library PRIVATE STATICBUILD)
endif()

target_link_libraries(test_mne_library PRIVATE
    mne_math
    mne_base
    mne_channels
    mne_core
    mne_fs
    mne_fwd
    mne_inv
    mne_io
    mne_mri
    Eigen3::Eigen
)
