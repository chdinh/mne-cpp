# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>

cmake_minimum_required(VERSION 3.14)
project(test_fwd_bem_data LANGUAGES CXX)

add_executable(test_fwd_bem_data test_fwd_bem_data.cpp)

# Register with CTest
enable_testing()
mne_add_test(${PROJECT_NAME}
    LABELS integration
    TIMEOUT 60
    REQUIRES_DATA
        mne-cpp-test-data/MEG/sample
        mne-cpp-test-data/Result
        mne-cpp-test-data/subjects/sample)
if(NOT BUILD_SHARED_LIBS)
    target_compile_definitions(test_fwd_bem_data PRIVATE STATICBUILD)
endif()

target_link_libraries(test_fwd_bem_data PRIVATE
    mne_base
    mne_core
    mne_fs
    mne_fwd
    mne_io
    mne_mri
    Eigen3::Eigen
)
