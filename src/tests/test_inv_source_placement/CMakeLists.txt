# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>

cmake_minimum_required(VERSION 3.14)
project(test_inv_source_placement LANGUAGES CXX)

if(WITH_CODE_COV)
  add_compile_options("--coverage" "-O1" "-g")
  add_link_options("--coverage")
endif()

set(SOURCES test_inv_source_placement.cpp)

add_executable(${PROJECT_NAME} ${SOURCES})

target_link_libraries(${PROJECT_NAME} PRIVATE
    mne_base
    mne_core
    mne_fs
    mne_fwd
    mne_inv
    mne_io
    mne_mri
    Eigen3::Eigen
)

target_compile_definitions(${PROJECT_NAME} PRIVATE DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/data")

set_target_properties(${PROJECT_NAME} PROPERTIES
  WIN32_EXECUTABLE FALSE
  MACOSX_BUNDLE FALSE
)

enable_testing()
mne_add_test(${PROJECT_NAME}
    LABELS integration parity
    TIMEOUT 300
    REQUIRES_DATA
        mne-cpp-test-data/MEG/sample/sample_audvis-ave.fif
        mne-cpp-test-data/MEG/sample/sample_audvis-cov.fif
        mne-cpp-test-data/Result/ref-sample_audvis-meg-eeg-oct-6-fwd.fif
        mne-cpp-test-data/subjects/sample/label/lh.aparc.annot
        mne-cpp-test-data/subjects/sample/label/rh.aparc.annot)
if(NOT BUILD_SHARED_LIBS)
    target_compile_definitions(${PROJECT_NAME} PRIVATE STATICBUILD)
endif()
