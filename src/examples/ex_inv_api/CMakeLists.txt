# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>

cmake_minimum_required(VERSION 3.14)
project(ex_inv_api LANGUAGES CXX)

add_executable(${PROJECT_NAME} main.cpp)

target_link_libraries(${PROJECT_NAME} PRIVATE
  mne_inv
  mne_fwd
  mne_fs
  mne_io
  mne_viz
  Eigen3::Eigen
)

if(TARGET mne_engine)
    target_sources(${PROJECT_NAME} PRIVATE replay.cpp)
    target_link_libraries(${PROJECT_NAME} PRIVATE mne_engine)
    target_compile_definitions(${PROJECT_NAME} PRIVATE MNE_INV_EXAMPLE_REPLAY)
endif()

if(NOT BUILD_SHARED_LIBS)
    target_compile_definitions(${PROJECT_NAME} PRIVATE STATICBUILD)
endif()

if(BUILD_TESTS)
    if(TARGET mne_engine)
        mne_add_test(ex_inv_api_replay LABELS example integration TIMEOUT 120
            COMMAND $<TARGET_FILE:ex_inv_api> --replay
            REQUIRES_DATA mne-cpp-test-data/MEG/sample/sample_audvis_trunc_raw.fif
                          mne-cpp-test-data/Result/ref-sample_audvis-meg-eeg-oct-6-fwd.fif
                          mne-cpp-test-data/MEG/sample/sample_audvis-cov.fif
                          mne-cpp-test-data/subjects/sample/label/lh.V1.label
                          mne-cpp-test-data/subjects/sample/surf/lh.white)
    endif()
    mne_add_test(${PROJECT_NAME} LABELS example integration TIMEOUT 300
        REQUIRES_DATA mne-cpp-test-data/Result/ref-sample_audvis-meg-eeg-oct-6-fwd.fif)
endif()
