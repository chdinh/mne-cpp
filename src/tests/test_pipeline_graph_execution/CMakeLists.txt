# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>

cmake_minimum_required(VERSION 3.14)
project(test_pipeline_graph_execution LANGUAGES CXX)

enable_testing()

set(SOURCES
    test_pipeline_graph_execution.cpp
)

add_executable(${PROJECT_NAME} ${SOURCES})

target_link_libraries(${PROJECT_NAME}
    PRIVATE
    mne_base
    mne_connectivity
    mne_core
    mne_dsp
    mne_engine
    mne_fs
    mne_fwd
    mne_inv
    mne_io
    mne_ml
    mne_mna
    mne_mri
    mne_pybridge
)

set_target_properties(${PROJECT_NAME} PROPERTIES
  WIN32_EXECUTABLE FALSE
  MACOSX_BUNDLE FALSE
)

mne_add_test(${PROJECT_NAME}
    LABELS unit
    TIMEOUT 60)
