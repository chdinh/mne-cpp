# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>

cmake_minimum_required(VERSION 3.14)
project(test_mna_inverse_pipeline LANGUAGES CXX)

set(SOURCES test_mna_inverse_pipeline.cpp)

add_executable(${PROJECT_NAME} ${SOURCES})

set(MNE_LIBS_REQUIRED
  mne_engine
  mne_mna
  mne_inv
  mne_fwd
  mne_io
  mne_fs
  mne_base
  mne_math
)

target_link_libraries(${PROJECT_NAME} PRIVATE
    ${MNE_LIBS_REQUIRED}
    Eigen3::Eigen
)

# The offline dSPM pipeline as an MNA project (a batch graph, not an MNE Scan setup)
target_compile_definitions(${PROJECT_NAME} PRIVATE
    MNA_INVERSE_DSPM_FILE="${CMAKE_CURRENT_SOURCE_DIR}/mna_inverse_dspm.mna")

set_target_properties(${PROJECT_NAME} PROPERTIES
    WIN32_EXECUTABLE FALSE
    MACOSX_BUNDLE FALSE
)

enable_testing()
mne_add_test(${PROJECT_NAME}
    LABELS integration
    TIMEOUT 300
    REQUIRES_DATA
        mne-cpp-test-data/MEG/sample)
if(NOT BUILD_SHARED_LIBS)
    target_compile_definitions(${PROJECT_NAME} PRIVATE STATICBUILD)
endif()
