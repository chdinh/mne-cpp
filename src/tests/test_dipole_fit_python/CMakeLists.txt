# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>

cmake_minimum_required(VERSION 3.14)
project(test_dipole_fit_python LANGUAGES CXX)

set(SOURCES
    test_dipole_fit_python.cpp
)

add_executable(${PROJECT_NAME} ${SOURCES})

set(MNE_LIBS_REQUIRED
  mne_math
  mne_base
  mne_core
  mne_fs
  mne_fwd
  mne_inv
  mne_io
  mne_mri
)

target_link_libraries(${PROJECT_NAME} PRIVATE
  ${MNE_LIBS_REQUIRED}
  Eigen3::Eigen
)

set_target_properties(${PROJECT_NAME} PROPERTIES
  WIN32_EXECUTABLE FALSE
  MACOSX_BUNDLE FALSE
)

# Register with CTest
enable_testing()
mne_add_test(${PROJECT_NAME}
    LABELS integration parity
    TIMEOUT 120
    REQUIRES_DATA
        mne-cpp-test-data/MEG/sample)
target_compile_definitions(${PROJECT_NAME} PRIVATE MNE_VOL_SRC_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/../test_fwd_source_space_ops_python/data")
target_compile_definitions(${PROJECT_NAME} PRIVATE MNE_CTF_COMP_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/../test_fwd_ctf_comp_python/data")
if(NOT BUILD_SHARED_LIBS)
    target_compile_definitions(${PROJECT_NAME} PRIVATE STATICBUILD)
endif()
