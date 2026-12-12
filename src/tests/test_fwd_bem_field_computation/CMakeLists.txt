# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>

cmake_minimum_required(VERSION 3.14)
project(test_fwd_bem_field_computation LANGUAGES CXX)

set(SOURCES test_fwd_bem_field_computation.cpp)

add_executable(${PROJECT_NAME} ${SOURCES})

set(MNE_LIBS_REQUIRED
    mne_base
    mne_core
    mne_fs
    mne_fwd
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

enable_testing()
# The BEM pipeline takes about 45 s in Release here but over seven minutes in a
# debug or coverage build, and it has already aborted at 300 s on a loaded
# runner. A test killed by a timeout also reports zero coverage for everything
# it exercises, which is how forward_solver.cpp came to look untested.
mne_add_test(${PROJECT_NAME}
    LABELS integration slow
    TIMEOUT 1800
    REQUIRES_DATA
        mne-cpp-test-data/MEG/sample
        mne-cpp-test-data/subjects/sample)
if(NOT BUILD_SHARED_LIBS)
    target_compile_definitions(${PROJECT_NAME} PRIVATE STATICBUILD)
endif()
