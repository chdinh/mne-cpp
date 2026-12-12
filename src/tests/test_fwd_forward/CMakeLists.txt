# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2022-2026 MNE-CPP Authors
#   Gabriel Motta <gabrielbenmotta@gmail.com>
#   Juan GPC <jgarciaprieto@mgh.harvard.edu>
#   Christoph Dinh <christoph.dinh@mne-cpp.org>

cmake_minimum_required(VERSION 3.14)
project(test_fwd_forward LANGUAGES CXX)

set(SOURCES
    test_fwd_forward.cpp
)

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

# Register with CTest
enable_testing()
# See test_fwd_bem_field_computation: this one takes over five minutes in a
# coverage build.
mne_add_test(${PROJECT_NAME}
    LABELS integration slow
    TIMEOUT 1800
    REQUIRES_DATA
        mne-cpp-test-data/MEG/sample
        mne-cpp-test-data/Result
        mne-cpp-test-data/subjects/sample)
set_tests_properties(${PROJECT_NAME} PROPERTIES RUN_SERIAL TRUE)
if(NOT BUILD_SHARED_LIBS)
    target_compile_definitions(${PROJECT_NAME} PRIVATE STATICBUILD)
endif()
