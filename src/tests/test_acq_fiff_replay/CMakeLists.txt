# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>

cmake_minimum_required(VERSION 3.14)
project(test_acq_fiff_replay LANGUAGES CXX)

add_executable(${PROJECT_NAME} test_acq_fiff_replay.cpp)

target_link_libraries(${PROJECT_NAME} PRIVATE mne_acq_fiff mne_math mne_base Eigen3::Eigen)

if(NOT BUILD_SHARED_LIBS)
    target_compile_definitions(${PROJECT_NAME} PRIVATE STATICBUILD)
endif()

set_target_properties(${PROJECT_NAME} PROPERTIES WIN32_EXECUTABLE FALSE MACOSX_BUNDLE FALSE)

mne_add_test(${PROJECT_NAME}
    LABELS unit
    TIMEOUT 300)
