# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>

cmake_minimum_required(VERSION 3.14)
project(test_network LANGUAGES CXX)

add_executable(${PROJECT_NAME} test_network.cpp)

target_link_libraries(${PROJECT_NAME} PRIVATE
    mne_acq
    mne_base
    mne_network)

set_target_properties(${PROJECT_NAME} PROPERTIES WIN32_EXECUTABLE FALSE MACOSX_BUNDLE FALSE)

mne_add_test(${PROJECT_NAME}
    LABELS unit
    TIMEOUT 60)
