# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>

cmake_minimum_required(VERSION 3.14)
project(test_browse_ubm_search LANGUAGES CXX)

mne_add_test(${PROJECT_NAME} LABELS integration TIMEOUT 60 REQUIRES_TARGETS mne_browse_ui
    ENVIRONMENT "TMPDIR=${CMAKE_CURRENT_BINARY_DIR}")
if(MNE_TEST_SKIPPED)
    return()
endif()

add_executable(${PROJECT_NAME} test_browse_ubm_search.cpp)
target_link_libraries(${PROJECT_NAME} PRIVATE mne_browse_ui)
