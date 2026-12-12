# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>

cmake_minimum_required(VERSION 3.14)
project(test_mne_acq_bench LANGUAGES CXX)

add_executable(${PROJECT_NAME} test_mne_acq_bench.cpp)

target_link_libraries(${PROJECT_NAME} PRIVATE
    mne_base)

set_target_properties(${PROJECT_NAME} PROPERTIES WIN32_EXECUTABLE FALSE MACOSX_BUNDLE FALSE)

if(TARGET mne_acq_bench)
    add_dependencies(${PROJECT_NAME} mne_acq_bench)
endif()

mne_add_test(${PROJECT_NAME}
    LABELS integration
    TIMEOUT 120)
