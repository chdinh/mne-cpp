# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>

cmake_minimum_required(VERSION 3.14)
project(test_mne_acq_soak LANGUAGES CXX)

add_executable(${PROJECT_NAME} test_mne_acq_soak.cpp)

target_link_libraries(${PROJECT_NAME} PRIVATE
    mne_base)

set_target_properties(${PROJECT_NAME} PROPERTIES WIN32_EXECUTABLE FALSE MACOSX_BUNDLE FALSE)

if(TARGET mne_acq_bench)
    add_dependencies(${PROJECT_NAME} mne_acq_bench)
endif()

# Exercise the BrainFlow data path without a vendor installation. The existing synthetic
# board double has a deliberately historical UTC clock.
if(TARGET brainflow_stub)
    add_dependencies(${PROJECT_NAME} brainflow_stub)
    target_compile_definitions(${PROJECT_NAME} PRIVATE BRAINFLOW_STUB="$<TARGET_FILE:brainflow_stub>")
endif()

# About 30 s of paced runs (a loaded runner may take several times as long); serial, so the lsl:// run's discovery and the pacing share the machine with no other test
mne_add_test(${PROJECT_NAME}
    LABELS integration
    TIMEOUT 900)
set_tests_properties(${PROJECT_NAME} PROPERTIES RUN_SERIAL TRUE)
