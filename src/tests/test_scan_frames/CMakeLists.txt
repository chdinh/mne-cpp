# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>

cmake_minimum_required(VERSION 3.14)
project(test_scan_frames LANGUAGES CXX)

enable_testing()
mne_add_test(${PROJECT_NAME}
    LABELS unit
    TIMEOUT 30
    REQUIRES_TARGETS mne_scan_core)
if(MNE_TEST_SKIPPED)
    return()
endif()

add_executable(${PROJECT_NAME} test_scan_frames.cpp)
target_link_libraries(${PROJECT_NAME} PRIVATE mne_scan_core)

add_executable(test_scan_frames_things_eeg test_scan_frames_things_eeg.cpp)
target_link_libraries(test_scan_frames_things_eeg PRIVATE mne_scan_core)
target_compile_definitions(test_scan_frames_things_eeg PRIVATE THINGS_EEG_EVENTS="${CMAKE_CURRENT_SOURCE_DIR}/data/things_eeg.tsv")
mne_add_test(test_scan_frames_things_eeg LABELS integration TIMEOUT 60)

add_executable(test_scan_p300 test_scan_p300.cpp)
target_link_libraries(test_scan_p300 PRIVATE mne_scan_core)
mne_add_test(test_scan_p300 LABELS unit TIMEOUT 30)

add_executable(test_scan_imagery test_scan_imagery.cpp)
target_link_libraries(test_scan_imagery PRIVATE mne_scan_core)
mne_add_test(test_scan_imagery LABELS unit parity TIMEOUT 30)

set_target_properties(${PROJECT_NAME} test_scan_imagery test_scan_p300 test_scan_frames_things_eeg PROPERTIES WIN32_EXECUTABLE FALSE MACOSX_BUNDLE FALSE)

if(TARGET mne_scan_ui)
    add_executable(test_scan_preview test_scan_preview.cpp)
    target_link_libraries(test_scan_preview PRIVATE mne_scan_ui)
    mne_add_test(test_scan_preview LABELS unit TIMEOUT 30)
    set_target_properties(test_scan_preview PROPERTIES WIN32_EXECUTABLE FALSE MACOSX_BUNDLE FALSE)
endif()
