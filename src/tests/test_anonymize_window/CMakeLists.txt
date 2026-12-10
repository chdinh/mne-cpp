# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>

# Qt-free: the window of MNE Anonymize without a toolkit - welcome screen, files, fields, options and output generated
# from the registry with undo, the Write button, the confirmation before replacing inputs, the chrome and the
# screenshots of ui.screenshot (written to MNE_CPP_FIGURE_DIR when it is set)
cmake_minimum_required(VERSION 3.14)
project(test_anonymize_window LANGUAGES CXX)

enable_testing()
mne_add_test(${PROJECT_NAME}
    LABELS integration
    TIMEOUT 300
    ENVIRONMENT TZ=UTC
    REQUIRES_TARGETS mne_anonymize_ui
    REQUIRES_DATA
        mne-cpp-test-data/MEG/sample/sample_audvis_trunc_raw.fif)
if(MNE_TEST_SKIPPED)
    return()
endif()

add_executable(${PROJECT_NAME} test_anonymize_window.cpp)
target_link_libraries(${PROJECT_NAME} PRIVATE mne_anonymize_ui)
target_compile_definitions(${PROJECT_NAME} PRIVATE ANONYMIZE_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/../test_mne_anonymize/data")

set_target_properties(${PROJECT_NAME} PROPERTIES
  WIN32_EXECUTABLE FALSE
  MACOSX_BUNDLE FALSE
)

if(NOT BUILD_SHARED_LIBS)
    target_compile_definitions(${PROJECT_NAME} PRIVATE STATICBUILD)
endif()
