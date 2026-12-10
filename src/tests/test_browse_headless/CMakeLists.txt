# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>

# Qt-free: mne_browse in Qt, SDL and headless for a few frames, and --headless --control driven over the control channel
# as an agent would drive it - the MNE sample data opened, its events found, the four conditions averaged and the noise
# covariance computed against MNE-Python (test_browse_core/data/browse_oracle.json), undo, ui.inspect and
# ui.screenshot, app.quit
cmake_minimum_required(VERSION 3.14)
project(test_browse_headless LANGUAGES CXX)

enable_testing()
# The executable without data: its registry, headless, and its window in Qt and in SDL for a few frames
mne_add_test(mne_browse_registry COMMAND $<TARGET_FILE:mne_browse> --registry-json LABELS unit TIMEOUT 120 REQUIRES_TARGETS mne_browse)
mne_add_test(mne_browse_headless COMMAND $<TARGET_FILE:mne_browse> --headless --control --frames 20 LABELS unit TIMEOUT 120
             REQUIRES_TARGETS mne_browse)
mne_add_test(mne_browse_qt COMMAND $<TARGET_FILE:mne_browse> --backend qt --frames 5 ENVIRONMENT QT_QPA_PLATFORM=offscreen
             LABELS unit TIMEOUT 120 REQUIRES_TARGETS mne_browse mne_viz_qt)
mne_add_test(mne_browse_sdl COMMAND $<TARGET_FILE:mne_browse> --backend sdl --frames 5 ENVIRONMENT SDL_VIDEODRIVER=dummy
             LABELS unit TIMEOUT 120 REQUIRES_TARGETS mne_browse mne_viz_sdl)

mne_add_test(${PROJECT_NAME}
    LABELS integration parity
    TIMEOUT 900
    REQUIRES_TARGETS mne_browse
    REQUIRES_DATA
        MNE-sample-data/MEG/sample/sample_audvis_raw.fif)
if(MNE_TEST_SKIPPED)
    return()
endif()

add_executable(${PROJECT_NAME} test_browse_headless.cpp)
target_link_libraries(${PROJECT_NAME} PRIVATE mne_engine mne_base)
target_compile_definitions(${PROJECT_NAME} PRIVATE MNE_BROWSE_EXECUTABLE="$<TARGET_FILE:mne_browse>"
                                                   ORACLE_FILE="${CMAKE_CURRENT_SOURCE_DIR}/../test_browse_core/data/browse_oracle.json")
# The test starts the application headless
add_dependencies(${PROJECT_NAME} mne_browse)

set_target_properties(${PROJECT_NAME} PROPERTIES
  WIN32_EXECUTABLE FALSE
  MACOSX_BUNDLE FALSE
)

if(NOT BUILD_SHARED_LIBS)
    target_compile_definitions(${PROJECT_NAME} PRIVATE STATICBUILD)
endif()
