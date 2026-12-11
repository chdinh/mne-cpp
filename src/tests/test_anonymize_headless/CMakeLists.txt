# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>

# Qt-free: mne_anonymize_gui in Qt, SDL and headless for a few frames, its registry, and --headless --control driven over
# the control channel as an agent drives it - files opened, fields read, options set and undone, files written with
# the bytes of the core, ui.inspect, ui.screenshot and app.quit
cmake_minimum_required(VERSION 3.14)
project(test_anonymize_headless LANGUAGES CXX)

enable_testing()
# The executable: its registry, headless, and its window in Qt and in SDL for a few frames, empty and with a file
if(DEFINED MNE_TEST_DATA_DIR)
    set(sample ${MNE_TEST_DATA_DIR}/mne-cpp-test-data/MEG/sample/sample_audvis_trunc_raw.fif)
else()
    get_property(sample GLOBAL PROPERTY MNE_TESTING_DEFAULT_DATA_DIR)
    set(sample ${sample}/mne-cpp-test-data/MEG/sample/sample_audvis_trunc_raw.fif)
endif()
mne_add_test(mne_anonymize_gui_registry COMMAND $<TARGET_FILE:mne_anonymize_gui> --registry-json LABELS unit TIMEOUT 120
             REQUIRES_TARGETS mne_anonymize_gui)
mne_add_test(mne_anonymize_gui_headless COMMAND $<TARGET_FILE:mne_anonymize_gui> --headless --control --frames 20 LABELS unit TIMEOUT 120
             REQUIRES_TARGETS mne_anonymize_gui)
mne_add_test(mne_anonymize_gui_qt COMMAND $<TARGET_FILE:mne_anonymize_gui> --backend qt --frames 5 ${sample} ENVIRONMENT QT_QPA_PLATFORM=offscreen
             LABELS unit TIMEOUT 120 REQUIRES_TARGETS mne_anonymize_gui mne_viz_qt REQUIRES_DATA mne-cpp-test-data/MEG/sample/sample_audvis_trunc_raw.fif)
mne_add_test(mne_anonymize_gui_sdl COMMAND $<TARGET_FILE:mne_anonymize_gui> --backend sdl --frames 5 ${sample} ENVIRONMENT SDL_VIDEODRIVER=dummy
             LABELS unit TIMEOUT 120 REQUIRES_TARGETS mne_anonymize_gui mne_viz_sdl REQUIRES_DATA mne-cpp-test-data/MEG/sample/sample_audvis_trunc_raw.fif)

mne_add_test(${PROJECT_NAME}
    LABELS integration
    TIMEOUT 300
    ENVIRONMENT TZ=UTC
    REQUIRES_TARGETS mne_anonymize_gui mne_anonymize_core
    REQUIRES_DATA
        mne-cpp-test-data/MEG/sample/sample_audvis_trunc_raw.fif)
if(MNE_TEST_SKIPPED)
    return()
endif()

add_executable(${PROJECT_NAME} test_anonymize_headless.cpp)
target_link_libraries(${PROJECT_NAME} PRIVATE mne_anonymize_core mne_engine mne_base)
target_compile_definitions(${PROJECT_NAME} PRIVATE MNE_ANONYMIZE_GUI_EXECUTABLE="$<TARGET_FILE:mne_anonymize_gui>"
                                                   ANONYMIZE_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/../test_mne_anonymize/data")
# The test starts the application headless
add_dependencies(${PROJECT_NAME} mne_anonymize_gui)

set_target_properties(${PROJECT_NAME} PROPERTIES
  WIN32_EXECUTABLE FALSE
  MACOSX_BUNDLE FALSE
)

if(NOT BUILD_SHARED_LIBS)
    target_compile_definitions(${PROJECT_NAME} PRIVATE STATICBUILD)
endif()
