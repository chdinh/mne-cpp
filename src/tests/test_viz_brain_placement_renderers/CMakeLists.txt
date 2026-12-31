# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>

cmake_minimum_required(VERSION 3.14)
project(test_viz_brain_placement_renderers LANGUAGES CXX)

# The placement oracle of test_viz_brain_placement on every GPUFrame renderer of this build: the software renderer,
# SDL GPU (mne_viz_sdl: Metal, Direct3D 12, Vulkan where a device exists) and QRhi offscreen (mne_viz_qt: Metal on
# macOS). The renderers are those of test_viz_backend_conformance; a backend that is not built contributes its empty
# source, so the test runs in the Qt-free build as well
set(_conformance_dir "${CMAKE_CURRENT_SOURCE_DIR}/../test_viz_backend_conformance")
set(SOURCES test_viz_brain_placement_renderers.cpp)
set(LIBS mne_viz mne_fs mne_base)

if(TARGET mne_viz_sdl)
    list(APPEND SOURCES "${_conformance_dir}/conformance_sdl.cpp")
    list(APPEND LIBS mne_viz_sdl)
else()
    list(APPEND SOURCES "${_conformance_dir}/conformance_sdl_none.cpp")
endif()

if(TARGET mne_viz_qt)
    set(QT_NO_PRIVATE_MODULE_WARNING ON)
    find_package(QT NAMES Qt6 REQUIRED COMPONENTS Core Gui)
    find_package(Qt${QT_VERSION_MAJOR} REQUIRED COMPONENTS Core Gui GuiPrivate)
    list(APPEND SOURCES "${_conformance_dir}/conformance_qt.cpp")
    list(APPEND LIBS mne_viz_qt Qt${QT_VERSION_MAJOR}::Core Qt${QT_VERSION_MAJOR}::Gui Qt${QT_VERSION_MAJOR}::GuiPrivate)
else()
    list(APPEND SOURCES "${_conformance_dir}/conformance_qt_none.cpp")
endif()

add_executable(${PROJECT_NAME} ${SOURCES})
target_include_directories(${PROJECT_NAME} PRIVATE "${_conformance_dir}")
target_link_libraries(${PROJECT_NAME} PRIVATE ${LIBS})

if(DEFINED MNE_TEST_DATA_DIR)
  set(_placement_data_root "${MNE_TEST_DATA_DIR}")
else()
  set(_placement_data_root "${CMAKE_SOURCE_DIR}/resources/data")
endif()
target_compile_definitions(${PROJECT_NAME} PRIVATE DATA_ROOT="${_placement_data_root}")

set_target_properties(${PROJECT_NAME} PROPERTIES
  WIN32_EXECUTABLE FALSE
  MACOSX_BUNDLE FALSE
)

enable_testing()
# Without a GPU renderer (no device, or neither backend built) the software renderer is still checked, and the test
# then reports itself skipped instead of passing
mne_add_test(${PROJECT_NAME}
    ENVIRONMENT QT_QPA_PLATFORM=offscreen
    LABELS integration
    TIMEOUT 300
    REQUIRES_DATA
        mne-cpp-test-data/subjects/sample/surf/lh.white
        mne-cpp-test-data/subjects/sample/surf/rh.white
        mne-cpp-test-data/subjects/sample/label/lh.aparc.annot
        mne-cpp-test-data/subjects/sample/label/rh.aparc.annot)
set_property(TEST ${PROJECT_NAME} PROPERTY SKIP_REGULAR_EXPRESSION "MNE_TEST_SKIPPED:")

# Keep white independently runnable with the small test data. Full sample surfaces use their own annotations.
mne_add_test(${PROJECT_NAME}_pial
    COMMAND $<TARGET_FILE:${PROJECT_NAME}> pial
    ENVIRONMENT QT_QPA_PLATFORM=offscreen
    LABELS integration
    TIMEOUT 300
    REQUIRES_DATA
        MNE-sample-data/subjects/sample/surf/lh.pial
        MNE-sample-data/subjects/sample/surf/rh.pial
        MNE-sample-data/subjects/sample/label/lh.aparc.annot
        MNE-sample-data/subjects/sample/label/rh.aparc.annot)
set_property(TEST ${PROJECT_NAME}_pial PROPERTY SKIP_REGULAR_EXPRESSION "MNE_TEST_SKIPPED:")

mne_add_test(${PROJECT_NAME}_inflated
    COMMAND $<TARGET_FILE:${PROJECT_NAME}> inflated
    ENVIRONMENT QT_QPA_PLATFORM=offscreen
    LABELS integration
    TIMEOUT 300
    REQUIRES_DATA
        MNE-sample-data/subjects/sample/surf/lh.inflated
        MNE-sample-data/subjects/sample/surf/rh.inflated
        MNE-sample-data/subjects/sample/label/lh.aparc.annot
        MNE-sample-data/subjects/sample/label/rh.aparc.annot)
set_property(TEST ${PROJECT_NAME}_inflated PROPERTY SKIP_REGULAR_EXPRESSION "MNE_TEST_SKIPPED:")

if(NOT BUILD_SHARED_LIBS)
    target_compile_definitions(${PROJECT_NAME} PRIVATE STATICBUILD)
endif()
