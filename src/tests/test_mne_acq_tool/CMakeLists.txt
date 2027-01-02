# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>

cmake_minimum_required(VERSION 3.14)
project(test_mne_acq_tool LANGUAGES CXX)

add_executable(${PROJECT_NAME} test_mne_acq_tool.cpp)

target_link_libraries(${PROJECT_NAME} PRIVATE
    mne_acq
    mne_math
    mne_base
    mne_core
    mne_io
    mne_network
    Eigen3::Eigen)

target_compile_definitions(${PROJECT_NAME} PRIVATE
    MNE_ACQ_OPTICAL_ORACLE="${CMAKE_CURRENT_SOURCE_DIR}/optical_recording.py"
    MNE_ACQ_BRAINFLOW_RECEIVE="${CMAKE_CURRENT_SOURCE_DIR}/brainflow_receive.py")
if(NOT BUILD_SHARED_LIBS)
    target_compile_definitions(${PROJECT_NAME} PRIVATE STATICBUILD)
endif()

set_target_properties(${PROJECT_NAME} PROPERTIES WIN32_EXECUTABLE FALSE MACOSX_BUNDLE FALSE)

if(TARGET mne_acq_tool)
    add_dependencies(${PROJECT_NAME} mne_acq_tool)
endif()

if(TARGET mne_brainflow2fiff)
    add_dependencies(${PROJECT_NAME} mne_brainflow2fiff)
    target_compile_definitions(${PROJECT_NAME} PRIVATE
        MNE_ACQ_BRAINFLOW_CONVERTER="$<TARGET_FILE:mne_brainflow2fiff>"
        MNE_ACQ_BRAINFLOW_ORACLE="${CMAKE_CURRENT_SOURCE_DIR}/brainflow_convert.py")
endif()

mne_add_test(${PROJECT_NAME}
    LABELS integration
    TIMEOUT 180)
set_tests_properties(${PROJECT_NAME} PROPERTIES RUN_SERIAL TRUE)
