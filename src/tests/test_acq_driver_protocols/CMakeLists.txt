# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>

cmake_minimum_required(VERSION 3.14)
project(test_acq_driver_protocols LANGUAGES CXX)

# Exercise the Windows drivers' portable protocol code without loading a driver or opening a device.
add_executable(${PROJECT_NAME} test_acq_driver_protocols.cpp)
target_link_libraries(${PROJECT_NAME} PRIVATE mne_acq)
# The driver templates are instantiated here with scripted I/O, not by the Linux acquisition library.
# Link a private copy of the actual Windows loader into the driver test. Only the test can
# supply its own SDK handle. The installed TMSi backend only loads the system driver.
if(WIN32 AND CMAKE_SIZEOF_VOID_P EQUAL 8)
    add_library(tmsi_sdk_stub SHARED tmsi_sdk_stub.cpp)
    add_library(gusbamp_sdk_stub SHARED gusbamp_sdk_stub.cpp)
    add_dependencies(${PROJECT_NAME} tmsi_sdk_stub gusbamp_sdk_stub)
    target_compile_definitions(${PROJECT_NAME} PRIVATE TMSI_SDK_STUB="$<TARGET_FILE:tmsi_sdk_stub>"
        GUSBAMP_SDK_STUB="$<TARGET_FILE:gusbamp_sdk_stub>")
    if(BUILD_SHARED_LIBS)
        target_sources(${PROJECT_NAME} PRIVATE
            ../../libs/mne/acq/devices/tmsi/tmsi_driver_win32.cpp
            ../../libs/mne/acq/devices/gusbamp/gusbamp_driver_win32.cpp
            ../../libs/mne/acq/detail/shared_library.cpp)
    endif()
endif()

if(WITH_CODE_COV)
    target_compile_options(${PROJECT_NAME} PRIVATE --coverage -O1 -g)
    target_link_options(${PROJECT_NAME} PRIVATE --coverage)
endif()
set_target_properties(${PROJECT_NAME} PROPERTIES WIN32_EXECUTABLE FALSE MACOSX_BUNDLE FALSE)

mne_add_test(${PROJECT_NAME}
    LABELS unit
    TIMEOUT 30)
