# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>

# The Qt-free core of MNE Anonymize (D51): FiffAnonymizer, the options, the fields before and after, the session with
# its file access and the anonymize.* commands, shared by the window (mne_anonymize_gui), the command-line tool
# mne_anonymize and agents. No toolkit and no window: it also builds for WebAssembly.
cmake_minimum_required(VERSION 3.14)
project(mne_anonymize_core LANGUAGES CXX)

set(SOURCES
    anonymize_commands.cpp
    anonymize_fields.cpp
    anonymize_file_access.cpp
    anonymize_options.cpp
    anonymize_session.cpp
    fiffanonymizer.cpp
)

set(HEADERS
    anonymize_commands.h
    anonymize_fields.h
    anonymize_file_access.h
    anonymize_options.h
    anonymize_session.h
    fiffanonymizer.h
)

add_library(${PROJECT_NAME} STATIC ${SOURCES} ${HEADERS})
target_include_directories(${PROJECT_NAME} PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(${PROJECT_NAME} PUBLIC
    mne_engine
    mne_io
    mne_base
    Eigen3::Eigen)
set_target_properties(${PROJECT_NAME} PROPERTIES POSITION_INDEPENDENT_CODE ON)

if(NOT BUILD_SHARED_LIBS)
    target_compile_definitions(${PROJECT_NAME} PUBLIC STATICBUILD)
endif()
