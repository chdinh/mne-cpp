# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>

cmake_minimum_required(VERSION 3.14)
project(test_nifti_reader LANGUAGES CXX)

# The zlib mne_base uses (re-used for synthesising a .nii.gz fixture inside the test).
if(TARGET mnecpp_zlib)
    set(ZLIB_TARGET mnecpp_zlib)
else()
    find_package(ZLIB REQUIRED)
    set(ZLIB_TARGET ZLIB::ZLIB)
endif()

set(SOURCES test_nifti_reader.cpp)

add_executable(${PROJECT_NAME} ${SOURCES})

target_link_libraries(${PROJECT_NAME} PRIVATE
    mne_base
    mne_core
    mne_io
    mne_mri
    Eigen3::Eigen
    ${ZLIB_TARGET}
)

target_include_directories(${PROJECT_NAME} PRIVATE ${CMAKE_SOURCE_DIR}/src)

set_target_properties(${PROJECT_NAME} PROPERTIES
    MACOSX_BUNDLE_GUI_IDENTIFIER mne-cpp.org
    MACOSX_BUNDLE OFF
    WIN32_EXECUTABLE FALSE
)

mne_add_test(${PROJECT_NAME}
    LABELS unit
    TIMEOUT 60
    ENVIRONMENT "DYLD_LIBRARY_PATH=${BINARY_OUTPUT_DIRECTORY}/lib")

