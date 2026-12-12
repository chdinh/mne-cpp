# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>

cmake_minimum_required(VERSION 3.14)
project(test_acq_sample_convert LANGUAGES CXX)

add_executable(${PROJECT_NAME} test_acq_sample_convert.cpp)

target_link_libraries(${PROJECT_NAME} PRIVATE mne_acq)

# The scalar reference must use the same arithmetic as the converters.
if(MSVC)
    target_compile_options(${PROJECT_NAME} PRIVATE /fp:precise /fp:contract-)
else()
    target_compile_options(${PROJECT_NAME} PRIVATE -ffp-contract=off)
endif()

set_target_properties(${PROJECT_NAME} PROPERTIES WIN32_EXECUTABLE FALSE MACOSX_BUNDLE FALSE)

mne_add_test(${PROJECT_NAME}
    LABELS unit
    TIMEOUT 120)
