# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>

# Qt-free: the core of MNE Anonymize - options, the fields before and after against what MNE-Python wrote into
# phi_raw.fif, anonymize_stream() in memory, the session, the anonymize.* commands and files kept in memory (D51).
# In UTC, so the dates of the fields are those of the oracle.
cmake_minimum_required(VERSION 3.14)
project(test_anonymize_core LANGUAGES CXX)

enable_testing()
mne_add_test(${PROJECT_NAME}
    LABELS unit parity
    TIMEOUT 300
    ENVIRONMENT TZ=UTC
    REQUIRES_TARGETS mne_anonymize_core
    REQUIRES_DATA
        mne-cpp-test-data/MEG/sample/sample_audvis_trunc_raw.fif)
if(MNE_TEST_SKIPPED)
    return()
endif()

add_executable(${PROJECT_NAME} test_anonymize_core.cpp)
target_link_libraries(${PROJECT_NAME} PRIVATE mne_anonymize_core)
target_compile_definitions(${PROJECT_NAME} PRIVATE ANONYMIZE_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/../test_mne_anonymize/data")

set_target_properties(${PROJECT_NAME} PROPERTIES
  WIN32_EXECUTABLE FALSE
  MACOSX_BUNDLE FALSE
)

if(NOT BUILD_SHARED_LIBS)
    target_compile_definitions(${PROJECT_NAME} PRIVATE STATICBUILD)
endif()
