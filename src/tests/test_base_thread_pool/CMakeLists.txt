# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>

cmake_minimum_required(VERSION 3.14)
project(test_base_thread_pool LANGUAGES CXX)

set(SOURCES
    test_base_thread_pool.cpp
)

add_executable(${PROJECT_NAME} ${SOURCES})

set(MNE_LIBS_REQUIRED
  mne_base
)

target_link_libraries(${PROJECT_NAME} PRIVATE
  ${MNE_LIBS_REQUIRED}
)

# Counts every mutex lock of the process (dyld interposing on macOS, symbol preemption on Linux); a library loaded
# at launch, so it also sees the locks of mne_base and the standard library
if((APPLE OR CMAKE_SYSTEM_NAME STREQUAL "Linux") AND NOT WASM)
  add_library(test_base_thread_pool_mutex_lock_counter SHARED mutex_lock_counter.cpp)
  target_link_libraries(test_base_thread_pool_mutex_lock_counter PRIVATE ${CMAKE_DL_LIBS})
  # Next to the libraries, where the test's run path looks
  set_target_properties(test_base_thread_pool_mutex_lock_counter PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${BINARY_OUTPUT_DIRECTORY}/lib")
  target_link_libraries(${PROJECT_NAME} PRIVATE test_base_thread_pool_mutex_lock_counter)
  target_compile_definitions(${PROJECT_NAME} PRIVATE MNE_TEST_MUTEX_LOCK_COUNTER)
endif()

set_target_properties(${PROJECT_NAME} PROPERTIES
  WIN32_EXECUTABLE FALSE
  MACOSX_BUNDLE FALSE
)

# Register with CTest
enable_testing()
mne_add_test(${PROJECT_NAME}
    LABELS unit
    TIMEOUT 60)
if(NOT BUILD_SHARED_LIBS)
    target_compile_definitions(${PROJECT_NAME} PRIVATE STATICBUILD)
endif()
