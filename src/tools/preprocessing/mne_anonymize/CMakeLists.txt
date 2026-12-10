# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>

cmake_minimum_required(VERSION 3.14)
project(mne_anonymize LANGUAGES CXX)

# Standard C++ only. The command line of MNE Anonymize: it runs the anonymize.* commands of the core of MNE Anonymize
# (src/apps/mne_anonymize/core), which the window mne_anonymize_gui and agents run too.
add_executable(${PROJECT_NAME}
    main.cpp
    settingscontrollercl.cpp
)

target_link_libraries(${PROJECT_NAME} PRIVATE
    mne_anonymize_core
    mne_engine
    mne_io
    mne_base
    Eigen3::Eigen
)

set_target_properties(${PROJECT_NAME} PROPERTIES
    MACOSX_BUNDLE FALSE
    WIN32_EXECUTABLE FALSE
)

install(TARGETS ${PROJECT_NAME}
    BUNDLE DESTINATION . COMPONENT applications
    RUNTIME DESTINATION bin COMPONENT applications
    LIBRARY DESTINATION lib COMPONENT applications)

if(NOT BUILD_SHARED_LIBS)
    target_compile_definitions(${PROJECT_NAME} PRIVATE STATICBUILD)
endif()
