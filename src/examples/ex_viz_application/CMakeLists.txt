# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>

cmake_minimum_required(VERSION 3.14)
project(ex_viz_application LANGUAGES CXX)

# A minimal application on the shared frame of mne_viz (D49): mne_add_application() compiles the registration of each
# window backend built, so the example runs in Qt, in SDL and headless without naming a toolkit
mne_add_application(${PROJECT_NAME} SOURCES main.cpp NO_INSTALL)
target_link_libraries(${PROJECT_NAME} PRIVATE mne_engine mne_base)

if(BUILD_TESTS)
    mne_add_test(${PROJECT_NAME}_registry COMMAND $<TARGET_FILE:${PROJECT_NAME}> --registry-json LABELS example unit TIMEOUT 120)
    mne_add_test(${PROJECT_NAME}_headless COMMAND $<TARGET_FILE:${PROJECT_NAME}> --headless --control --frames 20 LABELS example unit TIMEOUT 120)
    mne_add_test(${PROJECT_NAME}_qt COMMAND $<TARGET_FILE:${PROJECT_NAME}> --backend qt --frames 5 ENVIRONMENT QT_QPA_PLATFORM=offscreen
                 LABELS example unit TIMEOUT 120 REQUIRES_TARGETS mne_viz_qt)
    mne_add_test(${PROJECT_NAME}_sdl COMMAND $<TARGET_FILE:${PROJECT_NAME}> --backend sdl --frames 5 ENVIRONMENT SDL_VIDEODRIVER=dummy
                 LABELS example unit TIMEOUT 120 REQUIRES_TARGETS mne_viz_sdl)
endif()
