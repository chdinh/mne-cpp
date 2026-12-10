# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>

# Runs every tool of TOOL_LIST ("<name>|<path>" per line) with --help and --version: each must exit 0, the help
# must name the tool and the version must report VERSION. Then with --describe-json (T15.1): it must exit 0 and print
# a description of schema mne-cpp.tool-description/1 with the tool's name and version, effects, and an object input
# schema whose every property names its option (x-option) or position (x-positional);
# with PYTHON and VALIDATOR given, scripts/validate_tool_descriptions.py then checks the descriptions in depth
# (types, defaults, path roles, effects, the JSON Schema 2020-12 meta-schema). Lists every failure, then fails if
# there was one.

if(NOT TOOL_LIST OR NOT VERSION)
    message(FATAL_ERROR "usage: cmake -DTOOL_LIST=<file> -DVERSION=<x.y.z> -P run_tool_smoke.cmake")
endif()

file(STRINGS "${TOOL_LIST}" tool_lines)
list(LENGTH tool_lines tool_count)
if(tool_count EQUAL 0)
    message("MNE_TEST_SKIPPED: this configuration builds no command-line tools")
    return()
endif()

set(failures "")
set(structured "")
foreach(line IN LISTS tool_lines)
    string(REPLACE "|" ";" fields "${line}")
    list(GET fields 0 name)
    list(GET fields 1 path)
    if(NOT EXISTS "${path}")
        list(APPEND failures "${name}: not built (${path})")
        continue()
    endif()
    foreach(option IN ITEMS --help --version)
        execute_process(COMMAND "${path}" ${option}
                        RESULT_VARIABLE result
                        OUTPUT_VARIABLE output
                        ERROR_VARIABLE output
                        TIMEOUT 60)
        if(option STREQUAL "--help")
            set(expected "${name}")
        else()
            set(expected "${VERSION}")
        endif()
        string(FIND "${output}" "${expected}" found)
        if(NOT result STREQUAL "0")
            list(APPEND failures "${name} ${option}: exit ${result}")
        elseif(found EQUAL -1)
            list(APPEND failures "${name} ${option}: the output does not contain '${expected}'")
        endif()
    endforeach()

    execute_process(COMMAND "${path}" --describe-json
                    RESULT_VARIABLE result
                    OUTPUT_VARIABLE description
                    ERROR_VARIABLE description_error
                    TIMEOUT 60)
    if(NOT result STREQUAL "0")
        list(APPEND failures "${name} --describe-json: exit ${result}")
        continue()
    endif()
    string(JSON schema ERROR_VARIABLE json_error GET "${description}" schema)
    if(json_error)
        list(APPEND failures "${name} --describe-json: no JSON description (${json_error})")
        continue()
    endif()
    string(JSON described_name ERROR_VARIABLE json_error GET "${description}" name)
    string(JSON described_version ERROR_VARIABLE json_error GET "${description}" version)
    string(JSON input_type ERROR_VARIABLE json_error GET "${description}" input_schema type)
    string(JSON effect_count ERROR_VARIABLE json_error LENGTH "${description}" effects)
    if(NOT schema STREQUAL "mne-cpp.tool-description/1")
        list(APPEND failures "${name} --describe-json: schema '${schema}'")
    elseif(NOT described_name STREQUAL name OR NOT described_version STREQUAL VERSION)
        list(APPEND failures "${name} --describe-json: describes '${described_name}' ${described_version}")
    elseif(NOT input_type STREQUAL "object" OR json_error OR effect_count EQUAL 0)
        list(APPEND failures "${name} --describe-json: no object input schema or no effects")
    else()
        string(JSON property_count LENGTH "${description}" input_schema properties)
        if(property_count GREATER 0)
            math(EXPR last "${property_count} - 1")
            foreach(i RANGE ${last})
                string(JSON key MEMBER "${description}" input_schema properties ${i})
                string(JSON option ERROR_VARIABLE option_error GET "${description}" input_schema properties "${key}" x-option)
                string(JSON position ERROR_VARIABLE position_error GET "${description}" input_schema properties "${key}" x-positional)
                if(option_error AND position_error)
                    list(APPEND failures "${name} --describe-json: property '${key}' names neither its option nor its position")
                endif()
            endforeach()
        endif()
        string(JSON json_result GET "${description}" json_result)
        if(json_result)
            list(APPEND structured "${name}")
        endif()
    endif()
endforeach()

if(failures)
    list(LENGTH failures failure_count)
    list(JOIN failures "\n  " failure_text)
    message(FATAL_ERROR "${failure_count} smoke check(s) of ${tool_count} tools fail:\n  ${failure_text}")
endif()

# In depth: every description of the tools' folder against the description schema and JSON Schema 2020-12
if(PYTHON AND VALIDATOR)
    list(GET tool_lines 0 first_line)
    string(REPLACE "|" ";" first_fields "${first_line}")
    list(GET first_fields 1 first_path)
    get_filename_component(tool_dir "${first_path}" DIRECTORY)
    execute_process(COMMAND "${PYTHON}" "${VALIDATOR}" "${tool_dir}" --version "${VERSION}"
                    RESULT_VARIABLE result
                    OUTPUT_VARIABLE output
                    ERROR_VARIABLE output
                    TIMEOUT 600)
    if(NOT result STREQUAL "0")
        message(FATAL_ERROR "validate_tool_descriptions.py fails (exit ${result}):\n${output}")
    endif()
    string(STRIP "${output}" output)
    message(STATUS "${output}")
endif()

list(LENGTH structured structured_count)
message(STATUS "${tool_count} tools: --help and --version exit 0, --describe-json is valid; ${structured_count} write a --json result")
