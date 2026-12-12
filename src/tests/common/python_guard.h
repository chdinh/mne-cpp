//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     python_guard.h
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     November 2026
 * @brief    Guards that skip or fail a test function when Python or a Python package is missing.
 *
 * @c GUARD_PYTHON / @c GUARD_PYTHON_PACKAGE skip a test function (@c MNE_SKIP) with its reason when Python is missing
 * on developer machines but fail it (@c MNE_FAIL) when @c MNE_REQUIRE_PYTHON=true, so CI runs can never silently skip
 * cross-language regression coverage. They lived in @c pybridge/python_test_helper.h until 3.0.0; they expand to the
 * macros of the test framework (@c mne_test.h, D60), so they belong to the tests and keep @c mne_pybridge free of
 * any test framework.
 */

#ifndef MNE_TESTFRAMES_PYTHON_GUARD_H
#define MNE_TESTFRAMES_PYTHON_GUARD_H

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "mne_test.h"
#include "python_test_helper.h"

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <string>

//=============================================================================================================
// DEFINE MACROS
//=============================================================================================================

/**
 * @brief Skips (or fails) the current test function if a condition does not hold.
 *
 * Without @c MNE_REQUIRE_PYTHON the function is skipped with a clear message; with @c MNE_REQUIRE_PYTHON=true it fails,
 * so a missing Python installation is never silently ignored in CI.
 *
 * @param available  Condition, e.g. @c helper.is_available().
 * @param reason     Message, anything a @c std::string can be constructed from.
 */
#define GUARD_PYTHON(available, reason)                                           \
    do {                                                                          \
        if (!(available)) {                                                       \
            const std::string guardReason_(reason);                               \
            if (mne::PythonTestHelper::is_python_required())                      \
                MNE_FAIL("HARD FAIL (MNE_REQUIRE_PYTHON=true): " + guardReason_); \
            MNE_SKIP("SKIP: " + guardReason_);                                    \
        }                                                                         \
    } while (0)

/**
 * @brief Skips (or fails) the current test function if a Python package is missing.
 *
 * @param helper       A @c mne::PythonTestHelper.
 * @param packageName  Module name, e.g. "sklearn".
 */
#define GUARD_PYTHON_PACKAGE(helper, packageName) \
    GUARD_PYTHON((helper).has_package(packageName), std::string("Python package '") + (packageName) + "' not available")

#endif // MNE_TESTFRAMES_PYTHON_GUARD_H
