//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     anonymize_options.h
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    AnonymizeOptions: what MNE Anonymize writes in place of the personal information of a FIFF file, the
 *           options of mne_anonymize, of the anonymize.* commands and of the window of MNE Anonymize.
 */

#ifndef MNE_ANONYMIZE_OPTIONS_H
#define MNE_ANONYMIZE_OPTIONS_H

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "fiffanonymizer.h"

#include <mne/base/base.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <chrono>
#include <string>
#include <string_view>
#include <vector>

//=============================================================================================================
// DEFINE NAMESPACE mne
//=============================================================================================================

namespace mne
{

//=============================================================================================================
/**
 * @param[in] text  A date as YYYY-MM-DD or as mne_anonymize's DDMMYYYY.
 *
 * @return The date; not ok() if @p text is neither or names no day (e.g. 31022001), which FiffAnonymizer writes as 0.
 *
 * @since 3.0.0
 */
std::chrono::year_month_day parse_anonymize_date(std::string_view text);

//=============================================================================================================
/**
 * @param[in] date  A date, also one that is not ok().
 *
 * @return It as YYYY-MM-DD, with the fields it has (e.g. 2001-02-31), so parse_anonymize_date() gives it back.
 *
 * @since 3.0.0
 */
std::string anonymize_date_text(const std::chrono::year_month_day& date);

//=============================================================================================================
/**
 * @brief The options of an anonymization, as mne_anonymize has them on its command line: the measurement date and
 * the subject's birthday are replaced (by default by 2000-01-01) or shifted back by a number of days, the subject's
 * ID in the hospital information system is replaced, and brute mode and the MNE environment widen what is replaced.
 * JSON (to_json(), apply()) is what the anonymize.* commands take; configure() sets up a FiffAnonymizer.
 *
 * @since 3.0.0
 */
struct AnonymizeOptions
{
    bool brute = false;                         /**< Also the subject's sex, handedness, weight and height and the project's ID, name, aim and comment. */
    bool mne_environment = false;               /**< Also the working directory and command line of the MNE tools that wrote the file. */
    std::string measurement_date{"2000-01-01"}; /**< The measurement date written, YYYY-MM-DD or DDMMYYYY. */
    bool shift_measurement_date = false;        /**< Shift the measurement date back by measurement_date_offset instead. */
    int measurement_date_offset = 0;            /**< Days the measurement date is shifted back. */
    std::string subject_birthday{"2000-01-01"}; /**< The subject's birthday written, YYYY-MM-DD or DDMMYYYY. */
    bool shift_subject_birthday = false;        /**< Shift the birthday back by subject_birthday_offset instead. */
    int subject_birthday_offset = 0;            /**< Days the birthday is shifted back. */
    std::string his_id{"mne_anonymize"};        /**< The subject's ID in the hospital information system written. */
    bool verbose = false;                       /**< Log every field changed. */

    /** @return The options as JSON, every property of schema(). */
    [[nodiscard]] JSONObject to_json() const;

    //=========================================================================================================
    /**
     * Sets the options present in @p params; the others stay.
     *
     * @param[in] params    Properties of schema(); other keys are ignored.
     *
     * @return Whether any option is set by @p params.
     */
    bool apply(const JSONObject& params);

    /** Sets up @p anonymizer with these options. */
    void configure(MNEANONYMIZE::FiffAnonymizer& anonymizer) const;

    /** @return What is wrong with the options, e.g. a date that names no day and is written as 0. */
    [[nodiscard]] std::vector<std::string> warnings() const;

    /** @return The JSON Schema of the properties of the options, without defaults, so a partial update is possible. */
    [[nodiscard]] static JSONObject schema();

    bool operator==(const AnonymizeOptions& other) const = default;
};

} // namespace mne

#endif // MNE_ANONYMIZE_OPTIONS_H
