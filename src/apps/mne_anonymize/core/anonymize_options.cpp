//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     anonymize_options.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    AnonymizeOptions definitions.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "anonymize_options.h"

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <format>
#include <regex>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;

//=============================================================================================================
// DEFINE STATICS AND LOCAL METHODS
//=============================================================================================================

namespace
{

constexpr int kMaximumDays = 3'650'000;

JSONObject boolean_option(const char* title, const char* description)
{
    return JSONObject{{"type", "boolean"}, {"title", title}, {"description", description}};
}

JSONObject text_option(const char* title, const char* description)
{
    return JSONObject{{"type", "string"}, {"title", title}, {"description", description}};
}

JSONObject days_option(const char* title, const char* description)
{
    return JSONObject{{"type", "integer"}, {"title", title}, {"description", description}, {"minimum", -kMaximumDays}, {"maximum", kMaximumDays}, {"x-unit", "d"}};
}

std::string date_warning(const char* what, const std::string& text)
{
    return std::format("The {} '{}' names no day (YYYY-MM-DD or DDMMYYYY); it is written as 0, the Julian or Unix epoch.", what, text);
}

} // namespace

//=============================================================================================================
// DEFINE GLOBAL METHODS
//=============================================================================================================

std::chrono::year_month_day mne::parse_anonymize_date(std::string_view text)
{
    static const std::regex iso("^(-?\\d{4})-(\\d{2})-(\\d{2})$");
    static const std::regex digits("^(\\d{2})(\\d{2})(\\d{4})$");
    const std::string value(text);
    std::smatch match;
    if (std::regex_match(value, match, iso)) {
        return std::chrono::year_month_day{std::chrono::year{std::stoi(match[1].str())}, std::chrono::month{static_cast<unsigned>(std::stoi(match[2].str()))},
                                           std::chrono::day{static_cast<unsigned>(std::stoi(match[3].str()))}};
    }
    if (std::regex_match(value, match, digits)) {
        return std::chrono::year_month_day{std::chrono::year{std::stoi(match[3].str())}, std::chrono::month{static_cast<unsigned>(std::stoi(match[2].str()))},
                                           std::chrono::day{static_cast<unsigned>(std::stoi(match[1].str()))}};
    }
    return std::chrono::year_month_day{std::chrono::year{0}, std::chrono::month{0}, std::chrono::day{0}};
}

//=============================================================================================================

std::string mne::anonymize_date_text(const std::chrono::year_month_day& date)
{
    return std::format("{:04}-{:02}-{:02}", static_cast<int>(date.year()), static_cast<unsigned>(date.month()), static_cast<unsigned>(date.day()));
}

//=============================================================================================================
// DEFINE MEMBER METHODS
//=============================================================================================================

JSONObject AnonymizeOptions::to_json() const
{
    return JSONObject{{"brute", brute},
                      {"mne_environment", mne_environment},
                      {"measurement_date", measurement_date},
                      {"shift_measurement_date", shift_measurement_date},
                      {"measurement_date_offset", measurement_date_offset},
                      {"subject_birthday", subject_birthday},
                      {"shift_subject_birthday", shift_subject_birthday},
                      {"subject_birthday_offset", subject_birthday_offset},
                      {"his_id", his_id},
                      {"verbose", verbose}};
}

//=============================================================================================================

bool AnonymizeOptions::apply(const JSONObject& params)
{
    bool any = false;
    const auto flag = [&](const char* key, bool& value) {
        if (params.contains(key)) {
            value = params[key].to_bool(value);
            any = true;
        }
    };
    const auto text = [&](const char* key, std::string& value) {
        if (params.contains(key)) {
            value = params[key].to_std_string();
            any = true;
        }
    };
    const auto days = [&](const char* key, int& value) {
        if (params.contains(key)) {
            value = params[key].to_int(value);
            any = true;
        }
    };
    flag("brute", brute);
    flag("mne_environment", mne_environment);
    text("measurement_date", measurement_date);
    flag("shift_measurement_date", shift_measurement_date);
    days("measurement_date_offset", measurement_date_offset);
    text("subject_birthday", subject_birthday);
    flag("shift_subject_birthday", shift_subject_birthday);
    days("subject_birthday_offset", subject_birthday_offset);
    text("his_id", his_id);
    flag("verbose", verbose);
    return any;
}

//=============================================================================================================

void AnonymizeOptions::configure(MNEANONYMIZE::FiffAnonymizer& anonymizer) const
{
    anonymizer.setBruteMode(brute);
    anonymizer.setMNEEnvironmentMode(mne_environment);
    anonymizer.setMeasurementDate(parse_anonymize_date(measurement_date));
    anonymizer.setUseMeasurementDateOffset(shift_measurement_date);
    anonymizer.setMeasurementDateOffset(measurement_date_offset);
    anonymizer.setSubjectBirthday(parse_anonymize_date(subject_birthday));
    anonymizer.setUseSubjectBirthdayOffset(shift_subject_birthday);
    anonymizer.setSubjectBirthdayOffset(subject_birthday_offset);
    anonymizer.setSubjectHisId(his_id);
    anonymizer.setVerboseMode(verbose);
}

//=============================================================================================================

std::vector<std::string> AnonymizeOptions::warnings() const
{
    std::vector<std::string> found;
    if (!shift_measurement_date && !parse_anonymize_date(measurement_date).ok()) {
        found.push_back(date_warning("measurement date", measurement_date));
    }
    if (!shift_subject_birthday && !parse_anonymize_date(subject_birthday).ok()) {
        found.push_back(date_warning("subject's birthday", subject_birthday));
    }
    return found;
}

//=============================================================================================================

JSONObject AnonymizeOptions::schema()
{
    return JSONObject{
        {"brute", boolean_option("Brute mode", "Also replace the subject's sex, handedness, weight and height and the project's ID, name, aim and comment (mne_anonymize --brute).")},
        {"mne_environment", boolean_option("MNE environment", "Also replace the working directory and command line of the MNE tools that wrote the file (--mne_environment).")},
        {"measurement_date", text_option("Measurement date", "The measurement date written, YYYY-MM-DD or DDMMYYYY; 2000-01-01 by default (--measurement_date).")},
        {"shift_measurement_date", boolean_option("Shift the measurement date", "Shift the measurement date back by measurement_date_offset days instead of replacing it (--measurement_date_offset).")},
        {"measurement_date_offset", days_option("Measurement date offset", "Days the measurement date is shifted back, keeping the time of day.")},
        {"subject_birthday", text_option("Subject's birthday", "The subject's birthday written, YYYY-MM-DD or DDMMYYYY; 2000-01-01 by default (--subject_birthday).")},
        {"shift_subject_birthday", boolean_option("Shift the birthday", "Shift the subject's birthday back by subject_birthday_offset days instead of replacing it (--subject_birthday_offset).")},
        {"subject_birthday_offset", days_option("Birthday offset", "Days the subject's birthday is shifted back.")},
        {"his_id", text_option("Hospital ID", "The subject's ID in the hospital information system written; mne_anonymize by default (--his).")},
        {"verbose", boolean_option("Verbose", "Log every field changed (--verbose).")}};
}
