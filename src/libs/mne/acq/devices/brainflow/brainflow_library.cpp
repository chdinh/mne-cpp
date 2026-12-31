//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     brainflow_library.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     November 2026
 * @brief    BrainFlow's BoardController library, loaded at run time through its C interface.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "brainflow_library.h"

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <array>
#include <cctype>
#include <charconv>
#include <format>
#include <map>
#include <mutex>
#include <optional>
#include <type_traits>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;
using namespace mne::detail;

//=============================================================================================================
// STATIC HELPERS
//=============================================================================================================

namespace
{

constexpr int kSupportedMajor = 5;
constexpr int kDefaultPreset = 0;
constexpr int kFirstBoard = -3; // BrainFlow's playback file board
constexpr int kLastBoard = 255;
constexpr std::size_t kMaxDescription = 16384;

/** Reads the flat JSON object of a board description. */
class JsonCursor
{
public:
    explicit JsonCursor(std::string_view text)
    : m_text(text)
    {
    }

    bool eat(char c)
    {
        skip_space();
        if (m_at < m_text.size() && m_text[m_at] == c) {
            ++m_at;
            return true;
        }
        return false;
    }

    [[nodiscard]] char peek()
    {
        skip_space();
        return m_at < m_text.size() ? m_text[m_at] : '\0';
    }

    std::optional<std::string> string()
    {
        if (!eat('"')) {
            return std::nullopt;
        }
        std::string out;
        while (m_at < m_text.size() && m_text[m_at] != '"') {
            if (m_text[m_at] == '\\' && m_at + 1 < m_text.size()) {
                ++m_at; // board names are ASCII; an escape stands for the character after it
            }
            out += m_text[m_at++];
        }
        if (m_at == m_text.size()) {
            return std::nullopt;
        }
        ++m_at;
        return out;
    }

    /** @return An integer; the descriptions have no other numbers. */
    std::optional<int> integer()
    {
        skip_space();
        int value = 0;
        const char* begin = m_text.data() + m_at;
        const auto [end, error] = std::from_chars(begin, m_text.data() + m_text.size(), value);
        if (error != std::errc()) {
            return std::nullopt;
        }
        m_at += static_cast<std::size_t>(end - begin);
        return value;
    }

    /** Skips any value, nested or not. @return false if it is malformed. */
    bool skip_value()
    {
        const char c = peek();
        if (c == '"') {
            return string().has_value();
        }
        if (c == '[' || c == '{') {
            const char close = c == '[' ? ']' : '}';
            ++m_at;
            if (eat(close)) {
                return true;
            }
            do {
                if (close == '}' && (!string() || !eat(':'))) {
                    return false;
                }
                if (!skip_value()) {
                    return false;
                }
            } while (eat(','));
            return eat(close);
        }
        const std::size_t begin = m_at;
        while (m_at < m_text.size() && std::string_view(",]} \t\r\n").find(m_text[m_at]) == std::string_view::npos) {
            ++m_at;
        }
        return m_at > begin;
    }

private:
    void skip_space()
    {
        while (m_at < m_text.size() && std::isspace(static_cast<unsigned char>(m_text[m_at])) != 0) {
            ++m_at;
        }
    }

    std::string_view m_text;
    std::size_t m_at = 0;
};

/** Select the C ABI only for an unambiguous supported major.minor.patch. */
std::optional<int> supported_minor(std::string_view version)
{
    std::array<int, 3> parts{};
    for (std::size_t i = 0; i < parts.size(); ++i) {
        const auto [end, error] = std::from_chars(version.data(), version.data() + version.size(), parts[i]);
        if (error != std::errc() || parts[i] < 0) {
            return std::nullopt;
        }
        version.remove_prefix(static_cast<std::size_t>(end - version.data()));
        if (i + 1 < parts.size()) {
            if (!version.starts_with('.')) {
                return std::nullopt;
            }
            version.remove_prefix(1);
        }
    }
    return version.empty() && parts[0] == kSupportedMajor ? std::optional<int>(parts[1]) : std::nullopt;
}

} // namespace

//=============================================================================================================
// DEFINE MEMBER METHODS
//=============================================================================================================

std::span<const int> BrainFlowDescription::role(std::string_view role) const noexcept
{
    const auto it = std::find_if(roles.begin(), roles.end(), [&](const auto& r) { return r.first == role; });
    return it == roles.end() ? std::span<const int>() : std::span<const int>(it->second);
}

//=============================================================================================================

StreamExpected<std::shared_ptr<const BrainFlowLibrary>> BrainFlowLibrary::load(const std::vector<std::string>& candidates)
{
    // One library per candidate list while any session uses it
    static std::mutex mutex;
    static std::map<std::vector<std::string>, std::weak_ptr<const BrainFlowLibrary>> loaded;
    const std::lock_guard<std::mutex> lock(mutex);
    if (auto existing = loaded[candidates].lock()) {
        return existing;
    }
    auto shared = SharedLibrary::load(candidates);
    if (!shared) {
        return StreamError(StreamErrorCode::BackendUnavailable,
                           "BrainFlow not found: " + shared.error().text() + "; pip install brainflow, set MNE_CPP_BRAINFLOW_LIB or pass library=");
    }
    auto library = std::make_shared<BrainFlowLibrary>();
    library->m_library = std::move(*shared);
    std::string missing;
    const auto bind = [&](auto& function, const char* name) {
        function = reinterpret_cast<std::remove_reference_t<decltype(function)>>(library->m_library.symbol(name));
        if (function == nullptr) {
            missing += (missing.empty() ? "" : ", ") + std::string(name);
        }
    };
    // Resolve the version first. Several otherwise identically named symbols changed their
    // signatures within 5.x. Calling them with a different signature is undefined behavior.
    bind(library->m_get_version, "get_version_board_controller");
    if (!missing.empty()) {
        return StreamError(StreamErrorCode::BackendUnavailable, library->m_library.path() + " is not BrainFlow's BoardController: it lacks " + missing);
    }
    std::array<char, 64> version{};
    int length = 0;
    if (const int code = library->m_get_version(version.data(), &length, static_cast<int>(version.size())); code != 0) {
        return brainflow_error(code, "get_version_board_controller");
    }
    library->m_version.assign(version.data(), static_cast<std::size_t>(std::clamp(length, 0, static_cast<int>(version.size()))));
    const auto minor = supported_minor(library->m_version);
    if (!minor) {
        return StreamError(StreamErrorCode::UnsupportedVersion, std::format("BrainFlow {} at {} is not supported; brainflow:// needs BrainFlow {}.x", library->m_version, library->m_library.path(), kSupportedMajor));
    }
    library->m_minor = *minor;
    bind(library->prepare_session, "prepare_session");
    bind(library->start_stream, "start_stream");
    bind(library->stop_stream, "stop_stream");
    bind(library->release_session, "release_session");
    // Marker support is optional. A runtime without it can still acquire samples.
    const auto marker = library->m_library.symbol("insert_marker");
    if (*minor == 0) {
        library->m_marker50 = reinterpret_cast<decltype(library->m_marker50)>(marker);
        bind(library->m_count50, "get_board_data_count");
        bind(library->m_data50, "get_board_data");
        bind(library->m_descriptor50, "get_board_descr");
    } else {
        library->m_marker = reinterpret_cast<decltype(library->m_marker)>(marker);
        bind(library->m_count, "get_board_data_count");
        bind(library->m_data, "get_board_data");
        // BrainFlow added the destination capacity to get_board_descr in 5.22.
        if (*minor < 22) {
            bind(library->m_descriptor51, "get_board_descr");
        } else {
            bind(library->m_descriptor522, "get_board_descr");
        }
    }
    if (!missing.empty()) {
        return StreamError(StreamErrorCode::BackendUnavailable, library->m_library.path() + " is not BrainFlow's BoardController: it lacks " + missing);
    }
    loaded[candidates] = library;
    return std::shared_ptr<const BrainFlowLibrary>(std::move(library));
}

//=============================================================================================================

StreamExpected<BrainFlowDescription> BrainFlowLibrary::description(int board) const
{
    std::string json(kMaxDescription, '\0');
    int length = 0;
    int code;
    if (m_descriptor50) {
        code = m_descriptor50(board, json.data(), &length);
    } else if (m_descriptor51) {
        code = m_descriptor51(board, kDefaultPreset, json.data(), &length);
    } else {
        code = m_descriptor522(board, kDefaultPreset, json.data(), &length, static_cast<int>(json.size()));
    }
    if (code != 0) {
        StreamError error = brainflow_error(code, "get_board_descr");
        return StreamError(error.code(), std::format("BrainFlow does not know board {}: {}", board, error.text()));
    }
    json.resize(static_cast<std::size_t>(std::clamp(length, 0, static_cast<int>(json.size()))));
    return parse_brainflow_description(json);
}

//=============================================================================================================

StreamExpected<int> BrainFlowLibrary::find_board(std::string_view name) const
{
    const std::string wanted = brainflow_board_key(name);
    std::string known;
    for (int board = kFirstBoard; board <= kLastBoard; ++board) {
        auto description = this->description(board);
        if (!description) {
            continue;
        }
        if (brainflow_board_key(description->name) == wanted) {
            return board;
        }
        known += (known.empty() ? "" : ", ") + brainflow_board_key(description->name);
    }
    return StreamError(StreamErrorCode::InvalidParameter, std::format("BrainFlow {} has no board '{}'; pass a board id or one of: {}", m_version, name, known));
}

//=============================================================================================================
// DEFINE GLOBAL METHODS
//=============================================================================================================

StreamExpected<BrainFlowDescription> mne::detail::parse_brainflow_description(std::string_view json)
{
    const auto malformed = [&] {
        return StreamError(StreamErrorCode::DeviceIo, "malformed BrainFlow board description: " + std::string(json.substr(0, 200)));
    };
    JsonCursor cursor(json);
    BrainFlowDescription out;
    if (!cursor.eat('{')) {
        return malformed();
    }
    if (cursor.eat('}')) {
        return out;
    }
    do {
        auto key = cursor.string();
        if (!key || !cursor.eat(':')) {
            return malformed();
        }
        if (*key == "name" || *key == "eeg_names") {
            auto text = cursor.string();
            if (!text) {
                return malformed();
            }
            if (*key == "name") {
                out.name = std::move(*text);
            } else {
                for (std::size_t begin = 0; begin <= text->size();) {
                    const std::size_t end = std::min(text->find(',', begin), text->size());
                    out.eeg_names.push_back(text->substr(begin, end - begin));
                    begin = end + 1;
                }
            }
        } else if (cursor.peek() == '[' && key->ends_with("_channels")) {
            cursor.eat('[');
            std::vector<int> rows;
            if (!cursor.eat(']')) {
                do {
                    const auto row = cursor.integer();
                    if (!row) {
                        return malformed();
                    }
                    rows.push_back(*row);
                } while (cursor.eat(','));
                if (!cursor.eat(']')) {
                    return malformed();
                }
            }
            out.roles.emplace_back(std::move(*key), std::move(rows));
        } else if (*key == "sampling_rate" || *key == "num_rows" || key->ends_with("_channel")) {
            const auto value = cursor.integer();
            if (!value) {
                return malformed();
            }
            if (*key == "sampling_rate") {
                out.sampling_rate = *value;
            } else if (*key == "num_rows") {
                out.rows = static_cast<std::size_t>(std::max(*value, 0));
            } else {
                out.roles.emplace_back(std::move(*key), std::vector<int>{*value});
            }
        } else if (!cursor.skip_value()) {
            return malformed();
        }
    } while (cursor.eat(','));
    if (!cursor.eat('}')) {
        return malformed();
    }
    for (const auto& [role, rows] : out.roles) {
        if (std::any_of(rows.begin(), rows.end(), [&](int row) { return row < 0 || static_cast<std::size_t>(row) >= out.rows; })) {
            return StreamError(StreamErrorCode::DeviceIo, std::format("BrainFlow board {}: {} lies outside its {} rows", out.name, role, out.rows));
        }
    }
    return out;
}

//=============================================================================================================

StreamError mne::detail::brainflow_error(int code, std::string_view call)
{
    // BrainFlow's exit codes
    static constexpr std::array<std::string_view, 24> kNames = {
        "STATUS_OK", "PORT_ALREADY_OPEN_ERROR", "UNABLE_TO_OPEN_PORT_ERROR",
        "SET_PORT_ERROR", "BOARD_WRITE_ERROR", "INCOMMING_MSG_ERROR",
        "INITIAL_MSG_ERROR", "BOARD_NOT_READY_ERROR", "STREAM_ALREADY_RUN_ERROR",
        "INVALID_BUFFER_SIZE_ERROR", "STREAM_THREAD_ERROR", "STREAM_THREAD_IS_NOT_RUNNING",
        "EMPTY_BUFFER_ERROR", "INVALID_ARGUMENTS_ERROR", "UNSUPPORTED_BOARD_ERROR",
        "BOARD_NOT_CREATED_ERROR", "ANOTHER_BOARD_IS_CREATED_ERROR", "GENERAL_ERROR",
        "SYNC_TIMEOUT_ERROR", "JSON_NOT_FOUND_ERROR", "NO_SUCH_DATA_IN_JSON_ERROR",
        "CLASSIFIER_IS_NOT_PREPARED_ERROR", "ANOTHER_CLASSIFIER_IS_PREPARED_ERROR",
        "UNSUPPORTED_CLASSIFIER_AND_METRIC_COMBINATION_ERROR"};
    StreamErrorCode kind = StreamErrorCode::DeviceIo;
    switch (code) {
        case 2:
        case 3:
            kind = StreamErrorCode::DeviceNotFound;
            break;
        case 13:
        case 14:
            kind = StreamErrorCode::InvalidParameter;
            break;
        case 18:
            kind = StreamErrorCode::Timeout;
            break;
        default:
            break;
    }
    const std::string_view name = code >= 0 && static_cast<std::size_t>(code) < kNames.size() ? kNames[static_cast<std::size_t>(code)] : "unknown";
    return {kind, std::format("BrainFlow {} failed: {} ({})", call, name, code)};
}

//=============================================================================================================

std::string mne::detail::brainflow_board_key(std::string_view name)
{
    std::string out;
    for (const char c : name) {
        if (std::isalnum(static_cast<unsigned char>(c)) != 0) {
            out += static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        }
    }
    if (out.size() > 5 && out.ends_with("board")) {
        out.resize(out.size() - 5);
    }
    return out;
}
