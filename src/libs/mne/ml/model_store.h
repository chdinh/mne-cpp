//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     model_store.h
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    ModelStore: the per-user store of model files, with download and resume, SHA-256 checks, licence
 *           acceptance records, offline use and removal.
 *
 * T20.4, D52, D53. The store keeps the files of the models a person installed under user_settings_dir()/models (the
 * variable MNE_CPP_SETTINGS_DIR moves it), one folder per model with the files and installed.json (the model's
 * manifest entry, its licence and the files with their SHA-256), so installed models run offline. A file is
 * downloaded or copied into \<file\>.part, resumed from there after an interruption, and kept only if its size and
 * SHA-256 equal the manifest's; resolve() checks them again before a model runs, so a corrupted file is refused.
 *
 * Licences that require acceptance (the CC-BY-NC-4.0 weights of the Universal Brain Model) are accepted by a person:
 * acceptLicence() takes a HumanConsent, which the Models panel makes after showing the licence, or the command line
 * from --accept-license \<model\>, and it is refused on a thread that runs for an agent, a script or the control
 * channel (UnattendedScope). The acceptance is recorded per user (model, licence, SHA-256 of each file, time,
 * origin) in licence_acceptances.json; install() refuses a file whose licence was not accepted. The command registry
 * offers list, install, verify and remove of the store, never the acceptance (add_model_store() of mne_engine).
 */

#ifndef ML_MODEL_STORE_H
#define ML_MODEL_STORE_H

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "ml_global.h"
#include "model_manifest.h"
#include "model_variant.h"
#include <mne/base/error.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <cstdint>
#include <filesystem>
#include <functional>
#include <optional>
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
 * @brief Where a person gave consent to a licence.
 *
 * @since 3.0.0
 */
enum class ConsentOrigin : std::uint8_t
{
    Dialog = 0,     /**< A dialog of a user interface that showed the licence, its notice and restriction. */
    CommandLine = 1 /**< --accept-license \<model\> typed on the command line of a headless program. */
};

//=============================================================================================================
/**
 * A person's consent to the licence of one model, as a user interface or the command line obtained it. There is no
 * way to make one for an agent: ModelStore::acceptLicence() refuses consent on a thread inside an UnattendedScope,
 * and the command registry has no entry that accepts a licence.
 *
 * @brief A person's consent to a model's licence.
 *
 * @snippet ex_ubm_encoder/main.cpp model_store_usage
 *
 * @since 3.0.0
 */
class MLSHARED_EXPORT HumanConsent
{
public:
    //=========================================================================================================
    /**
     * @param[in] modelId     The model whose licence the dialog showed.
     * @param[in] licenceId   The licence the dialog showed, e.g. "CC-BY-NC-4.0".
     *
     * @return The consent the person gave by confirming the dialog.
     *
     * @since 3.0.0
     */
    [[nodiscard]] static HumanConsent fromDialog(std::string modelId, std::string licenceId);

    //=========================================================================================================
    /**
     * @param[in] acceptedModelId   The value of --accept-license, which must name the model.
     * @param[in] licenceId         The licence the program printed before, e.g. "CC-BY-NC-4.0".
     *
     * @return The consent the person gave on the command line.
     *
     * @since 3.0.0
     */
    [[nodiscard]] static HumanConsent fromCommandLine(std::string acceptedModelId, std::string licenceId);

    /** @return The model it accepts the licence of. @since 3.0.0 */
    [[nodiscard]] const std::string& modelId() const noexcept;

    /** @return The licence that was shown. @since 3.0.0 */
    [[nodiscard]] const std::string& licenceId() const noexcept;

    /** @return Where it was given. @since 3.0.0 */
    [[nodiscard]] ConsentOrigin origin() const noexcept;

private:
    HumanConsent(std::string modelId, std::string licenceId, ConsentOrigin origin);

    std::string m_modelId;
    std::string m_licenceId;
    ConsentOrigin m_origin;
};

//=============================================================================================================
/**
 * Marks the current thread, while it lives, as running for an agent, a script or the control channel: nothing a
 * person confirmed. ModelStore::acceptLicence() refuses consent inside one. Scopes nest.
 *
 * @brief The current thread runs unattended (for an agent, a script, the control channel).
 *
 * @snippet ex_ubm_encoder/main.cpp model_store_usage
 *
 * @since 3.0.0
 */
class MLSHARED_EXPORT UnattendedScope
{
public:
    UnattendedScope() noexcept;
    ~UnattendedScope();
    UnattendedScope(const UnattendedScope&) = delete;
    UnattendedScope& operator=(const UnattendedScope&) = delete;
    UnattendedScope(UnattendedScope&&) = delete;
    UnattendedScope& operator=(UnattendedScope&&) = delete;

    /** @return Whether the current thread is inside a scope. @since 3.0.0 */
    [[nodiscard]] static bool active() noexcept;
};

//=============================================================================================================
/**
 * @brief A recorded acceptance of a licence: who accepted which licence of which file, when and where.
 *
 * @snippet ex_ubm_encoder/main.cpp model_store_usage
 *
 * @since 3.0.0
 */
struct LicenceAcceptance
{
    std::string model{};                          /**< Model id. */
    std::string licence{};                        /**< Licence id. */
    std::string file{};                           /**< File of the model. */
    std::string sha256{};                         /**< Its SHA-256. */
    std::string accepted_at{};                    /**< ISO 8601 UTC time. */
    ConsentOrigin origin = ConsentOrigin::Dialog; /**< Where the consent was given. */
};

//=============================================================================================================
/**
 * @brief Bytes of a file copied so far; total unknown for a file without a size in the manifest.
 *
 * @snippet ex_ubm_encoder/main.cpp model_store_usage
 *
 * @since 3.0.0
 */
struct InstallProgress
{
    std::string file{};                   /**< The file. */
    std::uint64_t done = 0;               /**< Bytes in the partial file. */
    std::optional<std::uint64_t> total{}; /**< Size of the file. */
};

//=============================================================================================================
/**
 * @brief Where install() gets a file and how it reports.
 *
 * @snippet ex_ubm_encoder/main.cpp model_store_usage
 *
 * @since 3.0.0
 */
struct InstallOptions
{
    std::string source{};                                   /**< A URL (https, http, file) of the file, a local file, or a folder
                                                                    holding it; empty: the manifest's URLs, the primary first. */
    std::function<void(const InstallProgress&)> progress{}; /**< Called as bytes arrive. */
    std::function<bool()> cancelled{};                      /**< True cancels; the partial file stays for a resume. */
};

//=============================================================================================================
/**
 * @brief An installed file of a model.
 *
 * @snippet ex_ubm_encoder/main.cpp model_store_usage
 *
 * @since 3.0.0
 */
struct InstalledFile
{
    std::string file{};                     /**< File name. */
    std::uint64_t bytes = 0;                /**< Size. */
    std::string sha256{};                   /**< SHA-256, checked at installation. */
    std::vector<InferenceDevice> devices{}; /**< Devices it runs on. */
    std::string source{};                   /**< Where it came from. */
    std::string installed_at{};             /**< ISO 8601 UTC time. */
};

//=============================================================================================================
/**
 * @brief A model in the store: its files, licence and disk use.
 *
 * @snippet ex_ubm_encoder/main.cpp model_store_usage
 *
 * @since 3.0.0
 */
struct InstalledModel
{
    std::string id{};                   /**< Model id. */
    std::string bundle{};               /**< Bundle id of the manifest it came from. */
    std::string version{};              /**< Bundle version. */
    std::string title{};                /**< Name for people. */
    ModelLicence licence{};             /**< Licence of the files. */
    std::vector<InstalledFile> files{}; /**< Installed files. */
    std::uint64_t bytes = 0;            /**< Bytes of the folder, partial downloads included. */
    std::uint64_t partial_bytes = 0;    /**< Bytes of partial downloads, which install() resumes. */
    std::filesystem::path folder{};     /**< Its folder. */
};

//=============================================================================================================
/**
 * The per-user store of model files. Not thread-safe; one store object per thread, or the caller serialises.
 *
 * @brief The per-user store of model files: install with resume and hash check, licence records, offline use.
 *
 * @snippet ex_ubm_encoder/main.cpp model_store_usage
 *
 * @since 3.0.0
 */
class MLSHARED_EXPORT ModelStore
{
public:
    /**
     * Downloads @p url into the partial file @p part, appending to the bytes it holds (a resume); reports through
     * options.progress and stops when options.cancelled says so.
     */
    using Fetcher = std::function<Expected<void>(const std::string& url, const std::filesystem::path& part, const InstallOptions& options)>;

    //=========================================================================================================
    /**
     * @param[in] root   Folder of the store; created when the first file is installed.
     *
     * @since 3.0.0
     */
    explicit ModelStore(std::filesystem::path root = defaultRoot());

    /** @return user_settings_dir() / "models". @since 3.0.0 */
    [[nodiscard]] static std::filesystem::path defaultRoot();

    /** @return The folder of the store. @since 3.0.0 */
    [[nodiscard]] const std::filesystem::path& root() const noexcept;

    //=========================================================================================================
    /**
     * @param[in] fetcher   How http and https URLs are downloaded; the default runs the system's curl
     *                      (curlFetcher()). File URLs and local paths are copied by the store.
     *
     * @since 3.0.0
     */
    void setFetcher(Fetcher fetcher);

    //=========================================================================================================
    /**
     * @return A fetcher that runs curl (on PATH; Windows 10 and later, macOS and Linux have it): HTTPS with the
     *         system's certificates, redirects followed, resumed with a byte range, failing on HTTP errors.
     *
     * @since 3.0.0
     */
    [[nodiscard]] static Fetcher curlFetcher();

    //=========================================================================================================
    /**
     * @return The installed models, in ascending order of their ids; offline.
     *
     * @since 3.0.0
     */
    [[nodiscard]] std::vector<InstalledModel> list() const;

    //=========================================================================================================
    /**
     * @param[in] modelId   A model id.
     *
     * @return The installed model, or none.
     *
     * @since 3.0.0
     */
    [[nodiscard]] std::optional<InstalledModel> find(std::string_view modelId) const;

    //=========================================================================================================
    /**
     * Installs one file of a model: copies or downloads it into \<file\>.part (resuming one that exists), checks its
     * size and SHA-256 against @p manifest and moves it into the model's folder. A file already installed with the
     * same SHA-256 is kept as it is.
     *
     * @param[in] manifest   The bundle.
     * @param[in] modelId    A model of the bundle.
     * @param[in] file       One of its variants' files; empty: the first variant with a SHA-256.
     * @param[in] options    Source, progress and cancellation.
     *
     * @return The installed file, or ErrorCode::NotFound (no such model or file), ErrorCode::InvalidArgument (the
     *         licence requires acceptance and the person has not accepted it; the file has no SHA-256 in the
     *         manifest, i.e. it is not yet published), ErrorCode::Io (the source cannot be read or downloaded),
     *         ErrorCode::Format (size or SHA-256 differ: the partial file is removed), ErrorCode::Cancelled (the
     *         partial file stays), ErrorCode::Unsupported (an http URL without a fetcher or curl).
     *
     * @since 3.0.0
     */
    [[nodiscard]] Expected<InstalledFile> install(const ModelManifest& manifest, std::string_view modelId, std::string_view file = {},
                                                  const InstallOptions& options = {});

    //=========================================================================================================
    /**
     * Records that a person accepted the licence of @p modelId: one record per file of the model with a SHA-256.
     *
     * @param[in] manifest   The bundle.
     * @param[in] modelId    A model of the bundle.
     * @param[in] consent    The person's consent, for this model and the bundle's licence.
     *
     * @return Nothing, or ErrorCode::Unsupported (called inside an UnattendedScope: agents, scripts and the control
     *         channel cannot accept a licence for a person), ErrorCode::InvalidArgument (the consent names another
     *         model or licence; no file of the model has a SHA-256 yet), ErrorCode::NotFound (no such model),
     *         ErrorCode::Io (the record cannot be written).
     *
     * @since 3.0.0
     */
    [[nodiscard]] Expected<void> acceptLicence(const ModelManifest& manifest, std::string_view modelId, const HumanConsent& consent);

    //=========================================================================================================
    /**
     * @param[in] manifest   The bundle.
     * @param[in] modelId    A model of the bundle.
     * @param[in] file       One of its files; empty: every file of the model with a SHA-256.
     *
     * @return Whether the files may be installed: their licence requires no acceptance, or a person accepted it
     *         for this model, licence and SHA-256.
     *
     * @since 3.0.0
     */
    [[nodiscard]] bool licenceAccepted(const ModelManifest& manifest, std::string_view modelId, std::string_view file = {}) const;

    /** @return The recorded acceptances, oldest first. @since 3.0.0 */
    [[nodiscard]] std::vector<LicenceAcceptance> acceptances() const;

    //=========================================================================================================
    /**
     * The variants of an installed model for InferenceBackendRegistry::load() or UniversalBrainEncoder::load(),
     * offline: one per file and device it runs on, after checking that each file still has its size and, if
     * @p verifyHashes, its SHA-256.
     *
     * @param[in] modelId        An installed model.
     * @param[in] verifyHashes   Whether to hash every file again (default; a corrupted file is refused).
     *
     * @return The variants, or ErrorCode::NotFound (not installed), ErrorCode::Format (a file is missing, has
     *         another size or SHA-256: reinstall it).
     *
     * @since 3.0.0
     */
    [[nodiscard]] Expected<std::vector<ModelVariant>> resolve(std::string_view modelId, bool verifyHashes = true) const;

    //=========================================================================================================
    /**
     * Removes a model: its files, partial downloads and record; the licence acceptances stay.
     *
     * @param[in] modelId   A model id.
     *
     * @return Bytes freed, or ErrorCode::NotFound (nothing of it in the store), ErrorCode::Io.
     *
     * @since 3.0.0
     */
    [[nodiscard]] Expected<std::uint64_t> remove(std::string_view modelId);

    /** @return Bytes of everything in the store. @since 3.0.0 */
    [[nodiscard]] std::uint64_t diskUsage() const;

private:
    std::filesystem::path m_root;
    Fetcher m_fetcher;
};

//=============================================================================================================
/**
 * @param[in] path   A file.
 *
 * @return Its SHA-256 in lower-case hex, or ErrorCode::Io.
 *
 * @since 3.0.0
 */
MLSHARED_EXPORT Expected<std::string> file_sha256(const std::filesystem::path& path);

} // namespace mne

#endif // ML_MODEL_STORE_H
