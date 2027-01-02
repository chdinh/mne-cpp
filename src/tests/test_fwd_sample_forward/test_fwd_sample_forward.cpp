//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     test_fwd_sample_forward.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    ForwardSolver against mne.make_forward_solution on the subject sample (data/forward_oracle.json, generated
 *           with MNE-Python by data/make_forward_oracle.py): MEG and EEG of sample_audvis_raw.fif, the oct-6 source
 *           space, the three-layer BEM solution and sample_audvis_raw-trans.fif with mindist 5 mm - the channels, the
 *           sources kept and omitted per hemisphere, their positions in head coordinates and the gain matrix. The
 *           expected values were generated with MNE-Python (mne.make_forward_solution). The same solution with the
 *           transform given in memory (ForwardSolverSettings::mri_head_t, as MNE Analyze passes its coregistration),
 *           and a transform of the wrong frames refused.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include <mne/base/json.h>
#include <mne/base/string_utils.h>
#include <mne/core/constants.h>
#include <mne/fwd/compute/forward_solver.h>
#include <mne/fwd/compute/forward_solver_settings.h>
#include <mne/fwd/forward.h>
#include <mne/fwd/source_space/source_spaces.h>
#include <mne/io/fiff/fiff_trans_io.h>

//=============================================================================================================
// EIGEN INCLUDES
//=============================================================================================================

#include <Eigen/Core>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <set>
#include <string>
#include <vector>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;

//=============================================================================================================
// DEFINE STATICS AND LOCAL METHODS
//=============================================================================================================

namespace
{

int g_failures = 0; // NOLINT(cppcoreguidelines-avoid-non-const-global-variables): counted by CHECK

#define CHECK(condition)                                                                       \
    do {                                                                                       \
        if (!(condition)) {                                                                    \
            std::fprintf(stderr, "%s:%d: CHECK(%s) failed\n", __FILE__, __LINE__, #condition); \
            ++g_failures;                                                                      \
        }                                                                                      \
    } while (false)

JSONDocument read_json(const std::filesystem::path& path)
{
    std::ifstream in(path);
    const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    return JSONDocument::from_json(text);
}

std::vector<double> doubles_of(const JSONValue& value)
{
    std::vector<double> out;
    const JSONArray a = value.to_array();
    for (std::size_t i = 0; i < a.size(); ++i) {
        out.push_back(a.at(i).to_double());
    }
    return out;
}

/** The largest difference of two vectors relative to the largest magnitude of the reference. */
double relative_difference(const Eigen::VectorXd& got, const Eigen::VectorXd& reference)
{
    const double scale = reference.cwiseAbs().maxCoeff();
    return scale > 0.0 ? (got - reference).cwiseAbs().maxCoeff() / scale : (got - reference).cwiseAbs().maxCoeff();
}

} // namespace

//=============================================================================================================
// MAIN
//=============================================================================================================

int main()
{
    const std::filesystem::path sample = resource_path("data") / "MNE-sample-data";
    const std::filesystem::path subject = sample / "subjects" / "sample";
    const JSONDocument oracleDocument = read_json(std::filesystem::path(DATA_DIR) / "forward_oracle.json");
    const JSONObject oracle = oracleDocument.object();

    const auto make_settings = [&]() {
        auto made = std::make_shared<ForwardSolverSettings>();
        made->srcname = utf8_from_path(subject / "bem" / "sample-oct-6-src.fif");
        made->bemname = utf8_from_path(subject / "bem" / "sample-5120-5120-5120-bem-sol.fif");
        made->measname = utf8_from_path(sample / "MEG" / "sample" / "sample_audvis_raw.fif");
        made->solname = "unused-fwd.fif";
        made->include_meg = true;
        made->include_eeg = true;
        made->accurate = true;
        made->mindist = static_cast<float>(oracle["mindist_mm"].to_double() / 1000.0);
        return made;
    };
    auto settings = make_settings();
    settings->mriname = utf8_from_path(sample / "MEG" / "sample" / "sample_audvis_raw-trans.fif");
    CHECK(settings->checkIntegrity());

    const auto started = std::chrono::steady_clock::now();
    ForwardSolver solver(settings);
    std::unique_ptr<Forward> fwd = solver.calculateFwd();
    CHECK(fwd != nullptr);
    if (!fwd) {
        return 1;
    }
    std::printf("forward solution: %.1f s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count());

    // The channels: MEG first, then EEG, bad channels included, as mne.make_forward_solution keeps them
    const JSONArray channels = oracle["channels"].to_array();
    CHECK(static_cast<Eigen::Index>(fwd->sol.data.extent(0)) == static_cast<Eigen::Index>(channels.size()));
    CHECK(fwd->sol.row_names.size() == channels.size());
    for (std::size_t c = 0; c < channels.size() && c < fwd->sol.row_names.size(); ++c) {
        CHECK(fwd->sol.row_names[c] == channels.at(c).to_std_string());
    }
    const auto nmeg = static_cast<Eigen::Index>(oracle["nmeg"].to_integer());

    // The sources kept and those mindist omitted, per hemisphere
    CHECK(fwd->src.size() == 2);
    const SourceSpaces original = SourceSpaces::read(subject / "bem" / "sample-oct-6-src.fif").value();
    const JSONArray nsource = oracle["nsource"].to_array();
    const JSONArray excluded = oracle["excluded"].to_array();
    std::vector<std::pair<int, int>> sources;
    for (std::int32_t h = 0; h < 2 && h < fwd->src.size(); ++h) {
        const SourceSpaceHemisphere* kept = fwd->src.hemisphereAt(h);
        CHECK(kept->nuse == static_cast<int>(nsource.at(static_cast<std::size_t>(h)).to_integer()));
        std::set<int> keptVertices;
        for (const VertexIndex v : kept->vertno) {
            keptVertices.insert(v.value());
            sources.emplace_back(h, v.value());
        }
        std::vector<int> omitted;
        for (const VertexIndex v : original.hemisphereAt(h)->vertno) {
            if (!keptVertices.contains(v.value())) {
                omitted.push_back(v.value());
            }
        }
        const std::vector<double> expected = doubles_of(excluded.at(static_cast<std::size_t>(h)));
        CHECK(omitted.size() == expected.size());
        std::size_t differing = 0;
        for (std::size_t i = 0; i < omitted.size() && i < expected.size(); ++i) {
            differing += omitted[i] != static_cast<int>(expected[i]) ? 1 : 0;
        }
        std::printf("hemisphere %d: %d sources, %zu omitted (MNE-Python %zu), %zu differ\n", h, kept->nuse, omitted.size(), expected.size(), differing);
        CHECK(differing == 0);
    }
    CHECK(fwd->nsource == static_cast<int>(sources.size()));
    CHECK(static_cast<Eigen::Index>(fwd->sol.data.extent(1)) == 3 * static_cast<Eigen::Index>(sources.size()));
    CHECK(fwd->coord_frame == FIFFV_COORD_HEAD);
    CHECK(fwd->source_ori == FIFFV_MNE_FREE_ORI);
    if (static_cast<Eigen::Index>(fwd->sol.data.extent(1)) != 3 * static_cast<Eigen::Index>(sources.size()) || static_cast<Eigen::Index>(fwd->sol.data.extent(0)) != static_cast<Eigen::Index>(channels.size())) {
        return 1;
    }

    // The norm of the MEG and of the EEG columns of every third source
    const auto every = static_cast<Eigen::Index>(oracle["norm_every"].to_integer());
    const std::vector<double> normMeg = doubles_of(oracle["norm_meg"]);
    const std::vector<double> normEeg = doubles_of(oracle["norm_eeg"]);
    double worstMeg = 0.0;
    double worstEeg = 0.0;
    for (std::size_t i = 0; i < normMeg.size(); ++i) {
        const Eigen::Index s = static_cast<Eigen::Index>(i) * every;
        const auto block = Eigen::Map<const Eigen::MatrixXd>(fwd->sol.data.data_handle(), static_cast<Eigen::Index>(fwd->sol.data.extent(0)), static_cast<Eigen::Index>(fwd->sol.data.extent(1))).middleCols(3 * s, 3);
        worstMeg = std::max(worstMeg, std::abs(block.topRows(nmeg).norm() - normMeg[i]) / normMeg[i]);
        worstEeg = std::max(worstEeg, std::abs(block.bottomRows(block.rows() - nmeg).norm() - normEeg[i]) / normEeg[i]);
    }
    std::printf("column norms of %zu sources: MEG worst relative %.2e, EEG %.2e\n", normMeg.size(), worstMeg, worstEeg);
    CHECK(worstMeg < 1e-5);
    CHECK(worstEeg < 1e-5);

    // Every column of every 750th source and its position in head coordinates
    double worstColumnMeg = 0.0;
    double worstColumnEeg = 0.0;
    double worstPosition = 0.0;
    const JSONArray columns = oracle["columns"].to_array();
    for (std::size_t i = 0; i < columns.size(); ++i) {
        const JSONObject column = columns.at(i).to_object();
        const auto s = static_cast<Eigen::Index>(column["source"].to_integer());
        CHECK(sources[static_cast<std::size_t>(s)].first == static_cast<int>(column["hemi"].to_integer()));
        CHECK(sources[static_cast<std::size_t>(s)].second == static_cast<int>(column["vertex"].to_integer()));
        const std::vector<double> rr = doubles_of(column["rr_head_m"]);
        for (int k = 0; k < 3; ++k) {
            worstPosition = std::max(worstPosition, std::abs(static_cast<double>(fwd->source_rr(s, k)) - rr[static_cast<std::size_t>(k)]));
        }
        const JSONArray gain = column["gain"].to_array();
        for (int k = 0; k < 3; ++k) {
            const std::vector<double> values = doubles_of(gain.at(static_cast<std::size_t>(k)));
            const Eigen::VectorXd reference = Eigen::Map<const Eigen::VectorXd>(values.data(), static_cast<Eigen::Index>(values.size()));
            const Eigen::VectorXd got = Eigen::Map<const Eigen::MatrixXd>(fwd->sol.data.data_handle(), static_cast<Eigen::Index>(fwd->sol.data.extent(0)), static_cast<Eigen::Index>(fwd->sol.data.extent(1))).col(3 * s + k);
            worstColumnMeg = std::max(worstColumnMeg, relative_difference(got.head(nmeg), reference.head(nmeg)));
            worstColumnEeg = std::max(worstColumnEeg, relative_difference(got.tail(got.size() - nmeg), reference.tail(reference.size() - nmeg)));
        }
    }
    std::printf("columns of %zu sources: MEG worst %.2e, EEG worst %.2e of the largest entry; positions %.2e m\n", columns.size(), worstColumnMeg, worstColumnEeg, worstPosition);
    CHECK(worstColumnMeg < 2e-5);
    CHECK(worstColumnEeg < 2e-5);
    CHECK(worstPosition < 1e-6);

    // The transform in memory instead of the file gives the same solution; one of other frames is refused
    const Expected<Transform> mriHead = read_trans(sample / "MEG" / "sample" / "sample_audvis_raw-trans.fif", FIFFV_COORD_MRI, FIFFV_COORD_HEAD);
    CHECK(mriHead.has_value());
    if (mriHead) {
        auto given = make_settings();
        given->mri_head_t = *mriHead;
        CHECK(given->checkIntegrity());
        std::unique_ptr<Forward> same = ForwardSolver(given).calculateFwd();
        CHECK(same != nullptr && static_cast<Eigen::Index>(same->sol.data.extent(0)) == static_cast<Eigen::Index>(fwd->sol.data.extent(0)) && static_cast<Eigen::Index>(same->sol.data.extent(1)) == static_cast<Eigen::Index>(fwd->sol.data.extent(1)));
        if (same && static_cast<Eigen::Index>(same->sol.data.extent(1)) == static_cast<Eigen::Index>(fwd->sol.data.extent(1)) && static_cast<Eigen::Index>(same->sol.data.extent(0)) == static_cast<Eigen::Index>(fwd->sol.data.extent(0))) {
            const double difference = Eigen::Map<const Eigen::MatrixXd>((same->sol.data - fwd->sol.data).data_handle(), static_cast<Eigen::Index>((same->sol.data - fwd->sol.data).extent(0)), static_cast<Eigen::Index>((same->sol.data - fwd->sol.data).extent(1))).cwiseAbs().maxCoeff();
            std::printf("transform in memory: largest gain difference %.2e\n", difference);
            CHECK(difference == 0.0);
        }
        auto inverted = make_settings();
        inverted->mri_head_t = mriHead->inverted();
        CHECK(ForwardSolver(inverted).calculateFwd() == nullptr);
    }

    if (g_failures > 0) {
        std::fprintf(stderr, "%d checks failed\n", g_failures);
        return 1;
    }
    std::printf("all checks passed\n");
    return 0;
}
