//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     bench_eeg_retrieval.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    Native EEG image retrieval worker for the local participant benchmark.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include <mne/base/json.h>
#include <mne/math/matrix.h>
#include <mne/ml/decoding/eeg_image_retrieval_p.h>
#include <mne/ml/decoding/image_retrieval_p.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <unordered_set>
#include <vector>

using namespace mne;

namespace
{
// The driver runs one worker per participant and split in a private temporary directory.
// Both processes use the same host's native float64 representation and a contiguous trial per column.
Matrix<double> read_columns(const char* name, std::size_t rows, std::size_t columns)
{
    const auto bytes = rows * columns * sizeof(double);
    if (std::filesystem::file_size(name) != bytes) {
        throw std::runtime_error("Array size differs from the benchmark manifest");
    }
    Matrix<double> matrix(rows, columns);
    std::ifstream input(name, std::ios::binary);
    input.exceptions(std::ios::failbit | std::ios::badbit);
    input.read(reinterpret_cast<char*>(matrix.data_handle()), static_cast<std::streamsize>(bytes));
    return matrix;
}

void write_scores(const Matrix<double>& scores, const char* path)
{
    std::ofstream output;
    output.exceptions(std::ios::failbit | std::ios::badbit);
    output.open(path, std::ios::binary | std::ios::noreplace);
    output.write(reinterpret_cast<const char*>(scores.data_handle()), static_cast<std::streamsize>(scores.size() * sizeof(double)));
    output.close();
}

JSONObject report(const detail::ImageRetrievalResult& metrics)
{
    JSONArray ranks;
    for (const auto rank : metrics.ranks) {
        ranks.append(rank);
    }
    return JSONObject{{"ranks", ranks}, {"top1", metrics.top1}, {"top5", metrics.topK}, {"median_rank", metrics.medianRank}};
}
} // namespace

int main(int argc, char** argv)
{
    if (argc != 2 || std::string_view(argv[1]) != "--local-benchmark") {
        std::cerr << "Run scripts/ml/benchmark_eeg_retrieval.py with your own EEG epochs and image descriptors.\n";
        return 2;
    }
    try {
        std::ifstream input("manifest.txt");
        input.exceptions(std::ios::failbit | std::ios::badbit);
        std::size_t nImages, dimensions, nTrials, coordinates, samples;
        bool strict;
        double ridge;
        input >> nImages >> dimensions >> nTrials >> coordinates >> samples >> strict >> ridge;
        constexpr std::size_t maxValues = 128 * 1024 * 1024;
        if (!nImages || nImages > 100000 || !nTrials || nTrials > 200000 || !dimensions || dimensions > 4096 ||
            !coordinates || coordinates > 4096 || nImages * dimensions > maxValues || nTrials * dimensions > maxValues || nTrials * coordinates > maxValues) {
            throw std::runtime_error("Check feature dimensions and trial count against the local benchmark limits");
        }
        std::vector<detail::ImageIdentity> images(nImages);
        std::vector<detail::ImageTrial> trials(nTrials);
        for (auto& image : images) {
            input >> image.image >> image.conceptId;
        }
        std::unordered_set<std::uint32_t> trained;
        std::size_t heldOut = 0;
        for (auto& trial : trials) {
            input >> trial.begin >> trial.image >> trial.heldOut;
            if (trial.heldOut) {
                ++heldOut;
            } else {
                trained.insert(trial.image);
            }
        }
        if (trained.size() > nImages || heldOut * (nImages - trained.size()) > 32 * 1024 * 1024) {
            throw std::runtime_error("Invalid training set or more than 33554432 trial-candidate pairs");
        }
        const auto features = read_columns("features.f64", dimensions, nImages);
        const auto eeg = read_columns("eeg.f64", coordinates, nTrials);
        detail::EEGImageScores scores;
        const auto start = std::chrono::steady_clock::now();
        const auto result = detail::retrieve_eeg_images(images, features.view(), trials, eeg.view(), samples, strict, ridge, 5, &scores);
        const auto seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        if (!result) {
            std::cerr << result.error().what() << '\n';
            return 1;
        }
        write_scores(scores.single, "single.f64");
        write_scores(scores.averaged, "averaged.f64");
        JSONValue prior(nullptr);
        if (result->prior) {
            JSONArray cosines;
            for (const double cosine : result->prior->galleryCosines) {
                cosines.append(cosine);
            }
            prior = JSONObject{{"gallery_cosines", cosines}, {"single", report(result->prior->single)}, {"averaged", report(result->prior->averaged)}};
        }
        const JSONObject summary{{"native_seconds", seconds}, {"shared_concepts", result->sharedConcepts}, {"candidate_count", result->candidates.size()}, {"training_prior", prior}, {"single", report(result->single)}, {"averaged", report(result->averaged)}};
        std::cout << JSONDocument(summary).to_json() << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
