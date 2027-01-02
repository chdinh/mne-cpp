//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     main.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.4.0
 * @date     October 2026
 * @brief    K-means clustering, spatial decoding and ICA labelling on synthetic signals.
 *
 * Four sources are mixed into four channels by a fixed matrix. K-means groups the trials by channel
 * power without seeing their labels. Compare the groups with the simulated conditions only after fitting.
 * Each decoder must
 * recover the source it was built for (CSP: a class-dependent variance, SPoC: a
 * variance that tracks a continuous target, SSD: a 10 Hz rhythm), and the ICA
 * labeller must tell ocular, cardiac, muscle and brain components apart. Frozen and
 * supervised Riemannian MDM classify the covariances of held-out trials. The
 * CSP and SSD are saved in MNE-Python's HDF5 format and read back. The example
 * exits non-zero otherwise.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include <mne/base/base.h>
#include <mne/dsp/decoder_io.h>
#include <mne/io/hdf5/hdf5_file.h>
#include <mne/math/math.h>
#include <mne/ml/decoding/ridge_classifier.h>
#include <mne/ml/decoding/riemannian_mdm.h>
#include <mne/ml/ml.h>
#include <mne/viz/viz.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <numeric>
#include <print>
#include <bit>
#include <cstdint>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;

//=============================================================================================================
// DEFINE GLOBAL METHODS
//=============================================================================================================

namespace
{

constexpr double kPi = 3.14159265358979323846;
constexpr double kSFreq = 200.0;

//=============================================================================================================

Matrix<double> centered_epoch(MatrixView<const double> epoch)
{
    Matrix<double> centered(epoch.extent(0), epoch.extent(1));
    for (std::size_t channel = 0; channel < epoch.extent(0); ++channel) {
        double mean = 0.0;
        for (std::size_t t = 0; t < epoch.extent(1); ++t) {
            mean += epoch[channel, t];
        }
        mean /= static_cast<double>(epoch.extent(1));
        for (std::size_t t = 0; t < epoch.extent(1); ++t) {
            centered[channel, t] = epoch[channel, t] - mean;
        }
    }
    return centered;
}

//=============================================================================================================
/**
 * Standard normal deviate from the raw mt19937 stream via Box-Muller, identical on every standard library.
 */
double gaussian(std::mt19937& gen)
{
    const double u1 = (static_cast<double>(gen()) + 0.5) / 4294967296.0;
    const double u2 = (static_cast<double>(gen()) + 0.5) / 4294967296.0;
    return std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * kPi * u2);
}

//=============================================================================================================

Matrix<double> noise(std::mt19937& gen, int rows, int cols)
{
    Matrix<double> m(rows, cols);
    for (int j = 0; j < cols; ++j) {
        for (int i = 0; i < rows; ++i) {
            m[i, j] = gaussian(gen);
        }
    }
    return m;
}

//=============================================================================================================

Vector<double> row_values(MatrixView<const double> matrix, std::size_t row)
{
    Vector<double> values(matrix.extent(1));
    for (std::size_t t = 0; t < values.size(); ++t) {
        values[t] = matrix[row, t];
    }
    return values;
}

//=============================================================================================================

Vector<double> unit_column(MatrixView<const double> matrix, std::size_t column)
{
    Vector<double> v(matrix.extent(0));
    for (std::size_t ch = 0; ch < v.size(); ++ch) {
        v[ch] = matrix[ch, column];
    }
    return v / v.norm();
}

//=============================================================================================================

double correlation(Vector<double> x, Vector<double> y)
{
    for (auto* values : {&x, &y}) {
        auto samples = values->view();
        const auto mean = std::accumulate(samples.begin(), samples.end(), 0.0) / static_cast<double>(samples.size());
        for (auto& sample : samples) {
            sample -= mean;
        }
    }
    return linalg::dot(x.view(), y.view()) / (x.norm() * y.norm());
}

//=============================================================================================================

bool expect(bool condition, std::string_view what)
{
    std::println("{} {}", condition ? "  ok  " : "  FAIL", what);
    return condition;
}

//=============================================================================================================
/** Draws @p panel into @p figure with its top-left corner at (@p x, @p y); the figure grows to hold it. */
void place(viz::DisplayList& figure, const viz::DisplayList& panel, double x, double y)
{
    figure.width = std::max(figure.width, x + panel.width);
    figure.height = std::max(figure.height, y + panel.height);
    figure.background = figure.background ? figure.background : panel.background;
    const viz::Affine2D shift = viz::Affine2D::translation(x, y);
    figure.commands.reserve(figure.commands.size() + panel.commands.size());
    for (viz::Command command : panel.commands) {
        command.transform = command.transform * shift;
        for (viz::Clip& clip : command.clips) {
            clip.transform = clip.transform * shift;
        }
        figure.commands.push_back(std::move(command));
    }
}

//=============================================================================================================
/** @return @p v of unit length, with the sign that makes its dot product with @p reference positive. */
Vector<double> aligned_unit(const Vector<double>& v, const Vector<double>& reference)
{
    return linalg::dot(v.view(), reference.view()) < 0.0 ? -v : v;
}

//=============================================================================================================
/** One bar per channel of a spatial pattern. */
struct BarSeries
{
    std::string label;
    viz::Color color;
    Vector<double> values;
};

//=============================================================================================================
/** Grouped bars, one group per channel, with a value axis, a zero line and a legend. */
viz::DisplayList bar_panel(const std::string& title, const std::vector<BarSeries>& series, double width, double height,
                           const viz::TextMetrics& metrics, const viz::Font& font)
{
    const double line = metrics.height(font);
    const double left = 56.0;
    const double top = 3.0 * line + 22.0;
    const double plotWidth = width - left - 12.0;
    const double plotHeight = height - top - 2.0 * line - 20.0;
    const auto groups = static_cast<std::size_t>(series.front().values.size());
    double lo = 0.0;
    double hi = 0.0;
    for (const BarSeries& s : series) {
        lo = std::min(lo, std::ranges::min(s.values.view()));
        hi = std::max(hi, std::ranges::max(s.values.view()));
    }
    const double pad = 0.08 * (hi - lo);
    lo = lo < 0.0 ? lo - pad : 0.0;
    hi += pad;
    const auto yOf = [&](double v) {
        return top + (hi - v) / (hi - lo) * plotHeight;
    };

    viz::Canvas canvas(width, height, viz::Color::white());
    canvas.set_antialiasing(true);
    viz::Font titleFont = font;
    titleFont.pixel_size *= 1.25;
    titleFont.bold = true;
    canvas.set_font(titleFont);
    canvas.set_pen(viz::Color{51, 51, 51});
    canvas.draw_text(viz::Rect{0, 4, width, 1.5 * line}, viz::Align::Center, title);
    canvas.set_font(font);
    for (const double tick : viz::nice_ticks(lo, hi, 6)) {
        const double y = yOf(tick);
        canvas.set_pen(viz::Pen{{225, 225, 225}, 1});
        canvas.draw_line({left, y}, {left + plotWidth, y});
        canvas.set_pen(viz::Color{51, 51, 51});
        canvas.draw_text(viz::Rect{0, y - line, left - 8, 2 * line}, viz::Align::Right | viz::Align::VCenter, viz::tick_label(tick));
    }
    const double groupWidth = plotWidth / static_cast<double>(groups);
    const double barWidth = 0.7 * groupWidth / static_cast<double>(series.size());
    for (std::size_t g = 0; g < groups; ++g) {
        const double groupLeft = left + static_cast<double>(g) * groupWidth;
        for (std::size_t s = 0; s < series.size(); ++s) {
            const double x = groupLeft + 0.15 * groupWidth + static_cast<double>(s) * barWidth;
            const double y0 = yOf(0.0);
            const double y1 = yOf(series[s].values[g]);
            canvas.fill_rect(viz::Rect{x, std::min(y0, y1), barWidth - 2.0, std::fabs(y1 - y0)}, viz::Brush::solid(series[s].color));
        }
        canvas.set_pen(viz::Color{51, 51, 51});
        canvas.draw_text(viz::Rect{groupLeft, top + plotHeight + 6, groupWidth, line}, viz::Align::HCenter | viz::Align::Top,
                         std::format("ch {}", g));
    }
    canvas.set_pen(viz::Color{51, 51, 51});
    canvas.draw_line({left, yOf(0.0)}, {left + plotWidth, yOf(0.0)});
    canvas.draw_text(viz::Rect{left, height - line - 4, plotWidth, line}, viz::Align::Center, "channel");
    double legendX = left;
    for (const BarSeries& s : series) { // legend row between title and axes
        const double y = 1.5 * line + 12.0;
        canvas.fill_rect(viz::Rect{legendX, y + 2, 12, line - 4}, viz::Brush::solid(s.color));
        canvas.draw_text(viz::Rect{legendX + 18, y, 200, line}, viz::Align::Left | viz::Align::VCenter, s.label);
        legendX += 18 + metrics.advance(font, s.label) + 24;
    }
    canvas.set_pen(viz::Pen{{136, 136, 136}, 1});
    canvas.draw_rect(viz::Rect{left, top, plotWidth, plotHeight});
    return canvas.take();
}

//=============================================================================================================
/** A line chart of the first @p samples of each of @p series (label, values at kSFreq), the first solid, the others dashed. */
viz::DisplayList trace_chart(const std::string& title, const std::vector<std::pair<std::string, Vector<double>>>& series, int samples,
                             double width, double height, const viz::TextMetrics& metrics, const viz::Font& font)
{
    static constexpr std::array<viz::Color, 2> kColors = {viz::Color{70, 130, 180}, viz::Color{200, 60, 40}};
    viz::LineChart chart;
    chart.set_title(title);
    chart.set_x_label("time (s)");
    std::vector<double> t(static_cast<std::size_t>(samples));
    for (int i = 0; i < samples; ++i) {
        t[static_cast<std::size_t>(i)] = i / kSFreq;
    }
    for (std::size_t s = 0; s < series.size(); ++s) {
        const std::vector<double> y(series[s].second.data_handle(), series[s].second.data_handle() + samples);
        chart.add_series(t, y, series[s].first, kColors[s % kColors.size()], s == 0 ? viz::LineStyle::Solid : viz::LineStyle::Dash);
    }
    return chart.render(width, height, metrics, font);
}

} // namespace

//=============================================================================================================
// MAIN
//=============================================================================================================

int main()
{
    std::seed_seq seed{7}; // fixed on purpose: the checks below need reproducible data
    std::mt19937 gen(seed);
    bool ok = true;

    Matrix<double> mixing(4, 4); // channels x sources
    constexpr double weights[4][4] = {{1.0, 0.4, 0.2, 0.1}, {0.3, 1.0, 0.5, 0.2}, {0.2, 0.3, 1.0, 0.4}, {0.1, 0.2, 0.3, 1.0}};
    for (std::size_t ch = 0; ch < 4; ++ch) {
        for (std::size_t source = 0; source < 4; ++source) {
            mixing[ch, source] = weights[ch][source];
        }
    }

    // CSP: source 0 is strong in class 0, source 1 is strong in class 1
    std::vector<Matrix<double>> cspEpochs;
    std::array<int, 40> classes{};
    for (int e = 0; e < 40; ++e) {
        classes[e] = e % 2;
        Matrix<double> sources = noise(gen, 4, 200);
        for (std::size_t t = 0; t < sources.extent(1); ++t) {
            sources[classes[e], t] *= 4.0;
        }
        cspEpochs.push_back(mixing * sources);
    }

    //! [cluster_trials]
    // One row per trial, one log mean-square feature per channel. No labels or fitted spatial filters.
    mne::Matrix<double> logPower(cspEpochs.size(), mixing.extent(0));
    for (std::size_t i = 0; i < cspEpochs.size(); ++i) {
        const auto& epoch = cspEpochs[i];
        for (std::size_t channel = 0; channel < epoch.extent(0); ++channel) {
            double power = 0;
            for (std::size_t t = 0; t < epoch.extent(1); ++t) {
                power += epoch[channel, t] * epoch[channel, t];
            }
            logPower[i, channel] = std::log(power / static_cast<double>(epoch.extent(1)));
        }
    }
    KMeans clustering(KMeansDistance::SquaredEuclidean, KMeansStart::Sample, 5);
    clustering.seed(7);
    mne::Vector<int> groups;
    mne::Matrix<double> centroids, distances;
    mne::Vector<double> sums;
    const bool clustered = clustering.calculate(logPower, 2, groups, centroids, sums, distances);
    //! [cluster_trials]
    // Cluster IDs have no intrinsic order. Compare the partition, not the numeric labels.
    bool samePartition = clustered && groups.size() == static_cast<std::size_t>(classes.size());
    for (std::size_t i = 0; samePartition && i < classes.size(); ++i) {
        samePartition = (groups[i] == groups[0]) == (classes[i] == classes[0]);
    }
    ok &= expect(samePartition, "K-means recovers both simulated conditions from unlabelled channel powers");

    //! [csp_fit_transform]
    CSP csp(2); // one filter per class
    csp.fit(cspEpochs, classes);
    const Matrix<double> cspFeatures = csp.transform(cspEpochs); // epochs x components, log band power
    //! [csp_fit_transform]
    // Which component favours which class depends on the eigenvector order; score both assignments
    int agree = 0;
    for (int e = 0; e < 40; ++e) {
        agree += (cspFeatures[e, 0] > cspFeatures[e, 1]) == (classes[e] == 1);
    }
    const int cspCorrect = std::max(agree, 40 - agree);
    ok &= expect(csp.isFitted() && cspFeatures.extent(0) == 40 && cspFeatures.extent(1) == 2 && cspCorrect == 40,
                 std::format("CSP log-power features separate {} of 40 epochs", cspCorrect));

    // Classify the last two trials before using their cue labels for supervised adaptation.
    //! [riemannian_mdm]
    std::vector<mne::Matrix<double>> covariances;
    std::vector<MatrixView<const double>> trials;
    covariances.reserve(cspEpochs.size());
    trials.reserve(cspEpochs.size());
    for (const auto& epoch : cspEpochs) {
        const auto X = centered_epoch(epoch);
        const double n = static_cast<double>(epoch.extent(1));
        covariances.push_back(X * X.T() / (n - 1));
        trials.push_back(covariances.back().view());
    }
    RiemannianMDM baseline;
    baseline.fit(std::span(trials).first(38), {classes.data(), 38});
    RiemannianMDM adaptive = baseline;
    for (int trial = 38; trial < 40; ++trial) {
        const auto covariance = trials[static_cast<std::size_t>(trial)];
        const int frozenLabel = baseline.predict(covariance);
        const int adaptiveLabel = adaptive.predict(covariance);
        ok &= expect(frozenLabel == classes[trial] && adaptiveLabel == classes[trial],
                     std::format("Riemannian MDM identifies held-out trial {}", trial));
        adaptive.updateSupervised(covariance, classes[trial], 0.1);
    }
    //! [riemannian_mdm]

    // scikit-learn: cross_val_score(make_pipeline(StandardScaler(), RidgeClassifierCV(alphas)), x, y, cv=StratifiedKFold(5, shuffle=True, random_state=0))
    //! [ridge_cross_validation]
    Matrix<float> x(covariances.size(), covariances.front().size()); // trials x features: every entry of the covariances
    for (std::size_t trial = 0; trial < x.extent(0); ++trial) {
        for (std::size_t feature = 0; feature < x.extent(1); ++feature) {
            x[trial, feature] = static_cast<float>(covariances[trial].data_handle()[feature]);
        }
    }
    const std::vector<int> y(classes.begin(), classes.end());
    const std::vector<int> folds = stratified_folds(y, 5, 0).value();
    const auto decoded = cross_validate_ridge_classifier(x, y, folds, std::array{1.0, 10.0, 100.0, 1000.0});
    if (decoded) {
        std::println("Ridge classifier: {:.0f} % +- {:.0f} % of the held-out trials, chance is 50 %", 100.0 * decoded->mean(), 100.0 * decoded->standard_deviation());
    }
    //! [ridge_cross_validation]
    ok &= expect(decoded && decoded->mean() > 0.8, "The ridge classifier tells held-out trials apart");

    // SPoC: the variance of source 2 tracks a continuous target
    std::vector<Matrix<double>> spocEpochs;
    std::array<double, 40> target{};
    for (int e = 0; e < 40; ++e) {
        target[e] = 1.0 + 3.0 * (e % 8) / 7.0;
        Matrix<double> sources = noise(gen, 4, 200);
        for (std::size_t t = 0; t < sources.extent(1); ++t) {
            sources[2, t] *= target[e];
        }
        spocEpochs.push_back(mixing * sources);
    }

    //! [spoc_fit_transform]
    SPoC spoc(1);
    spoc.fit(spocEpochs, target);
    const Matrix<double> spocFeatures = spoc.transform(spocEpochs); // epochs x 1, log band power
    //! [spoc_fit_transform]
    Vector<double> logTarget(target.size()), logFeatures(target.size());
    for (std::size_t i = 0; i < target.size(); ++i) {
        logTarget[i] = std::log(target[i]);
        logFeatures[i] = spocFeatures[i, 0];
    }
    const double spocCorr = correlation(logFeatures, logTarget);
    ok &= expect(std::fabs(spocCorr) > 0.9, std::format("SPoC power follows log(target): |r| {:g} > 0.9", std::fabs(spocCorr)));

    // SSD: source 3 is a 10 Hz rhythm, the others are broadband
    Matrix<double> ssdSources = noise(gen, 4, 4000);
    for (std::size_t t = 0; t < ssdSources.extent(1); ++t) {
        ssdSources[3, t] = 3.0 * std::sin(2.0 * kPi * 10.0 * static_cast<double>(t) / kSFreq) + 0.3 * ssdSources[3, t];
    }
    const auto continuous = mixing * ssdSources;

    //! [ssd_fit_transform]
    SSD ssd(2);
    ssd.fit(continuous, kSFreq, 8.0, 12.0, 3.0, 20.0); // signal band, surrounding reference band
    const auto rhythm = ssd.transform(continuous);     // components x samples, strongest SNR first
    //! [ssd_fit_transform]
    auto recovered = row_values(rhythm, 0);
    const auto planted = row_values(ssdSources, 3);
    const double ssdCorr = std::fabs(correlation(recovered, planted));
    ok &= expect(ssdCorr > 0.9 && ssd.eigenvalues()[0] > ssd.eigenvalues()[1],
                 std::format("SSD component 0 recovers the 10 Hz source: |r| {:g} > 0.9", ssdCorr));

    // Save the CSP and the SSD as MNE-Python saves them (HDF5 through h5io) and read them back
    const TemporaryDirectory dir("ex_decoding");
    //! [decoder_files]
    const std::filesystem::path cspFile = dir.file_path("csp.h5");
    const Expected<void> cspSaved = write_csp(cspFile, csp); // mne.decoding.read_csp() loads it
    const Expected<CSP> cspLoaded = read_csp(cspFile);       // and read_csp() loads what CSP.save() wrote
    const std::filesystem::path ssdFile = dir.file_path("ssd.h5");
    const Expected<void> ssdSaved = write_ssd(ssdFile, ssd);
    const Expected<SSD> ssdLoaded = read_ssd(ssdFile);
    //! [decoder_files]
    ok &= expect(cspSaved && cspLoaded && (cspLoaded->transform(cspEpochs) - cspFeatures).norm() <= 1e-12 * cspFeatures.norm(), "CSP read back from its HDF5 file transforms as before");
    ok &= expect(ssdSaved && ssdLoaded && (ssdLoaded->transform(continuous) - rhythm).norm() <= 1e-12 * rhythm.norm(), "SSD read back from its HDF5 file transforms as before");

    // The file is plain HDF5: h5io stores the CSP's attributes as members "key_<name>" of the group "mnepython"
    //! [hdf5_inspect]
    const Expected<HDF5File> file = HDF5File::open(cspFile);
    const Expected<HDF5Dataset> stored = file ? file->root().dataset("mnepython/key_filters_") : Expected<HDF5Dataset>(std::unexpected(file.error()));
    const Expected<HDF5Value> filters = stored ? stored->read() : Expected<HDF5Value>(std::unexpected(stored.error()));
    if (filters) {
        std::println("filters_ in {}: {} of shape {} x {}", utf8_from_path(cspFile.filename()), filters->datatype().description(), filters->shape()[0], filters->shape()[1]);
    }
    //! [hdf5_inspect]
    const auto& fitted = csp.allFilters();
    bool identical = filters && filters->shape() == std::vector<std::uint64_t>{fitted.extent(0), fitted.extent(1)};
    if (identical) {
        const auto values = filters->toDoubles();
        identical = values && values->size() == fitted.size();
        for (std::size_t row = 0; identical && row < fitted.extent(0); ++row) {
            for (std::size_t col = 0; identical && col < fitted.extent(1); ++col) {
                identical = std::bit_cast<std::uint64_t>((*values)[row * fitted.extent(1) + col]) == std::bit_cast<std::uint64_t>(fitted[row, col]);
            }
        }
    }
    ok &= expect(identical, "the HDF5 dataset holds the CSP's filters bit for bit");

    // ICA labelling: blink-like, heartbeat-like, white (muscle-like) and slow (brain-like) components
    const int n = 2000;
    Matrix<double> eog(1, n), ecg(1, n), icaSources(4, n);
    const Matrix<double> white = noise(gen, 3, n);
    for (int t = 0; t < n; ++t) {
        eog[0, t] = std::exp(-std::pow(std::fmod(t, 400.0) - 200.0, 2) / 200.0);
        ecg[0, t] = std::exp(-std::pow(std::fmod(t, 170.0) - 85.0, 2) / 8.0);
        icaSources[0, t] = eog[0, t] + 0.05 * white[0, t];
        icaSources[1, t] = ecg[0, t] + 0.05 * white[1, t];
        icaSources[2, t] = white[2, t];
        icaSources[3, t] = std::sin(2.0 * kPi * 6.0 * t / kSFreq);
    }

    //! [ica_label_classify]
    const ICALabel labels = ICALabel::classify(icaSources, eog, ecg, kSFreq);
    const std::vector<int> reject = labels.artifactComponents(); // indices to drop before back-projection
    for (std::size_t k = 0; k < labels.size(); ++k) {
        std::println("component {} {} confidence {:g}", k, ICALabel::labelToString(labels.labels()[k]), labels.confidences()[k]);
    }
    //! [ica_label_classify]
    ok &= expect(labels.size() == 4 && labels.labels()[0] == ICAComponentLabel::Eog && labels.labels()[1] == ICAComponentLabel::Ecg && labels.labels()[2] == ICAComponentLabel::Muscle && labels.labels()[3] == ICAComponentLabel::Brain,
                 "ICA labels: EOG, ECG, muscle, brain");
    ok &= expect(reject == std::vector<int>({0, 1, 2}), "components 0-2 are rejected");

    //! [decoding_figures]
    const viz::FontTextMetrics metrics(viz::FontLibrary::shared());
    const viz::Font font{"", 0.0, 13.0};
    const viz::Color truthColor{160, 160, 160};
    const viz::Color estimateColor{70, 130, 180};

    // Compare sensor patterns with the known mixing columns of the simulated sources.
    viz::DisplayList patterns;
    const std::array truths{unit_column(mixing, 0), unit_column(mixing, 1)};
    for (std::size_t k = 0; k < std::min<std::size_t>(2, csp.patterns().extent(1)); ++k) {
        const auto pattern = unit_column(csp.patterns(), k);
        const auto source = std::fabs(linalg::dot(pattern.view(), truths[0].view())) >= std::fabs(linalg::dot(pattern.view(), truths[1].view())) ? 0 : 1;
        const auto& truth = truths[source];
        place(patterns,
              bar_panel(std::format("CSP component {} vs source {}", k, source),
                        {{"true mixing", truthColor, truth}, {"CSP pattern", estimateColor, aligned_unit(pattern, truth)}}, 380, 460, metrics, font),
              380.0 * static_cast<double>(k), 0.0);
    }
    if (spoc.patterns().extent(1) > 0) {
        const Vector<double> truth = unit_column(mixing, 2);
        place(patterns,
              bar_panel("SPoC component 0 vs source 2", {{"true mixing", truthColor, truth}, {"SPoC pattern", estimateColor, aligned_unit(unit_column(spoc.patterns(), 0), truth)}},
                        380, 460, metrics, font),
              760.0, 0.0);
    }
    viz::FigureWriter::save(patterns, "patterns",
                            "Spatial patterns (blue) of the two CSP components and of the SPoC component next to the true mixing columns "
                            "(grey) of the sources they were built to find, each scaled to unit length; the CSP patterns are the "
                            "pseudoinverse of the two kept filters only, so they approximate the mixing columns less closely.");

    // The labelled ICA components with the EOG and ECG references they were matched to, first 4 s
    constexpr int kShown = 800;
    viz::DisplayList components;
    for (std::size_t k = 0; k < std::min<std::size_t>(labels.size(), 4); ++k) {
        const ICAComponentLabel label = labels.labels()[k];
        if (k >= icaSources.extent(0)) {
            continue;
        }
        std::vector<std::pair<std::string, Vector<double>>> series{{std::format("component {}", k), row_values(icaSources, k)}};
        if (label == ICAComponentLabel::Eog) {
            series.emplace_back("EOG reference", row_values(eog, 0));
        } else if (label == ICAComponentLabel::Ecg) {
            series.emplace_back("ECG reference", row_values(ecg, 0));
        }
        const std::size_t row = k / 2;
        const std::size_t column = k % 2;
        place(components,
              trace_chart(std::format("component {}: {} ({:.0f} % confidence)", k, ICALabel::labelToString(label),
                                      100.0 * labels.confidences()[k]),
                          series, kShown, 560, 240, metrics, font),
              560.0 * static_cast<double>(column), 240.0 * static_cast<double>(row));
    }
    viz::FigureWriter::save(components, "ica_labels",
                            "The four ICA components with the label and confidence the classifier gave them; the EOG and ECG reference "
                            "channels (red dashed) lie on the components labelled ocular and cardiac.");

    // SSD: the strongest component against the planted 10 Hz rhythm, scaled by least squares (sign and amplitude are free)
    recovered *= linalg::dot(recovered.view(), planted.view()) / linalg::dot(recovered.view(), recovered.view());
    viz::FigureWriter::save(trace_chart("SSD component 0 vs planted 10 Hz source", {{"planted source 3", planted}, {"SSD component 0, scaled", recovered}}, 400,
                                        900, 460, metrics, font),
                            "ssd_component",
                            std::format("The first 2 s of the SSD component with the best 8-12 Hz signal-to-noise ratio (red dashed) on the 10 Hz "
                                        "source planted in the mixture (blue); correlation |r| = {:.3f}.",
                                        ssdCorr));
    //! [decoding_figures]

    std::println("{}", ok ? "All decoding checks passed." : "Decoding checks FAILED.");
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
