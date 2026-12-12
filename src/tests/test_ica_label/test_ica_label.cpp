//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     test_ica_label.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.3.0
 * @date     May, 2026
 * @brief    Tests for ICALabel (ICA component auto-classification).
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "../common/mne_test.h"
#include <mne/ml/decoding/ica_label.h>

//=============================================================================================================
// EIGEN INCLUDES
//=============================================================================================================

#include <Eigen/Core>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <cmath>
#include <random>
#include <numbers>
#include <format>
#include <vector>
#include <string>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;
using namespace Eigen;

//=============================================================================================================

class TestICALabel
{
public:
    void initTestCase();
    void testEmptyInput();
    void testEogDetection();
    void testEcgDetection();
    void testBrainDefault();
    void testArtifactComponents();
    void testMaxAbsCorrelation();
    void testMuscleScore();
    void testLabelToString();
    void testNoReferences();
    void testMultipleArtifacts();
    void cleanupTestCase();

private:
    MatrixXd m_sources;
    MatrixXd m_eogRef;
    MatrixXd m_ecgRef;
    double m_sFreq;
};

//=============================================================================================================

void TestICALabel::initTestCase()
{
    m_sFreq = 250.0;
    int nSamples = 500;

    std::mt19937 gen(42);
    std::normal_distribution<double> noise(0.0, 0.1);

    // Component 0: brain-like (10 Hz alpha)
    // Component 1: EOG-like (correlated with EOG ref)
    // Component 2: ECG-like (correlated with ECG ref)
    m_sources = MatrixXd(3, nSamples);

    // EOG reference signal
    m_eogRef = MatrixXd(1, nSamples);
    // ECG reference signal
    m_ecgRef = MatrixXd(1, nSamples);

    for (int t = 0; t < nSamples; ++t) {
        double time = static_cast<double>(t) / m_sFreq;
        // Brain component: 10 Hz sine
        m_sources(0, t) = std::sin(2.0 * std::numbers::pi * 10.0 * time) + noise(gen);
        // EOG reference
        m_eogRef(0, t) = std::sin(2.0 * std::numbers::pi * 0.5 * time) + noise(gen) * 0.1;
        // EOG-like component (highly correlated)
        m_sources(1, t) = m_eogRef(0, t) * 2.0 + noise(gen) * 0.05;
        // ECG reference
        m_ecgRef(0, t) = std::sin(2.0 * std::numbers::pi * 1.2 * time) + noise(gen) * 0.1;
        // ECG-like component
        m_sources(2, t) = m_ecgRef(0, t) * 1.5 + noise(gen) * 0.05;
    }
}

//=============================================================================================================

void TestICALabel::testEmptyInput()
{
    MatrixXd empty;
    const ICALabel labels = ICALabel::classify(empty, m_eogRef, m_ecgRef, m_sFreq);
    MNE_COMPARE(labels.size(), std::size_t(0));
    MNE_VERIFY(labels.artifactComponents().empty());
}

//=============================================================================================================

void TestICALabel::testEogDetection()
{
    const ICALabel labels = ICALabel::classify(m_sources, m_eogRef, m_ecgRef, m_sFreq);
    MNE_COMPARE(labels.size(), std::size_t(3));

    // Component 1 should be classified as EOG
    MNE_COMPARE(labels.labels()[1], ICAComponentLabel::Eog);
    MNE_VERIFY(labels.confidences()[1] > 0.3);
}

//=============================================================================================================

void TestICALabel::testEcgDetection()
{
    const ICALabel labels = ICALabel::classify(m_sources, m_eogRef, m_ecgRef, m_sFreq);

    // Component 2 should be classified as ECG
    MNE_COMPARE(labels.labels()[2], ICAComponentLabel::Ecg);
    MNE_VERIFY(labels.confidences()[2] > 0.3);
}

//=============================================================================================================

void TestICALabel::testBrainDefault()
{
    const ICALabel labels = ICALabel::classify(m_sources, m_eogRef, m_ecgRef, m_sFreq);

    // Component 0 (10 Hz alpha) should be brain
    MNE_COMPARE(labels.labels()[0], ICAComponentLabel::Brain);
}

//=============================================================================================================

void TestICALabel::testArtifactComponents()
{
    const ICALabel labels = ICALabel::classify(m_sources, m_eogRef, m_ecgRef, m_sFreq);
    const std::vector<int> artifacts = labels.artifactComponents();

    // Should find components 1 (EOG) and 2 (ECG) as artifacts
    MNE_COMPARE(artifacts, std::vector<int>({1, 2}));
}

//=============================================================================================================

void TestICALabel::testMaxAbsCorrelation()
{
    VectorXd a(100), b(100);
    for (int i = 0; i < 100; ++i) {
        a[i] = std::sin(2.0 * std::numbers::pi * i / 100.0);
        b[i] = a[i] * 2.0 + 0.01;
    }

    MatrixXd ref(1, 100);
    ref.row(0) = b.transpose();

    double corr = ICALabel::maxAbsCorrelation(a, ref);
    MNE_VERIFY2(corr > 0.99, std::format("Correlation {} < 0.99", corr));
}

//=============================================================================================================

void TestICALabel::testMuscleScore()
{
    // Low-frequency signal should have low muscle score
    VectorXd lowFreq(500);
    for (int i = 0; i < 500; ++i)
        lowFreq[i] = std::sin(2.0 * std::numbers::pi * 5.0 * i / 250.0);

    double score = ICALabel::muscleScore(lowFreq, 250.0);
    MNE_VERIFY2(score < 0.5, std::format("Muscle score {} >= 0.5 for low freq", score));
}

//=============================================================================================================

void TestICALabel::testLabelToString()
{
    MNE_COMPARE(ICALabel::labelToString(ICAComponentLabel::Brain), std::string("brain"));
    MNE_COMPARE(ICALabel::labelToString(ICAComponentLabel::Eog), std::string("eog"));
    MNE_COMPARE(ICALabel::labelToString(ICAComponentLabel::Ecg), std::string("ecg"));
    MNE_COMPARE(ICALabel::labelToString(ICAComponentLabel::Muscle), std::string("muscle"));
    MNE_COMPARE(ICALabel::labelToString(ICAComponentLabel::Other), std::string("other"));
}

//=============================================================================================================

void TestICALabel::testNoReferences()
{
    MatrixXd emptyRef;
    const ICALabel labels = ICALabel::classify(m_sources, emptyRef, emptyRef, m_sFreq);

    // Without references, all should be brain or other (no EOG/ECG detection possible)
    for (const ICAComponentLabel label : labels.labels()) {
        MNE_VERIFY(label != ICAComponentLabel::Eog);
        MNE_VERIFY(label != ICAComponentLabel::Ecg);
    }
}

//=============================================================================================================

void TestICALabel::testMultipleArtifacts()
{
    // Create data with 2 EOG components
    MatrixXd sources(4, 500);
    for (int t = 0; t < 500; ++t) {
        double time = static_cast<double>(t) / m_sFreq;
        sources(0, t) = std::sin(2.0 * std::numbers::pi * 10.0 * time); // brain
        sources(1, t) = m_eogRef(0, t) * 3.0;                           // EOG 1
        sources(2, t) = m_eogRef(0, t) * -2.5;                          // EOG 2 (anti-correlated)
        sources(3, t) = m_ecgRef(0, t) * 2.0;                           // ECG
    }

    const ICALabel labels = ICALabel::classify(sources, m_eogRef, m_ecgRef, m_sFreq);
    const std::vector<int> artifacts = labels.artifactComponents();
    MNE_VERIFY(artifacts.size() >= 2u);
}

//=============================================================================================================

void TestICALabel::cleanupTestCase()
{
}

MNE_TEST_MAIN(TestICALabel, MNE_TEST(testEmptyInput), MNE_TEST(testEogDetection), MNE_TEST(testEcgDetection), MNE_TEST(testBrainDefault), MNE_TEST(testArtifactComponents), MNE_TEST(testMaxAbsCorrelation), MNE_TEST(testMuscleScore), MNE_TEST(testLabelToString), MNE_TEST(testNoReferences), MNE_TEST(testMultipleArtifacts))
