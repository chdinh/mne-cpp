//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     test_label_time_course.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.3.0
 * @date     May, 2026
 * @brief    Tests for LabelTimeCourse against the closed form of mne.extract_label_time_course: sources whose normals
 *           point alternately out of and into the cortex, carrying the same signal with the sign of their normal.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "../common/mne_test.h"
#include <mne/inv/label_time_course.h>
#include <mne/inv/source_estimate.h>
#include <mne/core/constants.h>
#include <mne/fs/label.h>
#include <mne/fwd/source_space/source_space_hemisphere.h>
#include <mne/fwd/source_space/source_spaces.h>

//=============================================================================================================
// EIGEN INCLUDES
//=============================================================================================================

#include <Eigen/Core>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <vector>
#include <string>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;
using namespace Eigen;

//=============================================================================================================

namespace
{

constexpr int kSources = 20;

/** @return A hemisphere of kSources sources, all used; the normal of an odd vertex points along -z, else along +z. */
SourceSpaceHemisphere hemisphere(int id)
{
    SourceSpaceHemisphere h;
    h.id = id;
    h.np = kSources;
    h.nuse = kSources;
    h.rr = SourceSpaceHemisphere::PointsT::Zero(kSources, 3);
    h.nn = SourceSpaceHemisphere::NormalsT::Zero(kSources, 3);
    for (int v = 0; v < kSources; ++v) {
        h.nn(v, 2) = v % 2 == 0 ? 1.0F : -1.0F;
        h.vertno.emplace_back(v);
    }
    h.inuse = VectorXi::Ones(kSources);
    return h;
}

Label label_of(int first, int count, int hemi, const std::string& name)
{
    Label label;
    label.vertices = VectorXi::LinSpaced(count, first, first + count - 1);
    label.pos = MatrixX3f::Zero(count, 3);
    label.values = VectorXd::Ones(count);
    label.hemi = hemi;
    label.name = name;
    return label;
}

} // namespace

//=============================================================================================================

class TestLabelTimeCourse
{
public:
    void initTestCase();
    void testModes();
    void testRightHemisphere();
    void testSignFlip();
    void testEmptyLabel();
    void testRefused();

private:
    SourceSpaces m_src;
    SourceEstimate m_stc;
    RowVectorXd m_signal;
    std::vector<Label> m_labels;
};

//=============================================================================================================

void TestLabelTimeCourse::initTestCase()
{
    m_src.append(hemisphere(FIFFV_MNE_SURF_LEFT_HEMI));
    m_src.append(hemisphere(FIFFV_MNE_SURF_RIGHT_HEMI));

    // Every source carries the signal with the sign of its normal: the mean cancels, the flipped mean does not
    const int nTimes = 50;
    m_signal = RowVectorXd::LinSpaced(nTimes, -1.0, 2.0).array().sin();
    m_stc.data = MatrixXd::Zero(2 * kSources, nTimes);
    for (int r = 0; r < 2 * kSources; ++r) {
        m_stc.data.row(r) = ((r % kSources) % 2 == 0 ? 1.0 : -1.0) * m_signal;
    }
    std::vector<VertexIndex> vertices = index_range<VertexIndex>(kSources);
    vertices.insert(vertices.end(), vertices.begin(), vertices.end());
    m_stc.vertices = vertices;
    m_stc.tmin = 0.0f;
    m_stc.tstep = 0.001f;
    m_stc.times = RowVectorXf::LinSpaced(nTimes, 0.0f, 0.049f);

    // Vertices 0-4: three outward normals, two inward; 10-17 four of each, 3-7 three inward, two outward
    m_labels = {label_of(0, 5, 0, "first"), label_of(3, 5, 0, "second")};
}

//=============================================================================================================

void TestLabelTimeCourse::testModes()
{
    const Expected<MatrixXd> mean = LabelTimeCourse::extract(m_stc, m_labels, m_src, "mean");
    MNE_VERIFY(mean.has_value());
    MNE_COMPARE(mean->rows(), 2);
    // mean: (3 - 2) / 5 of the signal for the first label, (2 - 3) / 5 for the second
    MNE_VERIFY((mean->row(0) - m_signal / 5.0).cwiseAbs().maxCoeff() < 1e-12);
    MNE_VERIFY((mean->row(1) + m_signal / 5.0).cwiseAbs().maxCoeff() < 1e-12);

    // mean_flip: the flips follow the normals, oriented to the majority, so the signal comes back whole - signed by
    // the side most normals of the label point to
    const Expected<MatrixXd> meanFlip = LabelTimeCourse::extract(m_stc, m_labels, m_src, "mean_flip");
    MNE_VERIFY(meanFlip.has_value());
    MNE_VERIFY((meanFlip->row(0) - m_signal).cwiseAbs().maxCoeff() < 1e-12);
    MNE_VERIFY((meanFlip->row(1) + m_signal).cwiseAbs().maxCoeff() < 1e-12);
    const Expected<MatrixXd> automatic = LabelTimeCourse::extract(m_stc, m_labels, m_src);
    MNE_VERIFY(automatic.has_value() && *automatic == *meanFlip);

    // pca_flip of rank-one data: the signal itself (norm of the singular values over sqrt(n) = |signal|)
    const Expected<MatrixXd> pcaFlip = LabelTimeCourse::extract(m_stc, m_labels, m_src, "pca_flip");
    MNE_VERIFY(pcaFlip.has_value());
    MNE_VERIFY((pcaFlip->row(0) - m_signal).cwiseAbs().maxCoeff() < 1e-12);
    MNE_VERIFY((pcaFlip->row(1) + m_signal).cwiseAbs().maxCoeff() < 1e-12);

    // max: the largest absolute value, unsigned as in MNE-Python
    const Expected<MatrixXd> max = LabelTimeCourse::extract(m_stc, m_labels, m_src, "max");
    MNE_VERIFY(max.has_value());
    MNE_VERIFY((max->row(0) - m_signal.cwiseAbs()).cwiseAbs().maxCoeff() < 1e-12);
}

//=============================================================================================================

void TestLabelTimeCourse::testRightHemisphere()
{
    // A label of the right hemisphere reads the rows after the left hemisphere's
    MatrixXd data = m_stc.data;
    data.bottomRows(kSources) *= 3.0;
    SourceEstimate stc = m_stc;
    stc.data = data;
    const Expected<MatrixXd> tc = LabelTimeCourse::extract(stc, {label_of(0, 5, 0, "lh"), label_of(0, 5, 1, "rh")}, m_src, "mean_flip");
    MNE_VERIFY(tc.has_value());
    MNE_VERIFY((tc->row(0) - m_signal).cwiseAbs().maxCoeff() < 1e-12);
    MNE_VERIFY((tc->row(1) - 3.0 * m_signal).cwiseAbs().maxCoeff() < 1e-12);
}

//=============================================================================================================

void TestLabelTimeCourse::testSignFlip()
{
    const VectorXd flip = LabelTimeCourse::signFlip(m_labels[0], m_src);
    MNE_COMPARE(flip.size(), 5);
    MNE_COMPARE(flip, (VectorXd(5) << 1, -1, 1, -1, 1).finished());
    // The majority points inward: the inward normals get +1
    const VectorXd inward = LabelTimeCourse::signFlip(m_labels[1], m_src);
    MNE_COMPARE(inward, (VectorXd(5) << 1, -1, 1, -1, 1).finished());
    MNE_COMPARE(LabelTimeCourse::signFlip(label_of(100, 3, 0, "outside"), m_src).size(), 0);
}

//=============================================================================================================

void TestLabelTimeCourse::testEmptyLabel()
{
    const std::vector<Label> labels{m_labels[0], label_of(100, 3, 0, "outside")};
    MNE_VERIFY(!LabelTimeCourse::extract(m_stc, labels, m_src, "mean").has_value());
    const Expected<MatrixXd> allowed = LabelTimeCourse::extract(m_stc, labels, m_src, "mean", true);
    MNE_VERIFY(allowed.has_value());
    MNE_COMPARE(allowed->rows(), 2);
    MNE_COMPARE(allowed->row(1).norm(), 0.0);
}

//=============================================================================================================

void TestLabelTimeCourse::testRefused()
{
    MNE_VERIFY(!LabelTimeCourse::extract(m_stc, m_labels, m_src, "median").has_value());
    SourceEstimate fewer = m_stc;
    fewer.data = m_stc.data.topRows(kSources);
    fewer.vertices.resize(kSources);
    MNE_VERIFY(!LabelTimeCourse::extract(fewer, m_labels, m_src, "mean").has_value());
}

//=============================================================================================================

MNE_TEST_MAIN(TestLabelTimeCourse, MNE_TEST(testModes), MNE_TEST(testRightHemisphere), MNE_TEST(testSignFlip), MNE_TEST(testEmptyLabel), MNE_TEST(testRefused))
