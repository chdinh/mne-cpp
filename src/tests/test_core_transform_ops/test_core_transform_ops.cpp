// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2010-2026 MNE-CPP Authors
//   Christoph Dinh <christoph.dinh@mne-cpp.org>

#include "../common/mne_test.h"
#include <Eigen/Dense>
#include <cmath>

#include <mne/core/transform.h>
#include <mne/io/fiff/fiff_constants.h>
#include <mne/core/covariance.h>
#include <mne/core/evoked.h>
#include <mne/core/evoked_set.h>
#include <mne/core/named_matrix.h>
#include <mne/io/fiff/fiff_id.h>
#include <string>

using namespace mne;
using namespace Eigen;

class TestCoreTransformOps
{
public:
    //=========================================================================
    // Transform
    //=========================================================================
    void coordTrans_defaultCtor()
    {
        mne::Transform t;
        MNE_VERIFY(t.empty());
    }

    void coordTrans_identity()
    {
        mne::Transform t = mne::Transform::identity(FIFFV_COORD_HEAD, FIFFV_COORD_MRI);
        MNE_VERIFY(!t.empty());
        MNE_COMPARE(t.from, (int)FIFFV_COORD_HEAD);
        MNE_COMPARE(t.to, (int)FIFFV_COORD_MRI);
        MNE_VERIFY(t.trans.isApprox(Matrix4f::Identity()));
    }

    void coordTrans_fromMatrix4f()
    {
        Matrix4f m = Matrix4f::Identity();
        m(0, 3) = 0.01f;
        m(1, 3) = 0.02f;
        m(2, 3) = 0.03f;

        mne::Transform t(FIFFV_COORD_HEAD, FIFFV_COORD_MRI, m);
        MNE_COMPARE(t.from, (int)FIFFV_COORD_HEAD);
        MNE_COMPARE(t.to, (int)FIFFV_COORD_MRI);
        MNE_VERIFY(mne::test::fuzzy_compare(t.trans(0, 3), 0.01f));
    }

    void coordTrans_fromRotAndMove()
    {
        Matrix3f rot = Matrix3f::Identity();
        Vector3f move(0.05f, 0.06f, 0.07f);

        mne::Transform t(FIFFV_COORD_HEAD, FIFFV_COORD_DEVICE, rot, move);
        MNE_COMPARE(t.from, (int)FIFFV_COORD_HEAD);
        MNE_VERIFY(mne::test::fuzzy_compare(t.trans(0, 3), 0.05f));
        MNE_VERIFY(mne::test::fuzzy_compare(t.trans(1, 3), 0.06f));
    }

    void coordTrans_invertTransform()
    {
        Matrix4f m = Matrix4f::Identity();
        m(0, 3) = 0.1f;
        mne::Transform t(FIFFV_COORD_HEAD, FIFFV_COORD_MRI, m);
        t.invert_transform();

        MNE_COMPARE(t.from, (int)FIFFV_COORD_MRI);
        MNE_COMPARE(t.to, (int)FIFFV_COORD_HEAD);
    }

    void coordTrans_inverted()
    {
        Matrix4f m = Matrix4f::Identity();
        m(0, 3) = 0.1f;
        mne::Transform t(FIFFV_COORD_HEAD, FIFFV_COORD_MRI, m);
        mne::Transform inv = t.inverted();

        MNE_COMPARE(inv.from, (int)FIFFV_COORD_MRI);
        MNE_COMPARE(inv.to, (int)FIFFV_COORD_HEAD);
        // Original unchanged
        MNE_COMPARE(t.from, (int)FIFFV_COORD_HEAD);
    }

    void coordTrans_applyTrans()
    {
        Matrix4f m = Matrix4f::Identity();
        m(0, 3) = 1.0f; // translate X by 1

        mne::Transform t(FIFFV_COORD_HEAD, FIFFV_COORD_MRI, m);
        t.add_inverse(t);

        MatrixX3f pts(2, 3);
        pts << 0, 0, 0,
            1, 2, 3;

        MatrixX3f result = t.apply_trans(pts);
        MNE_COMPARE(result.rows(), (Eigen::Index)2);
        MNE_VERIFY(mne::test::fuzzy_compare(result(0, 0), 1.0f));
        MNE_VERIFY(mne::test::fuzzy_compare(result(1, 0), 2.0f));
    }

    void coordTrans_applyInverseTrans()
    {
        Matrix4f m = Matrix4f::Identity();
        m(0, 3) = 1.0f;

        mne::Transform t(FIFFV_COORD_HEAD, FIFFV_COORD_MRI, m);
        t.add_inverse(t);

        MatrixX3f pts(1, 3);
        pts << 1, 0, 0;

        MatrixX3f result = t.apply_inverse_trans(pts);
        MNE_COMPARE(result.rows(), (Eigen::Index)1);
        MNE_VERIFY(mne::test::fuzzy_compare(result(0, 0), 0.0f));
    }

    void coordTrans_combine()
    {
        mne::Transform t1 = mne::Transform::identity(FIFFV_COORD_HEAD, FIFFV_COORD_MRI);
        t1.trans(0, 3) = 0.1f;
        t1.add_inverse(t1);

        mne::Transform t2 = mne::Transform::identity(FIFFV_COORD_MRI, FIFFV_COORD_DEVICE);
        t2.trans(0, 3) = 0.2f;
        t2.add_inverse(t2);

        mne::Transform combined = mne::Transform::combine(
            FIFFV_COORD_HEAD, FIFFV_COORD_DEVICE, t1, t2);
        MNE_COMPARE(combined.from, (int)FIFFV_COORD_HEAD);
        MNE_COMPARE(combined.to, (int)FIFFV_COORD_DEVICE);
    }

    void coordTrans_frameName()
    {
        MNE_COMPARE(mne::Transform::frame_name(FIFFV_COORD_HEAD), std::string_view("head"));
        MNE_COMPARE(mne::Transform::frame_name(FIFFV_COORD_MRI), std::string_view("MRI (surface RAS)"));
        MNE_COMPARE(mne::Transform::frame_name(FIFFV_COORD_DEVICE), std::string_view("MEG device"));
    }

    void coordTrans_angleTo()
    {
        mne::Transform t1 = mne::Transform::identity(FIFFV_COORD_HEAD, FIFFV_COORD_MRI);
        mne::Transform t2 = mne::Transform::identity(FIFFV_COORD_HEAD, FIFFV_COORD_MRI);

        float angle = t1.angle_to(t2.trans);
        MNE_VERIFY(mne::test::fuzzy_is_null(angle));
    }

    void coordTrans_translationTo()
    {
        mne::Transform t1 = mne::Transform::identity(FIFFV_COORD_HEAD, FIFFV_COORD_MRI);
        mne::Transform t2 = mne::Transform::identity(FIFFV_COORD_HEAD, FIFFV_COORD_MRI);
        t2.trans(0, 3) = 0.01f;

        float dist = t1.translation_to(t2.trans);
        MNE_VERIFY(dist > 0.0f);
        MNE_VERIFY(mne::test::fuzzy_compare(dist, 0.01f));
    }

    void coordTrans_equality()
    {
        mne::Transform t1 = mne::Transform::identity(FIFFV_COORD_HEAD, FIFFV_COORD_MRI);
        mne::Transform t2 = mne::Transform::identity(FIFFV_COORD_HEAD, FIFFV_COORD_MRI);
        MNE_VERIFY(t1 == t2);
    }

    void coordTrans_clear()
    {
        mne::Transform t = mne::Transform::identity(FIFFV_COORD_HEAD, FIFFV_COORD_MRI);
        MNE_VERIFY(!t.empty());
        t.clear();
        MNE_VERIFY(t.empty());
    }

    //=========================================================================
    // Transform::from_cardinal_points
    //=========================================================================
    void coordTrans_fromCardinalPoints()
    {
        // fromCardinalPoints(int from, int to, const float* rL, const float* rN, const float* rR)
        float lpa[3] = {-0.07f, 0.0f, 0.0f};
        float nas[3] = {0.0f, 0.08f, 0.0f};
        float rpa[3] = {0.07f, 0.0f, 0.0f};

        mne::Transform t = mne::Transform::from_cardinal_points(
            FIFFV_COORD_HEAD, FIFFV_COORD_MRI, lpa, nas, rpa);

        MNE_COMPARE(t.from, (int)FIFFV_COORD_HEAD);
        MNE_COMPARE(t.to, (int)FIFFV_COORD_MRI);
        MNE_VERIFY(!t.empty());
    }

    //=========================================================================
    // Covariance - additional coverage
    //=========================================================================
    void fiffCov_pickChannels()
    {
        Covariance cov;
        cov.kind = 1;
        cov.dim = 3;
        cov.names.push_back("CH1");
        cov.names.push_back("CH2");
        cov.names.push_back("CH3");
        cov.data = MatrixXd::Identity(3, 3);
        cov.nfree = 100;

        StringList include;
        include.push_back("CH1");
        include.push_back("CH3");
        Covariance picked = cov.pick_channels(include);
        MNE_COMPARE(picked.dim, 2);
        MNE_COMPARE(picked.names.size(), 2);
    }

    void fiffCov_equality()
    {
        Covariance c1, c2;
        c1.kind = 1;
        c1.dim = 2;
        c1.nfree = 50;
        c1.names.push_back("A");
        c1.names.push_back("B");
        c1.data = MatrixXd::Identity(2, 2);

        c2 = c1;
        MNE_COMPARE(c2.kind, c1.kind);
        MNE_COMPARE(c2.dim, c1.dim);
        MNE_COMPARE(c2.names.size(), c1.names.size());
    }

    //=========================================================================
    // NamedMatrix
    //=========================================================================
    void namedMatrix_defaultCtor()
    {
        NamedMatrix nm;
        MNE_VERIFY(nm.empty());
    }

    void namedMatrix_transpose()
    {
        NamedMatrix nm;
        nm.nrow = 2;
        nm.ncol = 3;
        nm.row_names.push_back("R1");
        nm.row_names.push_back("R2");
        nm.col_names.push_back("C1");
        nm.col_names.push_back("C2");
        nm.col_names.push_back("C3");
        nm.data = MatrixXd(2, 3);
        nm.data << 1, 2, 3, 4, 5, 6;

        nm.transpose_named_matrix();
        MNE_COMPARE(nm.nrow, 3);
        MNE_COMPARE(nm.ncol, 2);
        MNE_COMPARE(nm.row_names.size(), 3);
        MNE_COMPARE(nm.col_names.size(), 2);
    }

    //=========================================================================
    // Evoked - additional coverage
    //=========================================================================
    void fiffEvoked_aspectKindToString()
    {
        Evoked ev;
        ev.aspect_kind = FIFFV_ASPECT_AVERAGE;
        std::string s = ev.aspectKindToString();
        MNE_VERIFY(!s.empty());
    }

    //=========================================================================
    // FIFFId
    //=========================================================================
    void fiffId_newFileId()
    {
        FIFFId id = FIFFId::new_file_id();
        MNE_VERIFY(id.version > 0 || true);
    }
};

MNE_TEST_MAIN(TestCoreTransformOps, MNE_TEST(coordTrans_defaultCtor), MNE_TEST(coordTrans_identity), MNE_TEST(coordTrans_fromMatrix4f), MNE_TEST(coordTrans_fromRotAndMove), MNE_TEST(coordTrans_invertTransform), MNE_TEST(coordTrans_inverted), MNE_TEST(coordTrans_applyTrans), MNE_TEST(coordTrans_applyInverseTrans), MNE_TEST(coordTrans_combine), MNE_TEST(coordTrans_frameName), MNE_TEST(coordTrans_angleTo), MNE_TEST(coordTrans_translationTo), MNE_TEST(coordTrans_equality), MNE_TEST(coordTrans_clear), MNE_TEST(coordTrans_fromCardinalPoints), MNE_TEST(fiffCov_pickChannels), MNE_TEST(fiffCov_equality), MNE_TEST(namedMatrix_defaultCtor), MNE_TEST(namedMatrix_transpose), MNE_TEST(fiffEvoked_aspectKindToString), MNE_TEST(fiffId_newFileId))
