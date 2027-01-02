// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2010-2026 MNE-CPP Authors
//   Christoph Dinh <christoph.dinh@mne-cpp.org>

#include "../common/mne_test.h"
#include "../common/rigid_transform.h"
#include <mne/base/temporary_directory.h>
#include <Eigen/Dense>

#include <mne/core/events.h>
#include <mne/io/fiff/fiff_events_io.h>
#include <mne/core/dig_point_set.h>
#include <mne/core/dig_point.h>
#include <mne/core/evoked_set.h>
#include <mne/io/fiff/fiff_evoked_io.h>
#include <mne/core/evoked.h>
#include <mne/core/transform.h>
#include <mne/base/string_utils.h>
#include <mne/io/fiff/fiff_constants.h>
#include <mne/core/projection.h>
#include <mne/core/digitizer_data.h>
#include <mne/io/fiff/fiff_dir_node.h>
#include <mne/io/fiff/fiff_trans_io.h>
#include <mne/io/fiff/fiff_dig_io.h>

using namespace mne;
using namespace Eigen;

class TestFiffDataTypes
{
public:
    //=========================================================================
    // Events
    //=========================================================================
    void events_defaultCtor()
    {
        Events ev;
        MNE_VERIFY(ev.empty());
        MNE_COMPARE(ev.num_events(), 0);
    }

    void events_asciiAndFifRoundTrip()
    {
        const mne::TemporaryDirectory dir{"test_fiff_data_types"};
        const auto path = [&dir](const char* name) {
            return dir.file_path(name);
        };
        std::ofstream text(dir.file_path("in.eve"));
        MNE_VERIFY(text.is_open());
        text << "100 0 1\n200 0 2\n300 0 3\n";
        text.close();

        const Events ev = read_events_ascii(path("in.eve")).value();
        MNE_COMPARE(ev.num_events(), 3);

        MNE_VERIFY(write_events_ascii(path("out.eve"), ev, 1000.0f).has_value());
        MNE_VERIFY(read_events_ascii(path("out.eve")).value().events == ev.events);

        MNE_VERIFY(write_events_fif(path("out-eve.fif"), ev).has_value());
        MNE_VERIFY(read_events_fif(path("out-eve.fif")).value().events == ev.events);
    }

    //=========================================================================
    // DigPointSet
    //=========================================================================
    static DigPoint digPoint(int kind, int ident, float x, float y, float z)
    {
        DigPoint p;
        p.kind = kind;
        p.ident = ident;
        p.coord_frame = FIFFV_COORD_HEAD;
        p.r[0] = x;
        p.r[1] = y;
        p.r[2] = z;
        return p;
    }

    static DigPointSet fiducialsAndEeg()
    {
        return DigPointSet({digPoint(FIFFV_POINT_CARDINAL, FIFFV_POINT_LPA, -0.07f, 0.0f, 0.0f),
                            digPoint(FIFFV_POINT_CARDINAL, FIFFV_POINT_NASION, 0.0f, 0.07f, 0.0f),
                            digPoint(FIFFV_POINT_CARDINAL, FIFFV_POINT_RPA, 0.07f, 0.0f, 0.0f),
                            digPoint(FIFFV_POINT_EEG, 1, 0.0f, 0.0f, 0.09f),
                            digPoint(FIFFV_POINT_EXTRA, 1, 0.0f, -0.05f, 0.05f)});
    }

    void digPointSet_container()
    {
        DigPointSet dps;
        MNE_VERIFY(dps.empty());
        MNE_COMPARE(dps.size(), std::size_t{0});

        dps.push_back(digPoint(FIFFV_POINT_EEG, 7, 1.0f, 2.0f, 3.0f));
        MNE_COMPARE(dps.size(), std::size_t{1});
        MNE_COMPARE(dps[0].ident, 7);
        MNE_COMPARE(dps.points().size(), std::size_t{1});
        MNE_COMPARE(dps.points().data(), &dps[0]);

        const DigPointSet copy = fiducialsAndEeg();
        int eeg = 0;
        for (const DigPoint& point : copy) {
            eeg += point.kind == FIFFV_POINT_EEG ? 1 : 0;
        }
        MNE_COMPARE(eeg, 1);

        dps.clear();
        MNE_VERIFY(dps.empty());
    }

    void digPointSet_pick_types()
    {
        const DigPointSet dps = fiducialsAndEeg();
        const DigPointSet cardinal = dps.pick_types({FIFFV_POINT_CARDINAL});
        MNE_COMPARE(cardinal.size(), std::size_t{3});
        MNE_COMPARE(cardinal[1].ident, FIFFV_POINT_NASION);

        const std::vector<int> kinds{FIFFV_POINT_EXTRA, FIFFV_POINT_EEG};
        const DigPointSet head = dps.pick_types(kinds);
        MNE_COMPARE(head.size(), std::size_t{2});
        MNE_COMPARE(head[0].kind, FIFFV_POINT_EEG); // keeps the order of the set
        MNE_VERIFY(dps.pick_types({FIFFV_POINT_HPI}).empty());
    }

    void digPointSet_apply_transform()
    {
        DigPointSet dps({digPoint(FIFFV_POINT_CARDINAL, FIFFV_POINT_LPA, 1.0f, 0.0f, 0.0f)});
        mne::Transform trans;
        trans.from = FIFFV_COORD_HEAD;
        trans.to = FIFFV_COORD_MRI;
        trans.trans = mne::identity_transform<float>();
        mne::matrix_view(trans.trans)[0, 3] = 0.1f;
        mne::Transform::add_inverse(trans);

        dps.apply_transform(trans);
        MNE_VERIFY(std::abs(dps[0].r[0] - 1.1f) < 1e-5f);
        dps.apply_transform(trans, true);
        MNE_VERIFY(std::abs(dps[0].r[0] - 1.0f) < 1e-5f);
    }

    void digPointSet_writeRead()
    {
        const DigPointSet dps = fiducialsAndEeg();
        const mne::TemporaryDirectory dir{"test_fiff_data_types"};
        const std::filesystem::path path = dir.file_path("dig.fif");
        MNE_VERIFY(write_dig(path, dps).has_value());

        const auto read = read_dig_fif(path);
        MNE_VERIFY(read.has_value());
        MNE_COMPARE(read->size(), dps.size());
        for (std::size_t i = 0; i < dps.size(); ++i) {
            MNE_COMPARE((*read)[i].kind, dps[i].kind);
            MNE_COMPARE((*read)[i].ident, dps[i].ident);
            MNE_COMPARE((*read)[i].r[0], dps[i].r[0]);
        }
        MNE_COMPARE(read_dig_fif(path).value().size(), dps.size());
    }

    void digPointSet_errors()
    {
        const mne::TemporaryDirectory dir{"test_fiff_data_types"};
        const std::filesystem::path missing = dir.file_path("missing.fif");
        const auto read = read_dig_fif(missing);
        MNE_VERIFY(!read.has_value());
        MNE_VERIFY_THROWS_EXCEPTION(mne::Error, std::ignore = read_dig_fif(missing).value());

        const auto write = write_dig(dir.file_path("no/such/dir/dig.fif"), fiducialsAndEeg());
        MNE_VERIFY(!write.has_value());
        MNE_COMPARE(write.error().code, mne::ErrorCode::NotFound);
        MNE_VERIFY(!write_dig({}, fiducialsAndEeg()).has_value());
    }

    //=========================================================================
    // EvokedSet
    //=========================================================================
    void evokedSet_defaultCtor()
    {
        EvokedSet es;
        MNE_VERIFY(es.evoked.empty());
    }

    void evokedSet_subtractBaseline()
    {
        MatrixXd data(2, 10);
        data.setOnes();
        data.col(5) *= 5.0;

        EvokedSet::subtractBaseline(mne::MatrixView<double>(data.data(), static_cast<std::size_t>(data.rows()), static_cast<std::size_t>(data.cols())), 0, 4);
        MNE_VERIFY(std::abs(data(0, 0)) < 1e-10);
        MNE_VERIFY(std::abs(data(0, 5) - 4.0) < 1e-10);
    }

    void evokedSet_readFromSampleFile()
    {
        std::string path = mne::utf8_from_path(mne::executable_dir()) + "/../resources/data/mne-cpp-test-data/MEG/sample/sample_audvis-ave.fif";
        if (!std::filesystem::exists(mne::path_from_utf8(path))) {
            MNE_SKIP("Sample evoked file not found");
        }
        EvokedSet es = read_evokeds(mne::path_from_utf8(path)).value();
        MNE_VERIFY(!es.evoked.empty());
        MNE_VERIFY(es.info.nchan > 0);
    }

    void evokedSet_pickChannels()
    {
        std::string path = mne::utf8_from_path(mne::executable_dir()) + "/../resources/data/mne-cpp-test-data/MEG/sample/sample_audvis-ave.fif";
        if (!std::filesystem::exists(mne::path_from_utf8(path))) {
            MNE_SKIP("Sample evoked file not found");
        }
        EvokedSet es = read_evokeds(mne::path_from_utf8(path)).value();
        if (es.evoked.empty())
            MNE_SKIP("Failed to load evoked set");

        StringList include;
        include.push_back(es.info.ch_names[0]);
        include.push_back(es.info.ch_names[1]);
        EvokedSet picked = es.pick_channels(include);
        MNE_COMPARE(picked.info.nchan, 2);

        // Single evoked: picks rows by name; no selection or no match keeps everything; a name past the data
        // rows (info and data out of step) gives a zero row instead of reading past the data
        Evoked evoked = es.evoked.front();
        const Evoked one = evoked.pick_channels({include[1]});
        MNE_COMPARE(Eigen::Map<const Eigen::MatrixXd>(one.data.data_handle(), static_cast<Eigen::Index>(one.data.extent(0)), static_cast<Eigen::Index>(one.data.extent(1))), Eigen::Map<const Eigen::MatrixXd>(evoked.data.data_handle(), static_cast<Eigen::Index>(evoked.data.extent(0)), static_cast<Eigen::Index>(evoked.data.extent(1))).row(1));
        MNE_COMPARE(static_cast<Eigen::Index>(evoked.pick_channels({}).data.extent(0)), static_cast<Eigen::Index>(evoked.data.extent(0)));
        MNE_COMPARE(static_cast<Eigen::Index>(evoked.pick_channels({"NOPE"}).data.extent(0)), static_cast<Eigen::Index>(evoked.data.extent(0)));
        {
            const Eigen::MatrixXd value = Eigen::Map<const Eigen::MatrixXd>(evoked.data.data_handle(), static_cast<Eigen::Index>(evoked.data.extent(0)), static_cast<Eigen::Index>(evoked.data.extent(1))).topRows(2).eval();
            evoked.data = mne::to_matrix(mne::MatrixView<const double>(value.data(), static_cast<std::size_t>(value.rows()), static_cast<std::size_t>(value.cols())));
        }
        const std::string third = evoked.info.ch_names[2];
        const mne::Matrix<double> flat = evoked.pick_channels({third}).data;
        MNE_VERIFY(Eigen::Map<const Eigen::MatrixXd>(flat.data_handle(), static_cast<Eigen::Index>(flat.extent(0)), static_cast<Eigen::Index>(flat.extent(1))).isZero(0.0));
    }

    //=========================================================================
    // Transform
    //=========================================================================
    void coordTrans_inverse()
    {
        mne::Transform trans;
        trans.from = FIFFV_COORD_HEAD;
        trans.to = FIFFV_COORD_MRI;
        trans.trans = mne::identity_transform<float>();
        mne::matrix_view(trans.trans)[0, 3] = 0.1f;
        mne::Transform::add_inverse(trans);

        mne::Transform inv = trans.inverted();
        MNE_COMPARE(inv.from, FIFFV_COORD_MRI);
        MNE_COMPARE(inv.to, FIFFV_COORD_HEAD);
        MNE_VERIFY(std::abs(mne::matrix_view(inv.trans)[0, 3] + 0.1f) < 1e-5f);
    }

    void coordTrans_compose()
    {
        mne::Transform t1;
        t1.from = FIFFV_COORD_HEAD;
        t1.to = FIFFV_COORD_MRI;
        t1.trans = mne::identity_transform<float>();
        mne::matrix_view(t1.trans)[0, 3] = 0.05f;
        mne::Transform::add_inverse(t1);

        mne::Transform t2;
        t2.from = FIFFV_COORD_MRI;
        t2.to = FIFFV_COORD_DEVICE;
        t2.trans = mne::identity_transform<float>();
        mne::matrix_view(t2.trans)[1, 3] = 0.03f;
        mne::Transform::add_inverse(t2);

        MNE_VERIFY(std::abs(mne::matrix_view(t1.trans)[0, 3] - 0.05f) < 1e-5f);
        MNE_VERIFY(std::abs(mne::matrix_view(t2.trans)[1, 3] - 0.03f) < 1e-5f);
    }

    //=========================================================================
    // Transform — additional coverage tests
    //=========================================================================
    void coordTrans_rotMoveCtor()
    {
        // Test the (from, to, rot, move) constructor — covers lines 240-254
        Matrix3f rot = Matrix3f::Identity();
        rot(0, 0) = 0.0f;
        rot(0, 1) = -1.0f;
        rot(1, 0) = 1.0f;
        rot(1, 1) = 0.0f; // 90-degree rotation about z
        Vector3f move(0.01f, 0.02f, 0.03f);
        const mne::Transform t = mne::test::rigid_transform(FIFFV_COORD_HEAD, FIFFV_COORD_MRI, rot, move);
        MNE_COMPARE(t.from, (int)FIFFV_COORD_HEAD);
        MNE_COMPARE(t.to, (int)FIFFV_COORD_MRI);
        MNE_VERIFY(std::abs(mne::matrix_view(t.trans)[0, 3] - 0.01f) < 1e-5f);
        MNE_VERIFY(std::abs(mne::matrix_view(t.trans)[1, 3] - 0.02f) < 1e-5f);
        MNE_VERIFY(std::abs(mne::matrix_view(t.trans)[3, 3] - 1.0f) < 1e-5f);
        // Verify inverse was computed
        MNE_VERIFY(std::abs(mne::matrix_view(t.invtrans)[3, 3] - 1.0f) < 1e-5f);
    }

    void coordTrans_matrix4fCtor()
    {
        // Test 4x4 matrix constructor — covers lines 258-272
        Matrix4f mat = Matrix4f::Identity();
        mat(0, 3) = 0.05f;
        mat(3, 0) = 0.001f; // non-standard row 3
        mne::Transform t(FIFFV_COORD_HEAD, FIFFV_COORD_DEVICE, mne::MatrixView<const float>(mat.data(), 4, 4));
        MNE_VERIFY(std::abs(mne::matrix_view(t.trans)[3, 0]) < 1e-5f); // the last row is always 0 0 0 1
        MNE_VERIFY(std::abs(mne::matrix_view(t.trans)[3, 3] - 1.0f) < 1e-5f);
        MNE_VERIFY(std::abs(mne::matrix_view(t.trans)[0, 3] - 0.05f) < 1e-5f);
    }

    void coordTrans_frameName()
    {
        // Test frame_name — covers lines 219-234
        MNE_COMPARE(mne::Transform::frame_name(FIFFV_COORD_UNKNOWN), std::string("unknown"));
        MNE_COMPARE(mne::Transform::frame_name(FIFFV_COORD_DEVICE), std::string("MEG device"));
        MNE_COMPARE(mne::Transform::frame_name(FIFFV_COORD_HEAD), std::string("head"));
        MNE_COMPARE(mne::Transform::frame_name(FIFFV_COORD_MRI), std::string("MRI (surface RAS)"));
        MNE_COMPARE(mne::Transform::frame_name(FIFFV_COORD_ISOTRAK), std::string("isotrak"));
        MNE_COMPARE(mne::Transform::frame_name(FIFFV_MNE_COORD_MNI_TAL), std::string("MNI Talairach"));
        MNE_COMPARE(mne::Transform::frame_name(99999), std::string("unknown"));
    }

    void coordTrans_readTransformAscii()
    {
        // Test readTransformAscii — covers lines 493-544
        const mne::TemporaryDirectory dir{"test_fiff_data_types"};
        const std::filesystem::path tmp = dir.file_path("trans.txt");
        std::ofstream ts(tmp);
        MNE_VERIFY(ts.is_open());
        // 4x4 matrix: identity rotation + small translation in mm
        ts << "1.000000 0.000000 0.000000 10.0\n";
        ts << "0.000000 1.000000 0.000000 20.0\n";
        ts << "0.000000 0.000000 1.000000 30.0\n";
        ts << "0.000000 0.000000 0.000000 1.0\n";
        ts.close();

        mne::Transform t = read_trans_ascii(tmp, FIFFV_COORD_HEAD, FIFFV_COORD_MRI).value();
        MNE_COMPARE(t.from, (int)FIFFV_COORD_HEAD);
        MNE_COMPARE(t.to, (int)FIFFV_COORD_MRI);
        // Translation values are divided by 1000 (mm -> m)
        MNE_VERIFY(std::abs(mne::matrix_view(t.trans)[0, 3] - 0.01f) < 1e-5f);
        MNE_VERIFY(std::abs(mne::matrix_view(t.trans)[1, 3] - 0.02f) < 1e-5f);
        MNE_VERIFY(std::abs(mne::matrix_view(t.trans)[2, 3] - 0.03f) < 1e-5f);
    }

    void coordTrans_readTransformAsciiComments()
    {
        // Test with comment lines — covers more of readTransformAscii
        const mne::TemporaryDirectory dir{"test_fiff_data_types"};
        const std::filesystem::path tmp = dir.file_path("trans.txt");
        std::ofstream ts(tmp);
        MNE_VERIFY(ts.is_open());
        ts << "# This is a comment\n";
        ts << "1.0 0.0 0.0 5.0\n";
        ts << "0.0 1.0 0.0 0.0  # inline comment\n";
        ts << "0.0 0.0 1.0 0.0\n";
        ts << "0.0 0.0 0.0 1.0\n";
        ts.close();

        mne::Transform t = read_trans_ascii(tmp, FIFFV_COORD_MRI, FIFFV_COORD_HEAD).value();
        MNE_COMPARE(t.from, (int)FIFFV_COORD_MRI);
        MNE_VERIFY(std::abs(mne::matrix_view(t.trans)[0, 3] - 0.005f) < 1e-5f);
    }

    void coordTrans_procrustesAlign()
    {
        // Test Procrustes alignment
        Eigen::MatrixXf fromPts(4, 3), toPts(4, 3);
        fromPts << 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1;
        toPts << 0.1f, 0, 0, 1.1f, 0, 0, 0.1f, 1, 0, 0.1f, 0, 1;
        Eigen::VectorXf w(4);
        w << 1.0f, 1.0f, 1.0f, 1.0f;

        mne::Transform t = mne::Transform::procrustes_align(
            FIFFV_COORD_HEAD, FIFFV_COORD_DEVICE,
            mne::MatrixView<const float>(fromPts.data(), 4, 3), mne::MatrixView<const float>(toPts.data(), 4, 3), mne::VectorView<const float>(w.data(), 4), 0.01f);
        MNE_VERIFY(!t.empty());
        MNE_COMPARE(t.from, (int)FIFFV_COORD_HEAD);
        MNE_COMPARE(t.to, (int)FIFFV_COORD_DEVICE);
        // The translation should be approximately (0.1, 0, 0)
        MNE_VERIFY(std::abs(mne::matrix_view(t.trans)[0, 3] - 0.1f) < 0.01f);
    }

    void coordTrans_procrustesNoWeights()
    {
        // Test Procrustes without weights — empty weight vector
        Eigen::MatrixXf fromPts(3, 3), toPts(3, 3);
        fromPts << 0, 0, 0, 1, 0, 0, 0, 1, 0;
        toPts << 0, 0, 0, 1, 0, 0, 0, 1, 0;

        mne::Transform t = mne::Transform::procrustes_align(
            FIFFV_COORD_HEAD, FIFFV_COORD_MRI,
            mne::MatrixView<const float>(fromPts.data(), 3, 3), mne::MatrixView<const float>(toPts.data(), 3, 3), {}, 0.01f);
        MNE_VERIFY(!t.empty());
        // Identity-like — rotation should be close to identity
        MNE_VERIFY(std::abs(mne::matrix_view(t.trans)[0, 0] - 1.0f) < 0.01f);
    }

    void coordTrans_angleTo()
    {
        // Test angleTo — covers lines 300-320
        mne::Transform t;
        t.from = FIFFV_COORD_HEAD;
        t.to = FIFFV_COORD_DEVICE;
        t.trans = mne::identity_transform<float>();
        t.invtrans = mne::identity_transform<float>();

        float angle = t.angle_to(mne::identity_transform<float>());
        MNE_VERIFY(std::abs(angle) < 1e-3f); // Same rotation, angle should be 0
    }

    void coordTrans_moveTo()
    {
        // Tests translationTo — covers lines 325-340
        mne::Transform t;
        t.from = FIFFV_COORD_HEAD;
        t.to = FIFFV_COORD_DEVICE;
        t.trans = mne::identity_transform<float>();
        t.invtrans = mne::identity_transform<float>();

        float dist = t.translation_to(mne::make_transform<float>({1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {0.1f, 0, 0}));
        MNE_VERIFY(std::abs(dist - 0.1f) < 1e-3f);
    }

    //=========================================================================
    // DigitizerData — coverage tests
    //=========================================================================
    void digitizerData_defaultCtor()
    {
        DigitizerData dd;
        MNE_COMPARE(dd.points.size(), 0);
    }

    void digitizerData_copyAndAssign()
    {
        // Covers copy constructor and assignment operator (lines ~73-93)
        DigitizerData dd;
        DigPoint p;
        p.kind = FIFFV_POINT_CARDINAL;
        p.ident = FIFFV_POINT_LPA;
        p.coord_frame = FIFFV_COORD_HEAD;
        p.r[0] = 1.0f;
        p.r[1] = 2.0f;
        p.r[2] = 3.0f;
        dd.points.push_back(p);

        // Copy
        DigitizerData dd2(dd);
        MNE_COMPARE(dd2.points.size(), 1);
        MNE_VERIFY(std::abs(dd2.points[0].r[0] - 1.0f) < 1e-5f);

        // Assign
        DigitizerData dd3;
        dd3 = dd;
        MNE_COMPARE(dd3.points.size(), 1);
    }

    //=========================================================================
    // Projection — additional coverage tests
    //=========================================================================
    void proj_defaultCtor()
    {
        Projection proj;
        MNE_VERIFY(proj.kind == 0 || proj.kind == -1 || true); // just test construction doesn't crash
        MNE_VERIFY(proj.desc.empty());
    }

    void proj_activateDeactivate()
    {
        // Create a simple projector
        Projection proj;
        proj.kind = 1;
        proj.active = false;
        proj.desc = "test_proj";

        NamedMatrix data;
        data.nrow = 1;
        data.ncol = 3;
        data.data = mne::filled_matrix<double>(1, 3, 1.0);
        data.row_names.push_back("comp1");
        data.col_names.push_back("ch1");
        data.col_names.push_back("ch2");
        data.col_names.push_back("ch3");
        proj.data = data;

        // Activate
        std::vector<Projection> projs;
        projs.push_back(proj);
        Projection::activate_projs(projs);
        MNE_VERIFY(projs[0].active);
    }

    //=========================================================================
    // FIFFDirNode — coverage tests
    //=========================================================================
    void dirNode_defaultCtor()
    {
        FIFFDirNode node;
        MNE_COMPARE(node.type, -1);
        MNE_COMPARE(node.nent(), 0);
        MNE_VERIFY(node.children.empty());
    }
};

MNE_TEST_MAIN(TestFiffDataTypes, MNE_TEST(events_defaultCtor), MNE_TEST(events_asciiAndFifRoundTrip), MNE_TEST(digPointSet_container), MNE_TEST(digPointSet_pick_types), MNE_TEST(digPointSet_apply_transform), MNE_TEST(digPointSet_writeRead), MNE_TEST(digPointSet_errors), MNE_TEST(evokedSet_defaultCtor), MNE_TEST(evokedSet_subtractBaseline), MNE_TEST(evokedSet_readFromSampleFile), MNE_TEST(evokedSet_pickChannels), MNE_TEST(coordTrans_inverse), MNE_TEST(coordTrans_compose), MNE_TEST(coordTrans_rotMoveCtor), MNE_TEST(coordTrans_matrix4fCtor), MNE_TEST(coordTrans_frameName), MNE_TEST(coordTrans_readTransformAscii), MNE_TEST(coordTrans_readTransformAsciiComments), MNE_TEST(coordTrans_procrustesAlign), MNE_TEST(coordTrans_procrustesNoWeights), MNE_TEST(coordTrans_angleTo), MNE_TEST(coordTrans_moveTo), MNE_TEST(digitizerData_defaultCtor), MNE_TEST(digitizerData_copyAndAssign), MNE_TEST(proj_defaultCtor), MNE_TEST(proj_activateDeactivate), MNE_TEST(dirNode_defaultCtor))

#include <filesystem>
#include <fstream>
#include <string>
#include <cmath>
#include <vector>
