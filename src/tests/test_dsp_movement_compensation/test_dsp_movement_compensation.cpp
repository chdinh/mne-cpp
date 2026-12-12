//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     test_dsp_movement_compensation.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.3.0
 * @date     May, 2026
 * @brief    Tests for MovementCompensation class.
 */

#include "../common/mne_test.h"
#include <mne/base/byte_stream.h>
#include <mne/base/temporary_directory.h>
#include <mne/dsp/sss/movement_compensation.h>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <cmath>
#include <filesystem>
#include <string>
#include <vector>

using namespace mne;
using namespace Eigen;

class TestMovementCompensation
{
public:
    void testHeadPosReadsAndWritesMaxFilterFiles()
    {
        // First lines of MNE-testing-data SSS/test_move_anon_raw_subsampled.pos (written by MaxFilter)
        const std::string maxfilter =
            " Time       q1       q2       q3       q4       q5       q6       g-value  error    velocity\n"
            "     9.000  0.07303  0.01133  0.03979  0.00747 -0.01983  0.07468  0.99955  0.00139  0.00177 \n"
            "    14.620  0.08603  0.01049  0.04267  0.00733 -0.02296  0.07470  0.99942  0.00138  0.00078 \n"
            "    14.820  0.12113  0.00887  0.04841  0.00723 -0.02991  0.07400  0.99913  0.00117  0.06945 \n";
        mne::TemporaryDirectory dir;
        MNE_VERIFY(dir.is_valid());
        const std::filesystem::path in = dir.file_path("in.pos");
        const std::filesystem::path out = dir.file_path("out.pos");
        MNE_VERIFY(write_text_file(in, maxfilter));

        const auto positions = MovementCompensation::read_head_pos(in);
        MNE_VERIFY(positions);
        MNE_COMPARE(positions->size(), std::size_t(3));
        const HeadPosition& first = positions->front();
        MNE_COMPARE(first.dTime, 9.0);
        MNE_COMPARE(first.rotation.vec(), Vector3d(0.07303, 0.01133, 0.03979));
        MNE_VERIFY(std::abs(first.rotation.norm() - 1.0) < 1e-12);
        MNE_COMPARE(first.translation, Vector3d(0.00747, -0.01983, 0.07468));
        MNE_COMPARE(first.dGof, 0.99955);
        MNE_COMPARE(first.dError, 0.00139);
        MNE_COMPARE(first.dVelocity, 0.00177);

        // Written exactly like mne.chpi.write_head_pos
        MNE_VERIFY(MovementCompensation::write_head_pos(out, *positions));
        MNE_COMPARE(read_text_file(out).value(),
                    std::string(" Time       q1       q2       q3       q4       q5       q6       g-value  error    velocity\n"
                                "     9.000  0.07303  0.01133  0.03979  0.00747 -0.01983  0.07468  0.99955  0.00139  0.00177\n"
                                "    14.620  0.08603  0.01049  0.04267  0.00733 -0.02296  0.07470  0.99942  0.00138  0.00078\n"
                                "    14.820  0.12113  0.00887  0.04841  0.00723 -0.02991  0.07400  0.99913  0.00117  0.06945\n"));

        // A quaternion with a negative scalar part is the same rotation as its negation, which is what the file holds
        HeadPosition turned;
        turned.rotation = Quaterniond(-0.6, 0.0, 0.0, 0.8);
        MNE_VERIFY(MovementCompensation::write_head_pos(out, std::vector{turned}));
        const auto back = MovementCompensation::read_head_pos(out);
        MNE_VERIFY(back && back->size() == 1);
        MNE_VERIFY(back->front().rotation.angularDistance(turned.rotation) < 1e-4);

        MNE_VERIFY(write_text_file(in, "# no positions\n"));
        MNE_VERIFY(MovementCompensation::read_head_pos(in).value().empty());
        MNE_VERIFY(write_text_file(in, std::string(maxfilter) + "    15.000  0.1  oops\n"));
        MNE_VERIFY(!MovementCompensation::read_head_pos(in));
        MNE_VERIFY(!MovementCompensation::read_head_pos("/nonexistent/path.pos"));
        MNE_VERIFY(!MovementCompensation::write_head_pos("/nonexistent/dir/file.pos", {}));
    }

    void testHeadPosEntryDefaults()
    {
        HeadPosition entry;
        MNE_VERIFY(std::abs(entry.dTime) < 1e-10);
        MNE_VERIFY(entry.translation.norm() < 1e-10);
        MNE_VERIFY(std::abs(entry.rotation.w() - 1.0) < 1e-10);
    }

    void testMaxwellMoveCompParamsDefaults()
    {
        MovementCompensationParams params;
        MNE_COMPARE(params.iOrderIn, 8);
        MNE_COMPARE(params.iOrderOut, 3);
        MNE_COMPARE(params.iRefIdx, 0);
        MNE_VERIFY(std::abs(params.origin.z() - 0.04) < 1e-10);
    }
};

MNE_TEST_MAIN(TestMovementCompensation, MNE_TEST(testHeadPosReadsAndWritesMaxFilterFiles), MNE_TEST(testHeadPosEntryDefaults), MNE_TEST(testMaxwellMoveCompParamsDefaults))
