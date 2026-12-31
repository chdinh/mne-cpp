//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     test_source_estimate_io.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.3.0
 * @date     May, 2026
 * @brief    Tests for source estimate extended I/O (CSV, matrix export).
 */

#include "../common/mne_test.h"
#include <mne/inv/source_estimate.h>
#include <mne/fs/label.h>
#include <mne/base/temporary_directory.h>
#include <mne/base/byte_stream.h>

#include <Eigen/Core>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <format>
#include <vector>
#include <algorithm>
#include <cstdint>
#include <cstddef>

using namespace mne;
using namespace Eigen;

class TestSourceEstimateIO
{
private:
    static std::string read_text(const std::filesystem::path& path)
    {
        std::ifstream in(path);
        return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
    }

    static void write_text(const std::filesystem::path& path, const std::string& text)
    {
        std::ofstream(path) << text;
    }

    SourceEstimate makeTestStc(int nVerts = 5, int nTimes = 10)
    {
        std::vector<VertexIndex> verts;
        verts.reserve(static_cast<std::size_t>(nVerts));
        for (int i = 0; i < nVerts; ++i)
            verts.emplace_back(i * 10);
        MatrixXd data = MatrixXd::Random(nVerts, nTimes);
        return SourceEstimate(data, verts, 0.1f, 0.001f);
    }

public:
    void testWriteCsv()
    {
        auto stc = makeTestStc();

        const mne::TemporaryDirectory tmp("test_source_estimate_io");
        MNE_VERIFY(tmp.is_valid());
        const std::filesystem::path path = tmp.file_path("stc");

        MNE_VERIFY(stc.write_csv(path));

        // File should exist and have content
        const std::string content = read_text(path);
        MNE_VERIFY(!content.empty());
        MNE_VERIFY(content.contains("time"));
    }

    void testCsvRoundTrip()
    {
        auto stc = makeTestStc(3, 8);

        const mne::TemporaryDirectory tmp("test_source_estimate_io");
        MNE_VERIFY(tmp.is_valid());
        const std::filesystem::path path = tmp.file_path("stc");

        MNE_VERIFY(stc.write_csv(path));

        auto loaded = SourceEstimate::read_csv(path);
        MNE_VERIFY(!loaded.empty());
        MNE_COMPARE(loaded.data.rows(), stc.data.rows());
        MNE_COMPARE(loaded.data.cols(), stc.data.cols());

        // Vertex indices should match
        MNE_VERIFY(loaded.vertices == stc.vertices);

        // Data should be close (limited by text precision)
        MNE_VERIFY((loaded.data - stc.data).norm() < 1e-5);
    }

    void testCsvRoundTripIsExact()
    {
        auto stc = makeTestStc(4, 6);
        stc.data(0, 0) = 1.0 / 3.0;
        stc.data(1, 2) = -2.5e-13;

        mne::TemporaryDirectory tmp;
        MNE_VERIFY(tmp.is_valid());
        const std::filesystem::path path = tmp.file_path("exact.csv");

        MNE_VERIFY(stc.write_csv(path));
        const auto loaded = SourceEstimate::read_csv(path);
        MNE_VERIFY(loaded.data == stc.data);
        MNE_COMPARE(loaded.tmin, stc.tmin);
    }

    void testCsvRefusesShortRow()
    {
        mne::TemporaryDirectory tmp;
        MNE_VERIFY(tmp.is_valid());
        const std::filesystem::path path = tmp.file_path("short.csv");
        write_text(path, "time,0,10\n0.1,1.0,2.0\n0.2,3.0\n0.3,5.0,6.0\n");

        MNE_VERIFY(SourceEstimate::read_csv(path).empty());
    }

    void testCsvWithCustomDelimiter()
    {
        auto stc = makeTestStc(2, 4);

        const mne::TemporaryDirectory tmp("test_source_estimate_io");
        MNE_VERIFY(tmp.is_valid());
        const std::filesystem::path path = tmp.file_path("stc");

        MNE_VERIFY(stc.write_csv(path, '\t'));

        auto loaded = SourceEstimate::read_csv(path, '\t');
        MNE_VERIFY(!loaded.empty());
        MNE_COMPARE(loaded.data.rows(), static_cast<Index>(2));
        MNE_COMPARE(loaded.data.cols(), static_cast<Index>(4));
    }

    void testWriteMatrix()
    {
        auto stc = makeTestStc(3, 5);

        const mne::TemporaryDirectory tmp("test_source_estimate_io");
        MNE_VERIFY(tmp.is_valid());
        const std::filesystem::path path = tmp.file_path("stc");

        MNE_VERIFY(stc.write_matrix(path));

        const std::string content = read_text(path);
        MNE_VERIFY(!content.empty());
        // Should not contain "time" header
        MNE_VERIFY(!content.contains("time"));
    }

    void testWriteEmptyStc()
    {
        SourceEstimate empty;
        const mne::TemporaryDirectory tmp("test_source_estimate_io");
        MNE_VERIFY(tmp.is_valid());
        const std::filesystem::path path = tmp.file_path("stc");

        MNE_VERIFY(!empty.write_csv(path));
        MNE_VERIFY(!empty.write_matrix(path));
    }

    void testReadNonexistent()
    {
        auto stc = SourceEstimate::read_csv("/nonexistent/path.csv");
        MNE_VERIFY(stc.empty());
    }

    void testCsvToleratesPaddingAndBlankLines()
    {
        // Padded fields, a trailing delimiter and blank lines do not change the values
        mne::TemporaryDirectory dir;
        const std::filesystem::path path = std::filesystem::path(dir.path()) / "padded.csv";
        write_text(path, "time, 3, 7,\n\n 0.010 , 1.5 ,\t-2 ,\n0.020,2.5,-3\n\n");
        const SourceEstimate stc = SourceEstimate::read_csv(path);
        MNE_VERIFY(stc.vertices == (std::vector<VertexIndex>{VertexIndex(3), VertexIndex(7)}));
        MNE_COMPARE(stc.data, (Eigen::MatrixXd(2, 2) << 1.5, 2.5, -2.0, -3.0).finished());
        MNE_COMPARE(stc.tmin, 0.010f);
        MNE_VERIFY(std::abs(stc.tstep - 0.010f) < 1e-7f);
    }

    void testCsvRejectsMalformedFiles()
    {
        mne::TemporaryDirectory dir;
        const std::filesystem::path base(dir.path());
        const auto read = [&base](const char* name, const std::string& text) {
            write_text(base / name, text);
            return SourceEstimate::read_csv(base / name);
        };
        MNE_VERIFY(read("nodelim.csv", "time\n0.0\n").empty());
        MNE_VERIFY(read("words.csv", "time,a,b\n0.0,1,2\n").empty());
        MNE_VERIFY(read("malformed.csv", "time,0,1\n0.0,1,x\n").empty());
        MNE_VERIFY(read("header_only.csv", "time,0,1\n").empty());

        // Files that cannot be written
        const SourceEstimate stc(Eigen::MatrixXd::Ones(2, 2), {VertexIndex(0), VertexIndex(1)}, 0.0f, 0.001f);
        MNE_VERIFY(!stc.write_csv(base / "missing" / "stc.csv"));
        MNE_VERIFY(!stc.write_matrix(base / "missing" / "stc.txt"));
    }

    void testCsvPreservesTimingInfo()
    {
        const std::vector<VertexIndex> verts{VertexIndex(5), VertexIndex(15)};
        MatrixXd data = MatrixXd::Ones(2, 3);
        SourceEstimate stc(data, verts, 0.05f, 0.002f);

        const mne::TemporaryDirectory tmp("test_source_estimate_io");
        MNE_VERIFY(tmp.is_valid());
        const std::filesystem::path path = tmp.file_path("stc");

        MNE_VERIFY(stc.write_csv(path));
        auto loaded = SourceEstimate::read_csv(path);

        MNE_VERIFY(std::abs(loaded.tmin - 0.05f) < 1e-4f);
        MNE_VERIFY(std::abs(loaded.tstep - 0.002f) < 1e-4f);
    }

    void testMnePythonStcAndW()
    {
        // Reference values produced by mne-python SourceEstimate.save (make_stc_fixtures.py), ftype "stc" and "w".
        MatrixXd ref(7, 4);
        ref << 1.764052391052246, 0.40015721321105957, 0.978738009929657, 2.2408931255340576,
            1.8675580024719238, -0.9772778749465942, 0.9500884413719177, -0.15135720372200012,
            -0.10321885347366333, 0.4105985164642334, 0.14404356479644775, 1.4542734622955322,
            0.7610377073287964, 0.12167501449584961, 0.44386324286460876, 0.3336743414402008,
            1.4940791130065918, -0.2051582634449005, 0.3130677044391632, -0.8540957570075989,
            -2.5529897212982178, 0.653618574142456, 0.8644362092018127, -0.7421650290489197,
            2.269754648208618, -1.4543657302856445, 0.04575851559638977, -0.18718385696411133;
        const std::vector<VertexIndex> verts = make_indices<VertexIndex>(std::vector<int>{3, 17, 42, 1000, 5, 99, 70000});
        const auto slice = [&verts](std::size_t offset, std::size_t count) {
            return std::vector<VertexIndex>(verts.begin() + static_cast<std::ptrdiff_t>(offset), verts.begin() + static_cast<std::ptrdiff_t>(offset + count));
        };
        const std::string dir = std::string(MNE_STC_DATA_DIR);

        const SourceEstimate lh((dir + "/py-lh.stc"));
        const SourceEstimate rh((dir + "/py-rh.stc"));
        MNE_VERIFY(lh.vertices == slice(0, 4));
        MNE_VERIFY(rh.vertices == slice(4, 3));
        MNE_VERIFY((lh.data - ref.topRows(4)).cwiseAbs().maxCoeff() < 1e-6);
        MNE_VERIFY((rh.data - ref.bottomRows(3)).cwiseAbs().maxCoeff() < 1e-6);
        MNE_VERIFY(std::abs(lh.tmin + 0.1f) < 1e-7f);
        MNE_VERIFY(std::abs(lh.tstep - 0.004f) < 1e-7f);
        MNE_COMPARE(static_cast<int>(lh.times.size()), 4);
        MNE_VERIFY(std::abs(lh.times[3] + 0.088f) < 1e-6f);

        for (const std::string& hemi : {std::string("lh"), std::string("rh")}) {
            const SourceEstimate w = SourceEstimate::read_w((dir + "/pyw-" + hemi + ".w")).value();
            const int offset = hemi == "lh" ? 0 : 4;
            MNE_VERIFY(w.vertices == slice(static_cast<std::size_t>(offset), w.vertices.size()));
            MNE_VERIFY((w.data.col(0) - ref.col(0).segment(offset, std::ssize(w.vertices))).cwiseAbs().maxCoeff() < 1e-6);
        }

        // Files written by MNE-CPP must be byte-identical to mne-python's.
        mne::TemporaryDirectory tmp;
        auto bytes = [](const std::filesystem::path& path) {
            const auto data = mne::read_file_bytes(path);
            return data ? *data : std::vector<std::byte>();
        };
        SourceEstimate both(ref, verts, -0.1f, 0.004f);
        MNE_COMPARE(both.write_hemisphere_pair(tmp.file_path("cpp")).error().code, mne::ErrorCode::Format);
        both.nVerticesLh = 4;
        MNE_VERIFY(both.write_hemisphere_pair(tmp.file_path("cpp-rh.stc")));
        MNE_COMPARE(bytes(tmp.file_path("cpp-lh.stc")), bytes(dir + "/py-lh.stc"));
        MNE_COMPARE(bytes(tmp.file_path("cpp-rh.stc")), bytes(dir + "/py-rh.stc"));
        MNE_VERIFY(SourceEstimate(ref.col(0).tail(3), slice(4, 3), 0.0f, 0.0f).write_w(tmp.file_path("cpp-rh.w")));
        MNE_COMPARE(bytes(tmp.file_path("cpp-rh.w")), bytes(dir + "/pyw-rh.w"));

        SourceEstimate bad(ref, slice(0, 4), 0.0f, 1.0f);
        bad.nVerticesLh = 2;
        MNE_COMPARE(bad.write_hemisphere_pair(tmp.file_path("bad")).error().code, mne::ErrorCode::Format);
        MNE_COMPARE(SourceEstimate::read_w(tmp.file_path("missing.w")).error().code, mne::ErrorCode::Io);
        MNE_COMPARE(SourceEstimate().write_w(tmp.file_path("empty.w")).error().code, mne::ErrorCode::Format);
        MNE_VERIFY(!std::filesystem::exists(tmp.file_path("empty.w")));
        MNE_COMPARE(SourceEstimate::read(tmp.file_path("missing.stc")).error().code, mne::ErrorCode::Io);

        // A file shorter than its header announces is rejected, not padded
        const std::filesystem::path cut = tmp.file_path("cut-lh.stc");
        std::vector<std::byte> cutBytes = bytes(dir + "/py-lh.stc");
        cutBytes.resize(cutBytes.size() - 4);
        MNE_VERIFY(mne::write_file_bytes(cut, cutBytes));
        MNE_COMPARE(SourceEstimate::read(cut).error().code, mne::ErrorCode::Format);

        // Label lookup: by vertex and hemisphere, the right one starting after nVerticesLh rows or, without it, where
        // the vertex numbers drop; a label of one hemisphere does not take the rows of the other with the same vertex
        Label lhLabel;
        lhLabel.hemi = 0;
        lhLabel.vertices = VectorXi(3);
        lhLabel.vertices << 17, 42, 99;
        Label rhLabel;
        rhLabel.hemi = 1;
        rhLabel.vertices = VectorXi(2);
        rhLabel.vertices << 70000, 3;
        const std::vector<SourceIndex> want{SourceIndex(1), SourceIndex(2), SourceIndex(6)};
        MNE_VERIFY(both.indices_by_label(std::array{lhLabel, rhLabel}) == want);
        SourceEstimate unsplit = both;
        unsplit.nVerticesLh = -1;
        MNE_VERIFY(unsplit.indices_by_label(std::array{lhLabel, rhLabel}) == want);
        MNE_VERIFY(both.row_hemispheres() == (std::vector<int>{0, 0, 0, 0, 1, 1, 1}) && unsplit.row_hemispheres() == both.row_hemispheres());
        MNE_VERIFY(both.indices_by_label({}).empty());
    }

    void testTruncatedStcAndWFiles()
    {
        // MNE-Python's files cut short: an .stc is tmin, tstep and the vertex count (12 bytes), 4 vertices of 4 bytes,
        // the time count (4 bytes) and the data; a .w file is 2 padding bytes, a 3-byte count and 7 bytes per vertex
        const std::string dir = std::string(MNE_STC_DATA_DIR);
        mne::TemporaryDirectory tmp;
        const auto cut = [&tmp](const std::string& source, const std::string& name, std::int64_t size) {
            const auto data = mne::read_file_bytes(source);
            const std::filesystem::path out = tmp.file_path(name);
            if (!data) {
                return std::filesystem::path();
            }
            const std::vector<std::byte> head(data->begin(), data->begin() + std::min<std::ptrdiff_t>(size, std::ssize(*data)));
            if (!mne::write_file_bytes(out, head)) {
                return std::filesystem::path();
            }
            return out;
        };
        const auto stcError = [&](std::int64_t size) {
            const auto stc = SourceEstimate::read(cut(dir + "/py-lh.stc", std::format("cut{}-lh.stc", size), size));
            return stc ? std::string() : std::string(stc.error().what());
        };
        MNE_VERIFY(stcError(8).find("is not a source estimate") != std::string::npos);
        MNE_VERIFY(stcError(20).find("ends inside its vertex list") != std::string::npos);
        MNE_VERIFY(stcError(28).find("ends before its number of time points") != std::string::npos);

        // Corrupt counts must fail before attempting to allocate billions of vertices or samples.
        for (const int offset : {8, 28}) {
            auto broken = mne::read_file_bytes(dir + "/py-lh.stc").value();
            std::fill_n(broken.begin() + offset, 4, std::byte{0xff});
            const auto corrupt = tmp.file_path("bad-count.stc");
            MNE_VERIFY(mne::write_file_bytes(corrupt, broken));
            const auto result = SourceEstimate::read(corrupt);
            MNE_VERIFY(!result && result.error().code == mne::ErrorCode::Format);
        }

        const auto wError = [&](std::int64_t size) {
            const auto w = SourceEstimate::read_w(cut(dir + "/pyw-rh.w", std::format("cut{}-rh.w", size), size));
            return w ? std::string() : std::string(w.error().what());
        };
        MNE_VERIFY(wError(4).find("is not a .w file") != std::string::npos);
        MNE_VERIFY2(wError(15).find("ends after 1 of its 3 vertices") != std::string::npos, wError(15).c_str());

        // Files in a directory that does not exist cannot be written
        SourceEstimate stc(MatrixXd::Ones(3, 2), make_indices<VertexIndex>(std::vector<int>{1, 2, 3}), 0.0f, 0.001f);
        stc.nVerticesLh = 2;
        const std::filesystem::path missing = std::filesystem::path(tmp.path()) / "missing";
        MNE_COMPARE(stc.write(missing / "x-lh.stc").error().code, mne::ErrorCode::Io);
        MNE_COMPARE(stc.write_hemisphere_pair(missing / "x").error().code, mne::ErrorCode::Io);
        MNE_COMPARE(stc.write_w(missing / "x-lh.w").error().code, mne::ErrorCode::Io);
    }
};

MNE_TEST_MAIN(TestSourceEstimateIO, MNE_TEST(testWriteCsv), MNE_TEST(testCsvRoundTrip), MNE_TEST(testCsvRoundTripIsExact), MNE_TEST(testCsvRefusesShortRow), MNE_TEST(testCsvWithCustomDelimiter), MNE_TEST(testWriteMatrix), MNE_TEST(testWriteEmptyStc), MNE_TEST(testReadNonexistent), MNE_TEST(testCsvToleratesPaddingAndBlankLines), MNE_TEST(testCsvRejectsMalformedFiles), MNE_TEST(testCsvPreservesTimingInfo), MNE_TEST(testMnePythonStcAndW), MNE_TEST(testTruncatedStcAndWFiles))
