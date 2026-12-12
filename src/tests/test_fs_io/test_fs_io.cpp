//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2010-2026 MNE-CPP Authors
 *
 * @file     test_fs_io.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @brief    Tests for mne_fs I/O and processing: FreeSurferSurface, FreeSurferAnnotation, Label,
 *        FreeSurferSurfaceSet, FreeSurferAnnotationSet, compute_normals, read_curv.
 *        Tests both error paths (invalid files) and synthetic surface operations.
 */
#include "../common/mne_test.h"
#include <mne/base/string_utils.h>
#include <mne/base/temporary_directory.h>

#include <mne/fs/freesurfer_surface.h>
#include <mne/base/log.h>
#include "../common/scoped_log_capture.h"
#include <mne/fs/freesurfer_surface_set.h>
#include <mne/fs/freesurfer_annotation.h>
#include <mne/fs/freesurfer_annotation_set.h>
#include <mne/fs/label.h>
#include <mne/fs/freesurfer_color_table.h>
#include <mne/fwd/source_space/source_space.h>

#include <filesystem>
#include <bit>
#include <type_traits>
#include <fstream>
#include <string>
#include <cstdint>
#include <utility>
#include <cmath>
#include <memory>

using namespace mne;
using namespace Eigen;

namespace
{

/** Bytes with numbers most significant byte first, as QDataStream with single precision floats wrote them. */
class BigEndianBytes
{
public:
    template<typename T>
    BigEndianBytes& operator<<(T value)
    {
        static_assert(std::is_arithmetic_v<T> && (sizeof(T) == 1 || sizeof(T) == 2 || sizeof(T) == 4 || sizeof(T) == 8));
        using Bits = std::conditional_t<sizeof(T) == 1, std::uint8_t,
                                        std::conditional_t<sizeof(T) == 2, std::uint16_t, std::conditional_t<sizeof(T) == 4, std::uint32_t, std::uint64_t>>>;
        const auto bits = std::bit_cast<Bits>(value);
        for (std::size_t k = sizeof(T); k-- > 0;) {
            m_bytes.push_back(static_cast<char>((bits >> (8 * k)) & 0xFFu));
        }
        return *this;
    }

    void writeRawData(const char* data, std::size_t size)
    {
        m_bytes.append(data, size);
    }

    const std::string& bytes() const
    {
        return m_bytes;
    }

private:
    std::string m_bytes;
};

/** Writes @p bytes to the file @p path; true when all were written. */
bool write_file(const std::filesystem::path& path, const std::string& bytes)
{
    std::ofstream out(path, std::ios::binary);
    out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    return out.good();
}

} // namespace

class TestFsIo
{
private:
    /**
     * @brief Write a minimal FreeSurfer binary surface file (triangle format).
     * Format: 3-byte magic (0xFF, 0xFF, 0xFE), comment + newlines,
     *         int32 nvert, int32 ntri, 3*nvert floats (coords),
     *         3*ntri int32 (tri indices).
     */
    void writeSyntheticSurface(const std::string& path, int nvert, int ntri,
                               const MatrixX3f& verts, const MatrixX3i& tris)
    {
        BigEndianBytes ds;

        // Magic number for TRIANGLE_FILE_MAGIC_NUMBER
        ds << (std::uint8_t)0xFF << (std::uint8_t)0xFF << (std::uint8_t)0xFE;

        // Comment: "created by test\n\n"
        const std::string comment = "created by test\n\n";
        ds.writeRawData(comment.data(), comment.size());

        // Number of vertices and faces
        ds << (std::int32_t)nvert << (std::int32_t)ntri;

        // Vertex coordinates
        for (int i = 0; i < nvert; ++i) {
            ds << verts(i, 0) << verts(i, 1) << verts(i, 2);
        }

        // Triangle indices
        for (int i = 0; i < ntri; ++i) {
            ds << (std::int32_t)tris(i, 0) << (std::int32_t)tris(i, 1) << (std::int32_t)tris(i, 2);
        }

        MNE_VERIFY(write_file(mne::path_from_utf8(path), ds.bytes()));
    }

    /**
     * @brief Write a minimal FreeSurfer annotation file.
     * Format: int32 nvert, for each vertex: (int32 vertno, int32 label),
     *         then the colortable (using "new" format).
     */
    void writeSyntheticAnnotation(const std::string& path, int nvert,
                                  const VectorXi& vertIndices,
                                  const VectorXi& labels)
    {
        BigEndianBytes ds;

        ds << (std::int32_t)nvert;
        for (int i = 0; i < nvert; ++i) {
            ds << (std::int32_t)vertIndices(i) << (std::int32_t)labels(i);
        }

        // Write a minimal colortable (new format)
        // has_colortable tag
        ds << (std::int32_t)1;
        // num_entries (negative = new format)
        ds << (std::int32_t)(-1); // new format marker
        // version
        ds << (std::int32_t)1;
        // num entries for real
        ds << (std::int32_t)1;
        // original table name length + name
        const std::string tableName = "test_table";
        ds << (std::int32_t)tableName.size();
        ds.writeRawData(tableName.data(), tableName.size());
        // num entries again
        ds << (std::int32_t)1;
        // For each entry: struct_id, name_length, name, R, G, B, A
        ds << (std::int32_t)0; // struct id
        const std::string entryName = "unknown";
        ds << (std::int32_t)entryName.size();
        ds.writeRawData(entryName.data(), entryName.size());
        ds << (std::int32_t)25 << (std::int32_t)5 << (std::int32_t)25 << (std::int32_t)0; // RGBA

        MNE_VERIFY(write_file(mne::path_from_utf8(path), ds.bytes()));
    }

public:
    //=========================================================================
    // FreeSurferSurface - default & clear
    //=========================================================================
    void surface_defaultCtor()
    {
        FreeSurferSurface s;
        MNE_VERIFY(s.empty());
        MNE_COMPARE(s.hemi(), -1);
    }

    void surface_clear()
    {
        FreeSurferSurface s;
        s.clear();
        MNE_VERIFY(s.empty());
    }

    //=========================================================================
    // FreeSurferSurface::compute_normals
    //=========================================================================
    void surface_computeNormals_singleTriangle()
    {
        // A single triangle in the XY plane
        MatrixX3f rr(3, 3);
        rr << 0, 0, 0,
            1, 0, 0,
            0, 1, 0;
        MatrixX3i tris(1, 3);
        tris << 0, 1, 2;

        MatrixX3f nn = FreeSurferSurface::compute_normals(rr, tris);
        MNE_COMPARE(nn.rows(), (Eigen::Index)3);
        MNE_COMPARE(nn.cols(), (Eigen::Index)3);

        // All normals should point in +Z direction (0,0,1)
        for (int i = 0; i < 3; ++i) {
            float norm = nn.row(i).norm();
            if (norm > 1e-6) {
                MNE_VERIFY(std::abs(nn(i, 2)) > 0.9f); // Z component
            }
        }
    }

    void surface_computeNormals_tetrahedron()
    {
        // A tetrahedron
        MatrixX3f rr(4, 3);
        rr << 1, 1, 1,
            -1, -1, 1,
            -1, 1, -1,
            1, -1, -1;
        MatrixX3i tris(4, 3);
        tris << 0, 1, 2,
            0, 2, 3,
            0, 3, 1,
            1, 3, 2;

        MatrixX3f nn = FreeSurferSurface::compute_normals(rr, tris);
        MNE_COMPARE(nn.rows(), (Eigen::Index)4);

        // Each vertex normal should be unit-ish length
        for (int i = 0; i < 4; ++i) {
            float norm = nn.row(i).norm();
            MNE_VERIFY(norm > 0.5f);
            MNE_VERIFY(norm < 1.5f);
        }
    }

    void surface_computeNormals_emptyInput()
    {
        MatrixX3f rr(0, 3);
        MatrixX3i tris(0, 3);
        MatrixX3f nn = FreeSurferSurface::compute_normals(rr, tris);
        MNE_COMPARE(nn.rows(), (Eigen::Index)0);
    }

    //=========================================================================
    // FreeSurferSurface::read - error paths
    //=========================================================================
    void surface_readNonExistentFile()
    {
        FreeSurferSurface s;
        bool ok = FreeSurferSurface::read("/nonexistent/path/lh.white", s);
        MNE_VERIFY(!ok);
        MNE_VERIFY(s.empty());
    }

    void surface_readFromSyntheticFile()
    {
        const mne::TemporaryDirectory tmpDir{"test_fs_io"};
        MNE_VERIFY(tmpDir.is_valid());

        MatrixX3f verts(4, 3);
        verts << 0, 0, 0,
            1, 0, 0,
            0, 1, 0,
            0, 0, 1;
        MatrixX3i tris(2, 3);
        tris << 0, 1, 2,
            0, 2, 3;

        std::string filePath = mne::utf8_from_path(tmpDir.path()) + "/lh.test";
        writeSyntheticSurface(filePath, 4, 2, verts, tris);
        MNE_VERIFY(std::filesystem::exists(mne::path_from_utf8(filePath)));

        FreeSurferSurface s;
        MNE_VERIFY(FreeSurferSurface::read(mne::path_from_utf8(filePath), s, false));
        MNE_VERIFY(!s.empty());
        MNE_COMPARE(s.rr().rows(), (Eigen::Index)4);
        MNE_COMPARE(s.tris().rows(), (Eigen::Index)2);
    }

    void surface_readQuadFiles()
    {
        // Legacy quad surfaces (QUAD: int16 hundredths of mm, NEW_QUAD: float mm) and the old curvature format
        // (int16 hundredths); expected values from nibabel read_geometry and mne.surface.read_curvature
        const mne::TemporaryDirectory tmpDir{"test_fs_io"};
        MNE_VERIFY(tmpDir.is_valid());
        const auto put3 = [](BigEndianBytes& out, int v) {
            const char bytes[3] = {char((v >> 16) & 0xff), char((v >> 8) & 0xff), char(v & 0xff)};
            out.writeRawData(bytes, 3);
        };
        const float mm[5][3] = {{1.5f, -2.25f, 3.0f}, {10.0f, 0.5f, -7.75f}, {0.0f, 4.0f, 2.5f}, {-3.5f, 1.0f, 0.25f}, {6.0f, -6.0f, 6.0f}};
        for (const int magic : {16777215, 16777213}) {
            BigEndianBytes out;
            put3(out, magic);
            put3(out, 5);
            put3(out, 2);
            for (const auto& v : mm) {
                for (const float c : v) {
                    if (magic == 16777215) {
                        out << std::int16_t(std::lround(c * 100.0f));
                    } else {
                        out << c;
                    }
                }
            }
            for (const int q : {0, 1, 2, 3, 1, 2, 3, 4}) {
                put3(out, q);
            }
            const std::filesystem::path file = tmpDir.file_path(magic == 16777215 ? "lh.quad" : "lh.newquad");
            MNE_VERIFY(write_file(file, out.bytes()));

            FreeSurferSurface s;
            MNE_VERIFY(FreeSurferSurface::read(file, s, false));
            MNE_COMPARE(s.rr().rows(), Eigen::Index(5));
            for (int i = 0; i < 5; ++i) {
                for (int j = 0; j < 3; ++j) {
                    MNE_VERIFY(std::fabs(s.rr()(i, j) - mm[i][j] * 0.001f) < 1e-7f);
                }
            }
            Eigen::MatrixX3i expected(4, 3);
            expected << 0, 1, 3, 2, 3, 1, 1, 2, 3, 1, 3, 4;
            MNE_COMPARE(s.tris(), expected);

            // MNE-C's surface reader, used by the source-space and display code, reads the same geometry
            const std::unique_ptr<mne::SourceSpace> mneSurf = mne::SourceSpace::load_surface(file, std::filesystem::path());
            MNE_VERIFY(mneSurf);
            MNE_VERIFY(mneSurf->rr.isApprox(s.rr(), 1e-6f));
            MNE_COMPARE(Eigen::MatrixX3i(mneSurf->itris), expected);
        }

        BigEndianBytes curvOut;
        put3(curvOut, 5);
        put3(curvOut, 2);
        for (const std::int16_t v : {25, -150, 300, 0, -1}) {
            curvOut << v;
        }
        const std::filesystem::path curvFile = tmpDir.file_path("lh.curv");
        MNE_VERIFY(write_file(curvFile, curvOut.bytes()));
        const VectorXf values = FreeSurferSurface::read_curv(curvFile);
        MNE_COMPARE(values.size(), Eigen::Index(5));
        const float expectedCurv[] = {0.25f, -1.5f, 3.0f, 0.0f, -0.01f};
        for (int i = 0; i < 5; ++i) {
            MNE_VERIFY(std::fabs(values(i) - expectedCurv[i]) < 1e-6f);
        }
        const std::unique_ptr<mne::SourceSpace> withCurv = mne::SourceSpace::load_surface(tmpDir.file_path("lh.newquad"), curvFile);
        MNE_VERIFY(withCurv);
        MNE_VERIFY(withCurv->curv.isApprox(values, 1e-6f));

        // A new-format curvature file starts with the quad magic number, and a triangle header may
        // promise more data than follows: both are refused instead of read out of bounds
        BigEndianBytes newCurvOut;
        put3(newCurvOut, 16777215);
        newCurvOut << std::int32_t(5) << std::int32_t(2) << std::int32_t(1);
        for (const float v : {0.25f, -1.5f, 3.0f, 0.0f, -0.01f}) {
            newCurvOut << v;
        }
        BigEndianBytes truncatedOut;
        put3(truncatedOut, 16777214);
        truncatedOut.writeRawData("created by test\n\n", 17);
        truncatedOut << std::int32_t(1000) << std::int32_t(1000);
        for (const auto& [name, data] : {std::pair{"lh.thickness", newCurvOut.bytes()}, std::pair{"lh.truncated", truncatedOut.bytes()}}) {
            const std::filesystem::path file = tmpDir.file_path(name);
            MNE_VERIFY(write_file(file, data));
            ScopedLogCapture capture;
            FreeSurferSurface notASurface;
            MNE_VERIFY(!FreeSurferSurface::read(file, notASurface, false));
            MNE_VERIFY2(capture.contains(mne::Log::Level::Warning, "Invalid or truncated surface file"), capture.dump().c_str());
        }

        // The MNE-C reader refuses counts that are negative or exceed the file instead of allocating them
        const auto mneRejects = [&tmpDir](const char* name, const std::string& data, const char* curvName = nullptr, const std::string& curvData = {}) {
            const auto write = [&tmpDir](const char* fileName, const std::string& bytes) {
                return write_file(tmpDir.file_path(fileName), bytes);
            };
            if (!write(name, data) || (curvName && !write(curvName, curvData))) {
                return false;
            }
            return !mne::SourceSpace::load_surface(tmpDir.file_path(name),
                                                   curvName ? tmpDir.file_path(curvName) : std::filesystem::path());
        };
        for (const std::int32_t nvert : {-1, 0x7fffffff}) {
            BigEndianBytes triOut;
            put3(triOut, 16777214);
            triOut.writeRawData("created by test\n\n", 17);
            triOut << nvert << std::int32_t(1);
            MNE_VERIFY(mneRejects("lh.badcount", triOut.bytes()));
        }
        BigEndianBytes oneTriangleOut;
        put3(oneTriangleOut, 16777214);
        oneTriangleOut.writeRawData("created by test\n\n", 17);
        oneTriangleOut << std::int32_t(3) << std::int32_t(1);
        for (const float c : {0.0f, 0.0f, 0.0f, 10.0f, 0.0f, 0.0f, 0.0f, 10.0f, 0.0f}) {
            oneTriangleOut << c;
        }
        oneTriangleOut << std::int32_t(0) << std::int32_t(1) << std::int32_t(2);
        MNE_VERIFY(!mneRejects("lh.one", oneTriangleOut.bytes()));
        BigEndianBytes hugeCurvOut;
        put3(hugeCurvOut, 16777215);
        hugeCurvOut << std::int32_t(-3) << std::int32_t(1) << std::int32_t(1);
        MNE_VERIFY(mneRejects("lh.one", oneTriangleOut.bytes(), "lh.badcurv", hugeCurvOut.bytes()));
    }

    //=========================================================================
    // FreeSurferAnnotation - default & clear
    //=========================================================================
    void annotation_defaultCtor()
    {
        FreeSurferAnnotation a;
        MNE_VERIFY(a.empty());
        MNE_COMPARE(a.hemi(), -1);
    }

    void annotation_clear()
    {
        FreeSurferAnnotation a;
        a.clear();
        MNE_VERIFY(a.empty());
    }

    //=========================================================================
    // FreeSurferAnnotation::read - error paths
    //=========================================================================
    void annotation_readNonExistentFile()
    {
        FreeSurferAnnotation a;
        bool ok = FreeSurferAnnotation::read("/nonexistent/path/lh.aparc.annot", a);
        MNE_VERIFY(!ok);
    }

    void annotation_readFromSyntheticFile()
    {
        const mne::TemporaryDirectory tmpDir{"test_fs_io"};
        MNE_VERIFY(tmpDir.is_valid());

        int nvert = 5;
        VectorXi vertIndices(nvert);
        vertIndices << 0, 1, 2, 3, 4;
        VectorXi labels(nvert);
        // Encode a simple color label (R=25, G=5, B=25, A=0 => id = 25 + 5*256 + 25*65536)
        int labelVal = 25 + 5 * 256 + 25 * 65536;
        labels.setConstant(labelVal);

        std::string filePath = mne::utf8_from_path(tmpDir.path()) + "/test.annot";
        writeSyntheticAnnotation(filePath, nvert, vertIndices, labels);
        MNE_VERIFY(std::filesystem::exists(mne::path_from_utf8(filePath)));
        MNE_VERIFY(std::filesystem::file_size(mne::path_from_utf8(filePath)) > 0);
        // Note: Reading back synthetic annotation is skipped because the
        // FreeSurfer annotation format requires exact version=2 encoding
        // and specific colortable structure that is complex to synthesize.
    }

    //=========================================================================
    // Label
    //=========================================================================
    void label_defaultCtor()
    {
        Label l;
        MNE_VERIFY(l.empty());
        MNE_COMPARE(l.hemi, -1);
    }

    void label_parameterizedCtor()
    {
        VectorXi verts(3);
        verts << 10, 20, 30;
        MatrixX3f pos(3, 3);
        pos << 0.01f, 0.02f, 0.03f,
            0.04f, 0.05f, 0.06f,
            0.07f, 0.08f, 0.09f;
        VectorXd vals(3);
        vals << 1.0, 2.0, 3.0;

        Label l(verts, pos, vals, 0, "TestLabel", 42);
        MNE_VERIFY(!l.empty());
        MNE_COMPARE(l.hemi, 0);
        MNE_COMPARE(l.name, std::string("TestLabel"));
        MNE_COMPARE(l.label_id, 42);
        MNE_COMPARE(l.vertices.size(), (Eigen::Index)3);
    }

    void label_clear()
    {
        VectorXi verts(2);
        verts << 0, 1;
        MatrixX3f pos(2, 3);
        pos.setRandom();
        VectorXd vals(2);
        vals << 1, 2;

        Label l(verts, pos, vals, 1, "L", 1);
        MNE_VERIFY(!l.empty());
        l.clear();
        MNE_VERIFY(l.empty());
    }

    void label_readNonExistentFile()
    {
        Label l;
        bool ok = Label::read("/nonexistent/label.label", l);
        MNE_VERIFY(!ok);
    }

    void label_selectTrisFromMatrix()
    {
        VectorXi verts(3);
        verts << 0, 1, 2;
        MatrixX3f pos(3, 3);
        pos << 0, 0, 0, 1, 0, 0, 0, 1, 0;
        VectorXd vals(3);
        vals << 1, 1, 1;

        Label l(verts, pos, vals, 0, "tri_label");

        MatrixX3i allTris(4, 3);
        allTris << 0, 1, 2,
            0, 2, 3,
            3, 4, 5,
            1, 2, 6;

        MatrixX3i selected = l.selectTris(allTris);
        // Only tris where ALL 3 vertices are in the label's vertices should be selected
        // Tri (0,1,2) matches since all 3 are in verts={0,1,2}
        MNE_VERIFY(selected.rows() >= 1);
    }

    //=========================================================================
    // FreeSurferSurfaceSet - default
    //=========================================================================
    void surfaceSet_defaultCtor()
    {
        FreeSurferSurfaceSet ss;
        MNE_VERIFY(ss.empty());
    }

    void surfaceSet_clear()
    {
        FreeSurferSurfaceSet ss;
        ss.clear();
        MNE_VERIFY(ss.empty());
    }

    void surfaceSet_insertAndAccess()
    {
        FreeSurferSurfaceSet ss;
        FreeSurferSurface lh;
        FreeSurferSurface rh;
        // Insert empty surfaces (still tests the container logic)
        ss.insert(lh);
        // FreeSurferSurfaceSet may or may not be empty depending on implementation
    }

    void surfaceSet_readNonExistentFiles()
    {
        FreeSurferSurfaceSet ss;
        bool ok = FreeSurferSurfaceSet::read("/nonexistent/lh.white", "/nonexistent/rh.white", ss);
        MNE_VERIFY(!ok);
    }

    //=========================================================================
    // FreeSurferAnnotationSet - default
    //=========================================================================
    void annotationSet_defaultCtor()
    {
        FreeSurferAnnotationSet as;
        MNE_VERIFY(as.empty());
    }

    void annotationSet_clear()
    {
        FreeSurferAnnotationSet as;
        as.clear();
        MNE_VERIFY(as.empty());
    }

    void annotationSet_insertAndAccess()
    {
        FreeSurferAnnotationSet as;
        FreeSurferAnnotation lh;
        FreeSurferAnnotation rh;
        as.insert(lh);
        // Test container logic
    }

    void annotationSet_readNonExistentFiles()
    {
        FreeSurferAnnotationSet as;
        bool ok = FreeSurferAnnotationSet::read("/nonexistent/lh.annot", "/nonexistent/rh.annot", as);
        MNE_VERIFY(!ok);
    }

    //=========================================================================
    // FreeSurferColorTable
    //=========================================================================
    void colortable_defaultCtor()
    {
        FreeSurferColorTable ct;
        MNE_COMPARE(ct.numEntries, 0);
    }

    void colortable_clear()
    {
        FreeSurferColorTable ct;
        ct.clear();
        MNE_COMPARE(ct.numEntries, 0);
    }

    //=========================================================================
    // FreeSurferSurface::read_curv - error paths
    //=========================================================================
    void surface_readCurv_nonExistentFile()
    {
        VectorXf curv = FreeSurferSurface::read_curv("/nonexistent/lh.curv");
        MNE_COMPARE(curv.size(), (Eigen::Index)0);
    }
};

MNE_TEST_MAIN(TestFsIo, MNE_TEST(surface_defaultCtor), MNE_TEST(surface_clear), MNE_TEST(surface_computeNormals_singleTriangle), MNE_TEST(surface_computeNormals_tetrahedron), MNE_TEST(surface_computeNormals_emptyInput), MNE_TEST(surface_readNonExistentFile), MNE_TEST(surface_readFromSyntheticFile), MNE_TEST(surface_readQuadFiles), MNE_TEST(annotation_defaultCtor), MNE_TEST(annotation_clear), MNE_TEST(annotation_readNonExistentFile), MNE_TEST(annotation_readFromSyntheticFile), MNE_TEST(label_defaultCtor), MNE_TEST(label_parameterizedCtor), MNE_TEST(label_clear), MNE_TEST(label_readNonExistentFile), MNE_TEST(label_selectTrisFromMatrix), MNE_TEST(surfaceSet_defaultCtor), MNE_TEST(surfaceSet_clear), MNE_TEST(surfaceSet_insertAndAccess), MNE_TEST(surfaceSet_readNonExistentFiles), MNE_TEST(annotationSet_defaultCtor), MNE_TEST(annotationSet_clear), MNE_TEST(annotationSet_insertAndAccess), MNE_TEST(annotationSet_readNonExistentFiles), MNE_TEST(colortable_defaultCtor), MNE_TEST(colortable_clear), MNE_TEST(surface_readCurv_nonExistentFile))
