//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     test_nifti_reader.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    2.3.0
 * @date     May, 2026
 * @brief    Round-trip tests for the NIfTI-1 reader (.nii and .nii.gz).
 *
 *           A tiny synthetic 4x5x6 float volume with an explicit sform is
 *           written to a temp .nii on disk, loaded via @ref MRIVolume::read,
 *           and the geometry, datatype, scalar values, and per-slice
 *           transforms are checked. The same buffer is gzip-compressed in
 *           memory and round-tripped via the @c .nii.gz extension to cover
 *           the decompression path.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "../common/mne_test.h"
#include <mne/base/endian.h>
#include <mne/base/string_utils.h>
#include <mne/base/temporary_directory.h>
#include <mne/math/geometry.h>
#include <mne/mri/nifti_reader.h>
#include <mne/mri/mri_types.h>
#include <mne/mri/mri_volume.h>
#include <mne/io/fiff/fiff_constants.h>
#include <zlib.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <filesystem>
#include <format>
#include <fstream>
#include <system_error>
#include <string>
#include <vector>
#include <cstdint>
#include <utility>
#include <cmath>
#include <algorithm>
#include <cstring>

using namespace mne;

namespace
{

std::string makeSyntheticNifti(int nx, int ny, int nz, float dx, float dy, float dz)
{
    // 348-byte header + 4-byte gap to vox_offset (352), then nx*ny*nz floats in fortran order.
    const int hdrSize = 348;
    const int dataOff = 352;
    std::string buf(static_cast<std::size_t>(dataOff + nx * ny * nz * 4), '\0');

    auto putI32 = [&](int off, std::int32_t v) {
        std::int32_t le = mne::to_little_endian<std::int32_t>(v);
        std::memcpy(buf.data() + off, &le, 4);
    };
    auto putI16 = [&](int off, std::int16_t v) {
        std::int16_t le = mne::to_little_endian<std::int16_t>(v);
        std::memcpy(buf.data() + off, &le, 2);
    };
    auto putF32 = [&](int off, float v) {
        std::uint32_t raw;
        std::memcpy(&raw, &v, 4);
        std::uint32_t le = mne::to_little_endian<std::uint32_t>(raw);
        std::memcpy(buf.data() + off, &le, 4);
    };

    putI32(0, hdrSize); // sizeof_hdr
    putI16(40, 3);      // dim[0] = ndim
    putI16(42, static_cast<std::int16_t>(nx));
    putI16(44, static_cast<std::int16_t>(ny));
    putI16(46, static_cast<std::int16_t>(nz));
    putI16(48, 1);    // dim[4] = nt
    putI16(70, 16);   // datatype = DT_FLOAT32
    putI16(72, 32);   // bitpix
    putF32(76, 1.0f); // pixdim[0] = qfac
    putF32(80, dx);
    putF32(84, dy);
    putF32(88, dz);
    putF32(108, static_cast<float>(dataOff)); // vox_offset
    putF32(112, 1.0f);                        // scl_slope
    putF32(116, 0.0f);                        // scl_inter
    putI16(254, 1);                           // sform_code = NIFTI_XFORM_SCANNER_ANAT
    // srow_x = (dx, 0, 0, -dx*nx/2); srow_y = (0, dy, 0, -dy*ny/2); srow_z = (0, 0, dz, -dz*nz/2)
    putF32(280, dx);
    putF32(284, 0);
    putF32(288, 0);
    putF32(292, -0.5f * dx * nx);
    putF32(296, 0);
    putF32(300, dy);
    putF32(304, 0);
    putF32(308, -0.5f * dy * ny);
    putF32(312, 0);
    putF32(316, 0);
    putF32(320, dz);
    putF32(324, -0.5f * dz * nz);
    std::memcpy(buf.data() + 344, "n+1\0", 4); // magic

    // Voxel payload: value = ix + 10*iy + 100*iz, in fortran order.
    char* data = buf.data() + dataOff;
    for (int iz = 0; iz < nz; ++iz) {
        for (int iy = 0; iy < ny; ++iy) {
            for (int ix = 0; ix < nx; ++ix) {
                const int idx = ix + nx * (iy + ny * iz);
                float v = static_cast<float>(ix + 10 * iy + 100 * iz);
                std::uint32_t raw;
                std::memcpy(&raw, &v, 4);
                std::uint32_t le = mne::to_little_endian<std::uint32_t>(raw);
                std::memcpy(data + idx * 4, &le, 4);
            }
        }
    }

    return buf;
}

/** Writes @p bytes to the file @p path; true when all were written. */
bool writeFile(const std::filesystem::path& path, const std::string& bytes)
{
    std::ofstream file(path, std::ios::binary);
    file.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    return file.good();
}

bool writeGz(const std::string& path, const std::string& raw)
{
    // Compress in memory with a gzip wrapper (MAX_WBITS + 16), mirroring the
    // library's inflateInit2(&strm, MAX_WBITS + 16) decoder.
    z_stream strm;
    std::memset(&strm, 0, sizeof(strm));
    if (deflateInit2(&strm, 6, Z_DEFLATED, MAX_WBITS + 16, 8, Z_DEFAULT_STRATEGY) != Z_OK) {
        return false;
    }

    std::string out(deflateBound(&strm, static_cast<uLong>(raw.size())), '\0');
    strm.next_in = reinterpret_cast<Bytef*>(const_cast<char*>(raw.data()));
    strm.avail_in = static_cast<uInt>(raw.size());
    strm.next_out = reinterpret_cast<Bytef*>(out.data());
    strm.avail_out = static_cast<uInt>(out.size());

    const int ret = deflate(&strm, Z_FINISH);
    const uLong produced = strm.total_out;
    deflateEnd(&strm);
    if (ret != Z_STREAM_END) {
        return false;
    }
    out.resize(produced);
    return writeFile(mne::path_from_utf8(path), out);
}

} // namespace

class TestNIfTIReader
{
public:
    void roundTripNii();
    void roundTripNiiGz();
    void readsEveryDatatypeAndForm_data();
    void readsEveryDatatypeAndForm();
    void rejectsBrokenFiles();
};

void TestNIfTIReader::roundTripNii()
{
    const int nx = 4, ny = 5, nz = 6;
    const float dx = 1.5f, dy = 1.25f, dz = 2.0f;
    const std::string buf = makeSyntheticNifti(nx, ny, nz, dx, dy, dz);

    const mne::TemporaryDirectory dir{"test_nifti_reader"};
    const std::string path = mne::utf8_from_path(dir.file_path("volume.nii"));
    MNE_VERIFY(writeFile(mne::path_from_utf8(path), buf));

    MRIVolume vol;
    MNE_VERIFY(vol.read(path));
    MNE_VERIFY(vol.isValid());
    MNE_COMPARE(vol.width, nx);
    MNE_COMPARE(vol.height, ny);
    MNE_COMPARE(vol.depth, nz);
    MNE_COMPARE(vol.slices.size(), nz);
    MNE_VERIFY(std::abs(vol.xsize - dx) < 1e-4f);
    MNE_VERIFY(std::abs(vol.ysize - dy) < 1e-4f);
    MNE_VERIFY(std::abs(vol.zsize - dz) < 1e-4f);

    const auto& sliceMid = vol.slices[nz / 2];
    MNE_COMPARE(sliceMid.pixelFormat, FIFFV_MRI_PIXEL_FLOAT);
    MNE_COMPARE(sliceMid.pixelsFloat.size(), nx * ny);
    const float expected = static_cast<float>(0 + 10 * 0 + 100 * (nz / 2));
    MNE_VERIFY(std::abs(sliceMid.pixelsFloat[0] - expected) < 1e-4f);

    const float expectedCorner = static_cast<float>((nx - 1) + 10 * (ny - 1) + 100 * (nz / 2));
    MNE_VERIFY(std::abs(sliceMid.pixelsFloat[nx * ny - 1] - expectedCorner) < 1e-4f);
}

void TestNIfTIReader::roundTripNiiGz()
{
    const int nx = 3, ny = 3, nz = 3;
    const std::string buf = makeSyntheticNifti(nx, ny, nz, 1.0f, 1.0f, 1.0f);

    const mne::TemporaryDirectory dir{"test_nifti_reader"};
    MNE_VERIFY(dir.is_valid());
    const std::string path = mne::utf8_from_path(dir.file_path("volume.nii.gz"));
    MNE_VERIFY2(writeGz(path, buf), "failed to gzip synthetic NIfTI");

    MRIVolume vol;
    MNE_VERIFY(vol.read(path));
    MNE_COMPARE(vol.width, nx);
    MNE_COMPARE(vol.depth, nz);
    MNE_VERIFY(!vol.slices.empty());
    MNE_COMPARE(vol.slices.back().pixelsFloat.size(), nx * ny);
}

namespace
{

// Rewrites the synthetic float volume as another datatype and byte order, with a qform instead of the sform
std::string variant(std::int16_t datatype, int bytesPerVoxel, bool bigEndian, bool qform, float slope, float inter)
{
    const int nx = 4, ny = 5, nz = 6, n = nx * ny * nz;
    std::string buf = makeSyntheticNifti(nx, ny, nz, 1.5f, 1.25f, 2.0f);
    buf.resize(static_cast<std::size_t>(352 + n * bytesPerVoxel));
    const auto put = [&](int off, const void* le, int size) {
        char* dst = buf.data() + off;
        std::memcpy(dst, le, size);
        if (bigEndian)
            std::reverse(dst, dst + size);
    };
    const auto putI16 = [&](int off, std::int16_t v) {
        put(off, &v, 2);
    };
    const auto putF32 = [&](int off, float v) {
        put(off, &v, 4);
    };
    const std::int32_t hdr = 348;
    put(0, &hdr, 4);
    for (const auto& [off, v] : {std::pair{40, 3}, std::pair{42, nx}, std::pair{44, ny}, std::pair{46, nz}, std::pair{48, 1}})
        putI16(off, static_cast<std::int16_t>(v));
    putI16(70, datatype);
    putI16(72, static_cast<std::int16_t>(8 * bytesPerVoxel));
    putF32(76, qform ? -1.0f : 1.0f);
    putF32(80, 1.5f);
    putF32(84, 1.25f);
    putF32(88, 2.0f);
    putF32(108, 352.0f);
    putF32(112, slope);
    putF32(116, inter);
    putI16(252, qform ? 1 : 0);
    putI16(254, qform ? 0 : 1);
    for (int k = 0; k < 12; ++k) {
        float sform;
        std::memcpy(&sform, buf.data() + 280 + 4 * k, 4);
        putF32(280 + 4 * k, mne::from_little_endian(sform));
    }
    for (const auto& [off, v] : {std::pair{256, 0.1f}, std::pair{260, 0.2f}, std::pair{264, 0.3f}, std::pair{268, 10.0f}, std::pair{272, -20.0f}, std::pair{276, 30.0f}})
        putF32(off, v);
    // Voxel i holds i - 30, so that the signed types see negative values
    for (int i = 0; i < n; ++i) {
        const std::int32_t value = i - 30;
        const float f = static_cast<float>(value);
        const std::int8_t i8 = static_cast<std::int8_t>(value);
        const std::int16_t i16 = static_cast<std::int16_t>(value);
        put(352 + i * bytesPerVoxel, datatype == 16 ? static_cast<const void*>(&f) : bytesPerVoxel == 1 ? static_cast<const void*>(&i8)
                : bytesPerVoxel == 2                                                                    ? static_cast<const void*>(&i16)
                                                                                                        : static_cast<const void*>(&value),
            bytesPerVoxel);
    }
    return buf;
}

/** The largest difference in mm between a transform in metres and one with lengths in mm. */
float largest_difference_mm(const Transform3D<float>& metres, const Transform3D<float>& millimetres)
{
    float largest = 0.0f;
    for (std::size_t i = 0; i < 16; ++i) {
        largest = std::max(largest, std::abs((i % 4 == 3 ? 1.0f : 1000.0f) * metres[i] - millimetres[i]));
    }
    return largest;
}

std::string writeTemp(const mne::TemporaryDirectory& dir, const std::string& name, const std::string& bytes)
{
    if (!writeFile(dir.file_path(name), bytes))
        return {};
    return mne::utf8_from_path(dir.file_path(name));
}

} // namespace

void TestNIfTIReader::readsEveryDatatypeAndForm_data()
{
    mne::test::add_column<int>("datatype");
    mne::test::add_column<int>("bytes");
    mne::test::add_column<bool>("bigEndian");
    mne::test::add_column<bool>("qform");
    mne::test::add_column<float>("slope");
    mne::test::add_column<float>("inter");
    mne::test::new_row("uint8") << 2 << 1 << false << false << 1.0f << 0.0f;
    mne::test::new_row("int8 big-endian") << 256 << 1 << true << false << 1.0f << 0.0f;
    mne::test::new_row("int16 big-endian qform") << 4 << 2 << true << true << 1.0f << 0.0f;
    mne::test::new_row("uint16") << 512 << 2 << false << true << 1.0f << 0.0f;
    mne::test::new_row("int32 scaled") << 8 << 4 << false << false << 2.0f << 1.0f;
    mne::test::new_row("float32 big-endian scaled") << 16 << 4 << true << true << 0.5f << -3.0f;
    mne::test::new_row("int16 scaled") << 4 << 2 << false << false << 0.1f << -2.5f;
    mne::test::new_row("int8 scaled") << 256 << 1 << false << false << 0.5f << 1.0f;
    mne::test::new_row("uint8 scaled") << 2 << 1 << false << false << 3.0f << -7.0f;
    mne::test::new_row("int16 with slope 0") << 4 << 2 << false << false << 0.0f << 5.0f;
}

void TestNIfTIReader::readsEveryDatatypeAndForm()
{
    MNE_FETCH(int, datatype);
    MNE_FETCH(int, bytes);
    MNE_FETCH(bool, bigEndian);
    MNE_FETCH(bool, qform);
    MNE_FETCH(float, slope);
    MNE_FETCH(float, inter);
    const mne::TemporaryDirectory dir{"test_nifti_reader"};
    MRIVolume vol;
    MNE_VERIFY(vol.read(writeTemp(dir, "v.nii", variant(static_cast<std::int16_t>(datatype), bytes, bigEndian, qform, slope, inter))));
    MNE_COMPARE(vol.width, 4);
    MNE_COMPARE(vol.depth, 6);

    // The affine is the one nibabel 5.3.3 reports (get_qform / get_sform), in metres
    const auto expected = qform ? make_transform<float>({1.109999975f, 0.894625695f, -0.46641711f}, {-0.64552141f, 0.999999981f, 0.381840473f}, {-0.861889494f, 0.13094473f, -1.799999994f}, {10, -20, 30}) : make_transform<float>({1.5f, 0, 0}, {0, 1.25f, 0}, {0, 0, 2}, {-3, -3.125f, -6});
    MNE_VERIFY(largest_difference_mm(vol.computeVox2Ras(), expected) < 1e-3f);

    // The values of nibabel's get_fdata(): signed values keep their sign, and every datatype is scaled
    const std::vector<float> values = vol.voxelDataAsFloat();
    MNE_COMPARE(values.size(), std::size_t{120});
    for (int i = 0; i < 120; ++i) {
        const int stored = datatype == 2 ? (i - 30) & 0xff : (datatype == 512 ? (i - 30) & 0xffff : i - 30);
        const double physical = slope == 0.0f ? stored : static_cast<double>(slope) * stored + static_cast<double>(inter);
        MNE_COMPARE(values[static_cast<std::size_t>(i)], static_cast<float>(physical));
    }
    // Voxels 0, 29, 30 and 119 as nibabel 5.5.0 printed them
    if (datatype == 4 && slope == 0.1f) {
        MNE_COMPARE(values[0], -5.5f);
        MNE_COMPARE(values[29], -2.5999999046325684f);
        MNE_COMPARE(values[30], -2.5f);
        MNE_COMPARE(values[119], 6.400000095367432f);
    }

    // Whole numbers without a sign keep the compact format of the file
    const bool compact = (datatype == 2 || datatype == 512) && slope == 1.0f;
    MNE_COMPARE(vol.slices[0].pixelFormat == FIFFV_MRI_PIXEL_FLOAT, !compact);

    // The MRI frame is surface RAS: FreeSurfer's get_vox2ras_tkr() of 4 x 5 x 6 voxels of 1.5 x 1.25 x 2 mm. The
    // header leads to scanner RAS instead.
    const auto surface = make_transform<float>({-1.5f, 0, 0}, {0, 0, -1.25f}, {0, 2, 0}, {3, -6, 3.125f});
    MNE_COMPARE(vol.voxelSurfRasT.from, FIFFV_MNE_COORD_MRI_VOXEL);
    MNE_COMPARE(vol.voxelSurfRasT.to, FIFFV_COORD_MRI);
    MNE_VERIFY(largest_difference_mm(vol.voxelSurfRasT.matrix(), surface) < 1e-5f);
    const Vec3<float> corner = transform_point(vol.slices[3].trans.matrix(), {1, 2, 0});
    const Vec3<float> voxel = transform_point(surface, {1, 2, 3});
    for (std::size_t axis = 0; axis < 3; ++axis) {
        MNE_VERIFY(std::abs(1000.0f * corner[axis] - voxel[axis]) < 1e-5f);
    }
}

void TestNIfTIReader::rejectsBrokenFiles()
{
    const mne::TemporaryDirectory dir{"test_nifti_reader"};
    const std::string good = variant(16, 4, false, false, 1.0f, 0.0f);
    MRIVolume vol;
    MNE_VERIFY(vol.read(writeTemp(dir, "good.nii", good)));
    const auto withI16 = [&good](int off, std::int16_t v) {
        std::string b = good;
        const std::int16_t le = mne::to_little_endian(v);
        std::memcpy(b.data() + off, &le, 2);
        return b;
    };
    std::string notNifti = good;
    const std::int32_t size347 = mne::to_little_endian<std::int32_t>(347);
    std::memcpy(notNifti.data(), &size347, 4);
    const std::vector<std::pair<std::string, std::string>> broken = {
        {"short.nii", good.substr(0, 100)},
        {"magic.nii", notNifti},
        {"flat.nii", withI16(40, 2)},
        {"double.nii", withI16(70, 64)},
        {"truncated.nii", good.substr(0, good.size() - 4)},
        {"empty.nii.gz", std::string()},
        {"garbage.nii.gz", std::string("not gzip at all")},
    };
    for (const auto& [name, bytes] : broken) {
        MNE_VERIFY2(!NIfTIReader::read(writeTemp(dir, name, bytes), vol), name);
    }
    MNE_VERIFY(!NIfTIReader::read(utf8_from_path(dir.file_path("missing.nii")), vol));

    // A gzip stream cut short ends in an error, not an endless wait for more input
    const std::string gz = mne::utf8_from_path(dir.file_path("cut.nii.gz"));
    MNE_VERIFY(writeGz(gz, good));
    const std::filesystem::path cut = mne::path_from_utf8(gz);
    std::error_code error;
    const std::uintmax_t size = std::filesystem::file_size(cut, error);
    MNE_VERIFY(!error);
    std::filesystem::resize_file(cut, size / 2, error);
    MNE_VERIFY(!error);
    MNE_VERIFY(!NIfTIReader::read(gz, vol));
}

MNE_TEST_MAIN(TestNIfTIReader, MNE_TEST(roundTripNii), MNE_TEST(roundTripNiiGz), MNE_TEST_DATA(readsEveryDatatypeAndForm), MNE_TEST(rejectsBrokenFiles))
