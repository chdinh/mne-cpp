//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     test_acq_dlpack_export.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     November 2026
 * @brief    Tests for dlpack_export.h: tensor descriptors per format, layout and memory kind, and a NumPy round trip.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "../common/mne_test.h"

#include <mne/base/process.h>
#include <mne/acq/dlpack_export.h>
#include <mne/base/string_utils.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <cstdint>
#include <memory>
#include <vector>
#include <format>
#include <string>
#include <cstddef>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;
using namespace std::chrono_literals;

extern "C" DLManagedTensorVersioned* dlpack_export_probe_export(int format, int planar, int channels, int samples);
extern "C" int dlpack_export_probe_release();

namespace
{
StreamInfo makeInfo(SampleFormat format, std::size_t channels)
{
    StreamInfo info;
    info.name = "test";
    info.format = format;
    info.sfreq = 1000.0;
    for (std::size_t c = 0; c < channels; ++c) {
        StreamChannelInfo ch;
        ch.name = "ch" + std::to_string(c);
        info.channels.push_back(ch);
    }
    return info;
}

// Consumer side: wraps the probe's tensor in a capsule and lets NumPy read it, for every format and layout.
constexpr const char* kNumPyScript = R"(
import ctypes, os, sys
import numpy as np
probe, libdir = sys.argv[1], sys.argv[2]
if hasattr(os, "add_dll_directory"):
    os.add_dll_directory(libdir)
lib = ctypes.CDLL(probe)
lib.dlpack_export_probe_export.restype = ctypes.c_void_p
lib.dlpack_export_probe_export.argtypes = [ctypes.c_int] * 4
capsule = ctypes.pythonapi.PyCapsule_New
capsule.restype = ctypes.py_object
capsule.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]

class View:
    def __init__(self, ptr):
        self.ptr = ptr
    def __dlpack__(self, stream=None, max_version=None, dl_device=None, copy=None):
        return capsule(self.ptr, b"dltensor_versioned", None)
    def __dlpack_device__(self):
        return (1, 0)

channels, samples = 5, 37
expected = np.arange(samples)[None, :] * 16.0 + np.arange(channels)[:, None] - 100.0
formats = {1: np.int16, 3: np.int32, 4: np.float32, 5: np.float64, 7: np.complex64}
for code, dtype in formats.items():
    for planar in (0, 1):
        ptr = lib.dlpack_export_probe_export(code, planar, channels, samples)
        assert ptr, (code, planar)
        a = np.from_dlpack(View(ptr))
        want = (expected - 1j * expected) if code == 7 else expected
        assert a.dtype == dtype and a.shape == (channels, samples), (code, planar, a.dtype, a.shape)
        assert not a.flags.writeable, (code, planar)
        assert np.array_equal(a, want.astype(dtype)), (code, planar)
        del a
        assert lib.dlpack_export_probe_release() == 0, (code, planar)
print("NUMPY_OK")
)";
} // namespace

//=============================================================================================================

class TestDLPackExport
{
public:
    void testDescriptor_data();
    void testDescriptor();
    void testUnsupported();
    void testMemoryKinds();
    void testNumPyRoundTrip();
};

//=============================================================================================================

void TestDLPackExport::testDescriptor_data()
{
    mne::test::add_column<int>("format");
    mne::test::add_column<bool>("planar");
    mne::test::add_column<int>("code");
    mne::test::add_column<int>("bits");
    const struct
    {
        SampleFormat format;
        DLDataTypeCode code;
        int bits;
    } kinds[] = {{SampleFormat::Int16, kDLInt, 16},
                 {SampleFormat::Int32, kDLInt, 32},
                 {SampleFormat::Float32, kDLFloat, 32},
                 {SampleFormat::Float64, kDLFloat, 64},
                 {SampleFormat::ComplexFloat32, kDLComplex, 64}};
    for (const auto& k : kinds) {
        for (const bool planar : {false, true}) {
            mne::test::new_row(std::format("{} {}", int(k.format), planar ? "planar" : "interleaved"))
                << int(k.format) << planar << int(k.code) << k.bits;
        }
    }
}

void TestDLPackExport::testDescriptor()
{
    MNE_FETCH(int, format);
    MNE_FETCH(bool, planar);
    MNE_FETCH(int, code);
    MNE_FETCH(int, bits);
    DLManagedTensorVersioned* m = dlpack_export_probe_export(format, planar ? 1 : 0, 5, 37);
    MNE_VERIFY(m != nullptr);
    const DLTensor& t = m->dl_tensor;
    MNE_COMPARE(m->version.major, std::uint32_t(DLPACK_MAJOR_VERSION));
    MNE_COMPARE(m->flags & DLPACK_FLAG_BITMASK_READ_ONLY, std::uint64_t(DLPACK_FLAG_BITMASK_READ_ONLY));
    MNE_COMPARE(int(t.device.device_type), int(kDLCPU));
    MNE_COMPARE(t.ndim, 2);
    MNE_COMPARE(int(t.dtype.code), code);
    MNE_COMPARE(int(t.dtype.bits), bits);
    MNE_COMPARE(int(t.dtype.lanes), 1);
    MNE_COMPARE(t.shape[0], std::int64_t(5));
    MNE_COMPARE(t.shape[1], std::int64_t(37));
    if (planar) {
        MNE_COMPARE(t.strides[1], std::int64_t(1));
        MNE_VERIFY(t.strides[0] >= 37);
    } else {
        MNE_COMPARE(t.strides[0], std::int64_t(1));
        MNE_COMPARE(t.strides[1], std::int64_t(5));
    }
    MNE_COMPARE(t.byte_offset, std::uint64_t(0));
    m->deleter(m);
    MNE_COMPARE(dlpack_export_probe_release(), 0);
}

//=============================================================================================================

void TestDLPackExport::testUnsupported()
{
    for (const SampleFormat format : {SampleFormat::Int24Packed, SampleFormat::ComplexInt16}) {
        auto writer = StreamWriter::create(makeInfo(format, 2));
        MNE_VERIFY(writer);
        auto reader = writer->stream().reader(StreamReader::ReadMode::Lossless);
        MNE_VERIFY(writer->beginWrite(4));
        writer->commit(4);
        auto view = reader->acquire(4, 0ns);
        MNE_VERIFY(view);
        MNE_VERIFY(to_dlpack(*view).error() == StreamErrorCode::UnsupportedFormat);
        MNE_VERIFY(reader->release(*view).ok());
    }
    auto writer = StreamWriter::create(makeInfo(SampleFormat::Float32, 2));
    auto reader = writer->stream().reader(StreamReader::ReadMode::Lossless);
    MNE_VERIFY(writer->beginWrite(4));
    writer->commit(4);
    auto view = reader->acquire(4, 0ns);
    MNE_VERIFY(view && view->partCount() == 1);
    MNE_VERIFY(to_dlpack(*view, 1).error() == StreamErrorCode::InvalidParameter);
    MNE_VERIFY(reader->release(*view).ok());
}

//=============================================================================================================

void TestDLPackExport::testMemoryKinds()
{
    // Pinned host, GPU and managed memory map to the CUDA device types with the ring's device ordinal. The
    // samples are never touched, so plain host memory stands in for them.
    constexpr std::size_t kCapacity = 1024;
    constexpr std::size_t kBytes = kCapacity * 3 * sizeof(float);
    const struct
    {
        RingMemoryKind kind;
        DLDeviceType type;
    } kinds[] = {{RingMemoryKind::HostPinned, kDLCUDAHost},
                 {RingMemoryKind::Device, kDLCUDA},
                 {RingMemoryKind::Managed, kDLCUDAManaged}};
    for (const auto& k : kinds) {
        std::unique_ptr<std::byte[], void (*)(std::byte*)> buffer(
            static_cast<std::byte*>(::operator new[](kBytes, std::align_val_t(4096))),
            [](std::byte* p) { ::operator delete[](p, std::align_val_t(4096)); });
        SampleStreamOptions options;
        options.lockMemory = false;
        options.prefault = false;
        options.external.data = buffer.get();
        options.external.bytes = kBytes;
        options.external.memory = {k.kind, 2};
        auto writer = StreamWriter::create(makeInfo(SampleFormat::Float32, 3), options);
        MNE_VERIFY(writer);
        auto reader = writer->stream().reader(StreamReader::ReadMode::Lossless);
        MNE_VERIFY(writer->grant(8).ok());
        writer->commit(8);
        auto view = reader->acquire(8, 0ns);
        MNE_VERIFY(view);
        auto tensor = to_dlpack(*view);
        MNE_VERIFY(tensor);
        MNE_COMPARE(int((*tensor)->dl_tensor.device.device_type), int(k.type));
        MNE_COMPARE((*tensor)->dl_tensor.device.device_id, 2);
        MNE_COMPARE(static_cast<const void*>((*tensor)->dl_tensor.data), static_cast<const void*>(buffer.get()));
        (*tensor)->deleter(*tensor);
        MNE_VERIFY(reader->release(*view).ok());
    }
}

//=============================================================================================================

void TestDLPackExport::testNumPyRoundTrip()
{
    if (std::string_view(DLPACK_EXPORT_PROBE_PATH).empty()) {
        MNE_SKIP("no loadable probe library in this build (sanitizers)");
    }
    const std::vector<std::string> check = {"-c", "import numpy, sys; sys.exit(0 if hasattr(numpy, 'from_dlpack') else 1)"};
    std::string python;
    mne::ProcessOptions probeOptions;
    probeOptions.timeout = std::chrono::milliseconds(60000);
    for (const std::string& candidate : {std::string("python3"), std::string("python")}) {
        if (mne::run_process(candidate, check, probeOptions).ok()) {
            python = candidate;
            break;
        }
    }
    if (python.empty()) {
        MNE_SKIP("no Python with NumPy >= 1.22 on PATH");
    }
    mne::ProcessOptions runOptions;
    runOptions.timeout = std::chrono::milliseconds(120000);
    const mne::ProcessResult run = mne::run_process(python, std::vector<std::string>{"-c", kNumPyScript, DLPACK_EXPORT_PROBE_PATH, ACQ_LIBRARY_DIR}, runOptions);
    MNE_VERIFY(run.started && !run.timed_out);
    const std::string output = run.std_out + run.std_err;
    MNE_VERIFY2(run.exit_code == 0 && output.contains("NUMPY_OK"), output);
}

//=============================================================================================================

MNE_TEST_MAIN(TestDLPackExport, MNE_TEST_DATA(testDescriptor), MNE_TEST(testUnsupported), MNE_TEST(testMemoryKinds), MNE_TEST(testNumPyRoundTrip))
