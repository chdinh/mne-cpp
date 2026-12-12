//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     test_acq_stream_error.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     November 2026
 * @brief    Tests for the mne_acq error catalogue and StreamExpected.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "../common/mne_test.h"
#include <mne/acq/stream_error.h>
#include <mne/acq/acq_global.h>
#include <mne/acq/sample_format.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <cstring>
#include <memory>
#include <set>
#include <string>
#include <string_view>
#include <format>
#include <utility>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;

//=============================================================================================================

class TestStreamError
{
public:
    void testCatalogueIsComplete();
    void testUnknownCodeMapsToInternal();
    void testContextAndText();
    void testExpectedValueAndError();
    void testExpectedMoveOnly();
    void testSampleFormatNamesAndBuildInfo();
};

//=============================================================================================================

void TestStreamError::testCatalogueIsComplete()
{
    std::set<std::string_view> names;
    std::set<std::string_view> anchors;
    std::size_t entries = 0;
    for (int v = 0; v <= 0xFFFF; ++v) {
        const auto code = static_cast<StreamErrorCode>(v);
        const StreamErrorInfo& info = stream_error_info(code);
        if (info.code != code) {
            continue;
        }
        ++entries;
        MNE_VERIFY2(!info.name.empty(), std::format("code {} has no name", v));
        MNE_VERIFY2(!info.message.empty(), info.name.data());
        MNE_VERIFY2(code == StreamErrorCode::None || !info.fix.empty(), info.name.data());
        // Anchors resolve on the generated page doc/website/docs/manual/acq-errors.mdx.
        constexpr std::string_view kPage = "acq-errors#";
        MNE_VERIFY2(info.docAnchor.starts_with(kPage) && info.docAnchor.size() > kPage.size(), info.name.data());
        MNE_VERIFY2(anchors.insert(info.docAnchor).second, info.name.data());
        MNE_VERIFY2(names.insert(info.name).second, info.name.data());
    }
    // None, 8 data-path codes and 20 control-path codes; update when codes are added.
    MNE_COMPARE(entries, std::size_t(29));
}

//=============================================================================================================

void TestStreamError::testUnknownCodeMapsToInternal()
{
    const StreamErrorInfo& info = stream_error_info(static_cast<StreamErrorCode>(4242));
    MNE_COMPARE(info.code, StreamErrorCode::Internal);
}

//=============================================================================================================

void TestStreamError::testContextAndText()
{
    const StreamError plain(StreamErrorCode::Timeout);
    MNE_VERIFY(!plain.ok());
    MNE_VERIFY(plain.context().empty());
    MNE_VERIFY(plain == StreamErrorCode::Timeout);

    const StreamError withContext(StreamErrorCode::UnknownScheme, "foo://bar");
    MNE_VERIFY(withContext.context() == "foo://bar");
    const std::string text = withContext.text();
    MNE_VERIFY(text.find("foo://bar") != std::string::npos);
    MNE_VERIFY(text.find(std::string(withContext.info().message)) != std::string::npos);
    MNE_VERIFY(text.find(std::string(withContext.info().fix)) != std::string::npos);

    StreamError copy = withContext;
    MNE_VERIFY(copy.context() == withContext.context());
    copy = StreamError();
    MNE_VERIFY(copy.ok());
    MNE_VERIFY(withContext.context() == "foo://bar");
}

//=============================================================================================================

void TestStreamError::testExpectedValueAndError()
{
    StreamExpected<int> value(42);
    MNE_VERIFY(value.hasValue());
    MNE_COMPARE(*value, 42);
    MNE_VERIFY(value.error().ok());

    StreamExpected<int> error(StreamErrorCode::Overrun);
    MNE_VERIFY(!error);
    MNE_VERIFY(error.error() == StreamErrorCode::Overrun);

    StreamExpected<int> copy = value;
    copy = error;
    MNE_VERIFY(!copy.hasValue());
    copy = value;
    MNE_COMPARE(*copy, 42);

    StreamExpected<std::string> text(std::string("abc"));
    MNE_COMPARE(text->size(), std::size_t(3));
}

//=============================================================================================================

void TestStreamError::testExpectedMoveOnly()
{
    StreamExpected<std::unique_ptr<int>> owned(std::make_unique<int>(7));
    StreamExpected<std::unique_ptr<int>> moved(std::move(owned));
    MNE_VERIFY(moved.hasValue());
    MNE_COMPARE(**moved, 7);
    std::unique_ptr<int> out = std::move(moved).value();
    MNE_COMPARE(*out, 7);

    // A move-only value is taken straight out of a temporary result, as in *stream.reader(mode).
    auto make = [] {
        return StreamExpected<std::unique_ptr<int>>(std::make_unique<int>(9));
    };
    std::unique_ptr<int> direct = *make();
    MNE_COMPARE(*direct, 9);

    // A named value is copied in once, not twice.
    const std::string name = "abc";
    StreamExpected<std::string> copied(name);
    MNE_COMPARE(*copied, name);
}

//=============================================================================================================

void TestStreamError::testSampleFormatNamesAndBuildInfo()
{
    MNE_VERIFY(sample_format_name(SampleFormat::Int16) == "int16");
    MNE_VERIFY(sample_format_name(SampleFormat::Int24Packed) == "int24");
    MNE_VERIFY(sample_format_name(SampleFormat::Int32) == "int32");
    MNE_VERIFY(sample_format_name(SampleFormat::Float32) == "float32");
    MNE_VERIFY(sample_format_name(SampleFormat::Float64) == "float64");
    MNE_VERIFY(sample_format_name(SampleFormat::ComplexInt16) == "cint16");
    MNE_VERIFY(sample_format_name(SampleFormat::ComplexFloat32) == "cfloat32");
    MNE_VERIFY(sample_format_name(static_cast<SampleFormat>(0)) == "unknown");
    MNE_COMPARE(bytes_per_sample(static_cast<SampleFormat>(0)), std::size_t(0));
    MNE_VERIFY(is_complex(SampleFormat::ComplexInt16) && !is_complex(SampleFormat::Float64));
    Int24 negative{{0xFF, 0xFF, 0xFF}};
    MNE_COMPARE(negative.value(), -1);
    MNE_VERIFY(std::strlen(acq_build_date_time()) > 0 && std::strlen(acq_build_hash()) > 0 && std::strlen(acq_build_hash_long()) > 0);
}

//=============================================================================================================

MNE_TEST_MAIN(TestStreamError, MNE_TEST(testCatalogueIsComplete), MNE_TEST(testUnknownCodeMapsToInternal), MNE_TEST(testContextAndText), MNE_TEST(testExpectedValueAndError), MNE_TEST(testExpectedMoveOnly), MNE_TEST(testSampleFormatNamesAndBuildInfo))
