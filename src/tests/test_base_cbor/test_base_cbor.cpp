//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     test_base_cbor.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     November 2026
 * @brief    Tests the CBOR classes against Qt's: encoded bytes, decoding, JSON conversion and malformed input. The
 *           bytes and JSON text are those Qt 6.12 gave, frozen when the test left Qt Test (TASK 26).
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "../common/mne_test.h"
#include <mne/base/cbor.h>
#include <mne/base/json.h>
#include <mne/base/string_utils.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;

//=============================================================================================================
// DEFINE STATICS AND LOCAL METHODS
//=============================================================================================================

namespace
{

/** The bytes written as hexadecimal digits in @p hex. */
CborByteArray fromHex(std::string_view hex)
{
    const auto digit = [](char c) {
        return c <= '9' ? c - '0' : c - 'a' + 10;
    };
    CborByteArray out;
    for (std::size_t i = 0; i + 1 < hex.size(); i += 2) {
        out.push_back(static_cast<std::byte>(digit(hex[i]) * 16 + digit(hex[i + 1])));
    }
    return out;
}

/** A tree built with mne_base, and the CBOR bytes (hex) and JSON text {"v": value} QCborValue wrote for it. */
struct Sample
{
    const char* cbor;
    const char* json;
    CBORValue ours;
};

std::vector<Sample> samples()
{
    const CborByteArray blob = fromHex("0001feff");
    CBORMap map;
    map["zeta"] = 1;
    map["alpha"] = "\xC2\xB5V";
    map["nested"] = CBORArray{true, nullptr, 2.5};

    std::vector<Sample> pairs{
        {"00", "{\"v\":0}", 0},
        {"17", "{\"v\":23}", 23},
        {"1818", "{\"v\":24}", 24},
        {"18ff", "{\"v\":255}", 255},
        {"190100", "{\"v\":256}", 256},
        {"19ffff", "{\"v\":65535}", 65535},
        {"1a00010000", "{\"v\":65536}", 65536},
        {"1b0000000100000000", "{\"v\":4294967296}", std::int64_t{4294967296LL}},
        {"20", "{\"v\":-1}", -1},
        {"3818", "{\"v\":-25}", -25},
        {"3b7fffffffffffffff", "{\"v\":-9223372036854775808}", std::numeric_limits<std::int64_t>::min()},
        {"1b7fffffffffffffff", "{\"v\":9223372036854775807}", std::numeric_limits<std::int64_t>::max()},
        {"fb3fe0000000000000", "{\"v\":0.5}", 0.5},
        {"fbfe37e43c8800759c", "{\"v\":-1e+300}", -1e300},
        {"f5", "{\"v\":true}", true},
        {"f4", "{\"v\":false}", false},
        {"f6", "{\"v\":null}", nullptr},
        {"f7", "{\"v\":null}", CBORValue()},
        {"60", "{\"v\":\"\"}", ""},
        {"7074657874207769746820e697a5e69cac", "{\"v\":\"text with \xE6\x97\xA5\xE6\x9C\xAC\"}", "text with \xE6\x97\xA5\xE6\x9C\xAC"},
        {"440001feff", "{\"v\":\"AAH-_w\"}", blob},
        {"40", "{\"v\":\"\"}", CborByteArray{}},
        {"c07818323032362d30312d30315431323a30303a30302e3030305a", "{\"v\":\"2026-01-01T12:00:00.000Z\"}", CBORValue::tagged(0, "2026-01-01T12:00:00.000Z")},
        {"d6440001feff", "{\"v\":\"AAH+/w==\"}", CBORValue::tagged(22, blob)},
        {"d7440001feff", "{\"v\":\"0001feff\"}", CBORValue::tagged(23, blob)},
        {"a3647a6574610165616c70686163c2b556666e657374656483f5f6fb4004000000000000", "{\"v\":{\"alpha\":\"\xC2\xB5V\",\"nested\":[true,null,2.5],\"zeta\":1}}", map},
        {"83a3647a6574610165616c70686163c2b556666e657374656483f5f6fb4004000000000000440001feff80", "{\"v\":[{\"alpha\":\"\xC2\xB5V\",\"nested\":[true,null,2.5],\"zeta\":1},\"AAH-_w\",[]]}", CBORArray{map, blob, CBORArray{}}},
    };
    return pairs;
}

} // namespace

//=============================================================================================================
/**
 * @brief Tests mne::CBORValue, CBORArray and CBORMap against QCborValue, QCborArray and QCborMap.
 */
class TestBaseCbor
{
public:
    void encodingMatchesQt();
    void decodingRoundTripsQtBytes();
    void decodingAcceptsEveryEncodingForm();
    void jsonConversionMatchesQt();
    void mapsKeepInsertionOrderAndLookUpKeys();
    void stringListsAndKeyFiltersMatchQt();
    void malformedInputIsRejected();
};

//=============================================================================================================

void TestBaseCbor::encodingMatchesQt()
{
    for (const auto& [cbor, json, ours] : samples()) {
        MNE_COMPARE(to_hex(ours.to_cbor()), std::string(cbor));
    }
}

//=============================================================================================================

void TestBaseCbor::decodingRoundTripsQtBytes()
{
    for (const auto& [cbor, json, ours] : samples()) {
        CBORParseError error;
        const CBORValue decoded = CBORValue::from_cbor(fromHex(cbor), &error);
        MNE_COMPARE(error.error, CBORParseError::NoError);
        MNE_VERIFY2(decoded == ours, cbor);
        MNE_COMPARE(decoded.to_cbor(), fromHex(cbor));
    }
}

//=============================================================================================================

void TestBaseCbor::decodingAcceptsEveryEncodingForm()
{
    // Indefinite-length strings, arrays and maps, long integer heads and 16- and 32-bit floats, as RFC 8949
    // appendix A; each must decode to the same value as Qt decodes it to
    // The bytes and how Qt encoded the value it decoded from them
    const std::vector<std::pair<const char*, const char*>> inputs{
        {"7f657374726561646d696e67ff", "6973747265616d696e67"},
        {"5f42010243030405ff", "450102030405"},
        {"9f018202039f0405ffff", "8301820203820405"},
        {"bf61610161629f0203ffff", "a26161016162820203"},
        {"1b000000e8d4a51000", "1b000000e8d4a51000"},
        {"f93c00", "fb3ff0000000000000"},
        {"f97bff", "fb40effc0000000000"},
        {"f90001", "fb3e70000000000000"},
        {"f97c00", "fb7ff0000000000000"},
        {"fa47c35000", "fb40f86a0000000000"},
        {"f7", "f7"},
    };
    for (const auto& [input, qt] : inputs) {
        CBORParseError error;
        const CBORValue decoded = CBORValue::from_cbor(fromHex(input), &error);
        MNE_COMPARE(error.error, CBORParseError::NoError);
        MNE_COMPARE(to_hex(decoded.to_cbor()), std::string(qt));
    }
    // Integer keys become their decimal text, as QCborMap::toJsonObject() writes them
    MNE_COMPARE(CBORValue::from_cbor(fromHex("a201020304")).to_map().keys(), (std::vector<std::string>{"1", "3"}));
    // Integers beyond std::int64_t become doubles; Qt wraps -2^64 to 0
    MNE_COMPARE(CBORValue::from_cbor(fromHex("3bffffffffffffffff")).to_double(), -18446744073709551616.0);
    MNE_COMPARE(CBORValue::from_cbor(fromHex("1bffffffffffffffff")).to_double(), 18446744073709551615.0);
}

//=============================================================================================================

void TestBaseCbor::jsonConversionMatchesQt()
{
    for (const auto& [cbor, json, ours] : samples()) {
        const std::string actual = JSONDocument(JSONObject{{"v", ours.to_json_value()}}).to_json(JSONDocument::Compact);
        MNE_COMPARE(actual, std::string(json));
    }

    const std::string json = R"({"b":[1,2.5,"x",null,true],"a":{"n":-7,"big":9007199254740993}})";
    // QCborValue::fromJsonValue of the same object, encoded
    const std::string qt = "a26161a2636269671b0020000000000001616e2661628501fb40040000000000006178f6f5";
    const CBORValue ours = CBORValue::from_json_value(JSONDocument::from_json(json).object());
    MNE_COMPARE(to_hex(ours.to_cbor()), qt);
    MNE_COMPARE(ours.to_map().to_json_object(), JSONDocument::from_json(json).object());
}

//=============================================================================================================

void TestBaseCbor::mapsKeepInsertionOrderAndLookUpKeys()
{
    CBORMap map{{"b", 1}, {"a", "two"}};
    map.insert("b", 3);
    map["c"] = CborByteArray{std::byte{7}};
    MNE_COMPARE(map.keys(), (std::vector<std::string>{"b", "a", "c"}));
    MNE_COMPARE(map.value("b").to_integer(), std::int64_t{3});
    MNE_VERIFY(map.value("missing").is_undefined());
    MNE_COMPARE(CBORValue(map)["a"].to_string(), std::string_view("two"));
    MNE_COMPARE(map["c"].to_byte_array().size(), std::size_t{1});
    map.remove("a");
    MNE_VERIFY(!map.contains("a") && map.size() == 2);
    const CBORValue date = CBORValue::tagged(0, "2026-01-01T00:00:00Z");
    MNE_COMPARE(date.tag(), std::uint64_t{0});
    MNE_COMPARE(date.tagged_value().to_string(), std::string_view("2026-01-01T00:00:00Z"));
    MNE_COMPARE(CBORValue(2).to_double(), 2.0);
    MNE_VERIFY(CBORValue("x").to_array().empty());
}

//=============================================================================================================

void TestBaseCbor::stringListsAndKeyFiltersMatchQt()
{
    const std::vector<std::string> list{"-u", "", "\xC2\xB5V"};
    // As QCborArray::fromStringList encoded it
    MNE_COMPARE(CBORValue(CBORArray::from_string_list(list)).to_cbor(), fromHex("83622d756063c2b556"));

    CBORMap map{{"id", "run-01"}, {"data", CborByteArray{std::byte{1}, std::byte{2}}}, {"n", 3}};
    const JSONObject json = map.to_json_object({"data"});
    MNE_COMPARE(json.keys(), (std::vector<std::string>{"id", "n"}));
    MNE_COMPARE(map.to_json_object(), CBORMap(map).to_json_object({}));
    MNE_COMPARE(map.to_json_object()["data"].to_string(), std::string_view("AQI")); // base64url, like Qt
}

//=============================================================================================================

void TestBaseCbor::malformedInputIsRejected()
{
    // Each input is rejected by Qt too, except trailing bytes, which Qt ignores, and keys Qt accepts but JSON cannot
    // hold; the codes are Qt's where both detect the same problem first
    CborByteArray deep(2000, std::byte{0x81});
    deep.push_back(std::byte{0x00});
    const std::vector<std::pair<CborByteArray, CBORParseError::Code>> inputs{
        {CborByteArray(), CBORParseError::EndOfFile},
        {fromHex("1a0001"), CBORParseError::EndOfFile},  // truncated integer
        {fromHex("63616263"), CBORParseError::NoError},  // valid control case
        {fromHex("6361"), CBORParseError::DataTooLarge}, // text longer than the input
        {fromHex("0102"), CBORParseError::GarbageAtEnd}, // two values
        {fromHex("ff"), CBORParseError::UnexpectedBreak},
        {fromHex("1c"), CBORParseError::UnknownType},       // reserved additional info
        {fromHex("1f"), CBORParseError::IllegalNumber},     // indefinite integer
        {fromHex("7f4100ff"), CBORParseError::IllegalType}, // byte chunk in a text string
        {fromHex("62c328"), CBORParseError::InvalidUtf8String},
        {fromHex("5bffffffffffffff00"), CBORParseError::DataTooLarge}, // length beyond the input
        {fromHex("9bffffffffffffff00"), CBORParseError::DataTooLarge}, // element count beyond the input
        {fromHex("f81f"), CBORParseError::IllegalSimpleType},          // two-byte simple value below 32
        {fromHex("a18001"), CBORParseError::UnsupportedType},          // array as key
        {deep, CBORParseError::NestingTooDeep},
    };
    for (const auto& [input, code] : inputs) {
        CBORParseError error;
        const CBORValue decoded = CBORValue::from_cbor(input, &error);
        const std::span<const std::byte> head(input.data(), std::min<std::size_t>(input.size(), 16));
        MNE_VERIFY2(error.error == code, to_hex(head) + " -> " + std::to_string(error.error));
        MNE_COMPARE(decoded.is_undefined(), code != CBORParseError::NoError);
        MNE_VERIFY(!error.error_string().empty());
    }
}

//=============================================================================================================
// MAIN
//=============================================================================================================

MNE_TEST_MAIN(TestBaseCbor, MNE_TEST(encodingMatchesQt), MNE_TEST(decodingRoundTripsQtBytes), MNE_TEST(decodingAcceptsEveryEncodingForm), MNE_TEST(jsonConversionMatchesQt), MNE_TEST(mapsKeepInsertionOrderAndLookUpKeys), MNE_TEST(stringListsAndKeyFiltersMatchQt), MNE_TEST(malformedInputIsRejected))
