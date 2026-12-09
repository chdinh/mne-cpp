//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     test_base_strong_index.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    Tests that VertexIndex, SourceIndex and LabelId cannot be mixed up with each other or with an int.
 *
 * The compile-time part is the compile-fail test of T19.2: each static_assert states that an expression does not
 * compile (a requires-expression or a type trait that is false), so the test fails to build if an index type gains
 * a conversion. A label id cannot be passed where a vertex is expected, a source not where a vertex is expected and
 * an int not implicitly; the types do not compare with each other or with an int. The run-time part checks that the
 * types are as cheap as an int and work in ordered and hashed containers and with std::format.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include <mne/base/error.h>
#include <mne/base/strong_index.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <concepts>
#include <cstdio>
#include <format>
#include <map>
#include <set>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <vector>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;

namespace
{

int g_failures = 0;

#define CHECK(condition)                                                                       \
    do {                                                                                       \
        if (!(condition)) {                                                                    \
            std::fprintf(stderr, "%s:%d: CHECK(%s) failed\n", __FILE__, __LINE__, #condition); \
            ++g_failures;                                                                      \
        }                                                                                      \
    } while (false)

//=============================================================================================================
// Compile-fail checks: each requires-expression names a call that must not compile
//=============================================================================================================

/** A function that takes a vertex, as SourceSpaceHemisphere and the brain view do. */
[[maybe_unused]] void takes_vertex(VertexIndex /*vertex*/)
{
}

/** A function that takes a source, as SourceSpaces::locate() does. */
[[maybe_unused]] void takes_source(SourceIndex /*source*/)
{
}

template<class T>
concept PassableAsVertex = requires(T value)
{
    takes_vertex(value);
};

template<class T>
concept PassableAsSource = requires(T value)
{
    takes_source(value);
};

template<class T, class U>
concept Comparable = requires(T a, U b)
{
    a == b;
}
|| requires(T a, U b)
{
    a < b;
};

template<class T>
concept InVertexList = requires(std::vector<VertexIndex> list, T value)
{
    list.push_back(value);
};

// A vertex is a vertex
static_assert(PassableAsVertex<VertexIndex>);
static_assert(PassableAsSource<SourceIndex>);
static_assert(InVertexList<VertexIndex>);

// A label id cannot be passed as a vertex, nor a source, nor an int without saying which index it is
static_assert(!PassableAsVertex<LabelId>);
static_assert(!PassableAsVertex<SourceIndex>);
static_assert(!PassableAsVertex<int>);
static_assert(!PassableAsVertex<long>);
static_assert(!PassableAsSource<VertexIndex>);
static_assert(!PassableAsSource<LabelId>);
static_assert(!PassableAsSource<int>);
static_assert(!InVertexList<LabelId>);
static_assert(!InVertexList<SourceIndex>);
static_assert(!InVertexList<int>);

// No conversion in any direction, not even an explicit one between two index types
static_assert(!std::is_convertible_v<int, VertexIndex>);
static_assert(!std::is_convertible_v<VertexIndex, int>);
static_assert(!std::is_convertible_v<LabelId, VertexIndex>);
static_assert(!std::is_convertible_v<SourceIndex, VertexIndex>);
static_assert(!std::is_convertible_v<VertexIndex, SourceIndex>);
static_assert(!std::is_constructible_v<VertexIndex, LabelId>);
static_assert(!std::is_constructible_v<VertexIndex, SourceIndex>);
static_assert(!std::is_constructible_v<LabelId, VertexIndex>);
static_assert(!std::is_constructible_v<int, VertexIndex>);
static_assert(!std::is_assignable_v<VertexIndex&, LabelId>);
static_assert(!std::is_assignable_v<VertexIndex&, SourceIndex>);
static_assert(!std::is_assignable_v<VertexIndex&, int>);

// An int becomes an index only explicitly
static_assert(std::is_constructible_v<VertexIndex, int>);
static_assert(std::is_constructible_v<SourceIndex, int>);
static_assert(std::is_constructible_v<LabelId, int>);

// Indices compare with indices of their own type only
static_assert(std::totally_ordered<VertexIndex>);
static_assert(std::totally_ordered<LabelId>);
static_assert(!Comparable<VertexIndex, LabelId>);
static_assert(!Comparable<VertexIndex, SourceIndex>);
static_assert(!Comparable<VertexIndex, int>);
static_assert(!Comparable<int, LabelId>);

// As cheap as the int they hold
static_assert(sizeof(VertexIndex) == sizeof(int) && sizeof(SourceIndex) == sizeof(int) && sizeof(LabelId) == sizeof(int));
static_assert(std::is_trivially_copyable_v<VertexIndex> && std::is_trivially_copyable_v<SourceIndex> && std::is_trivially_copyable_v<LabelId>);
static_assert(std::is_standard_layout_v<VertexIndex>);
static_assert(VertexIndex(7).value() == 7 && !VertexIndex().valid() && VertexIndex(0).valid());

//=============================================================================================================

void test_containers()
{
    const std::vector<VertexIndex> vertices = make_indices<VertexIndex>(std::vector<int>{1, 5, 3, 5});
    CHECK(vertices.size() == 4 && vertices[1] == VertexIndex(5));
    CHECK(index_values<std::vector<int>>(vertices) == (std::vector<int>{1, 5, 3, 5}));
    CHECK(index_range<SourceIndex>(3) == (std::vector<SourceIndex>{SourceIndex(0), SourceIndex(1), SourceIndex(2)}));
    CHECK(index_range<SourceIndex>(-1).empty());

    const std::set<VertexIndex> ordered(vertices.begin(), vertices.end());
    CHECK(ordered.size() == 3 && *ordered.begin() == VertexIndex(1) && *ordered.rbegin() == VertexIndex(5));
    const std::unordered_set<VertexIndex> hashed(vertices.begin(), vertices.end());
    CHECK(hashed.size() == 3 && hashed.contains(VertexIndex(3)) && !hashed.contains(VertexIndex(4)));

    std::unordered_map<VertexIndex, LabelId> labelOf;
    labelOf.emplace(VertexIndex(10), LabelId(1001));
    std::map<LabelId, std::vector<VertexIndex>> verticesOf;
    verticesOf[LabelId(1001)].push_back(VertexIndex(10));
    CHECK(labelOf.at(VertexIndex(10)) == LabelId(1001) && verticesOf.at(LabelId(1001)).front() == VertexIndex(10));

    const std::unordered_set<SourceIndex> sources = {SourceIndex(2), SourceIndex(2)};
    const std::unordered_set<LabelId> labels = {LabelId(1), LabelId(2)};
    CHECK(sources.size() == 1 && labels.size() == 2);

    CHECK(std::format("{} {} {:>4}", VertexIndex(12), SourceIndex(3), LabelId(5)) == "12 3    5");
}

//=============================================================================================================

void test_expected_comparison()
{
    // An Expected compares with a value in either order without the C++20 ambiguity of the std::expected base
    const Expected<VertexIndex> vertex = VertexIndex(4);
    const Expected<int> count = 2;
    const Expected<int> failed = fail(ErrorCode::InvalidArgument, "no value");
    CHECK(vertex == VertexIndex(4) && VertexIndex(4) == vertex && vertex != VertexIndex(5));
    CHECK(count == 2 && 2 == count && count != -1);
    CHECK(failed != -1 && !(failed == 0));
}

} // namespace

//=============================================================================================================

int main()
{
    test_containers();
    test_expected_comparison();
    std::printf("%d failure(s)\n", g_failures);
    return g_failures == 0 ? 0 : 1;
}
