//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     test_base_shared_memory.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    Tests SharedMemorySegment: names, create and open, ownership of the name, moves, and a second process that
 *           writes into a segment this one created.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "../common/mne_test.h"
#include <mne/base/process.h>
#include <mne/base/shared_memory.h>
#include <mne/base/string_utils.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <format>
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

constexpr std::string_view kChild = "--child-write";
#ifdef _WIN32
constexpr const char* kSelf = "test_base_shared_memory.exe";
#else
constexpr const char* kSelf = "test_base_shared_memory";
#endif
constexpr std::string_view kText = "written by the child";

/** @return A segment name unique to this process and @p tag. */
std::string unique_name(std::string_view tag)
{
    return std::format("mnet{}{}", current_process_id(), tag);
}

/** What this executable does when started with --child-write <name>: writes kText into the segment. */
int child(const char* name)
{
    auto segment = SharedMemorySegment::open(name);
    if (!segment || segment->bytes().size() < kText.size() || segment->owner()) {
        return 1;
    }
    std::memcpy(segment->bytes().data(), kText.data(), kText.size());
    return 0;
}

} // namespace

//=============================================================================================================
/**
 * @brief Tests SharedMemorySegment.
 */
class TestBaseSharedMemory
{
public:
    void checksNames();
    void createsAndOpensASegment();
    void refusesATakenNameAndAMissingSegment();
    void removesTheNameWithItsCreator();
    void movesTheMapping();
    void sharesTheBytesWithAnotherProcess();
};

//=============================================================================================================

void TestBaseSharedMemory::checksNames()
{
    MNE_VERIFY(SharedMemorySegment::valid_name("mne123-4"));
    MNE_VERIFY(SharedMemorySegment::valid_name("a.b_c-D"));
    MNE_VERIFY(!SharedMemorySegment::valid_name(""));
    MNE_VERIFY(!SharedMemorySegment::valid_name("with/slash"));
    MNE_VERIFY(!SharedMemorySegment::valid_name("with space"));
    MNE_VERIFY(SharedMemorySegment::valid_name(std::string(SharedMemorySegment::kMaxNameLength, 'x')));
    MNE_VERIFY(!SharedMemorySegment::valid_name(std::string(SharedMemorySegment::kMaxNameLength + 1, 'x')));
    const auto invalid = SharedMemorySegment::create("bad name", 64);
    MNE_VERIFY(!invalid);
    MNE_COMPARE(invalid.error().code, ErrorCode::Format);
    const auto empty = SharedMemorySegment::create(unique_name("e"), 0);
    MNE_VERIFY(!empty);
    MNE_COMPARE(empty.error().code, ErrorCode::Format);
    MNE_VERIFY(!SharedMemorySegment::open("bad/name"));
}

//=============================================================================================================

void TestBaseSharedMemory::createsAndOpensASegment()
{
    const std::string name = unique_name("a");
    auto created = SharedMemorySegment::create(name, 10000);
    MNE_VERIFY2(created, created ? "" : created.error().what());
    MNE_VERIFY(created->valid());
    MNE_VERIFY(created->owner());
    MNE_COMPARE(created->name(), name);
    MNE_COMPARE(created->bytes().size(), std::size_t{10000});
    MNE_VERIFY(std::ranges::all_of(created->bytes(), [](std::byte b) { return b == std::byte{0}; }));
    created->bytes()[123] = std::byte{42};

    auto opened = SharedMemorySegment::open(name);
    MNE_VERIFY2(opened, opened ? "" : opened.error().what());
    MNE_VERIFY(!opened->owner());
    MNE_VERIFY(opened->bytes().size() >= std::size_t{10000});
    MNE_COMPARE(opened->bytes()[123], std::byte{42});
    opened->bytes()[7] = std::byte{9};
    const SharedMemorySegment& constant = *created;
    MNE_COMPARE(constant.bytes()[7], std::byte{9});
}

//=============================================================================================================

void TestBaseSharedMemory::refusesATakenNameAndAMissingSegment()
{
    const std::string name = unique_name("b");
    auto created = SharedMemorySegment::create(name, 64);
    MNE_VERIFY(created);
    const auto again = SharedMemorySegment::create(name, 64);
    MNE_VERIFY(!again);
    MNE_COMPARE(again.error().code, ErrorCode::Io);
    const auto missing = SharedMemorySegment::open(unique_name("missing"));
    MNE_VERIFY(!missing);
    MNE_COMPARE(missing.error().code, ErrorCode::NotFound);
}

//=============================================================================================================

void TestBaseSharedMemory::removesTheNameWithItsCreator()
{
    const std::string name = unique_name("c");
    {
        auto created = SharedMemorySegment::create(name, 64);
        MNE_VERIFY(created);
    }
    const auto gone = SharedMemorySegment::open(name);
    MNE_VERIFY(!gone);
    MNE_COMPARE(gone.error().code, ErrorCode::NotFound);
    // The name can be taken again
    MNE_VERIFY(SharedMemorySegment::create(name, 64));
}

//=============================================================================================================

void TestBaseSharedMemory::movesTheMapping()
{
    const std::string name = unique_name("d");
    auto created = SharedMemorySegment::create(name, 256);
    MNE_VERIFY(created);
    SharedMemorySegment moved(std::move(*created));
    MNE_VERIFY(moved.valid());
    MNE_VERIFY(!created->valid()); // NOLINT(bugprone-use-after-move): the moved-from segment is empty by contract
    MNE_VERIFY(created->name().empty());
    SharedMemorySegment assigned;
    MNE_VERIFY(!assigned.valid());
    MNE_VERIFY(assigned.bytes().empty());
    assigned = std::move(moved);
    MNE_VERIFY(assigned.valid());
    MNE_VERIFY(assigned.owner());
    MNE_COMPARE(assigned.name(), name);
    MNE_VERIFY(SharedMemorySegment::open(name));
    assigned = SharedMemorySegment();
    MNE_VERIFY(!SharedMemorySegment::open(name));
}

//=============================================================================================================

void TestBaseSharedMemory::sharesTheBytesWithAnotherProcess()
{
    const std::string name = unique_name("p");
    auto created = SharedMemorySegment::create(name, 4096);
    MNE_VERIFY(created);
    const ProcessResult child =
        run_process(executable_dir() / kSelf, std::vector<std::string>{std::string(kChild), name});
    MNE_VERIFY2(child.ok(), child.std_err.c_str());
    const std::string_view written(reinterpret_cast<const char*>(created->bytes().data()), kText.size());
    MNE_VERIFY(written == kText);
}

//=============================================================================================================
// MAIN
//=============================================================================================================

int main(int argc, char* argv[])
{
    if (argc > 2 && std::string_view(argv[1]) == kChild) {
        return child(argv[2]);
    }
    using MneTestSuite = TestBaseSharedMemory;
    return mne::test::run<TestBaseSharedMemory>("TestBaseSharedMemory", {MNE_TEST(checksNames), MNE_TEST(createsAndOpensASegment), MNE_TEST(refusesATakenNameAndAMissingSegment), MNE_TEST(removesTheNameWithItsCreator), MNE_TEST(movesTheMapping), MNE_TEST(sharesTheBytesWithAnotherProcess)}, argc, argv);
}
