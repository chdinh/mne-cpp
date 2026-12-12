//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     test_base_temporary_directory.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    Tests TemporaryDirectory: a new, unique directory under the temporary directory, removed with its
 *           contents unless asked to stay.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "../common/mne_test.h"
#include <mne/base/temporary_directory.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <filesystem>
#include <fstream>
#include <set>
#include <string>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;

//=============================================================================================================
/**
 * Tests TemporaryDirectory.
 */
class TestBaseTemporaryDirectory
{
public:
    void makesAnEmptyDirectoryUnderTheTemporaryDirectory();
    void namesAreUnique();
    void removesTheDirectoryWithItsContents();
    void keepsTheDirectoryWithoutAutoRemove();
};

//=============================================================================================================

void TestBaseTemporaryDirectory::makesAnEmptyDirectoryUnderTheTemporaryDirectory()
{
    const TemporaryDirectory dir("test_base_temporary_directory");
    MNE_VERIFY(dir.is_valid());
    MNE_VERIFY(std::filesystem::is_directory(dir.path()));
    MNE_VERIFY(std::filesystem::is_empty(dir.path()));
    MNE_VERIFY(std::filesystem::equivalent(dir.path().parent_path(), std::filesystem::temp_directory_path()));
    MNE_VERIFY(dir.path().filename().string().starts_with("test_base_temporary_directory-"));
    MNE_COMPARE(dir.file_path("a_raw.fif"), dir.path() / "a_raw.fif");
}

//=============================================================================================================

void TestBaseTemporaryDirectory::namesAreUnique()
{
    std::set<std::filesystem::path> paths;
    for (int i = 0; i < 20; ++i) {
        const TemporaryDirectory dir("test_base_temporary_directory");
        MNE_VERIFY(dir.is_valid());
        paths.insert(dir.path());
    }
    MNE_COMPARE(paths.size(), std::size_t{20});
    const TemporaryDirectory first("test_base_temporary_directory");
    const TemporaryDirectory second("test_base_temporary_directory");
    MNE_VERIFY(first.path() != second.path());
    MNE_VERIFY(std::filesystem::is_directory(first.path()) && std::filesystem::is_directory(second.path()));
}

//=============================================================================================================

void TestBaseTemporaryDirectory::removesTheDirectoryWithItsContents()
{
    std::filesystem::path path;
    {
        const TemporaryDirectory dir("test_base_temporary_directory");
        path = dir.path();
        std::filesystem::create_directories(dir.file_path("sub/deeper"));
        std::ofstream(dir.file_path("sub/deeper/data.txt")) << "samples";
        MNE_VERIFY(std::filesystem::exists(dir.file_path("sub/deeper/data.txt")));
    }
    MNE_VERIFY(!path.empty());
    MNE_VERIFY(!std::filesystem::exists(path));
}

//=============================================================================================================

void TestBaseTemporaryDirectory::keepsTheDirectoryWithoutAutoRemove()
{
    std::filesystem::path path;
    {
        TemporaryDirectory dir("test_base_temporary_directory");
        dir.set_auto_remove(false);
        path = dir.path();
    }
    MNE_VERIFY(std::filesystem::is_directory(path));
    std::filesystem::remove_all(path);
}

//=============================================================================================================
// MAIN
//=============================================================================================================

MNE_TEST_MAIN(TestBaseTemporaryDirectory, MNE_TEST(makesAnEmptyDirectoryUnderTheTemporaryDirectory), MNE_TEST(namesAreUnique), MNE_TEST(removesTheDirectoryWithItsContents), MNE_TEST(keepsTheDirectoryWithoutAutoRemove))
