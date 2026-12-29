//===- TmpDirCleanupTest.cpp - Temporary directory cleanup tests ----------===//
//
// Part of Comgr, under the Apache License v2.0 with LLVM Exceptions. See
// amd/comgr/LICENSE.TXT in this repository for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "common.h"
#include "gtest/gtest.h"

#include "llvm/ADT/SmallString.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/Path.h"

#include <cstdlib>
#include <cstring>
#include <string>

using namespace llvm;
using namespace llvm::sys;

static void setEnv(const char *Name, const char *Value) {
#ifdef _WIN32
  _putenv_s(Name, Value ? Value : "");
#else
  if (Value) {
    setenv(Name, Value, /* Overwrite */ 1);
  } else {
    unsetenv(Name);
  }
#endif
}

namespace {

// MemoryBuffer::getFile memory-maps files at least this large, unless their
// size is a multiple of the page size.
constexpr size_t MmapThreshold = 16 * 1024;

const char *const TmpDirPrefix = "comgr-";

// Points the system temporary directory at a fresh one, so leftover Comgr
// directories can be counted. AMD_COMGR_SAVE_TEMPS keeps them on purpose, and
// Comgr reads it once into a static, so clear it before any action runs.
class TmpDirCleanupTest : public ::testing::Test {
protected:
  void SetUp() override {
    ASSERT_FALSE(fs::createUniqueDirectory("comgr-tmpdir-test", TmpDir));

    for (const char *Var : {"TMPDIR", "TMP", "TEMP"}) {
      setEnv(Var, TmpDir.c_str());
    }
    setEnv("AMD_COMGR_SAVE_TEMPS", nullptr);
    setEnv("AMD_COMGR_CACHE", "0");
  }

  void TearDown() override { fs::remove_directories(TmpDir); }

  SmallString<128> TmpDir;
};

} // namespace

// Preprocesses a kernel padded with a PadSize-byte string literal and returns
// the size of the output.
static size_t preprocess(size_t PadSize) {
  const std::string Source = "kernel void k(global int *p) {\n"
                             "  constant char *s = \"" +
                             std::string(PadSize, 'A') +
                             "\";\n"
                             "  p[0] = (int)s[0];\n"
                             "}\n";

  amd_comgr_data_set_t In, Out;
  amd_comgr_action_info_t Action;
  amd_comgr_data_t Data;

  EXPECT_COMGR(create_data_set(&In));
  EXPECT_COMGR(create_data(AMD_COMGR_DATA_KIND_SOURCE, &Data));
  EXPECT_COMGR(set_data(Data, Source.size(), Source.data()));
  EXPECT_COMGR(set_data_name(Data, "source.cl"));
  EXPECT_COMGR(data_set_add(In, Data));
  EXPECT_COMGR(release_data(Data));

  EXPECT_COMGR(create_action_info(&Action));
  EXPECT_COMGR(action_info_set_language(Action, AMD_COMGR_LANGUAGE_OPENCL_1_2));
  EXPECT_COMGR(action_info_set_isa_name(Action, "amdgcn-amd-amdhsa--gfx900"));

  EXPECT_COMGR(create_data_set(&Out));
  EXPECT_COMGR(
      do_action(AMD_COMGR_ACTION_SOURCE_TO_PREPROCESSOR, Action, In, Out));

  size_t Size = 0;
  EXPECT_COMGR(action_data_get_data(Out, AMD_COMGR_DATA_KIND_SOURCE, 0, &Data));
  EXPECT_COMGR(get_data(Data, &Size, nullptr));
  EXPECT_COMGR(release_data(Data));

  EXPECT_COMGR(destroy_action_info(Action));
  EXPECT_COMGR(destroy_data_set(In));
  EXPECT_COMGR(destroy_data_set(Out));
  return Size;
}

static unsigned countComgrDirs(StringRef Dir) {
  unsigned Count = 0;
  std::error_code EC;
  for (fs::directory_iterator It(Dir, EC), End; It != End && !EC;
       It.increment(EC)) {
    if (path::filename(It->path()).starts_with(TmpDirPrefix)) {
      ++Count;
    }
  }

  EXPECT_FALSE(EC);
  return Count;
}

namespace {

// On Windows, a mapped output keeps its file open, which used to block removal
// of the action's temporary directory. Consecutive pad sizes give consecutive
// output sizes, so at least one is not a page multiple and gets mapped.
TEST_F(TmpDirCleanupTest, LargeOutput) {
  for (size_t PadSize : {MmapThreshold, MmapThreshold + 1}) {
    EXPECT_GE(preprocess(PadSize), MmapThreshold);
  }

  EXPECT_EQ(0u, countComgrDirs(TmpDir));
}

} // namespace
