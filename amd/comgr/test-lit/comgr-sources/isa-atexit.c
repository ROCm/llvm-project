//===- isa-atexit.c -------------------------------------------------------===//
//
// Part of Comgr, under the Apache License v2.0 with LLVM Exceptions. See
// amd/comgr/LICENSE.TXT in this repository for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "amd_comgr.h"
#include "common.h"

// Bounds for the copies taken in main(); both exceed what Comgr reports.
enum { MaxIsaCount = 256, MaxIsaNameSize = 128 };

static char SavedNames[MaxIsaCount][MaxIsaNameSize];
static size_t SavedCount;

// fail() calls exit(), which is undefined inside an atexit handler.
static void failAtExit(const char *What, const char *IsaName) {
  printf("FAILED: %s: %s\n", What, IsaName);
  fflush(stdout);
  _Exit(1);
}

// Runs after the destructors of every static Comgr created in main().
static void checkAtExit(void) {
  size_t Count;
  if (amd_comgr_get_isa_count(&Count) != AMD_COMGR_STATUS_SUCCESS ||
      Count != SavedCount) {
    failAtExit("ISA count changed at exit", "");
  }

  for (size_t I = 0; I < SavedCount; ++I) {
    const char *Name;
    if (amd_comgr_get_isa_name(I, &Name) != AMD_COMGR_STATUS_SUCCESS ||
        strcmp(Name, SavedNames[I])) {
      failAtExit("ISA name changed at exit", SavedNames[I]);
    }

    amd_comgr_metadata_node_t Root;
    if (amd_comgr_get_isa_metadata(SavedNames[I], &Root) !=
        AMD_COMGR_STATUS_SUCCESS) {
      failAtExit("ISA rejected at exit", SavedNames[I]);
    }
    amd_comgr_destroy_metadata(Root);
  }
}

int main(void) {
  // Register before the first Comgr call, as rocprofiler-sdk does: anything
  // Comgr registers for destruction afterwards runs before this handler.
  atexit(checkAtExit);

  amd_comgr_(get_isa_count(&SavedCount));
  if (SavedCount > MaxIsaCount) {
    fail("Expected at most %d ISAs, got %zu", MaxIsaCount, SavedCount);
  }

  for (size_t I = 0; I < SavedCount; ++I) {
    const char *Name;
    amd_comgr_(get_isa_name(I, &Name));
    if (strlen(Name) >= MaxIsaNameSize) {
      fail("ISA name too long: %s", Name);
    }
    strcpy(SavedNames[I], Name);
  }

  return 0;
}
