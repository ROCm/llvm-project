//===- metadata_merge_test.c ----------------------------------------------===//
//
// Part of Comgr, under the Apache License v2.0 with LLVM Exceptions. See
// amd/comgr/LICENSE.TXT in this repository for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "amd_comgr.h"
#include "common.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct TestMetaDataS {
  char *Buf;
  amd_comgr_data_t Data;
  amd_comgr_metadata_node_t Root;
} test_meta_data_t;

static void read_metadata(test_meta_data_t *MetaData, const char *File,
                          bool ErrorExpected, bool Display) {
  long Size;
  amd_comgr_status_t Status;
  amd_comgr_metadata_kind_t Mkind = AMD_COMGR_METADATA_KIND_NULL;

  // Read input file
  char Buffer[1024];
  snprintf(Buffer, 1024, "%s/%s", TEST_OBJ_DIR, File);
  Size = setBuf(Buffer, &MetaData->Buf);

  Status =
      amd_comgr_create_data(AMD_COMGR_DATA_KIND_RELOCATABLE, &MetaData->Data);
  checkError(Status, "amd_comgr_create_data");

  Status = amd_comgr_set_data(MetaData->Data, Size, MetaData->Buf);
  checkError(Status, "amd_comgr_set_data");

  Status = amd_comgr_set_data_name(MetaData->Data, NULL);
  checkError(Status, "amd_comgr_set_data_name");

  // Get metadata from data object
  if (Display) {
    printf("Get metadata from %s\n", File);
  }

  Status = amd_comgr_get_data_metadata(MetaData->Data, &MetaData->Root);
  if (Status) {
    if (!ErrorExpected) {
      printf("Unexpected error from amd_comgr_get_data_metadata\n");
      exit(1);
    }
    // The failure was expected, so there is no metadata to inspect.
    return;
  }

  // the root must be map
  Status = amd_comgr_get_metadata_kind(MetaData->Root, &Mkind);
  checkError(Status, "amd_comgr_get_metadata_kind");
  if (Mkind != AMD_COMGR_METADATA_KIND_MAP) {
    printf("Root is not map\n");
    exit(1);
  }

  if (Display) {
    // print code object metadata
    int Indent = 0;
    printf("Metadata for file %s : start\n", File);
    Status = amd_comgr_iterate_map_metadata(MetaData->Root, printEntry,
                                            (void *)&Indent);
    checkError(Status, "amd_comgr_iterate_map_metadata");
    printf("Metadata for file %s : end\n\n", File);
  }
}

static void checkList(test_meta_data_t *MetaData, const char *Key,
                      size_t ExpectedSize, const char *const *ExpectedValues) {
  amd_comgr_metadata_node_t List;
  checkError(amd_comgr_metadata_lookup(MetaData->Root, Key, &List),
             "amd_comgr_metadata_lookup");
  amd_comgr_metadata_kind_t Kind;
  checkError(amd_comgr_get_metadata_kind(List, &Kind),
             "amd_comgr_get_metadata_kind");
  if (Kind != AMD_COMGR_METADATA_KIND_LIST)
    fail("%s: expected a list", Key);

  size_t Size;
  checkError(amd_comgr_get_metadata_list_size(List, &Size),
             "amd_comgr_get_metadata_list_size");
  if (Size != ExpectedSize)
    fail("%s: expected %zu entries, got %zu", Key, ExpectedSize, Size);

  for (size_t I = 0; ExpectedValues && I < Size; ++I) {
    amd_comgr_metadata_node_t Value;
    checkError(amd_comgr_index_list_metadata(List, I, &Value),
               "amd_comgr_index_list_metadata");
    if (strcmp(Key, "amdhsa.kernels") == 0) {
      amd_comgr_metadata_node_t Kernel = Value;
      checkError(amd_comgr_metadata_lookup(Kernel, ".name", &Value),
                 "amd_comgr_metadata_lookup");
      checkError(amd_comgr_destroy_metadata(Kernel),
                 "amd_comgr_destroy_metadata");
    }

    size_t Length;
    checkError(amd_comgr_get_metadata_string(Value, &Length, NULL),
               "amd_comgr_get_metadata_string");
    char *Actual = malloc(Length);
    if (!Actual)
      fail("malloc");
    checkError(amd_comgr_get_metadata_string(Value, &Length, Actual),
               "amd_comgr_get_metadata_string");
    if (strcmp(Actual, ExpectedValues[I]) != 0)
      fail("%s[%zu]: expected %s, got %s", Key, I, ExpectedValues[I], Actual);
    free(Actual);
    checkError(amd_comgr_destroy_metadata(Value), "amd_comgr_destroy_metadata");
  }
  checkError(amd_comgr_destroy_metadata(List), "amd_comgr_destroy_metadata");
}

static void close_meta_data(test_meta_data_t *MetaData) {
  amd_comgr_status_t Status;

  Status = amd_comgr_destroy_metadata(MetaData->Root);
  checkError(Status, "amd_comgr_destroy_metadata");

  Status = amd_comgr_release_data(MetaData->Data);
  checkError(Status, "amd_comgr_release_data");
  free(MetaData->Buf);

  memset(MetaData, 0, sizeof(test_meta_data_t));
}

static void checkMergedMetadata(const char *File, const char *MinorVersion) {
  test_meta_data_t MetaData = {0};
  const char *Kernels[] = {"kernel0", "kernel1"};
  const char *Version[] = {"1", MinorVersion};

  read_metadata(&MetaData, File, false, false);
  checkList(&MetaData, "amdhsa.kernels", 2, Kernels);
  checkList(&MetaData, "amdhsa.version", 2, Version);
  close_meta_data(&MetaData);
}

int main(int argc, char *argv[]) {
  test_meta_data_t MetaData;

  memset(&MetaData, 0, sizeof(test_meta_data_t));

#define READ_METADATA(meta, file, is_error, display)                           \
  do {                                                                         \
    read_metadata(&meta, file, is_error, display);                             \
    close_meta_data(&meta);                                                    \
  } while (0)

#define LOOKUP_LIST_METADATA(meta, file, key, size, is_error)                  \
  do {                                                                         \
    read_metadata(&meta, file, is_error, false);                               \
    checkList(&meta, key, size, NULL);                                         \
    close_meta_data(&meta);                                                    \
  } while (0)

  READ_METADATA(MetaData, "source1-v2.o", false, true);
  READ_METADATA(MetaData, "source2-v2.o", false, true);
  READ_METADATA(MetaData, "source1-v3.o", false, true);
  READ_METADATA(MetaData, "source2-v3.o", false, true);

  READ_METADATA(MetaData, "shared12-v2.so", true, true);

  LOOKUP_LIST_METADATA(MetaData, "shared12-v3.so", "amdhsa.printf", 1, false);
  LOOKUP_LIST_METADATA(MetaData, "shared12-v3.so", "amdhsa.kernels", 2, false);
  LOOKUP_LIST_METADATA(MetaData, "shared12-v3.so", "amdhsa.version", 2, false);

  LOOKUP_LIST_METADATA(MetaData, "shared14-v3.so", "amdhsa.version", 2, true);
  LOOKUP_LIST_METADATA(MetaData, "shared23-v3.so", "amdhsa.kernels", 2, true);

  // Code object v4 uses metadata 1.1, and v5 uses metadata 1.2.
  checkMergedMetadata("multiple-note-records.out", "1");
  checkMergedMetadata("multiple-note-records-v5.out", "2");

  printf("Metadata merge tests : passed\n");

  return 0;
}
