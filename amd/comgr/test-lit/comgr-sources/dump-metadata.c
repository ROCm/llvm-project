//===- dump-metadata.c ----------------------------------------------------===//
//
// Part of Comgr, under the Apache License v2.0 with LLVM Exceptions. See
// amd/comgr/LICENSE.TXT in this repository for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "amd_comgr.h"
#include "common.h"

static void printString(amd_comgr_metadata_node_t Node) {
  size_t Size;
  amd_comgr_(get_metadata_string(Node, &Size, NULL));
  char *Text = malloc(Size);
  if (!Text)
    fail("malloc");
  amd_comgr_(get_metadata_string(Node, &Size, Text));
  printf("%s", Text);
  free(Text);
}

static void printNode(amd_comgr_metadata_node_t Node, int Indent);

static amd_comgr_status_t printEntry(amd_comgr_metadata_node_t Key,
                                     amd_comgr_metadata_node_t Value,
                                     void *UserData) {
  int Indent = *(int *)UserData;
  printf("%*s", Indent, "");
  printString(Key);
  printf(": ");
  printNode(Value, Indent + 2);
  return AMD_COMGR_STATUS_SUCCESS;
}

static void printNode(amd_comgr_metadata_node_t Node, int Indent) {
  amd_comgr_metadata_kind_t Kind;
  amd_comgr_(get_metadata_kind(Node, &Kind));
  size_t Size;
  switch (Kind) {
  case AMD_COMGR_METADATA_KIND_STRING:
    printString(Node);
    printf("\n");
    break;
  case AMD_COMGR_METADATA_KIND_MAP:
    amd_comgr_(get_metadata_map_size(Node, &Size));
    printf("map[%zu]\n", Size);
    amd_comgr_(iterate_map_metadata(Node, printEntry, &Indent));
    break;
  case AMD_COMGR_METADATA_KIND_LIST:
    amd_comgr_(get_metadata_list_size(Node, &Size));
    printf("list[%zu]\n", Size);
    for (size_t I = 0; I < Size; ++I) {
      amd_comgr_metadata_node_t Item;
      amd_comgr_(index_list_metadata(Node, I, &Item));
      printf("%*s- ", Indent, "");
      printNode(Item, Indent + 2);
      amd_comgr_(destroy_metadata(Item));
    }
    break;
  default:
    fail("Unexpected metadata kind %d", Kind);
  }
}

int main(int argc, char *argv[]) {
  if (argc < 2)
    fail("Usage: dump-metadata <code-object> [key ...]");

  char *Buf;
  size_t Size = setBuf(argv[1], &Buf);
  amd_comgr_data_t Data;
  const char *Ext = strrchr(argv[1], '.');
  amd_comgr_data_kind_t DataKind =
      (Ext && strcmp(Ext, ".so") == 0) ? AMD_COMGR_DATA_KIND_EXECUTABLE
                                       : AMD_COMGR_DATA_KIND_RELOCATABLE;
  amd_comgr_(create_data(DataKind, &Data));
  amd_comgr_(set_data(Data, Size, Buf));
  free(Buf);

  amd_comgr_metadata_node_t Root;
  amd_comgr_(get_data_metadata(Data, &Root));
  if (argc == 2) {
    int Indent = 0;
    amd_comgr_(iterate_map_metadata(Root, printEntry, &Indent));
  }
  for (int I = 2; I < argc; ++I) {
    amd_comgr_metadata_node_t Value;
    amd_comgr_(metadata_lookup(Root, argv[I], &Value));
    printf("%s: ", argv[I]);
    printNode(Value, 2);
    amd_comgr_(destroy_metadata(Value));
  }

  amd_comgr_(destroy_metadata(Root));
  amd_comgr_(release_data(Data));
  return 0;
}
