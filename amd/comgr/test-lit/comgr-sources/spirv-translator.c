//===- spirv-translator.c -------------------------------------------------===//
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

// Tests the AMD_COMGR_ACTION_TRANSLATE_SPIRV_TO_BC action
//     Accepts one or more .spv files, and returns one or more .bc files
//     Optional: --isa <isa_name> to set the ISA for offload arch forwarding

int main(int argc, char *argv[]) {
  char *BufSpirv;
  size_t SizeSpirv;
  amd_comgr_data_t DataSpirv;
  amd_comgr_data_set_t DataSetSpirv, DataSetBc;
  amd_comgr_action_info_t DataAction;
  size_t Count;

  // Parse arguments: spirv-translator [--expect-error-first <file>] [--isa
  // <name>] [--block-sizes <comma-separated block sizes>] file.spv -o file.bc
  const char *IsaName = NULL;
  const char *RejectedFile = NULL;
  const char *InputFile = NULL;
  const char *OutputFile = NULL;
  size_t BlockSizeCount = 0;
  size_t *BlockSizes = NULL;

  for (int I = 1; I < argc; I++) {
    if (strcmp(argv[I], "--isa") == 0) {
      if (I + 1 >= argc) {
        fprintf(stderr, "--isa requires an argument\n");
        exit(1);
      }
      IsaName = argv[++I];
    } else if (strcmp(argv[I], "--expect-error-first") == 0) {
      if (I + 1 >= argc)
        fail("--expect-error-first requires an input file");
      RejectedFile = argv[++I];
    } else if (strcmp(argv[I], "--block-sizes") == 0) {
      if (I + 1 >= argc) {
        fprintf(stderr, "--block-sizes requires an argument\n");
        exit(1);
      }
      char *BlockSizesStr = argv[++I];
      // First count the number of block sizes
      BlockSizeCount = 1;
      for (char *P = BlockSizesStr; *P; P++)
        if (*P == ',')
          BlockSizeCount++;
      BlockSizes = (size_t *)malloc(BlockSizeCount * sizeof(size_t));
      size_t Index = 0;
      char *Token = strtok(BlockSizesStr, ",");
      while (Token) {
        size_t BlockSize = strtoul(Token, NULL, 10);
        if (BlockSize == 0) {
          fprintf(stderr, "Invalid block size: '%s'\n", Token);
          exit(1);
        }
        BlockSizes[Index++] = BlockSize;
        Token = strtok(NULL, ",");
      }
    } else if (strcmp(argv[I], "-o") == 0) {
      if (I + 1 >= argc) {
        fprintf(stderr, "-o requires an argument\n");
        exit(1);
      }
      OutputFile = argv[++I];
    } else if (!InputFile && argv[I][0] != '-') {
      InputFile = argv[I];
    } else {
      fprintf(stderr, "Usage: spirv-translator [--expect-error-first <file>] "
                      "[--isa <name>] [--block-sizes "
                      "<comma-separated block sizes>] file.spv -o file.bc\n");
      exit(1);
    }
  }

  if (!InputFile || !OutputFile) {
    fprintf(stderr, "Usage: spirv-translator [--expect-error-first <file>] "
                    "[--isa <name>] [--block-sizes "
                    "<comma-separated block sizes>] file.spv -o file.bc\n");
    exit(1);
  }

  amd_comgr_(create_data_set(&DataSetSpirv));
  amd_comgr_(create_data(AMD_COMGR_DATA_KIND_SPIRV, &DataSpirv));
  amd_comgr_(set_data_name(DataSpirv, "source.spv"));
  amd_comgr_(data_set_add(DataSetSpirv, DataSpirv));

  amd_comgr_(create_action_info(&DataAction));

  if (IsaName)
    amd_comgr_(action_info_set_isa_name(DataAction, IsaName));

  amd_comgr_(create_data_set(&DataSetBc));

  if (BlockSizeCount)
    amd_comgr_(
        action_info_set_block_sizes(DataAction, BlockSizes, BlockSizeCount));

  if (RejectedFile) {
    SizeSpirv = setBuf(RejectedFile, &BufSpirv);
    amd_comgr_(set_data(DataSpirv, SizeSpirv, BufSpirv));
    free(BufSpirv);
    amd_comgr_status_t Status =
        amd_comgr_do_action(AMD_COMGR_ACTION_TRANSLATE_SPIRV_TO_BC, DataAction,
                            DataSetSpirv, DataSetBc);
    if (Status != AMD_COMGR_STATUS_ERROR)
      fail("expected a reader error, got status %d", (int)Status);
    amd_comgr_(action_data_count(DataSetBc, AMD_COMGR_DATA_KIND_BC, &Count));
    if (Count != 0)
      fail("reader error produced %zu bitcode objects", Count);
  }

  SizeSpirv = setBuf(InputFile, &BufSpirv);
  amd_comgr_(set_data(DataSpirv, SizeSpirv, BufSpirv));
  amd_comgr_(do_action(AMD_COMGR_ACTION_TRANSLATE_SPIRV_TO_BC, DataAction,
                       DataSetSpirv, DataSetBc));

  amd_comgr_(action_data_count(DataSetBc, AMD_COMGR_DATA_KIND_BC, &Count));

  if (Count != 1) {
    printf("AMD_COMGR_ACTION_COMPILE_SOURCE_TO_BC Failed: "
           "produced %zu BC objects (expected 1)\n",
           Count);
    exit(1);
  }

  // Write bitcode to file
  amd_comgr_data_t DataSpirvBc;

  amd_comgr_(
      action_data_get_data(DataSetBc, AMD_COMGR_DATA_KIND_BC, 0, &DataSpirvBc));

  dumpData(DataSpirvBc, OutputFile);

  amd_comgr_(release_data(DataSpirv));
  amd_comgr_(release_data(DataSpirvBc));
  amd_comgr_(destroy_data_set(DataSetSpirv));
  amd_comgr_(destroy_data_set(DataSetBc));
  amd_comgr_(destroy_action_info(DataAction));
  free(BufSpirv);
  if (BlockSizes)
    free(BlockSizes);
  return 0;
}
