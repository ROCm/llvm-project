// REQUIRES: linux
// RUN: %clang -O2 -I%S/../../lib/profile -I%S/../../include -c %S/Inputs/instrprof-custom-profile-runtime.c -o %t.runtime.o
// RUN: %clang_profgen -O2 -I%S/../../lib/profile -I%S/../../include %s %t.runtime.o -o %t
// RUN: rm -rf %t.dir
// RUN: mkdir -p %t.dir/nested
// RUN: env LLVM_PROFILE_FILE=%t.dir/initial.profraw %run %t %t.dir

#include "InstrProfiling.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int checkFilename(const char *directory, const char *pattern) {
  char filename[4096];
  int length =
      snprintf(filename, sizeof(filename), "%s/%s", directory, pattern);
  if (length < 0 || (size_t)length >= sizeof(filename))
    return 1;
  __llvm_profile_set_filename(filename);
  const char *expanded = __llvm_profile_get_filename();
  if (!expanded || !*expanded)
    return 1;
  const char *basename = strrchr(expanded, '/');
  if (!basename)
    return 1;
  size_t directoryLength = basename - expanded + 1;
  const char *target = "test-device";
  size_t expectedLength = strlen(expanded) + strlen(target) + 2;
  char *expected = malloc(expectedLength);
  if (!expected)
    return 1;
  snprintf(expected, expectedLength, "%.*s%s.%s", (int)directoryLength,
           expanded, target, basename + 1);

  const char sentinel[] = "host file must not be overwritten";
  FILE *hostFile = fopen(expanded, "wb");
  if (!hostFile)
    return 1;
  if (fwrite(sentinel, 1, sizeof(sentinel), hostFile) != sizeof(sentinel))
    return 1;
  if (fclose(hostFile) != 0)
    return 1;

  int status = __llvm_write_custom_profile(
      target, __llvm_profile_begin_data(), __llvm_profile_end_data(),
      __llvm_profile_begin_counters(), __llvm_profile_end_counters(), NULL,
      NULL, __llvm_profile_begin_names(), __llvm_profile_end_names(), NULL);
  if (status != 0 || access(expected, F_OK) != 0) {
    fprintf(stderr, "Missing custom profile: %s (status %d)\n", expected,
            status);
    return 1;
  }
  char contents[sizeof(sentinel)];
  hostFile = fopen(expanded, "rb");
  if (!hostFile)
    return 1;
  size_t bytesRead = fread(contents, 1, sizeof(contents), hostFile);
  if (fclose(hostFile) != 0)
    return 1;
  if (bytesRead != sizeof(sentinel) ||
      memcmp(contents, sentinel, sizeof(sentinel))) {
    fprintf(stderr, "Custom profile overwrote host file: %s\n", expanded);
    return 1;
  }
  int cleanupStatus = remove(expanded);
  free(expected);
  free((void *)expanded);
  return cleanupStatus != 0;
}

int main(int argumentCount, const char **arguments) {
  if (argumentCount != 2)
    return 1;
  const char *patterns[] = {"plain.profraw", "expanded-%m.profraw",
                            "host-%h-process-%p-merge-%m.profraw",
                            "nested/expanded-%m.profraw"};
  for (size_t index = 0; index < sizeof(patterns) / sizeof(patterns[0]);
       ++index)
    if (checkFilename(arguments[1], patterns[index]))
      return 1;
  return 0;
}
