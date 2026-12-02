// LeakSanitizer reaches memory of a GPU runtime attached through
// <sanitizer/gpu_runtime.h> (PTR_INFO op with the other threads stopped): a
// referenced block isn't reported, a lost one is, with its allocation stack.
// UNSUPPORTED: android
// REQUIRES: asan-64-bits, leak-detection
// RUN: %clangxx_asan -O0 %s -o %t
// RUN: %env_asan_opts=detect_leaks=1 %run %t kept 2>&1 | FileCheck %s --check-prefix=KEPT
// RUN: %env_asan_opts=detect_leaks=1 not %run %t lost 2>&1 | FileCheck %s --check-prefix=LOST

#include "gpu_runtime_fake.h"

static void *kept;

__attribute__((noinline)) void *DeviceMalloc(size_t n) {
  return fake::Malloc(n);
}

int main(int argc, char **argv) {
  if (argc < 2 || !fake::Attach())
    return 1;
  void *p = DeviceMalloc(100);
  if (!p)
    return 2;
  if (!strcmp(argv[1], "kept"))
    kept = p;
  p = nullptr;
  fprintf(stderr, "done\n");
  return 0;
}

// KEPT: done
// KEPT-NOT: LeakSanitizer
// LOST: done
// LOST: ERROR: LeakSanitizer: detected memory leaks
// LOST: Direct leak of 100 byte(s)
// LOST: in DeviceMalloc
