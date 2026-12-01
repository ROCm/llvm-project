// Reports on memory of a GPU runtime attached through <sanitizer/gpu_runtime.h>:
// redzones, quarantine and allocation stacks starting in the runtime.
// REQUIRES: asan-64-bits
// UNSUPPORTED: android
// RUN: %clangxx_asan -O0 %s -o %t
// RUN: not %run %t overflow 2>&1 | FileCheck %s --check-prefix=OVERFLOW
// RUN: not %run %t underflow 2>&1 | FileCheck %s --check-prefix=UNDERFLOW
// RUN: not %run %t use-after-free 2>&1 | FileCheck %s --check-prefix=UAF
// RUN: not %run %t double-free 2>&1 | FileCheck %s --check-prefix=DOUBLE
// RUN: not %run %t free-middle 2>&1 | FileCheck %s --check-prefix=MIDDLE
// RUN: not %run %t overflow-64k 2>&1 | FileCheck %s --check-prefix=OVERFLOW64K

#include "gpu_runtime_fake.h"
#include <stdlib.h>

__attribute__((noinline)) char *DeviceMalloc(size_t n) {
  return (char *)fake::Malloc(n);
}

__attribute__((noinline)) void DeviceFree(void *p) { fake::Free(p); }

int main(int argc, char **argv) {
  if (argc < 2)
    return 1;
  const bool page64k = !strcmp(argv[1], "overflow-64k");
  if (!fake::Attach(page64k ? 65536 : 4096))
    return 2;
  char *p = DeviceMalloc(100);
  if (!p)
    return 3;
  if (!strcmp(argv[1], "overflow") || page64k) {
    p[100] = 1;
    // OVERFLOW: ERROR: AddressSanitizer: heap-buffer-overflow
    // OVERFLOW: WRITE of size 1
    // OVERFLOW: 0 bytes after 100-byte region
    // OVERFLOW: allocated by thread T0 here:
    // OVERFLOW: in DeviceMalloc
    // OVERFLOW64K: ERROR: AddressSanitizer: heap-buffer-overflow
    // OVERFLOW64K: 0 bytes after 100-byte region
  } else if (!strcmp(argv[1], "underflow")) {
    p[-1] = 1;
    // UNDERFLOW: ERROR: AddressSanitizer: heap-buffer-overflow
    // UNDERFLOW: 1 bytes before 100-byte region
  } else if (!strcmp(argv[1], "use-after-free")) {
    DeviceFree(p);
    return p[10];
    // UAF: ERROR: AddressSanitizer: heap-use-after-free
    // UAF: freed by thread T0 here:
    // UAF: in DeviceFree
    // UAF: previously allocated by thread T0 here:
    // UAF: in DeviceMalloc
  } else if (!strcmp(argv[1], "double-free")) {
    DeviceFree(p);
    DeviceFree(p);
    // DOUBLE: ERROR: AddressSanitizer: attempting double-free
    // DOUBLE: in DeviceFree
  } else if (!strcmp(argv[1], "free-middle")) {
    DeviceFree(p + 1);
    // MIDDLE: ERROR: AddressSanitizer: attempting free on address which was not malloc()-ed
  }
  return 0;
}
