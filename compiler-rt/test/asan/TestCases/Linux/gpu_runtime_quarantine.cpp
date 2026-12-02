// The FREE op of an attached GPU runtime runs when ASan recycles a block from
// its quarantine: inside the FREE event with quarantine_size_mb=0, and later
// from an unrelated host free() or a purge otherwise.
// REQUIRES: asan-64-bits
// UNSUPPORTED: android
// RUN: %clangxx_asan -O0 %s -o %t
// RUN: %env_asan_opts=quarantine_size_mb=0 %run %t zero 2>&1 | FileCheck %s --check-prefix=ZERO
// RUN: %env_asan_opts=quarantine_size_mb=1:thread_local_quarantine_size_kb=64 %run %t host-free 2>&1 | FileCheck %s --check-prefix=HOST
// RUN: %run %t purge 2>&1 | FileCheck %s --check-prefix=PURGE

#include "gpu_runtime_fake.h"
#include <sanitizer/allocator_interface.h>
#include <sanitizer/asan_interface.h>
#include <stdlib.h>

int main(int argc, char **argv) {
  if (argc < 2 || !fake::Attach())
    return 1;
  char *p = (char *)fake::Malloc(100);
  int owned = -1;
  if (!p || fake::Free(p, 0, &owned) != __GPU_OK || owned != 1)
    return 2;
  if (!strcmp(argv[1], "zero")) {
    // ZERO: freed in the event: 1
    printf("freed in the event: %d\n", fake::frees_queued);
  } else if (!strcmp(argv[1], "host-free")) {
    // HOST: before: 0
    printf("before: %d\n", fake::frees_queued);
    void *host[64];
    for (void *&h : host)
      h = malloc(64 << 10);
    fake::in_host_free = true;
    for (void *h : host)
      free(h);
    fake::in_host_free = false;
    // HOST: from host free(): 1
    printf("from host free(): %d\n", fake::frees_in_host_free);
  } else {
    // PURGE: quarantined: 1, freed: 0
    printf("quarantined: %d, freed: %d\n", __asan_address_is_poisoned(p),
           fake::frees_queued);
    __sanitizer_purge_allocator();
    // PURGE: after purge: freed 1
    printf("after purge: freed %d\n", fake::frees_queued);
  }
  // The runtime frees what the FREE op queued on its own schedule.
  fake::DrainQueue();
  // ZERO: unmapped: 1
  // HOST: unmapped: 1
  // PURGE: unmapped: 1
  printf("unmapped: %d\n", fake::frees_done);
  return 0;
}
