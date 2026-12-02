// IPC and address-space reservation events of <sanitizer/gpu_runtime.h>, with
// a 4 KiB and a 64 KiB GPU page.
// REQUIRES: asan-64-bits
// UNSUPPORTED: android
// RUN: %clangxx_asan -O0 %s -o %t
// RUN: %run %t 4096 2>&1 | FileCheck %s
// RUN: %run %t 65536 2>&1 | FileCheck %s

#include "gpu_runtime_fake.h"
#include <sanitizer/asan_interface.h>
#include <stdlib.h>

static __gpu_range_args Range(uint32_t event, void *dst, size_t bytes) {
  __gpu_range_args a;
  memset(&a, 0, sizeof(a));
  a.size = sizeof(a);
  a.dst = dst;
  a.bytes = bytes;
  if (fake::Event(event, &a) != __GPU_OK)
    a.out = (void *)-1;
  return a;
}

int main(int argc, char **argv) {
  const size_t page = argc > 1 ? strtoul(argv[1], nullptr, 0) : 4096;
  if (!fake::Attach(page))
    return 1;

  // An export of an ASan allocation covers the whole block.
  char *p = (char *)fake::Malloc(100);
  fake::Block *b = fake::Find(p);
  __gpu_range_args r = Range(__GPU_EVENT_IPC_EXPORT, p, 100);
  // CHECK: export: block 1, whole length 1
  printf("export: block %d, whole length %d\n", r.out == b->base,
         r.out_bytes == b->size);
  r = Range(__GPU_EVENT_IPC_EXPORT, p, 50);
  // CHECK: partial export unchanged: 1
  printf("partial export unchanged: %d\n", r.out == p && r.out_bytes == 50);
  char *host = (char *)malloc(100);
  r = Range(__GPU_EVENT_IPC_EXPORT, host, 100);
  // CHECK: host export unchanged: 1
  printf("host export unchanged: %d\n", r.out == host && r.out_bytes == 100);
  free(host);

  // An import is mapped with a header page in front.
  char *mapped = (char *)fake::Map(100 + page, 0, false);
  r = Range(__GPU_EVENT_IPC_ATTACH, mapped, 100);
  char *u = (char *)r.out;
  // CHECK: attach: user 1, header 1, user range 0, tail 1
  printf("attach: user %d, header %d, user range %d, tail %d\n",
         u == mapped + page, __asan_address_is_poisoned(u - 1),
         __asan_address_is_poisoned(u) || __asan_address_is_poisoned(u + 99),
         __asan_address_is_poisoned(u + 100));
  __gpu_ptr_args d;
  memset(&d, 0, sizeof(d));
  d.size = sizeof(d);
  d.p = u;
  int status = fake::Event(__GPU_EVENT_IPC_DETACH, &d);
  // CHECK: detach: status 0, base 1, size 1, header clear 1, tail clear 1
  printf("detach: status %d, base %d, size %d, header clear %d, tail clear "
         "%d\n",
         status, d.base == mapped, d.bytes == 2 * page,
         !__asan_address_is_poisoned(u - 1),
         !__asan_address_is_poisoned(u + 100));
  status = fake::Event(__GPU_EVENT_IPC_DETACH, &d);
  // CHECK: detach again: error 1, base 1
  printf("detach again: error %d, base %d\n", status == __GPU_ERROR,
         d.base == mapped);

  // Reservations go through the RESERVE op and are freed with their size.
  char *v = (char *)fake::Reserve(3 * page, 2 * page);
  fake::Block *vb = fake::Find(v);
  // CHECK: reserve: op 1, allocs 1, aligned 1, redzone 1
  printf("reserve: op %d, allocs %d, aligned %d, redzone %d\n", fake::reserves,
         fake::allocs, ((uintptr_t)v & (2 * page - 1)) == 0,
         vb && vb->reserved && __asan_address_is_poisoned(v + 3 * page));
  // CHECK: odd alignment: refused 1
  printf("odd alignment: refused %d\n",
         fake::Reserve(page, 3 * page) == nullptr);
  int owned = -1;
  status = fake::Free(v, page, &owned);
  // CHECK: size mismatch: error 1, owned 1, still live 1
  printf("size mismatch: error %d, owned %d, still live %d\n",
         status == __GPU_ERROR, owned, !__asan_address_is_poisoned(v));
  status = fake::Free(v, 3 * page, &owned);
  // CHECK: release: status 0, owned 1, quarantined 1
  printf("release: status %d, owned %d, quarantined %d\n", status, owned,
         __asan_address_is_poisoned(v));
  fake::Free(p);
  return 0;
}
