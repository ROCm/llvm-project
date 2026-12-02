// Attach rules, allocation through the runtime's ops, pointer queries and
// struct size versioning of <sanitizer/gpu_runtime.h>.
// REQUIRES: asan-64-bits
// UNSUPPORTED: android
// RUN: %clangxx_asan -O0 %s -o %t
// RUN: env SANITIZER_HSA_RUNTIME_PATH=/nonexistent/libhsa-runtime64.so.1 %run %t 2>&1 | FileCheck %s

#include "gpu_runtime_fake.h"
#include <sanitizer/asan_interface.h>
#include <stddef.h>
#include <stdlib.h>

static int Attach(__gpu_attach *a) { return fake::AttachFn()(a); }

int main() {
  // CHECK: exported: 1
  printf("exported: %d\n", fake::AttachFn() != nullptr);

  // CHECK: null 1, short 1, no runtime 1, page 3000 1, page 4097 1, page 2048 1
  __gpu_attach a = fake::AttachArgs();
  int null_ = Attach(nullptr) != 0;
  a.size = offsetof(__gpu_attach, tool_ctx);
  int short_ = Attach(&a) != 0;
  a = fake::AttachArgs();
  a.runtime = nullptr;
  int no_runtime = Attach(&a) != 0;
  a = fake::AttachArgs(3000);
  int p3000 = Attach(&a) != 0;
  a = fake::AttachArgs(4097);
  int p4097 = Attach(&a) != 0;
  a = fake::AttachArgs(2048);
  int p2048 = Attach(&a) != 0;
  printf("null %d, short %d, no runtime %d, page 3000 %d, page 4097 %d, "
         "page 2048 %d\n",
         null_, short_, no_runtime, p3000, p4097, p2048);

  // A larger struct from a newer runtime is accepted; the tail is untouched.
  struct {
    __gpu_attach a;
    uint64_t canary;
  } big;
  big.a = fake::AttachArgs();
  big.a.size = sizeof(big);
  big.canary = 0x1234;
  // CHECK: larger: 0, tool set 1, canary 1
  int larger = Attach(&big.a);
  printf("larger: %d, tool set %d, canary %d\n", larger, big.a.tool != nullptr,
         big.canary == 0x1234);
  fake::tool = big.a.tool;
  fake::tool_ctx = big.a.tool_ctx;

  // CHECK: second attach: 1
  a = fake::AttachArgs();
  printf("second attach: %d\n", Attach(&a) != 0);

  // CHECK: unknown event 1, code object load 1
  printf("unknown event %d, code object load %d\n",
         fake::Event(1000, nullptr) == __GPU_NOT_SUPPORTED,
         fake::Event(__GPU_EVENT_CODE_OBJECT_LOAD, nullptr) ==
             __GPU_NOT_SUPPORTED);

  int ctx;
  char *p = (char *)fake::Malloc(100, &ctx);
  fake::Block *b = fake::Find(p);
  // CHECK: ALLOC: allocs 1, alloc_ctx 1, block holds header page 1, user page aligned 1
  printf("ALLOC: allocs %d, alloc_ctx %d, block holds header page %d, user "
         "page aligned %d\n",
         fake::allocs, fake::last_alloc_ctx == &ctx,
         b && b->base + fake::page_size == p,
         ((uintptr_t)p & (fake::page_size - 1)) == 0);
  // CHECK: redzone: left 1, user 0, right 1
  printf("redzone: left %d, user %d, right %d\n",
         __asan_address_is_poisoned(p - 1), __asan_address_is_poisoned(p + 99),
         __asan_address_is_poisoned(p + 100));

  __gpu_ptr_args i = fake::PtrInfo(p + 10);
  // CHECK: PTR_INFO live: owned 1, user range 1, block 1
  printf("PTR_INFO live: owned %d, user range %d, block %d\n", i.owned,
         i.base == p && i.bytes == 100, i.block == b->base);
  i = fake::PtrInfo(p - 8);
  // CHECK: PTR_INFO header: owned 0, block 1
  printf("PTR_INFO header: owned %d, block %d\n", i.owned, i.block == b->base);
  char *host = (char *)malloc(100);
  i = fake::PtrInfo(host);
  // CHECK: PTR_INFO host: owned 0, block 0
  printf("PTR_INFO host: owned %d, block %d\n", i.owned, i.block != nullptr);
  int owned = -1;
  // CHECK: FREE host pointer: status 0, owned 0
  printf("FREE host pointer: status %d, owned %d\n",
         fake::Free(host, 0, &owned), owned);
  free(host);

  // Smaller event structs than the fields the event uses are refused; larger
  // ones keep their tail.
  struct {
    __gpu_ptr_args a;
    uint64_t canary;
  } big_ptr;
  memset(&big_ptr, 0, sizeof(big_ptr));
  big_ptr.a.size = sizeof(big_ptr);
  big_ptr.a.p = p;
  big_ptr.canary = 0x5678;
  int status = fake::Event(__GPU_EVENT_PTR_INFO, &big_ptr.a);
  // CHECK: larger PTR_INFO: status 0, owned 1, canary 1
  printf("larger PTR_INFO: status %d, owned %d, canary %d\n", status,
         big_ptr.a.owned, big_ptr.canary == 0x5678);
  __gpu_ptr_args small;
  memset(&small, 0, sizeof(small));
  small.size = offsetof(__gpu_ptr_args, owned);
  small.p = p;
  small.owned = 7;
  status = fake::Event(__GPU_EVENT_PTR_INFO, &small);
  // CHECK: smaller PTR_INFO: error 1, untouched 1
  printf("smaller PTR_INFO: error %d, untouched %d\n", status == __GPU_ERROR,
         small.owned == 7 && small.base == nullptr);
  struct {
    __gpu_alloc_args a;
    uint64_t canary;
  } big_alloc;
  memset(&big_alloc, 0, sizeof(big_alloc));
  big_alloc.a.size = sizeof(big_alloc);
  big_alloc.a.bytes = 10;
  big_alloc.canary = 0x9abc;
  status = fake::Event(__GPU_EVENT_MALLOC, &big_alloc.a);
  // CHECK: larger MALLOC: status 0, pointer 1, canary 1
  printf("larger MALLOC: status %d, pointer %d, canary %d\n", status,
         big_alloc.a.p != nullptr, big_alloc.canary == 0x9abc);
  fake::Free(big_alloc.a.p);
  __gpu_alloc_args small_alloc;
  memset(&small_alloc, 0, sizeof(small_alloc));
  small_alloc.size = offsetof(__gpu_alloc_args, p);
  small_alloc.bytes = 10;
  // CHECK: smaller MALLOC: error 1, allocs 2
  printf("smaller MALLOC: error %d, allocs %d\n",
         fake::Event(__GPU_EVENT_MALLOC, &small_alloc) == __GPU_ERROR,
         fake::allocs);

  // CHECK: FREE: status 0, owned 1, quarantined 1, not freed yet 1
  status = fake::Free(p, 0, &owned);
  printf("FREE: status %d, owned %d, quarantined %d, not freed yet %d\n",
         status, owned, __asan_address_is_poisoned(p), fake::frees_queued == 0);
  i = fake::PtrInfo(p);
  // CHECK: PTR_INFO quarantined: owned 0, block 1
  printf("PTR_INFO quarantined: owned %d, block %d\n", i.owned,
         i.block == b->base);
  // CHECK: unknown pointer: owned 0, block 0
  i = fake::PtrInfo((void *)0x1000);
  printf("unknown pointer: owned %d, block %d\n", i.owned, i.block != nullptr);
  return 0;
}
