// SHUTDOWN and re-attach of a GPU runtime attached through
// <sanitizer/gpu_runtime.h>, and the HSA interceptors once one attached: they
// only forward, and the ROCr named by SANITIZER_HSA_RUNTIME_PATH stays
// unloaded.
// REQUIRES: asan-64-bits
// UNSUPPORTED: android
// RUN: %clangxx -DFAKE_ROCR -fPIC -shared -I%p/../../../../lib %s -o %t-rocr.so
// RUN: %clangxx_asan -O0 -I%p/../../../../lib %s -o %t
// RUN: env SANITIZER_HSA_RUNTIME_PATH=%t-rocr.so %env_asan_opts=allocator_may_return_null=1 %run %t %t-rocr.so 2>&1 | FileCheck %s

#include "sanitizer_common/sanitizer_offload_hsa.h"

#ifdef FAKE_ROCR
extern "C" hsa_status_t hsa_init() { return HSA_STATUS_SUCCESS; }
#else
#  include "gpu_runtime_fake.h"
#  include <sanitizer/allocator_interface.h>
#  include <sanitizer/asan_interface.h>

int main(int argc, char **argv) {
  if (argc < 2 || !fake::Attach())
    return 1;
  char *live = (char *)fake::Malloc(100);
  char *freed = (char *)fake::Malloc(100);
  if (!live || !freed || fake::Free(freed) != __GPU_OK)
    return 2;

  // CHECK: hsa_init forwards without ROCr: 1
  printf("hsa_init forwards without ROCr: %d\n",
         hsa_init() == HSA_STATUS_ERROR_NOT_INITIALIZED);
  void *q = nullptr;
  const hsa_amd_memory_pool_t pool = {1};
  // CHECK: pool allocate forwards: 1, allocs 2
  printf("pool allocate forwards: %d, allocs %d\n",
         hsa_amd_memory_pool_allocate(pool, 100, 0, &q) ==
             HSA_STATUS_ERROR_NOT_INITIALIZED,
         fake::allocs);
  char dst[8], src[8] = {};
  // CHECK: copy forwards: 1
  printf("copy forwards: %d\n", hsa_memory_copy(dst, src, sizeof(src)) ==
                                    HSA_STATUS_ERROR_NOT_INITIALIZED);
  // CHECK: ROCr loaded: 0
  printf("ROCr loaded: %d\n",
         dlopen(argv[1], RTLD_LAZY | RTLD_NOLOAD) != nullptr);

  // After SHUTDOWN ASan calls no op; what it holds is the runtime's.
  fake::Shutdown();
  const int ptr_infos = fake::ptr_infos;
  __sanitizer_purge_allocator();
  // CHECK: after shutdown: frees 0, ptr infos 0, malloc fails 1
  printf("after shutdown: frees %d, ptr infos %d, malloc fails %d\n",
         fake::frees_queued, fake::ptr_infos - ptr_infos,
         fake::Malloc(10) == nullptr);
  // CHECK: still redzoned: 1
  printf("still redzoned: %d\n", __asan_address_is_poisoned(live + 100));

  // Attach again, as after a re-initialization of the runtime.
  // CHECK: other page size refused: 1
  printf("other page size refused: %d\n", !fake::Attach(65536));
  // CHECK: re-attach: 1
  printf("re-attach: %d\n", fake::Attach());
  char *p = (char *)fake::Malloc(100);
  int owned = -1;
  // CHECK: after re-attach: malloc 1, redzone 1, free owned 1
  printf("after re-attach: malloc %d, redzone %d, ", p != nullptr,
         p && __asan_address_is_poisoned(p + 100));
  fake::Free(p, 0, &owned);
  printf("free owned %d\n", owned);
  __sanitizer_purge_allocator();
  // CHECK: purge after re-attach: frees 1
  printf("purge after re-attach: frees %d\n", fake::frees_queued);
  return 0;
}
#endif
