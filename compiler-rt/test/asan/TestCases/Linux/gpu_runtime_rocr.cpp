// A GPU runtime cannot attach through <sanitizer/gpu_runtime.h> once ASan
// tracks a ROCr's memory: one device memory backend per process.
// REQUIRES: asan-64-bits
// UNSUPPORTED: android
// RUN: %clangxx -DFAKE_ROCR -fPIC -shared -I%p/../../../../lib %s -o %t-rocr.so
// RUN: %clangxx_asan -O0 -I%p/../../../../lib %s %t-rocr.so -o %t
// RUN: env SANITIZER_HSA_RUNTIME_PATH=%t-rocr.so %run %t 2>&1 | FileCheck %s

#include "sanitizer_common/sanitizer_offload_hsa.h"

#ifdef FAKE_ROCR
extern "C" {
hsa_status_t hsa_init() { return HSA_STATUS_SUCCESS; }
hsa_status_t hsa_amd_memory_pool_allocate(hsa_amd_memory_pool_t, size_t,
                                          uint32_t, void **) {
  return HSA_STATUS_ERROR;
}
hsa_status_t hsa_amd_memory_pool_free(void *) { return HSA_STATUS_ERROR; }
hsa_status_t hsa_amd_pointer_info(const void *, hsa_amd_pointer_info_t *,
                                  void *(*)(size_t), uint32_t *,
                                  hsa_agent_t **) {
  return HSA_STATUS_ERROR;
}
hsa_status_t hsa_amd_vmem_address_reserve_align(void **, size_t, uint64_t,
                                                uint64_t, uint64_t) {
  return HSA_STATUS_ERROR;
}
hsa_status_t hsa_amd_vmem_address_free(void *, size_t) {
  return HSA_STATUS_ERROR;
}
hsa_status_t
hsa_amd_register_system_event_handler(hsa_amd_system_event_callback_t, void *) {
  return HSA_STATUS_SUCCESS;
}
}
#else
#  include "gpu_runtime_fake.h"

int main() {
  // CHECK: hsa_init: 1
  printf("hsa_init: %d\n", hsa_init() == HSA_STATUS_SUCCESS);
  // CHECK: attach declined: 1
  printf("attach declined: %d\n", !fake::Attach());
  return 0;
}
#endif
