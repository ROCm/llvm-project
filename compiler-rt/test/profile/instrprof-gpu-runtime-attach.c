// The resident-image drain of clang_rt.profile_rocm through a GPU runtime
// attached with <sanitizer/gpu_runtime.h>: at exit it walks the runtime's code
// objects (ITERATE_CODE_OBJECTS), looks up __llvm_profile_sections
// (FIND_SYMBOL), names the device (DEVICE_INFO) and copies (COPY); at
// CODE_OBJECT_UNLOAD it drains that code object. It never loads HIP or ROCr: a
// fake of each stands in for the GPU stack and announces a load.

// REQUIRES: profile-rocm
// RUN: rm -rf %t.dir && mkdir -p %t.dir
// RUN: %clang -DFAKE_HIP -fPIC -shared %s -o %t.dir/libamdhip64.so
// RUN: %clang -DFAKE_HSA -fPIC -shared %s -o %t.dir/libhsa-runtime64.so
// RUN: %clang_profgen -o %t %s %profile_rocm_lib -Wl,-u,__llvm_profile_gpu_attach -Wl,--export-dynamic-symbol=__llvm_profile_gpu_attach -ldl -lpthread
// RUN: env LD_LIBRARY_PATH=%t.dir LLVM_PROFILE_VERBOSE=1 LLVM_PROFILE_FILE=%t.profraw %run %t attach 2>&1 | FileCheck %s
// RUN: env LD_LIBRARY_PATH=%t.dir LLVM_PROFILE_VERBOSE=1 LLVM_PROFILE_FILE=%t.profraw %run %t unload 2>&1 | FileCheck %s --check-prefix=UNLOAD
// RUN: env LD_LIBRARY_PATH=%t.dir LLVM_PROFILE_VERBOSE=1 LLVM_PROFILE_FILE=%t.profraw %run %t shutdown 2>&1 | FileCheck %s --check-prefix=SHUTDOWN
// RUN: env LD_LIBRARY_PATH=%t.dir LLVM_PROFILE_VERBOSE=1 LLVM_PROFILE_FILE=%t.profraw %run %t none 2>&1 | FileCheck %s --check-prefix=NONE

#include <sanitizer/gpu_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(FAKE_HIP)
__attribute__((constructor)) static void Loaded(void) {
  fprintf(stderr, "fake HIP: loaded\n");
}
int hipMemcpy(void) { abort(); }
#elif defined(FAKE_HSA)
int hsa_init(void) {
  fprintf(stderr, "fake ROCr: hsa_init\n");
  return 0x1000; // HSA_STATUS_ERROR
}
int hsa_system_get_major_extension_table(void) { return 0x1000; }
int hsa_iterate_agents(void) { return 0x1000; }
int hsa_agent_get_info(void) { return 0x1000; }
int hsa_executable_iterate_agent_symbols(void) { return 0x1000; }
int hsa_executable_symbol_get_info(void) { return 0x1000; }
#else
#  include <dlfcn.h>

// An empty __llvm_profile_sections table (all bounds null) in "device" memory.
static uint64_t sections[64];
static int iterations, finds, other_finds, copies, device_infos;

static int Runtime(void *ctx, uint32_t op, void *args) {
  switch (op) {
  case __GPU_OP_ITERATE_CODE_OBJECTS: {
    struct __gpu_iterate_args *a = (struct __gpu_iterate_args *)args;
    ++iterations;
    for (uint64_t h = 1; h <= 2; ++h) {
      struct __gpu_code_object co;
      memset(&co, 0, sizeof(co));
      co.size = sizeof(co);
      co.handle = h;
      co.device = 0;
      if (a->callback(a->arg, &co))
        break;
    }
    return __GPU_OK;
  }
  case __GPU_OP_FIND_SYMBOL: {
    struct __gpu_symbol_args *a = (struct __gpu_symbol_args *)args;
    if (strcmp(a->name, "__llvm_profile_sections")) {
      ++other_finds;
      return __GPU_ERROR;
    }
    ++finds;
    if (a->code_object != 1) // only the first one is instrumented
      return __GPU_ERROR;
    a->addr = (uint64_t)(uintptr_t)sections;
    a->bytes = sizeof(sections);
    return __GPU_OK;
  }
  case __GPU_OP_DEVICE_INFO: {
    struct __gpu_device_args *a = (struct __gpu_device_args *)args;
    ++device_infos;
    a->count = 1;
    if (a->device != 0)
      return __GPU_ERROR;
    strcpy(a->arch, "gfx942");
    return __GPU_OK;
  }
  case __GPU_OP_COPY: {
    struct __gpu_copy_args *a = (struct __gpu_copy_args *)args;
    ++copies;
    memcpy(a->dst, a->src, a->bytes);
    return __GPU_OK;
  }
  default:
    return __GPU_NOT_SUPPORTED;
  }
}

// A destructor runs after the profile runtime's exit drain (an atexit handler).
__attribute__((destructor)) static void Report(void) {
  fprintf(stderr,
          "runtime calls: iterations %d, finds %d, other %d, copies %d, "
          "device infos %d\n",
          iterations, finds, other_finds, copies > 0, device_infos > 0);
}

int main(int argc, char **argv) {
  if (argc < 2 || !strcmp(argv[1], "none"))
    return 0;
  int (*attach)(struct __gpu_attach *) = (int (*)(struct __gpu_attach *))dlsym(
      RTLD_DEFAULT, "__llvm_profile_gpu_attach");
  struct __gpu_attach a;
  memset(&a, 0, sizeof(a));
  a.size = offsetof(struct __gpu_attach, tool);
  a.runtime = Runtime;
  a.page_size = 4096;
  int short_status = attach ? attach(&a) : -1;
  a.size = sizeof(a);
  int status = attach ? attach(&a) : -1;
  int again = attach ? attach(&a) : -1;
  fprintf(stderr, "exported %d, short %d, attach %d, again %d, tool %d\n",
          attach != NULL, short_status != 0, status, again != 0,
          a.tool != NULL);
  if (!strcmp(argv[1], "unload")) {
    struct __gpu_code_object co;
    memset(&co, 0, sizeof(co));
    co.size = sizeof(co);
    co.handle = 1;
    co.device = 0;
    fprintf(stderr, "unload: %d\n",
            a.tool(a.tool_ctx, __GPU_EVENT_CODE_OBJECT_UNLOAD, &co));
  }
  if (!strcmp(argv[1], "shutdown"))
    fprintf(stderr, "shutdown: %d\n",
            a.tool(a.tool_ctx, __GPU_EVENT_SHUTDOWN, NULL));
  return 0;
}
#endif

// CHECK-NOT: fake {{HIP|ROCr}}
// CHECK: exported 1, short 1, attach 0, again 1, tool 1
// CHECK-NOT: fake {{HIP|ROCr}}
// CHECK: draining code object 0x1 on gfx942
// CHECK: empty device profile sections, skipping
// CHECK: GPU runtime walk complete: code objects=2 found=1 drained=0
// CHECK-NOT: fake {{HIP|ROCr}}
// CHECK: runtime calls: iterations 1, finds 2, other 0, copies 1, device infos 1

// UNLOAD-NOT: fake {{HIP|ROCr}}
// UNLOAD: exported 1, short 1, attach 0, again 1, tool 1
// UNLOAD: draining code object 0x1 on gfx942 (unload)
// UNLOAD: empty device profile sections, skipping
// UNLOAD: unload: 0
// UNLOAD-NOT: fake {{HIP|ROCr}}
// UNLOAD: runtime calls: iterations 1, finds 3, other 0, copies 1, device infos 1

// SHUTDOWN-NOT: fake {{HIP|ROCr}}
// SHUTDOWN: exported 1, short 1, attach 0, again 1, tool 1
// SHUTDOWN: shutdown: 0
// SHUTDOWN-NOT: fake {{HIP|ROCr}}
// SHUTDOWN-NOT: GPU runtime walk
// SHUTDOWN: runtime calls: iterations 0, finds 0, other 0, copies 0, device infos 0

// Without an attached runtime the drain binds ROCr, as before.
// NONE: fake ROCr: hsa_init
