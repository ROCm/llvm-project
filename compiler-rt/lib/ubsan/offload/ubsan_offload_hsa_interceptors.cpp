//===-- ubsan_offload_hsa_interceptors.cpp ----------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "interception/interception.h"
#include "sanitizer_common/sanitizer_atomic.h"
#include "sanitizer_common/sanitizer_common.h"
#include "sanitizer_common/sanitizer_gpu_runtime.h"
#include "sanitizer_common/sanitizer_mutex.h"
#include "sanitizer_common/sanitizer_offload.h"
#include "sanitizer_common/sanitizer_platform.h"
#include "ubsan_diag.h"
#include "ubsan_offload.h"

#if !SANITIZER_LINUX
#error "Offload UBSan reporting is supported on Linux only"
#endif

using namespace __sanitizer;
using namespace __ubsan;

namespace __ubsan {

static StaticSpinMutex InitMutex;
static atomic_uint8_t Initialized;

void Initialize() {
  if (LIKELY(atomic_load(&Initialized, memory_order_acquire)))
    return;
  SpinMutexLock L(&InitMutex);
  if (atomic_load(&Initialized, memory_order_relaxed))
    return;
  SanitizerToolName = "UndefinedBehaviorSanitizer";
  __ubsan_set_offload_symbolize(
      [](uptr PC) { return Offload::Get().Symbolize(PC); });
  Offload::Get().RegisterHandler(HandleOffloadReport);
  Atexit([] { Offload::Get().UntrackImages(); });
  AddDieCallback([] { Offload::Get().UntrackImages(); });
  atomic_store(&Initialized, 1, memory_order_release);
}

} // namespace __ubsan

// The shared runtime exports these to every program, act as if HSA is absent
// when it is not loaded.
#define UBSAN_HSA_ENTER(name)                                                  \
  Initialize();                                                                \
  if (UNLIKELY(!REAL(name))) {                                                 \
    INTERCEPT_FUNCTION(name);                                                  \
    if (UNLIKELY(!REAL(name))) {                                               \
      VReport(1, "%s: cannot find %s in this process\n", SanitizerToolName,    \
              #name);                                                          \
      return HSA_STATUS_ERROR;                                                 \
    }                                                                          \
  }

#define UBSAN_HSA_FORWARD(name, ...)                                           \
  UBSAN_HSA_ENTER(name);                                                       \
  if (UNLIKELY(!Offload::Get().Ready() || Offload::Get().UsesGpuRuntime()))    \
    return REAL(name)(__VA_ARGS__);

// With a GPU runtime attached through <sanitizer/gpu_runtime.h> the
// interceptors only forward: its events replace them.
#define UBSAN_HSA_FORWARD_IF_GPU_RUNTIME(name, ...)                            \
  if (UNLIKELY(Offload::Get().UsesGpuRuntime()))                               \
    return REAL(name)(__VA_ARGS__);

INTERCEPTOR(hsa_status_t, hsa_init, void) {
  UBSAN_HSA_ENTER(hsa_init);
  UBSAN_HSA_FORWARD_IF_GPU_RUNTIME(hsa_init);

  hsa_status_t Status = REAL(hsa_init)();
  if (Status != HSA_STATUS_SUCCESS)
    return Status;

  Offload::Get().Init();
  return Status;
}

INTERCEPTOR(hsa_status_t, hsa_shut_down, void) {
  UBSAN_HSA_ENTER(hsa_shut_down);
  UBSAN_HSA_FORWARD_IF_GPU_RUNTIME(hsa_shut_down);

  Offload::Get().Shutdown();
  return REAL(hsa_shut_down)();
}

INTERCEPTOR(hsa_status_t, hsa_executable_freeze, hsa_executable_t Executable,
            const char *Options) {
  UBSAN_HSA_FORWARD(hsa_executable_freeze, Executable, Options);

  hsa_status_t Status = REAL(hsa_executable_freeze)(Executable, Options);
  if (Status == HSA_STATUS_SUCCESS)
    Offload::Get().TrackExecutable(Executable);
  return Status;
}

INTERCEPTOR(hsa_status_t, hsa_executable_destroy, hsa_executable_t Executable) {
  UBSAN_HSA_FORWARD(hsa_executable_destroy, Executable);

  Offload::Get().UntrackExecutable(Executable);
  return REAL(hsa_executable_destroy)(Executable);
}

extern "C" void __ubsan_offload_init() { __ubsan::Initialize(); }

// Events of a GPU runtime attached through <sanitizer/gpu_runtime.h>.
static int UbsanGpuTool(void *, u32 Event, void *Args) {
  __gpu_code_object Co;
  switch (Event) {
  case __GPU_EVENT_SHUTDOWN:
    Offload::Get().DetachGpuRuntime();
    return __GPU_OK;
  case __GPU_EVENT_CODE_OBJECT_LOAD:
    if (!GpuArgsIn(
            Args, SANITIZER_GPU_MIN_SIZE(__gpu_code_object, storage_size), &Co))
      return __GPU_ERROR;
    Offload::Get().CodeObjectLoaded(Co);
    return __GPU_OK;
  case __GPU_EVENT_CODE_OBJECT_UNLOAD:
    if (!GpuArgsIn(Args, SANITIZER_GPU_MIN_SIZE(__gpu_code_object, handle),
                   &Co))
      return __GPU_ERROR;
    Offload::Get().CodeObjectUnloaded(Co);
    return __GPU_OK;
  default:
    return __GPU_NOT_SUPPORTED;
  }
}

// In the object __ubsan_offload_init is in, so that the -u the driver passes
// for static runtimes keeps it.
extern "C" int __ubsan_gpu_attach(__gpu_attach *A) {
  __ubsan::Initialize();
  return Offload::Get().AttachGpuRuntime(A, UbsanGpuTool);
}

__attribute__((constructor(0))) static void UbsanOffloadDynInit() {
  __ubsan_offload_init();
  WarnIfHsaNotInterposed();
}
