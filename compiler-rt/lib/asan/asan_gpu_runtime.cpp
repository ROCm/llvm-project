//===-- asan_gpu_runtime.cpp ----------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file is a part of AddressSanitizer.
//
// __asan_gpu_attach and the AddressSanitizer events of
// <sanitizer/gpu_runtime.h> (SANITIZER_AMDHSA). The events are the HSA
// interceptors' wrappers in asan_hsa_allocator.cpp and asan_hsa_linux.cpp
// without the HSA types; device memory comes from the attached runtime's
// ALLOC, RESERVE, FREE and PTR_INFO ops (see AmdHsaDeviceAllocator).
//
//===----------------------------------------------------------------------===//

#include "sanitizer_common/sanitizer_platform.h"

#if SANITIZER_AMDHSA

#  include "asan_allocator.h"
#  include "asan_flags.h"
#  include "asan_hsa_allocator.h"
#  include "asan_interceptors_memintrinsics.h"
#  include "asan_internal.h"
#  include "asan_report.h"
#  include "asan_stack.h"
#  include "asan_suppressions.h"
#  include "sanitizer_common/sanitizer_gpu_runtime.h"

namespace __asan {

using __sanitizer::AmdHsaDeviceAllocator;
using __sanitizer::GpuArgsIn;
using __sanitizer::GpuArgsOut;
using __sanitizer::GpuRuntimeAllocationInfo;

static uptr GpuPageSize() { return AmdHsaDeviceAllocator::Gpu().PageSize(); }

// IPC imports poisoned by IPC_ATTACH: the mapping to clear and hand back at
// IPC_DETACH.
namespace {
struct IpcImport {
  uptr user;
  uptr mapped_base;
  uptr mapped_size;
};
StaticSpinMutex ipc_imports_mu;
InternalMmapVectorNoCtor<IpcImport> ipc_imports;
}  // namespace

static int OnAlloc(void* args, bool reserve, BufferedStackTrace* stack) {
  __gpu_alloc_args a;
  if (!GpuArgsIn(args, SANITIZER_GPU_MIN_SIZE(__gpu_alloc_args, p), &a))
    return __GPU_ERROR;
  a.p = nullptr;
  uptr alignment = a.align;
  int status = __GPU_ERROR;
  if (AsanGpuAlignment(GpuPageSize(), &alignment)) {
    GpuRuntimeAllocationInfo info;
    info.alloc_ctx = a.alloc_ctx;
    info.reserve = reserve;
    a.p = AsanHsaAllocate(a.bytes, alignment, stack, &info);
    status = a.p ? __GPU_OK : (info.status ? info.status : __GPU_ERROR);
  }
  GpuArgsOut(args, a);
  return status;
}

static int OnFree(void* args, BufferedStackTrace* stack) {
  __gpu_ptr_args a;
  if (!GpuArgsIn(args, SANITIZER_GPU_MIN_SIZE(__gpu_ptr_args, owned), &a))
    return __GPU_ERROR;
  int status = __GPU_OK;
  a.owned = 0;
  if (a.p) {
    switch (AsanGpuReleaseChunk(a.p, a.bytes, stack, /*device_only=*/true)) {
      case kAsanGpuNotOwned:
        break;
      case kAsanGpuReleased:
        a.owned = 1;
        break;
      case kAsanGpuInvalidSize:
        a.owned = 1;
        status = __GPU_ERROR;
        break;
    }
  }
  GpuArgsOut(args, a);
  return status;
}

static int OnPointerInfo(void* args) {
  __gpu_ptr_args a;
  if (!GpuArgsIn(args, SANITIZER_GPU_MIN_SIZE(__gpu_ptr_args, owned), &a))
    return __GPU_ERROR;
  uptr block = 0, beg = 0, size = 0;
  bool live = false;
  const uptr p = reinterpret_cast<uptr>(a.p);
  a.base = a.block = nullptr;
  a.bytes = 0;
  a.owned = 0;
  if (p && AsanHsaGetDeviceChunkInfo(a.p, &block, &beg, &size, &live)) {
    a.block = reinterpret_cast<void*>(block);
    if (live && p >= beg && (p < beg + size || p == beg)) {
      a.base = reinterpret_cast<void*>(beg);
      a.bytes = size;
      a.owned = 1;
    }
  }
  GpuArgsOut(args, a);
  return __GPU_OK;
}

static int OnIpcExport(void* args) {
  __gpu_range_args a;
  if (!GpuArgsIn(args, SANITIZER_GPU_MIN_SIZE(__gpu_range_args, out_bytes), &a))
    return __GPU_ERROR;
  void* out = nullptr;
  size_t out_bytes = 0;
  if (a.dst && AsanHsaIsDeviceChunk(a.dst) &&
      AsanHsaTranslateIpcCreate(a.dst, a.bytes, GpuPageSize(), &out,
                                &out_bytes)) {
    a.out = out;
    a.out_bytes = out_bytes;
  } else {
    a.out = a.dst;
    a.out_bytes = a.bytes;
  }
  GpuArgsOut(args, a);
  return __GPU_OK;
}

static int OnIpcAttach(void* args) {
  __gpu_range_args a;
  if (!GpuArgsIn(args, SANITIZER_GPU_MIN_SIZE(__gpu_range_args, out), &a) ||
      !a.dst)
    return __GPU_ERROR;
  const uptr page = GpuPageSize();
  const uptr base = reinterpret_cast<uptr>(a.dst);
  const uptr user = AsanGpuPoisonIpcImport(base, a.bytes, page);
  {
    SpinMutexLock l(&ipc_imports_mu);
    ipc_imports.push_back({user, base, page + RoundUpTo(a.bytes, page)});
  }
  a.out = reinterpret_cast<void*>(user);
  GpuArgsOut(args, a);
  return __GPU_OK;
}

static int OnIpcDetach(void* args) {
  __gpu_ptr_args a;
  if (!GpuArgsIn(args, SANITIZER_GPU_MIN_SIZE(__gpu_ptr_args, bytes), &a))
    return __GPU_ERROR;
  const uptr user = reinterpret_cast<uptr>(a.p);
  IpcImport import = {};
  {
    SpinMutexLock l(&ipc_imports_mu);
    for (uptr i = 0; i < ipc_imports.size(); ++i) {
      if (ipc_imports[i].user != user)
        continue;
      import = ipc_imports[i];
      ipc_imports[i] = ipc_imports.back();
      ipc_imports.pop_back();
      break;
    }
  }
  if (!import.mapped_base) {
    // Not an import ASan saw: the mapping is still in front of the pointer.
    a.base = reinterpret_cast<void*>(user - GpuPageSize());
    a.bytes = 0;
    GpuArgsOut(args, a);
    return __GPU_ERROR;
  }
  AsanGpuClearIpcImport(import.mapped_base, import.mapped_size);
  a.base = reinterpret_cast<void*>(import.mapped_base);
  a.bytes = import.mapped_size;
  GpuArgsOut(args, a);
  return __GPU_OK;
}

// The checks of the intercepted HSA copies. A report aborts unless
// halt_on_error=0, and then the copy goes ahead as an intercepted one would.
static int OnMemcpy(void* args) {
  __gpu_copy_args a;
  if (!GpuArgsIn(args, SANITIZER_GPU_MIN_SIZE(__gpu_copy_args, bytes), &a))
    return __GPU_ERROR;
  if (flags()->replace_intrin) {
    if (a.dst != a.src)
      CHECK_RANGES_OVERLAP("gpu_memcpy", a.dst, a.bytes, a.src, a.bytes);
    ASAN_READ_RANGE(nullptr, a.src, a.bytes);
    ASAN_WRITE_RANGE(nullptr, a.dst, a.bytes);
  }
  return __GPU_OK;
}

// The tool callback handed to the GPU runtime. The allocation stacks are taken
// here so that they start in the runtime's frames.
static int AsanGpuTool(void* tool_ctx, u32 event, void* args) {
  (void)tool_ctx;
  switch (event) {
    case __GPU_EVENT_SHUTDOWN:
      AmdHsaDeviceAllocator::DetachGpuRuntime();
      return __GPU_OK;
    case __GPU_EVENT_MALLOC: {
      GET_STACK_TRACE_MALLOC;
      return OnAlloc(args, /*reserve=*/false, &stack);
    }
    case __GPU_EVENT_RESERVE: {
      GET_STACK_TRACE_MALLOC;
      return OnAlloc(args, /*reserve=*/true, &stack);
    }
    case __GPU_EVENT_FREE: {
      GET_STACK_TRACE_FREE;
      return OnFree(args, &stack);
    }
    case __GPU_EVENT_PTR_INFO:
      return OnPointerInfo(args);
    case __GPU_EVENT_IPC_EXPORT:
      return OnIpcExport(args);
    case __GPU_EVENT_IPC_ATTACH:
      return OnIpcAttach(args);
    case __GPU_EVENT_IPC_DETACH:
      return OnIpcDetach(args);
    case __GPU_EVENT_MEMCPY:
      return OnMemcpy(args);
    default:
      return __GPU_NOT_SUPPORTED;
  }
}

}  // namespace __asan

extern "C" SANITIZER_INTERFACE_ATTRIBUTE int __asan_gpu_attach(
    __gpu_attach* a) {
  __asan::AsanInitFromRtl();
  return __sanitizer::AmdHsaDeviceAllocator::AttachGpuRuntime(
      a, __asan::AsanGpuTool, nullptr);
}

#endif  // SANITIZER_AMDHSA
