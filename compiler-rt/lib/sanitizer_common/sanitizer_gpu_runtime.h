//===-- sanitizer_gpu_runtime.h ---------------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The attach side of <sanitizer/gpu_runtime.h>, shared by the runtimes that
// export a *_gpu_attach function: attach bookkeeping, size-checked copies of
// the versioned argument structs and the runtime op call.
//
//===----------------------------------------------------------------------===//
#ifndef SANITIZER_GPU_RUNTIME_INTERNAL_H
#define SANITIZER_GPU_RUNTIME_INTERNAL_H

#include "sanitizer/gpu_runtime.h"
#include "sanitizer_atomic.h"
#include "sanitizer_internal_defs.h"
#include "sanitizer_libc.h"
#include "sanitizer_mutex.h"

namespace __sanitizer {

// Size of the prefix of struct Type that ends with Field: the smallest `size`
// a caller may pass when the callee reads Field.
#define SANITIZER_GPU_MIN_SIZE(Type, Field) \
  (__builtin_offsetof(Type, Field) + sizeof(((Type*)nullptr)->Field))

// Copies the caller's struct into a zeroed Local. Fields beyond the caller's
// size read as zero. Fails when Args is null or its size is below MinSize.
template <typename T>
bool GpuArgsIn(const void* Args, uptr MinSize, T* Local) {
  internal_memset(Local, 0, sizeof(T));
  if (!Args)
    return false;
  const uptr Size = *static_cast<const size_t*>(Args);
  if (Size < MinSize)
    return false;
  internal_memcpy(Local, Args, Min<uptr>(Size, sizeof(T)));
  Local->size = sizeof(T);
  return true;
}

// Writes Local back into the caller's struct, only within the caller's size,
// leaving its size field alone.
template <typename T>
void GpuArgsOut(void* Args, const T& Local) {
  const uptr Size = Min<uptr>(*static_cast<size_t*>(Args), sizeof(T));
  if (Size > sizeof(size_t))
    internal_memcpy(static_cast<char*>(Args) + sizeof(size_t),
                    reinterpret_cast<const char*>(&Local) + sizeof(size_t),
                    Size - sizeof(size_t));
}

// Fixed-size args struct for an op call, sized by this side.
template <typename T>
T GpuArgs() {
  T Args;
  internal_memset(&Args, 0, sizeof(Args));
  Args.size = sizeof(Args);
  return Args;
}

// One attached GPU runtime. Zero-initialized at load time; no constructor.
class GpuRuntime {
 public:
  using ToolFn = int (*)(void* ToolCtx, u32 Event, void* Args);

  // Validates and records A, then hands it the tool callback. Returns
  // __GPU_OK, or __GPU_ERROR to decline (bad struct, or already attached).
  int Attach(__gpu_attach* A, ToolFn Tool, void* ToolCtx) {
    constexpr uptr kMinSize = SANITIZER_GPU_MIN_SIZE(__gpu_attach, tool_ctx);
    if (!A || A->size < kMinSize || !A->runtime || !A->page_size ||
        A->page_size < 4096 || (A->page_size & (A->page_size - 1)))
      return __GPU_ERROR;
    SpinMutexLock L(&Mu);
    if (Attached())
      return __GPU_ERROR;
    Runtime = A->runtime;
    Ctx = A->ctx;
    Page = A->page_size;
    A->tool = Tool;
    A->tool_ctx = ToolCtx;
    atomic_store(&Generation, atomic_load_relaxed(&Generation) + 1,
                 memory_order_relaxed);
    atomic_store(&State, kAttached, memory_order_release);
    return __GPU_OK;
  }

  // SHUTDOWN: no more op calls until the next Attach.
  void Detach() {
    SpinMutexLock L(&Mu);
    atomic_store(&State, kDetached, memory_order_release);
  }

  bool Attached() const {
    return atomic_load(&State, memory_order_acquire) == kAttached;
  }
  // True once a runtime attached, also after its SHUTDOWN.
  bool EverAttached() const {
    return atomic_load(&Generation, memory_order_acquire) != 0;
  }
  // Page size of the attached (or last attached) runtime, 0 before any.
  uptr PageSize() const { return Page; }

  // Calls op Op; __GPU_ERROR when no runtime is attached.
  int Call(u32 Op, void* Args) const {
    if (!Attached())
      return __GPU_ERROR;
    return Runtime(Ctx, Op, Args);
  }

 private:
  enum : u8 { kDetached = 0, kAttached = 1 };
  int (*Runtime)(void*, u32, void*);
  void* Ctx;
  uptr Page;
  atomic_uint8_t State;
  atomic_uint32_t Generation;
  StaticSpinMutex Mu;
};

}  // namespace __sanitizer

#endif  // SANITIZER_GPU_RUNTIME_INTERNAL_H
