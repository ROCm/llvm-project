//===-- sanitizer_allocator_amdhsa.h ----------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Part of the Sanitizer Allocator. HSA device memory backend for
// DeviceAllocatorT.
//
//===----------------------------------------------------------------------===//
#ifndef SANITIZER_ALLOCATOR_H
#  error This file must be included after sanitizer_allocator.h
#endif

#if SANITIZER_AMDHSA

static const DeviceAllocationType DAT_AMDHSA =
    static_cast<DeviceAllocationType>(1);
// Allocation through a runtime attached with <sanitizer/gpu_runtime.h>.
static const DeviceAllocationType DAT_GPU_RUNTIME =
    static_cast<DeviceAllocationType>(2);

// dlopen handle for the loaded ROCr (libhsa-runtime64), or null. Unless
// allow_dlopen, only a ROCr that is already loaded is found.
void* GetHsaRuntimeHandle(bool allow_dlopen = true);

class GpuRuntime;

// Device memory comes either from ROCr, found by name (the HSA backend), or
// from a GPU runtime attached through <sanitizer/gpu_runtime.h> (the GPU
// runtime backend). The first backend to come up is used for the rest of the
// process.
class AmdHsaDeviceAllocator {
 public:
  static constexpr bool kEnableDeviceBackend = true;

  static bool Init(bool allow_dlopen = false);
  // Attaches a GPU runtime (A as passed to the tool's attach function).
  // Declines with a non-zero return when the HSA backend is in use, a runtime
  // is attached, or A is invalid or has another page size than a runtime
  // attached before.
  static int AttachGpuRuntime(::__gpu_attach* A, int (*Tool)(void*, u32, void*),
                              void* ToolCtx);
  // __GPU_EVENT_SHUTDOWN: stops calling the runtime until it attaches again.
  static void DetachGpuRuntime();
  // True once a GPU runtime attached, also after its shutdown.
  static bool UsesGpuRuntime();
  static GpuRuntime& Gpu();
  static void* Allocate(uptr size, uptr alignment,
                        DeviceAllocationInfo* da_info);
  static void Deallocate(void* p);
  static bool GetPointerInfo(uptr ptr, DevicePointerInfo* ptr_info);
  static uptr GetPageSize();
  static void RegisterSystemEventHandlers();
  static bool IsRuntimeShutdown();
  static void ClearRuntimeShutdownState();
  static void NoteDeviceAllocatorFailure(DeviceAllocationInfo* da_info,
                                         DeviceAllocFailure failure);

 private:
  static void NotifyRuntimeShutdown();
};

// GPU-only hsa_amd_vmem_address_reserve_align (without
// HSA_AMD_VMEM_ADDRESS_NO_REGISTER) returns KFD "address only" VA that is not
// host-writable. Sanitizer runtimes that cannot place metadata in the reserved
// range track such reservations here for double-free detection on free.
class VmemGpuReserveTracker {
 public:
  enum FreeResult {
    kNotTracked,
    kFirstFree,
    kSizeMismatch,
    kDoubleFree,
  };

  // Provenance returned for a double-freed reservation so the reporter can
  // print the reserve and first-free stacks (captured as StackDepot ids).
  struct ReservationInfo {
    uptr base;
    uptr size;
    u32 reserve_stack_id;
    u32 reserve_tid;
    u32 first_free_stack_id;
    u32 first_free_tid;
  };

  static VmemGpuReserveTracker& Get();

  void OnReserve(uptr ptr, uptr size, u32 reserve_stack_id, u32 reserve_tid);
  // CheckFree validates without updating state; call MarkFreed only after the
  // real hsa_amd_vmem_address_free succeeds.
  FreeResult CheckFree(uptr ptr, uptr size);
  void MarkFreed(uptr ptr, uptr size, u32 free_stack_id, u32 free_tid);
  // Fills *out for the reservation at ptr. Returns false when untracked.
  bool GetReservationInfo(uptr ptr, ReservationInfo* out);

 private:
  struct VmemGpuReservation {
    uptr ptr;
    uptr size;
    bool freed;
    u32 reserve_stack_id;
    u32 reserve_tid;
    u32 first_free_stack_id;
    u32 first_free_tid;
  };

  void EnsureInited();

  StaticSpinMutex mu_;
  InternalMmapVectorNoCtor<VmemGpuReservation> reservations_;
  atomic_uint8_t inited_;
};

// True when ROCr reserves host-accessible VA (e.g. HIP managed / SVM).
inline bool AmdHsaVmemReserveUsesHostMapping(u64 flags) {
  return (flags & HSA_AMD_VMEM_ADDRESS_NO_REGISTER) != 0;
}

struct AmdHsaAllocationInfo : public DeviceAllocationInfo {
  AmdHsaAllocationInfo() : DeviceAllocationInfo(DAT_AMDHSA) {
    status = HSA_STATUS_SUCCESS;
    alloc_func = nullptr;
  }
  // If allocation fails without an HSA API status, record one so callers never
  // see *ptr == nullptr with status still SUCCESS.
  void EnsureFailureStatus(hsa_status_t err) {
    if (status == HSA_STATUS_SUCCESS)
      status = err;
  }

  hsa_status_t status;
  void* alloc_func;
  hsa_amd_memory_pool_t memory_pool;
  u64 alignment;
  u64 address;
  u64 flags64;
  usize size;
  u32 flags;
  void* ptr;
};

// DeviceAllocationInfo for the GPU runtime backend: the ALLOC or RESERVE op.
struct GpuRuntimeAllocationInfo : public DeviceAllocationInfo {
  GpuRuntimeAllocationInfo() : DeviceAllocationInfo(DAT_GPU_RUNTIME) {}
  void* alloc_ctx = nullptr;
  bool reserve = false;
  int status = 0;  // __GPU_OK
};

// AMDGPU device heap for CombinedAllocator's third template parameter:
// DeviceAllocatorT<Primary, AmdHsaDeviceAllocator>.
template <class PrimaryAllocator>
using AmdHsaDeviceAllocatorT =
    DeviceAllocatorT<PrimaryAllocator, AmdHsaDeviceAllocator>;

#endif  // SANITIZER_AMDHSA
