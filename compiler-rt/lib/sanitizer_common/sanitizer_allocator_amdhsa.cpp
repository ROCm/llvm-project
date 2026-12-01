//===-- sanitizer_allocator_amdhsa.cpp --------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Part of the Sanitizer Allocator.
//
//===----------------------------------------------------------------------===//
#include "sanitizer_platform.h"

#if SANITIZER_AMDHSA
#  include <dlfcn.h>  // For dlopen, dlsym
#  include <link.h>   // For dl_iterate_phdr

#  include "sanitizer_allocator.h"
#  include "sanitizer_atomic.h"
#  include "sanitizer_gpu_runtime.h"
#  include "sanitizer_libc.h"

namespace __sanitizer {

struct HsaFunctions {
  // -------------- Memory Allocate/Deallocate Functions ----------------
  hsa_status_t (*memory_pool_allocate)(hsa_amd_memory_pool_t memory_pool,
                                       size_t size, uint32_t flags, void** ptr);
  hsa_status_t (*memory_pool_free)(void* ptr);
  hsa_status_t (*pointer_info)(void* ptr, hsa_amd_pointer_info_t* info,
                               void* (*alloc)(size_t),
                               uint32_t* num_agents_accessible,
                               hsa_agent_t** accessible);
  hsa_status_t (*vmem_address_reserve_align)(void** ptr, size_t size,
                                             uint64_t address,
                                             uint64_t alignment,
                                             uint64_t flags);
  hsa_status_t (*vmem_address_free)(void* ptr, size_t size);

  // ----------------- System Event Register Function -------------------
  hsa_status_t (*register_system_event_handler)(
      hsa_amd_system_event_callback_t callback, void* data);
};

static HsaFunctions hsa_amd;

// ROCr handle
static void* hsa_runtime_handle = nullptr;
// Mutex to protect the ROCr handle
static StaticSpinMutex hsa_runtime_handle_mu;
// Mutex to protect hsa_amd symbol loading
static StaticSpinMutex hsa_runtime_init_mu;

// Default ROCr library soname
static const char kDefaultHsaRuntimePath[] = "libhsa-runtime64.so.1";
static const char kHsaRuntimeName[] = "libhsa-runtime64";

// HSA_EXT_POINTER_TYPE_SVM: a reservation registered with
// hsa_amd_svm_attributes_set (e.g. HIP managed memory). Older ROCr reports
// these as RESERVED_ADDR and older hsa_ext_amd.h does not define the value.
static constexpr int kHsaExtPointerTypeSvm = 7;

// Always align to page boundary to match current ROCr behavior
static const size_t kPageSize_ = 4096;

static atomic_uint8_t amdhsa_runtime_shutdown{0};
static atomic_uint8_t amdhsa_event_registered{0};
static atomic_uint8_t hsa_amd_symbols_loaded{0};

// The GPU runtime attached through <sanitizer/gpu_runtime.h>, if any.
static GpuRuntime gpu_runtime;

static bool HsaSymbolsLoaded() {
  return atomic_load(&hsa_amd_symbols_loaded, memory_order_acquire) != 0;
}

GpuRuntime& AmdHsaDeviceAllocator::Gpu() { return gpu_runtime; }

bool AmdHsaDeviceAllocator::UsesGpuRuntime() {
  return gpu_runtime.EverAttached();
}

int AmdHsaDeviceAllocator::AttachGpuRuntime(::__gpu_attach* A,
                                            int (*Tool)(void*, u32, void*),
                                            void* ToolCtx) {
  SpinMutexLock l(&hsa_runtime_init_mu);
  if (HsaSymbolsLoaded()) {
    VReport(1, "AmdHsa: ROCr is in use, GPU runtime attach declined\n");
    return __GPU_ERROR;
  }
  // DeviceAllocatorT keeps the page size of the first backend it saw.
  if (A && gpu_runtime.EverAttached() &&
      A->page_size != gpu_runtime.PageSize()) {
    VReport(1, "AmdHsa: GPU runtime page size changed, attach declined\n");
    return __GPU_ERROR;
  }
  const int status = gpu_runtime.Attach(A, Tool, ToolCtx);
  if (status != __GPU_OK) {
    VReport(1, "AmdHsa: GPU runtime attach declined\n");
    return status;
  }
  atomic_store(&amdhsa_runtime_shutdown, 0, memory_order_release);
  VReport(1, "AmdHsa: GPU runtime attached, page size %zu\n", A->page_size);
  return __GPU_OK;
}

void AmdHsaDeviceAllocator::DetachGpuRuntime() {
  NotifyRuntimeShutdown();
  gpu_runtime.Detach();
}

// Check AMDGPU runtime shutdown state
bool AmdHsaDeviceAllocator::IsRuntimeShutdown() {
  return static_cast<bool>(
      atomic_load(&amdhsa_runtime_shutdown, memory_order_acquire));
}

// Notify AMDGPU runtime shutdown to allocator
void AmdHsaDeviceAllocator::NotifyRuntimeShutdown() {
  uint8_t shutdown = 0;
  if (atomic_compare_exchange_strong(&amdhsa_runtime_shutdown, &shutdown, 1,
                                     memory_order_acq_rel)) {
    VReport(2, "AmdHsa Allocator: AMDGPU runtime shutdown detected\n");
  }
}

// Clear shutdown state when hsa_init() succeeds again (re-init after shutdown).
// Resets amdhsa_runtime_shutdown so allocator operations are enabled, and
// amdhsa_event_registered so RegisterSystemEventHandlers() will register the
// shutdown callback for the new runtime instance.
void AmdHsaDeviceAllocator::ClearRuntimeShutdownState() {
  atomic_store(&amdhsa_runtime_shutdown, 0, memory_order_release);
  atomic_store(&amdhsa_event_registered, 0, memory_order_release);
}

void AmdHsaDeviceAllocator::NoteDeviceAllocatorFailure(
    DeviceAllocationInfo* da_info, DeviceAllocFailure failure) {
  if (da_info && da_info->type_ == DAT_GPU_RUNTIME) {
    GpuRuntimeAllocationInfo* info =
        static_cast<GpuRuntimeAllocationInfo*>(da_info);
    if (info->status == __GPU_OK)
      info->status = __GPU_ERROR;
    return;
  }
  if (!da_info || da_info->type_ != DAT_AMDHSA)
    return;
  AmdHsaAllocationInfo* aa_info =
      reinterpret_cast<AmdHsaAllocationInfo*>(da_info);
  switch (failure) {
    case DEV_ALLOC_FAILURE_NOT_INITIALIZED:
      aa_info->EnsureFailureStatus(HSA_STATUS_ERROR_NOT_INITIALIZED);
      break;
    case DEV_ALLOC_FAILURE_OUT_OF_RESOURCES:
      aa_info->EnsureFailureStatus(HSA_STATUS_ERROR_OUT_OF_RESOURCES);
      break;
  }
}

static int FindLoadedHsaRuntime(struct dl_phdr_info* info, size_t, void* arg) {
  if (!info->dlpi_name || !internal_strstr(info->dlpi_name, kHsaRuntimeName))
    return 0;
  internal_strncpy(static_cast<char*>(arg), info->dlpi_name,
                   kMaxPathLength - 1);
  return 1;
}

// The handle is looked up from the loaded objects rather than by name: ROCr
// may live in an RTLD_LOCAL group (e.g. a HIP library dlopen'ed by Python)
// found via another object's RUNPATH, which neither RTLD_NEXT nor a name-based
// dlopen from this runtime can see. dlsym() on this handle returns ROCr's own
// definitions, never the sanitizer interceptors.
void* GetHsaRuntimeHandle(bool allow_dlopen) {
  SpinMutexLock l(&hsa_runtime_handle_mu);
  if (hsa_runtime_handle)
    return hsa_runtime_handle;

  const char* path = GetEnv("SANITIZER_HSA_RUNTIME_PATH");
  if (path && path[0])
    hsa_runtime_handle = dlopen(path, RTLD_LAZY | RTLD_NOLOAD);

  if (!hsa_runtime_handle) {
    // Static to keep this function's stack frame small. It is only used while
    // hsa_runtime_handle_mu is held.
    static char loaded_path[kMaxPathLength];
    internal_memset(loaded_path, 0, sizeof(loaded_path));
    if (dl_iterate_phdr(FindLoadedHsaRuntime, loaded_path)) {
      hsa_runtime_handle = dlopen(loaded_path, RTLD_LAZY | RTLD_NOLOAD);
      VReport(2, "AmdHsa: loaded ROCr %s, handle %p\n", loaded_path,
              hsa_runtime_handle);
    }
  }

  if (!hsa_runtime_handle && allow_dlopen) {
    if (!path || !path[0])
      path = kDefaultHsaRuntimePath;
    hsa_runtime_handle = dlopen(path, RTLD_NOW);
    if (!hsa_runtime_handle) {
      const char* err = dlerror();
      VReport(2, "AmdHsa: dlopen(%s) failed: %s\n", path,
              err ? err : "unknown error");
    }
  }
  return hsa_runtime_handle;
}

// Init(false): no-op during __asan_init (no dlopen, no dlsym).
// Init(true): from asan_hsa_init() after REAL(hsa_init); ROCr may be up while
// this still fails (hsa_init can succeed with an unloaded device backend).
// Bind hsa_amd_* via dlsym(handle) — not REAL() here and not
// RTLD_NEXT/DEFAULT (those resolve ASan interceptors and recurse).
bool AmdHsaDeviceAllocator::Init(bool allow_dlopen) {
  // With the GPU runtime backend there is nothing to load, and ROCr stays
  // unbound for the rest of the process.
  if (UsesGpuRuntime())
    return gpu_runtime.Attached();
  SpinMutexLock l(&hsa_runtime_init_mu);
  if (HsaSymbolsLoaded())
    return true;
  if (UsesGpuRuntime())
    return false;

  // Never dlopen during __asan_init.
  if (!allow_dlopen)
    return false;

  if (!GetHsaRuntimeHandle())
    return false;

  struct HsaSymbolEntry {
    const char* name;
    void** slot;
  };
  // HSA Symbol Entries Table
  const HsaSymbolEntry kSymbols[] = {
      {"hsa_amd_memory_pool_allocate", (void**)&hsa_amd.memory_pool_allocate},
      {"hsa_amd_memory_pool_free", (void**)&hsa_amd.memory_pool_free},
      {"hsa_amd_pointer_info", (void**)&hsa_amd.pointer_info},
      {"hsa_amd_vmem_address_reserve_align",
       (void**)&hsa_amd.vmem_address_reserve_align},
      {"hsa_amd_vmem_address_free", (void**)&hsa_amd.vmem_address_free},
      {"hsa_amd_register_system_event_handler",
       (void**)&hsa_amd.register_system_event_handler},
  };

  bool success = true;
  for (uptr i = 0; i < ARRAY_SIZE(kSymbols); ++i) {
    void* sym = dlsym(hsa_runtime_handle, kSymbols[i].name);
    if (!sym) {
      VReport(2, "AmdHsa Init: Failed to load %s from ROCr handle\n",
              kSymbols[i].name);
      success = false;
    }
    *kSymbols[i].slot = sym;
  }
  if (!success) {
    internal_memset(&hsa_amd, 0, sizeof(hsa_amd));
    VReport(1, "AmdHsa Init: Failed to load AMDGPU runtime functions\n");
    return false;
  }
  atomic_store(&hsa_amd_symbols_loaded, 1, memory_order_release);
  return true;
}

// ALLOC or RESERVE op of the attached GPU runtime.
static void* AllocateFromGpuRuntime(uptr size, uptr alignment,
                                    GpuRuntimeAllocationInfo* info) {
  if (UNLIKELY(AmdHsaDeviceAllocator::IsRuntimeShutdown()) ||
      !gpu_runtime.Attached()) {
    info->status = __GPU_ERROR;
    return nullptr;
  }
  __gpu_alloc_args args = GpuArgs<__gpu_alloc_args>();
  args.bytes = size;
  args.align = alignment;
  args.alloc_ctx = info->alloc_ctx;
  info->status = gpu_runtime.Call(
      info->reserve ? __GPU_OP_RESERVE : __GPU_OP_ALLOC, &args);
  if (info->status != __GPU_OK || !args.p) {
    if (info->status == __GPU_OK)
      info->status = __GPU_ERROR;
    return nullptr;
  }
  if (!IsAligned(reinterpret_cast<uptr>(args.p),
                 Max<uptr>(alignment, gpu_runtime.PageSize()))) {
    Report("ERROR: %s: GPU runtime returned misaligned block %p\n",
           SanitizerToolName, args.p);
    Die();
  }
  return args.p;
}

void* AmdHsaDeviceAllocator::Allocate(uptr size, uptr alignment,
                                      DeviceAllocationInfo* da_info) {
  if (da_info->type_ == DAT_GPU_RUNTIME)
    return AllocateFromGpuRuntime(
        size, alignment, static_cast<GpuRuntimeAllocationInfo*>(da_info));
  AmdHsaAllocationInfo* aa_info =
      reinterpret_cast<AmdHsaAllocationInfo*>(da_info);

  // Do not allocate if AMDGPU runtime is shutdown
  if (UNLIKELY(IsRuntimeShutdown())) {
    VReport(1,
            "AmdHsa Allocate: Runtime shutdown, skipping allocation for size "
            "%zu alignment %zu\n",
            size, alignment);
    aa_info->EnsureFailureStatus(HSA_STATUS_ERROR_INVALID_RUNTIME_STATE);
    return nullptr;
  }

  if (!HsaSymbolsLoaded()) {
    aa_info->EnsureFailureStatus(HSA_STATUS_ERROR_NOT_INITIALIZED);
    return nullptr;
  }

  if (!aa_info->memory_pool.handle) {
    aa_info->status = hsa_amd.vmem_address_reserve_align(
        &aa_info->ptr, size, aa_info->address, aa_info->alignment,
        aa_info->flags64);
  } else {
    aa_info->status = hsa_amd.memory_pool_allocate(
        aa_info->memory_pool, size, aa_info->flags, &aa_info->ptr);
  }
  if (aa_info->status != HSA_STATUS_SUCCESS)
    return nullptr;

  return aa_info->ptr;
}

void AmdHsaDeviceAllocator::Deallocate(void* p) {
  // Deallocate does nothing after AMDGPU runtime shutdown
  if (UNLIKELY(IsRuntimeShutdown())) {
    VReport(
        1,
        "AmdHsa Deallocate: Runtime shutdown, skipping deallocation for %p\n",
        reinterpret_cast<void*>(p));
    return;
  }

  if (UsesGpuRuntime()) {
    // The runtime only queues the block: this runs inside free().
    __gpu_ptr_args args = GpuArgs<__gpu_ptr_args>();
    args.p = p;
    UNUSED int status = gpu_runtime.Call(__GPU_OP_FREE, &args);
    return;
  }

  DevicePointerInfo DevPtrInfo;
  if (AmdHsaDeviceAllocator::GetPointerInfo(reinterpret_cast<uptr>(p),
                                            &DevPtrInfo)) {
    if (DevPtrInfo.type == HSA_EXT_POINTER_TYPE_HSA) {
      UNUSED hsa_status_t status = hsa_amd.memory_pool_free(p);
    } else if (DevPtrInfo.type == HSA_EXT_POINTER_TYPE_RESERVED_ADDR ||
               DevPtrInfo.type == kHsaExtPointerTypeSvm) {
      UNUSED hsa_status_t status =
          hsa_amd.vmem_address_free(p, DevPtrInfo.map_size);
    }
  }
}

static uptr AmdHsaPointerInfoMapBase(uptr ptr,
                                     const hsa_amd_pointer_info_t& info) {
  switch (static_cast<int>(info.type)) {
    case HSA_EXT_POINTER_TYPE_RESERVED_ADDR:
    case kHsaExtPointerTypeSvm: {
      uptr map_beg = reinterpret_cast<uptr>(info.hostBaseAddress);
      // ROCr sets hostBaseAddress to the OS/KFD reservation base (os_addr).
      // With HSA_AMD_VMEM_ADDRESS_NO_REGISTER the user VA from reserve_align
      // is AlignUp(os_addr, alignment) and is the handle for vmem_address_free;
      // it can differ from hostBaseAddress when alignment > page size.
      if (map_beg && ptr >= map_beg && ptr < map_beg + info.sizeInBytes)
        return map_beg;
      return ptr;
    }
    case HSA_EXT_POINTER_TYPE_HSA:
    case HSA_EXT_POINTER_TYPE_HSA_VMEM:
    case HSA_EXT_POINTER_TYPE_IPC:
      // Match ROCr PtrInfo block_info: prefer host mapping when present.
      if (info.hostBaseAddress)
        return reinterpret_cast<uptr>(info.hostBaseAddress);
      return reinterpret_cast<uptr>(info.agentBaseAddress);
    case HSA_EXT_POINTER_TYPE_LOCKED:
      return reinterpret_cast<uptr>(info.hostBaseAddress);
    default:
      return 0;
  }
}

bool AmdHsaDeviceAllocator::GetPointerInfo(uptr ptr,
                                           DevicePointerInfo* ptr_info) {
  if (!ptr_info)
    return false;

  // GetPointerInfo returns false after AMDGPU runtime shutdown
  if (UNLIKELY(IsRuntimeShutdown())) {
    VReport(1,
            "AmdHsa GetPointerInfo: Runtime shutdown, skipping query for %p\n",
            reinterpret_cast<void*>(ptr));
    return false;
  }

  if (UsesGpuRuntime()) {
    // Under the device allocator's lock, and during leak checks with the
    // other threads stopped.
    __gpu_ptr_args args = GpuArgs<__gpu_ptr_args>();
    args.p = reinterpret_cast<void*>(ptr);
    if (gpu_runtime.Call(__GPU_OP_PTR_INFO, &args) != __GPU_OK || !args.base ||
        !args.bytes)
      return false;
    ptr_info->map_beg = reinterpret_cast<uptr>(args.base);
    ptr_info->map_size = args.bytes;
    ptr_info->type = 0;
    return true;
  }

  hsa_amd_pointer_info_t info;
  info.size = sizeof(hsa_amd_pointer_info_t);
  hsa_status_t status =
      hsa_amd.pointer_info(reinterpret_cast<void*>(ptr), &info, 0, 0, 0);

  if (status != HSA_STATUS_SUCCESS)
    return false;

  if (info.type == HSA_EXT_POINTER_TYPE_UNKNOWN || !info.sizeInBytes)
    return false;

  const uptr map_beg = AmdHsaPointerInfoMapBase(ptr, info);
  if (!map_beg)
    return false;

  ptr_info->map_beg = map_beg;
  ptr_info->map_size = info.sizeInBytes;
  ptr_info->type = reinterpret_cast<hsa_amd_pointer_type_t>(info.type);

  return true;
}
// Register shutdown system event handler only once
// TODO: Register multiple event handlers if needed in future
void AmdHsaDeviceAllocator::RegisterSystemEventHandlers() {
  uint8_t registered = 0;
  // Check if shutdown event handler is already registered
  if (atomic_compare_exchange_strong(&amdhsa_event_registered, &registered, 1,
                                     memory_order_acq_rel)) {
    // Callback to detect and notify AMDGPU runtime shutdown
    hsa_amd_system_event_callback_t callback = [](const hsa_amd_event_t* event,
                                                  void* data) {
      if (!event)
        return HSA_STATUS_ERROR_INVALID_ARGUMENT;
      if (event->event_type == HSA_AMD_SYSTEM_SHUTDOWN_EVENT)
        AmdHsaDeviceAllocator::NotifyRuntimeShutdown();
      return HSA_STATUS_SUCCESS;
    };
    // Register the event callback
    hsa_status_t status =
        hsa_amd.register_system_event_handler(callback, nullptr);
    // Check as registered if successful
    if (status == HSA_STATUS_SUCCESS)
      VReport(
          1,
          "AmdHsa RegisterSystemEventHandlers: Registered shutdown event \n");
    else {
      VReport(1,
              "AmdHsa RegisterSystemEventHandlers: Failed to register shutdown "
              "event \n");
      atomic_store(&amdhsa_event_registered, 0, memory_order_release);
    }
  }
}

uptr AmdHsaDeviceAllocator::GetPageSize() {
  return UsesGpuRuntime() ? gpu_runtime.PageSize() : kPageSize_;
}

// File-scope singleton: function-local static would emit __cxa_guard_* calls
// that are unavailable when this TU is linked into standalone runtimes.
static VmemGpuReserveTracker vmem_gpu_reserve_tracker;

VmemGpuReserveTracker& VmemGpuReserveTracker::Get() {
  return vmem_gpu_reserve_tracker;
}

void VmemGpuReserveTracker::EnsureInited() {
  if (atomic_load(&inited_, memory_order_acquire))
    return;
  SpinMutexLock l(&mu_);
  if (atomic_load(&inited_, memory_order_relaxed))
    return;
  reservations_.Initialize(0);
  atomic_store(&inited_, 1, memory_order_release);
}

void VmemGpuReserveTracker::OnReserve(uptr ptr, uptr size, u32 reserve_stack_id,
                                      u32 reserve_tid) {
  EnsureInited();
  SpinMutexLock l(&mu_);
  VmemGpuReservation entry;
  entry.ptr = ptr;
  entry.size = size;
  entry.freed = false;
  entry.reserve_stack_id = reserve_stack_id;
  entry.reserve_tid = reserve_tid;
  entry.first_free_stack_id = 0;
  entry.first_free_tid = 0;
  reservations_.push_back(entry);
}

VmemGpuReserveTracker::FreeResult VmemGpuReserveTracker::CheckFree(uptr ptr,
                                                                   uptr size) {
  EnsureInited();
  SpinMutexLock l(&mu_);
  for (uptr i = 0; i < reservations_.size(); ++i) {
    const VmemGpuReservation& r = reservations_[i];
    if (r.ptr != ptr)
      continue;
    if (r.size != size)
      return kSizeMismatch;
    if (r.freed)
      return kDoubleFree;
    return kFirstFree;
  }
  return kNotTracked;
}

void VmemGpuReserveTracker::MarkFreed(uptr ptr, uptr size, u32 free_stack_id,
                                      u32 free_tid) {
  EnsureInited();
  SpinMutexLock l(&mu_);
  for (uptr i = 0; i < reservations_.size(); ++i) {
    VmemGpuReservation& r = reservations_[i];
    if (r.ptr == ptr && r.size == size) {
      r.freed = true;
      r.first_free_stack_id = free_stack_id;
      r.first_free_tid = free_tid;
      return;
    }
  }
}

bool VmemGpuReserveTracker::GetReservationInfo(uptr ptr, ReservationInfo* out) {
  if (!out)
    return false;
  EnsureInited();
  SpinMutexLock l(&mu_);
  for (uptr i = 0; i < reservations_.size(); ++i) {
    const VmemGpuReservation& r = reservations_[i];
    if (r.ptr != ptr)
      continue;
    out->base = r.ptr;
    out->size = r.size;
    out->reserve_stack_id = r.reserve_stack_id;
    out->reserve_tid = r.reserve_tid;
    out->first_free_stack_id = r.first_free_stack_id;
    out->first_free_tid = r.first_free_tid;
    return true;
  }
  return false;
}

}  // namespace __sanitizer
#endif  // SANITIZER_AMDHSA
