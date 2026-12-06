//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Reports device heap allocations that are still live when a device is torn
/// down or the program exits. The offload plugin registers the regions it
/// hands to the device allocator, and the GPU runtime in asan_gpu.cpp tags
/// every allocation in them with a header.
///
//===----------------------------------------------------------------------===//

#include "asan_mapping.h"
#include "asan_offload.h"
#include "asan_report.h"
#include "sanitizer_common/sanitizer_common.h"
#include "sanitizer_common/sanitizer_flags.h"
#include "sanitizer_common/sanitizer_libc.h"
#include "sanitizer_common/sanitizer_mutex.h"
#include "sanitizer_common/sanitizer_offload.h"

using namespace __sanitizer;

namespace __asan {
namespace {

// Must match the device allocator in asan_gpu.cpp.
constexpr u64 kAllocMagic = 0xfedcba1ee1abcdefull;
constexpr uptr kAllocHeaderBytes = 32;
constexpr uptr kAllocRedzoneBytes = 32;
constexpr u8 kHeapLeftRedzoneMagic = 0xfa;
constexpr u8 kHeapFreeMagic = 0xfd;

struct AllocHeader {
  u64 magic;
  u64 base;
  u64 pc;
  u32 total;
  u32 size;
};
static_assert(sizeof(AllocHeader) == kAllocHeaderBytes,
              "header must match the device allocator");

struct DeviceHeap {
  int Device;
  uptr Beg;
  uptr Size;
};

StaticSpinMutex HeapsMutex;
InternalMmapVectorNoCtor<DeviceHeap> Heaps;

u8 ShadowByte(uptr Addr) {
  return AddrIsInMem(Addr) ? *reinterpret_cast<u8*>(MEM_TO_SHADOW(Addr)) : 0;
}

// A header is only trusted if it describes itself and its redzone is still
// poisoned, user data can contain the magic.
bool IsChunk(const AllocHeader& H, uptr Addr, uptr End) {
  if (H.magic != kAllocMagic || H.base != Addr)
    return false;
  uptr UserSize = RoundUpTo(H.size ? H.size : 1, ASAN_SHADOW_GRANULARITY);
  if (H.total != kAllocHeaderBytes + UserSize + kAllocRedzoneBytes ||
      H.total > End - Addr)
    return false;
  return ShadowByte(Addr) == kHeapLeftRedzoneMagic;
}

// Freed chunks keep their header while they sit in the device quarantine.
bool IsFreed(uptr Addr) {
  return ShadowByte(Addr + kAllocHeaderBytes) == kHeapFreeMagic;
}

// Device memory may not be host-accessible, so the heap is copied out in
// windows. Each window copies one header past its end so that a header
// straddling the boundary can still be read.
void ScanHeap(const DeviceHeap& Heap) {
  constexpr uptr kWindow = 1 << 20;
  InternalMmapVector<u8> Buf(Min(Heap.Size, kWindow + kAllocHeaderBytes));
  const uptr End = Heap.Beg + Heap.Size;
  uptr Off = 0;
  for (uptr W = 0; W < Heap.Size; W += kWindow) {
    if (Off >= W + kWindow)
      continue;
    uptr N = Min(Heap.Size - W, kWindow + kAllocHeaderBytes);
    if (!Offload::Get().Copy(Buf.data(), reinterpret_cast<void*>(Heap.Beg + W),
                             N)) {
      VReport(1, "%s: cannot read device heap at %p\n", SanitizerToolName,
              reinterpret_cast<void*>(Heap.Beg + W));
      return;
    }
    for (; Off < W + kWindow && Off + kAllocHeaderBytes <= Heap.Size;
         Off += sizeof(u64)) {
      const u8* P = &Buf[Off - W];
      u64 Magic;
      internal_memcpy(&Magic, P, sizeof(Magic));
      if (Magic != kAllocMagic)
        continue;
      AllocHeader H;
      internal_memcpy(&H, P, sizeof(H));
      uptr Addr = Heap.Beg + Off;
      if (!IsChunk(H, Addr, End))
        continue;
      if (!IsFreed(Addr))
        ReportNonselfLeak(H.pc, H.size, Heap.Device, "amdgpu",
                          /*vma_adjust=*/0, /*fd=*/-1,
                          /*file_extent_size=*/0, /*file_extent_start=*/0);
      Off += H.total - sizeof(u64);
    }
  }
}

}  // namespace

void ReportDeviceLeaks(int Device) {
  if (!common_flags()->detect_leaks || !Offload::Get().Ready())
    return;
  // Scanned heaps are forgotten so that they are only reported once.
  InternalMmapVector<DeviceHeap> Scan;
  {
    SpinMutexLock L(&HeapsMutex);
    for (uptr I = 0; I < Heaps.size();) {
      if (Device >= 0 && Heaps[I].Device != Device) {
        ++I;
        continue;
      }
      Scan.push_back(Heaps[I]);
      Heaps[I] = Heaps.back();
      Heaps.pop_back();
    }
  }
  if (Scan.empty())
    return;
  for (const DeviceHeap& Heap : Scan) ScanHeap(Heap);
  ReportNonselfLeak(/*alloc_pc=*/0, /*alloc_size=*/0, /*device_id=*/-1,
                    "amdgpu", /*vma_adjust=*/0, /*fd=*/-1,
                    /*file_extent_size=*/0, /*file_extent_start=*/0);
}

}  // namespace __asan

using namespace __asan;

extern "C" SANITIZER_INTERFACE_ATTRIBUTE void
__asan_offload_register_device_heap(int Device, void* Beg, uptr Size) {
  if (!Beg || !Size)
    return;
  SpinMutexLock L(&HeapsMutex);
  Heaps.push_back({Device, reinterpret_cast<uptr>(Beg), Size});
}

extern "C" SANITIZER_INTERFACE_ATTRIBUTE void
__asan_offload_unregister_device_heap(void* Beg) {
  SpinMutexLock L(&HeapsMutex);
  for (uptr I = 0; I < Heaps.size(); ++I) {
    if (Heaps[I].Beg != reinterpret_cast<uptr>(Beg))
      continue;
    Heaps[I] = Heaps.back();
    Heaps.pop_back();
    return;
  }
}

// Called once all kernels on Device have finished and before its heap is
// released.
extern "C" SANITIZER_INTERFACE_ATTRIBUTE void
__asan_offload_report_device_leaks(int Device) {
  ReportDeviceLeaks(Device);
}
