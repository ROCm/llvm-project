//===-- sanitizer_allocator_device.h ----------------------------*- C++ -*-===//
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
#ifndef SANITIZER_ALLOCATOR_H
#  error This file must be included inside sanitizer_allocator.h
#endif

// DeviceAllocatorT: device-mapped heap bookkeeping. Map/unmap uses the
// primary's MapUnmapCallback. Alloc/free/pointer queries use DeviceBackend
// (NoOpDeviceAllocator, AmdHsaDeviceAllocator, ...).

enum DeviceAllocationType {
  DAT_UNKNOWN = 0,
};

enum DeviceAllocFailure {
  DEV_ALLOC_FAILURE_NOT_INITIALIZED,
  DEV_ALLOC_FAILURE_OUT_OF_RESOURCES,
};

// Device memory allocation usually requires additional information, we can put
// all the additional information into a data structure DeviceAllocationInfo.
// This is only a parent structure since different vendors may require
// different allocation info.
struct DeviceAllocationInfo {
  explicit DeviceAllocationInfo(DeviceAllocationType type = DAT_UNKNOWN)
      : type_(type) {}
  DeviceAllocationType type_;
};

struct DevicePointerInfo {
  u64 type;
  uptr map_beg;
  uptr map_size;
};

struct NoOpDeviceAllocator {
  // When kEnableDeviceBackend is false, DeviceAllocatorT::Init skips device
  // book-keeping (no chunk table setup or InitMemFuncs at allocator init).
  static constexpr bool kEnableDeviceBackend = false;

  static bool Init() { return false; }

  static void* Allocate(uptr size, uptr alignment,
                        DeviceAllocationInfo* da_info) {
    (void)size;
    (void)alignment;
    (void)da_info;
    return nullptr;
  }

  static void Deallocate(void* p) { (void)p; }

  static bool GetPointerInfo(uptr ptr, DevicePointerInfo* ptr_info) {
    (void)ptr;
    (void)ptr_info;
    return false;
  }

  static uptr GetPageSize() { return 4096; }

  static bool IsRuntimeShutdown() { return false; }

  static void NoteDeviceAllocatorFailure(DeviceAllocationInfo* da_info,
                                         DeviceAllocFailure failure) {
    (void)da_info;
    (void)failure;
  }
};

// mutex_ is a leaf lock: never call into DeviceBackend while holding it.
template <class PrimaryAllocator, class DeviceBackend = NoOpDeviceAllocator>
class DeviceAllocatorT {
 public:
  using MapUnmapCallback = typename PrimaryAllocator::MapUnmapCallback;

  // Metadata layout mirrors the primary allocator so device-tier chunks carry
  // the same per-chunk metadata size. Sourced from the primary template arg so
  // callers (and any wrapper) need not thread it in.
  void Init() {
    internal_memset(this, 0, sizeof(*this));
    if (!DeviceBackend::kEnableDeviceBackend)
      return;
    enabled_ = true;
    kMetadataSize_ = PrimaryAllocator::kMetadataSize;
    chunks_.Initialize(0);
    InitMemFuncs();
  }

  void* Allocate(AllocatorStats* stat, uptr size, uptr alignment,
                 DeviceAllocationInfo* da_info) {
    if (!da_info || !InitMemFuncs()) {
      if (da_info)
        DeviceBackend::NoteDeviceAllocatorFailure(
            da_info, DEV_ALLOC_FAILURE_NOT_INITIALIZED);
      return nullptr;
    }

    // Allocate an extra page for Metadata
    if (kMetadataSize_ + (size % page_size_) > page_size_) {
      size += page_size_;
    }
    CHECK(IsPowerOfTwo(alignment));
    uptr map_size = RoundUpMapSize(size);
    if (alignment > page_size_)
      map_size += alignment;
    // Overflow.
    if (map_size < size) {
      Report(
          "WARNING: %s: DeviceAllocator allocation overflow: "
          "0x%zx bytes with 0x%zx alignment requested\n",
          SanitizerToolName, map_size, alignment);
      DeviceBackend::NoteDeviceAllocatorFailure(
          da_info, DEV_ALLOC_FAILURE_OUT_OF_RESOURCES);
      return nullptr;
    }
    void* ptr = DeviceBackend::Allocate(map_size, alignment, da_info);
    if (!ptr) {
      DeviceBackend::NoteDeviceAllocatorFailure(
          da_info, DEV_ALLOC_FAILURE_OUT_OF_RESOURCES);
      return nullptr;
    }
    uptr map_beg = reinterpret_cast<uptr>(ptr);
    CHECK(IsAligned(map_beg, page_size_));
    MapUnmapCallback().OnMap(map_beg, map_size);
    uptr map_end = map_beg + map_size;
    uptr res = map_beg;
    if (res & (alignment - 1))  // Align.
      res += alignment - (res & (alignment - 1));
    CHECK(IsAligned(res, alignment));
    CHECK(IsAligned(res, page_size_));
    CHECK_GE(res + size, map_beg);
    CHECK_LE(res + size, map_end);
    uptr size_log = MostSignificantSetBitIndex(map_size);
    CHECK_LT(size_log, ARRAY_SIZE(stats.by_size_log));
    ChunkRecord record;
    record.chunk = map_beg;
    if (!DeviceBackend::GetPointerInfo(map_beg, &record.info)) {
      record.info.type = DAT_UNKNOWN;
      record.info.map_beg = map_beg;
      record.info.map_size = map_size;
    }
    CHECK_GE(map_beg, record.info.map_beg);
    CHECK_LT(map_beg, record.info.map_beg + record.info.map_size);
    {
      SpinMutexLock l(&mutex_);
      chunks_.push_back(record);
      chunks_sorted_ = false;
      stats.n_allocs++;
      stats.currently_allocated += map_size;
      stats.max_allocated = Max(stats.max_allocated, stats.currently_allocated);
      stats.by_size_log[size_log]++;
      stat->Add(AllocatorStatAllocated, map_size);
      stat->Add(AllocatorStatMapped, map_size);
    }
    return reinterpret_cast<void*>(res);
  }

  void Deallocate(AllocatorStats* stat, void* p) {
    Header h;
    {
      SpinMutexLock l(&mutex_);
      uptr idx;
      uptr p_ = reinterpret_cast<uptr>(p);
      EnsureSortedChunks();  // Avoid doing the sort while iterating.
      uptr n = chunks_.size();
      for (idx = 0; idx < n; idx++) {
        if (chunks_[idx].chunk >= p_)
          break;
      }
      CHECK_LT(idx, n);
      CHECK_EQ(chunks_[idx].chunk, p_);
      h = chunks_[idx].info;
      chunks_[idx] = chunks_[n - 1];
      chunks_.pop_back();
      chunks_sorted_ = false;
      stats.n_frees++;
      stats.currently_allocated -= h.map_size;
      stat->Sub(AllocatorStatAllocated, h.map_size);
      stat->Sub(AllocatorStatMapped, h.map_size);
    }
    MapUnmapCallback().OnUnmap(h.map_beg, h.map_size);
    DeviceBackend::Deallocate(p);
  }

  uptr TotalMemoryUsed() {
    LookupLock l(this);
    uptr res = 0;
    for (uptr i = 0; i < chunks_.size(); i++)
      res += RoundUpMapSize(chunks_[i].info.map_size);
    return res;
  }

  bool PointerIsMine(const void* p) const {
    return GetBlockBegin(p) != nullptr;
  }

  uptr GetActuallyAllocatedSize(void* p) {
    CHECK(IsAligned(reinterpret_cast<uptr>(p), page_size_));
    LookupLock l(this);
    const ChunkRecord* r = FindChunk(reinterpret_cast<uptr>(p));
    return r ? r->info.map_size : 0;
  }

  void* GetMetaData(const void* p) {
    CHECK(IsAligned(reinterpret_cast<uptr>(p), page_size_));
    LookupLock l(this);
    return GetMetaDataLocked(p);
  }

  // Requires the allocator to be locked, possibly by another thread.
  void* GetMetaDataFastLocked(const void* p) {
    mutex_.CheckLocked();
    return GetMetaDataLocked(p);
  }

  void* GetBlockBegin(const void* ptr) const {
    if (!mem_funcs_inited_)
      return nullptr;
    LookupLock l(this);
    const ChunkRecord* r = FindChunk(reinterpret_cast<uptr>(ptr));
    return r ? GetUser(r->chunk) : nullptr;
  }

  void EnsureSortedChunks() {
    if (chunks_sorted_)
      return;
    Sort(chunks_.data(), chunks_.size(), ChunkLess());
    chunks_sorted_ = true;
  }

  // This function does the same as GetBlockBegin, but is much faster.
  // Must be called with the allocator locked.
  void* GetBlockBeginFastLocked(const void* ptr) {
    if (!mem_funcs_inited_)
      return nullptr;
    mutex_.CheckLocked();
    uptr p = reinterpret_cast<uptr>(ptr);
    uptr n = chunks_.size();
    if (!n)
      return nullptr;
    EnsureSortedChunks();
    const ChunkRecord& last = chunks_[n - 1];
    uptr min_mmap_ = chunks_[0].chunk;
    uptr max_mmap_ = last.info.map_beg + last.info.map_size;
    if (p < min_mmap_ || p >= max_mmap_)
      return nullptr;
    uptr beg = 0, end = n - 1;
    // This loop is a log(n) lower_bound. It does not check for the exact match
    // to avoid expensive cache-thrashing loads.
    while (end - beg >= 2) {
      uptr mid = (beg + end) / 2;  // Invariant: mid >= beg + 1
      if (p < chunks_[mid].chunk)
        end = mid - 1;  // We are not interested in chunks[mid].
      else
        beg = mid;  // chunks[mid] may still be what we want.
    }

    if (beg < end) {
      CHECK_EQ(beg + 1, end);
      // There are 2 chunks left, choose one.
      if (p >= chunks_[end].chunk)
        beg = end;
    }

    const ChunkRecord& r = chunks_[beg];
    if (p != r.chunk &&
        (p < r.info.map_beg || r.info.map_beg + r.info.map_size <= p))
      return nullptr;
    return GetUser(r.chunk);
  }

  void PrintStats() {
    Printf(
        "Stats: DeviceAllocator: allocated %zd times, "
        "remains %zd (%zd K) max %zd M; by size logs: ",
        stats.n_allocs, stats.n_allocs - stats.n_frees,
        stats.currently_allocated >> 10, stats.max_allocated >> 20);
    for (uptr i = 0; i < ARRAY_SIZE(stats.by_size_log); i++) {
      uptr c = stats.by_size_log[i];
      if (!c)
        continue;
      Printf("%zd:%zd; ", i, c);
    }
    Printf("\n");
  }

  // ForceLock() and ForceUnlock() are needed to implement Darwin malloc zone
  // introspection API.
  void ForceLock() SANITIZER_ACQUIRE(mutex_) {
    mutex_.Lock();
    atomic_store_relaxed(&force_lock_owner_, GetTid());
  }

  void ForceUnlock() SANITIZER_RELEASE(mutex_) {
    atomic_store_relaxed(&force_lock_owner_, 0);
    mutex_.Unlock();
  }

  // Iterate over all existing chunks.
  // The allocator must be locked when calling this function.
  void ForEachChunk(ForEachChunkCallback callback, void* arg) {
    EnsureSortedChunks();  // Avoid doing the sort while iterating.
    for (uptr i = 0; i < chunks_.size(); i++) {
      const uptr t = chunks_[i].chunk;
      callback(t, arg);
      // Consistency check: verify that the array did not change.
      CHECK_EQ(chunks_[i].chunk, t);
    }
  }

 private:
  typedef DevicePointerInfo Header;

  struct ChunkRecord {
    uptr chunk;
    Header info;
  };

  struct ChunkLess {
    bool operator()(const ChunkRecord& a, const ChunkRecord& b) const {
      return a.chunk < b.chunk;
    }
  };

  // Skips locking on the thread that holds ForceLock().
  class LookupLock {
   public:
    explicit LookupLock(const DeviceAllocatorT* a)
        SANITIZER_NO_THREAD_SAFETY_ANALYSIS
        : mu_(atomic_load_relaxed(&a->force_lock_owner_) == GetTid()
                  ? nullptr
                  : &a->mutex_) {
      if (mu_)
        mu_->Lock();
    }
    ~LookupLock() SANITIZER_NO_THREAD_SAFETY_ANALYSIS {
      if (mu_)
        mu_->Unlock();
    }

   private:
    StaticSpinMutex* mu_;
  };

  bool InitMemFuncs() {
    if (!enabled_ || mem_funcs_inited_ || mem_funcs_init_count_ >= 2) {
      return mem_funcs_inited_;
    }
    mem_funcs_inited_ = DeviceBackend::Init();
    mem_funcs_init_count_++;
    if (mem_funcs_inited_)
      page_size_ = DeviceBackend::GetPageSize();
    return mem_funcs_inited_;
  }

  // Requires mutex_.
  const ChunkRecord* FindChunk(uptr p) const {
    const ChunkRecord* nearest = nullptr;
    for (uptr i = 0; i < chunks_.size(); i++) {
      const ChunkRecord& r = chunks_[i];
      if (p < r.chunk)
        continue;  // p is at left to this chunk, skip it.
      if (!nearest || r.chunk > nearest->chunk)
        nearest = &r;
    }
    if (!nearest)
      return nullptr;
    if (p != nearest->chunk &&
        nearest->info.map_beg + nearest->info.map_size <= p)
      return nullptr;
    return nearest;
  }

  void* GetMetaDataLocked(const void* p) const {
    const ChunkRecord* r = FindChunk(reinterpret_cast<uptr>(p));
    return r ? reinterpret_cast<void*>(r->info.map_beg + r->info.map_size -
                                       kMetadataSize_)
             : nullptr;
  }

  void* GetUser(const uptr ptr) const { return reinterpret_cast<void*>(ptr); }

  uptr RoundUpMapSize(uptr size) {
    return RoundUpTo(size, page_size_) + page_size_;
  }

  bool enabled_;
  bool mem_funcs_inited_;
  // Maximum of mem_funcs_init_count_ is 2:
  //   1. The initial init called from Init(...), it could fail if
  //      libhsa-runtime64.so is dynamically loaded with dlopen()
  //   2. A potential deferred init called by Allocate(...)
  u32 mem_funcs_init_count_;
  uptr kMetadataSize_;
  uptr page_size_;
  InternalMmapVectorNoCtor<ChunkRecord> chunks_;
  bool chunks_sorted_;
  struct Stats {
    uptr n_allocs, n_frees, currently_allocated, max_allocated, by_size_log[64];
  } stats;
  mutable StaticSpinMutex mutex_;
  atomic_uint64_t force_lock_owner_;
};

// Inert device tier: DeviceAllocatorT<PrimaryAllocator, NoOpDeviceAllocator>
// (same MapUnmapCallback as primary; no device allocations). Usable as the
// device backend for DeviceCombinedAllocator when no real device heap is
// wired up.
template <class PrimaryAllocator>
using DefaultDeviceAllocator =
    DeviceAllocatorT<PrimaryAllocator, NoOpDeviceAllocator>;
