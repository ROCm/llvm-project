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

  static void Deallocate(void* p, const DevicePointerInfo& info) {
    (void)p;
    (void)info;
  }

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
// Deallocate() defers the backend free to ReleaseDeferredFrees().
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
    deferred_frees_.Initialize(0);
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
      InsertChunk(record);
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
    ChunkRecord record;
    {
      SpinMutexLock l(&mutex_);
      uptr p_ = reinterpret_cast<uptr>(p);
      uptr idx = LowerBound(p_);
      CHECK_LT(idx, chunks_.size());
      CHECK_EQ(chunks_[idx].chunk, p_);
      record = chunks_[idx];
      EraseChunk(idx);
      stats.n_frees++;
      stats.currently_allocated -= record.info.map_size;
      stat->Sub(AllocatorStatAllocated, record.info.map_size);
      stat->Sub(AllocatorStatMapped, record.info.map_size);
    }
    MapUnmapCallback().OnUnmap(record.info.map_beg, record.info.map_size);
    SpinMutexLock l(&deferred_mutex_);
    deferred_frees_.push_back(record);
    atomic_store_relaxed(&num_deferred_frees_, deferred_frees_.size());
  }

  // Call without holding any device runtime or allocator locks.
  void ReleaseDeferredFrees() {
    ChunkRecord record;
    while (PopDeferredFree(&record))
      DeviceBackend::Deallocate(reinterpret_cast<void*>(record.chunk),
                                record.info);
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
    uptr p = reinterpret_cast<uptr>(ptr);
    // Host pointers are rejected here, so host frees never wait for mutex_.
    if (!InDeviceRange(p))
      return nullptr;
    LookupLock l(this);
    const ChunkRecord* r = FindChunk(p);
    return r ? GetUser(r->chunk) : nullptr;
  }

  // This function does the same as GetBlockBegin, but must be called with the
  // allocator locked.
  void* GetBlockBeginFastLocked(const void* ptr) {
    if (!mem_funcs_inited_)
      return nullptr;
    mutex_.CheckLocked();
    const ChunkRecord* r = FindChunk(reinterpret_cast<uptr>(ptr));
    return r ? GetUser(r->chunk) : nullptr;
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

  // Grow-only range covering all device mappings.
  bool InDeviceRange(uptr p) const {
    return p >= atomic_load_relaxed(&heap_beg_) &&
           p < atomic_load_relaxed(&heap_end_);
  }

  // chunks_ is sorted by address. Requires mutex_.
  uptr LowerBound(uptr chunk) const {
    uptr first = 0, last = chunks_.size();
    while (first < last) {
      uptr mid = (first + last) / 2;
      if (chunks_[mid].chunk < chunk)
        first = mid + 1;
      else
        last = mid;
    }
    return first;
  }

  void InsertChunk(const ChunkRecord& record) {
    uptr idx = LowerBound(record.chunk);
    chunks_.push_back(record);
    ChunkRecord* data = chunks_.data();
    internal_memmove(&data[idx + 1], &data[idx],
                     (chunks_.size() - 1 - idx) * sizeof(ChunkRecord));
    data[idx] = record;
    uptr beg = record.info.map_beg;
    uptr end = beg + record.info.map_size;
    uptr heap_beg = atomic_load_relaxed(&heap_beg_);
    if (!atomic_load_relaxed(&heap_end_) || beg < heap_beg)
      atomic_store_relaxed(&heap_beg_, beg);
    if (end > atomic_load_relaxed(&heap_end_))
      atomic_store_relaxed(&heap_end_, end);
  }

  void EraseChunk(uptr idx) {
    ChunkRecord* data = chunks_.data();
    internal_memmove(&data[idx], &data[idx + 1],
                     (chunks_.size() - 1 - idx) * sizeof(ChunkRecord));
    chunks_.pop_back();
  }

  bool PopDeferredFree(ChunkRecord* record) {
    if (!atomic_load_relaxed(&num_deferred_frees_))
      return false;
    SpinMutexLock l(&deferred_mutex_);
    if (deferred_frees_.empty())
      return false;
    *record = deferred_frees_.back();
    deferred_frees_.pop_back();
    atomic_store_relaxed(&num_deferred_frees_, deferred_frees_.size());
    return true;
  }

  // Requires mutex_.
  const ChunkRecord* FindChunk(uptr p) const {
    uptr idx = LowerBound(p + 1);
    if (!idx)
      return nullptr;
    const ChunkRecord& r = chunks_[idx - 1];
    if (p != r.chunk && r.info.map_beg + r.info.map_size <= p)
      return nullptr;
    return &r;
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
  atomic_uintptr_t heap_beg_;
  atomic_uintptr_t heap_end_;
  struct Stats {
    uptr n_allocs, n_frees, currently_allocated, max_allocated, by_size_log[64];
  } stats;
  mutable StaticSpinMutex mutex_;
  atomic_uint64_t force_lock_owner_;
  // Leaf lock, never held across DeviceBackend calls.
  StaticSpinMutex deferred_mutex_;
  InternalMmapVectorNoCtor<ChunkRecord> deferred_frees_;
  atomic_uintptr_t num_deferred_frees_;
};

// Inert device tier: DeviceAllocatorT<PrimaryAllocator, NoOpDeviceAllocator>
// (same MapUnmapCallback as primary; no device allocations). Usable as the
// device backend for DeviceCombinedAllocator when no real device heap is
// wired up.
template <class PrimaryAllocator>
using DefaultDeviceAllocator =
    DeviceAllocatorT<PrimaryAllocator, NoOpDeviceAllocator>;
