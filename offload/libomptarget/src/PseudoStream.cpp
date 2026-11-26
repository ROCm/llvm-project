//===-- PseudoStream.cpp - In-order device streams keyed by the compiler --===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// See PseudoStream.h.
//
//===----------------------------------------------------------------------===//

#include "PseudoStream.h"

#include "omptarget.h"

#include "OpenMP/InternalTypes.h"
#include "Shared/Debug.h"
#include "Shared/EnvironmentVar.h"
#include "device.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"

#include <algorithm>
#include <atomic>
#include <memory>
#include <mutex>

using namespace llvm::omp::target::debug;

namespace {

struct StreamTy {
  void *Key;
  DeviceTy *Device;
  std::unique_ptr<AsyncInfoTy> AsyncInfo;
  /// Constructs issued since the stream was last completed.
  uint32_t NumPending = 0;
};

/// The most constructs a stream issues before it is completed. The device
/// and the runtime keep per-operation state (signals, kernel argument
/// buffers, post-processing) until then, so a stream that is never waited for
/// would otherwise grow without bound.
uint32_t getMaxPending() {
  static uint32_t Max = [] {
    UInt32Envar Env("LIBOMPTARGET_PSEUDO_STREAM_MAX_PENDING", 4096);
    return std::max<uint32_t>(Env.get(), 1);
  }();
  return Max;
}

/// The streams of one task. Only the thread executing the task touches them
/// (an untied task runs on one thread at a time), so they need no lock.
struct TaskStreamsTy {
  llvm::SmallVector<StreamTy, 2> Streams;
};

using TableTy = llvm::DenseMap<void *, std::unique_ptr<TaskStreamsTy>>;

/// Never destroyed: the hooks can run during process teardown.
std::mutex &getTableMutex() {
  static std::mutex *Mutex = new std::mutex();
  return *Mutex;
}
TableTy &getTable() {
  static TableTy *Table = new TableTy();
  return *Table;
}

/// Number of tasks with streams, so the synchronization hooks (called at every
/// taskwait, barrier, task end and task-scheduling loop iteration) can return
/// without taking the lock in programs that never use a pseudo-stream.
std::atomic<size_t> NumTasks{0};

/// Bumped whenever a task's streams are released, invalidating every thread's
/// cached lookup (a task's address can be reused by a later task).
std::atomic<uint64_t> Epoch{0};

thread_local void *CachedTask = nullptr;
thread_local TaskStreamsTy *CachedStreams = nullptr;
thread_local uint64_t CachedEpoch = ~uint64_t(0);

TaskStreamsTy *lookup(void *Task, bool Create) {
  uint64_t Now = Epoch.load(std::memory_order_acquire);
  if (CachedTask == Task && CachedEpoch == Now)
    return CachedStreams;

  std::scoped_lock<std::mutex> Lock(getTableMutex());
  TableTy &Table = getTable();
  auto It = Table.find(Task);
  TaskStreamsTy *Streams = nullptr;
  if (It != Table.end()) {
    Streams = It->second.get();
  } else if (Create) {
    Streams = (Table[Task] = std::make_unique<TaskStreamsTy>()).get();
    NumTasks.fetch_add(1, std::memory_order_release);
  }
  if (Streams) {
    CachedTask = Task;
    CachedStreams = Streams;
    CachedEpoch = Now;
  }
  return Streams;
}

void *currentTask() {
  int32_t Gtid = __kmpc_global_thread_num(nullptr);
  return __kmpc_omp_get_current_task(Gtid);
}

void syncStream(StreamTy &Stream) {
  if (Stream.AsyncInfo->synchronize() != OFFLOAD_SUCCESS)
    FATAL_MESSAGE(Stream.Device->DeviceID,
                  "failed to synchronize pseudo-stream %p", Stream.Key);
  Stream.NumPending = 0;
}

/// Synchronize all of \p Streams. Querying each first lets every stream issue
/// what it still has to (with agent-scope fences, a system-scope release)
/// before the host waits on any of them, so that the waits overlap instead of
/// each paying a round trip to the device.
void syncStreams(llvm::MutableArrayRef<StreamTy> Streams) {
  if (Streams.size() > 1)
    for (StreamTy &Stream : Streams)
      (void)Stream.AsyncInfo->isDone();
  for (StreamTy &Stream : Streams)
    syncStream(Stream);
}

} // namespace

namespace llvm::omp::target::pseudo_stream {

AsyncInfoTy *get(DeviceTy &Device, void *Key) {
  void *Task = currentTask();
  if (!Task)
    return nullptr;

  TaskStreamsTy *Streams = lookup(Task, /*Create=*/true);
  for (StreamTy &Stream : Streams->Streams) {
    if (Stream.Key != Key)
      continue;
    if (Stream.Device != &Device) {
      // The dependence is on the key, whatever the device: finish the work on
      // the old device before starting on the new one.
      syncStream(Stream);
      Stream.AsyncInfo = std::make_unique<AsyncInfoTy>(Device);
      Stream.Device = &Device;
    } else if (Stream.NumPending >= getMaxPending()) {
      syncStream(Stream);
    }
    ++Stream.NumPending;
    return Stream.AsyncInfo.get();
  }

  ODBG(ODT_Sync) << "New pseudo-stream " << Key << " for task " << Task
                 << " on device " << Device.DeviceID;
  Streams->Streams.push_back(
      StreamTy{Key, &Device, std::make_unique<AsyncInfoTy>(Device), 1});
  return Streams->Streams.back().AsyncInfo.get();
}

void wait(void *Key) {
  if (!NumTasks.load(std::memory_order_acquire))
    return;
  void *Task = currentTask();
  if (!Task)
    return;
  if (TaskStreamsTy *Streams = lookup(Task, /*Create=*/false))
    for (StreamTy &Stream : Streams->Streams)
      if (Stream.Key == Key)
        syncStream(Stream);
}

void syncTask(void *Task) {
  if (!Task || !NumTasks.load(std::memory_order_acquire))
    return;
  if (TaskStreamsTy *Streams = lookup(Task, /*Create=*/false))
    syncStreams(Streams->Streams);
}

void releaseTask(void *Task) {
  if (!Task || !NumTasks.load(std::memory_order_acquire))
    return;

  std::unique_ptr<TaskStreamsTy> Streams;
  {
    std::scoped_lock<std::mutex> Lock(getTableMutex());
    TableTy &Table = getTable();
    auto It = Table.find(Task);
    if (It == Table.end())
      return;
    Streams = std::move(It->second);
    Table.erase(It);
    NumTasks.fetch_sub(1, std::memory_order_release);
    Epoch.fetch_add(1, std::memory_order_acq_rel);
  }
  syncStreams(Streams->Streams);
}

void releaseAll() {
  TableTy Released;
  {
    std::scoped_lock<std::mutex> Lock(getTableMutex());
    TableTy &Table = getTable();
    Released = std::move(Table);
    Table.clear();
    NumTasks.store(0, std::memory_order_release);
    Epoch.fetch_add(1, std::memory_order_acq_rel);
  }
  for (auto &Entry : Released)
    syncStreams(Entry.second->Streams);
}

} // namespace llvm::omp::target::pseudo_stream
