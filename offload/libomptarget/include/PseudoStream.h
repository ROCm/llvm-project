//===-- PseudoStream.h - In-order device streams keyed by the compiler ----===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// A pseudo-stream is an in-order device queue owned by an encountering task
// and named by an address (the "key"). The compiler issues a construct on one
// instead of creating a target task when that is equivalent:
//
//   int dummy; // local, used only as below
//   #pragma omp target teams loop nowait depend(inout: dummy)
//   ...
//   #pragma omp target teams loop nowait depend(inout: dummy)
//   ...
//   #pragma omp taskwait
//
// Every task the encountering task generates with a dependence on 'dummy' is
// one of these constructs, so their only ordering constraint is program order
// among themselves; a queue provides exactly that.
//
// The constructs can be target regions or the data constructs 'target enter
// data', 'target exit data' and 'target update'. A data construct changes the
// mapping table when it is issued, in program order; device memory that a
// 'target exit data' releases is freed when the stream completes, unless the
// mapping was reused by then.
//
// The work counts as the encountering task's own and is completed by the
// synchronization points that would complete a child task: taskwait, taskgroup
// end and barriers (via __tgt_target_sync), and the end of an explicit task
// (__tgt_target_task_finish). Completing at more points than required only
// adds ordering, so a stream is also completed when it is used on another
// device, and after LIBOMPTARGET_PSEUDO_STREAM_MAX_PENDING constructs.
//
//===----------------------------------------------------------------------===//

#ifndef OMPTARGET_PSEUDO_STREAM_H
#define OMPTARGET_PSEUDO_STREAM_H

#include <cstdint>

class AsyncInfoTy;
struct DeviceTy;

namespace llvm::omp::target::pseudo_stream {

/// The stream named \p Key of the task the calling thread is executing, on
/// \p Device. Work previously issued on that stream for another device is
/// completed first. Returns null if there is no current task, in which case
/// the caller should issue the work synchronously.
AsyncInfoTy *get(DeviceTy &Device, void *Key);

/// Complete the stream named \p Key of the current task, if there is one.
void wait(void *Key);

/// Complete every stream of \p Task. Keeps the streams for reuse.
void syncTask(void *Task);

/// Complete every stream of \p Task and release them; \p Task is ending.
void releaseTask(void *Task);

/// Complete and release every stream, at runtime teardown.
void releaseAll();

} // namespace llvm::omp::target::pseudo_stream

#endif // OMPTARGET_PSEUDO_STREAM_H
