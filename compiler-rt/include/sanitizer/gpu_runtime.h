//===-- sanitizer/gpu_runtime.h ---------------------------------*- C -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Interface between a GPU runtime and the compiler-rt runtimes that track GPU
// memory and code objects ("tools": AddressSanitizer, the UBSan offload
// runtime and the ROCm profile runtime). It names no API of any GPU runtime or
// driver (HIP, HSA, ...): a tool reaches the GPU only through the ops below,
// so any GPU runtime that implements them can host the tools. The struct and
// the op and event numbers carry no OS-specific types; Linux only is a limit of
// the tools' current implementation (dlsym(RTLD_DEFAULT, ...) discovery;
// SANITIZER_AMDHSA is defined only for 64-bit Linux), not of this header.
//
// Each tool exports one attach function:
//
//   int __asan_gpu_attach(struct __gpu_attach *a);
//   int __ubsan_gpu_attach(struct __gpu_attach *a);
//   int __llvm_profile_gpu_attach(struct __gpu_attach *a);
//
// The GPU runtime looks them up with dlsym(RTLD_DEFAULT, ...) during its
// initialization, before its first allocation or code-object load, and calls
// each one it finds. Attach returns __GPU_OK to accept, after storing the
// tool's event callback in the struct, and __GPU_ERROR to decline. The GPU
// runtime never calls a tool that declined the attach call. After
// __GPU_EVENT_SHUTDOWN a GPU runtime that is initialized again attaches
// again. A tool serves one GPU runtime at a time and declines a second attach
// while one is attached; tool_ctx is opaque to the GPU runtime, so a tool can
// later tell several runtimes apart by it without a change to these structs.
//
// After attach there is one call in each direction: the GPU runtime's
// `runtime(ctx, op, args)` (services, __GPU_OP_*) and the tool's
// `tool(tool_ctx, event, args)` (notifications, __GPU_EVENT_*). Both return
// __GPU_OK on success, __GPU_NOT_SUPPORTED for an unknown op or event, and
// another value for a failure. The ops are a tool's only way into the GPU
// runtime: a tool calls no other function of it, nor of any library below it.
//
// Where a tool may call an op:
// - ALLOC, RESERVE, FREE and PTR_INFO: as each op describes, from the memory
//   events and from inside the tool's own allocator.
// - The others (ITERATE_CODE_OBJECTS, FIND_SYMBOL, DOORBELL_*, ALLOC_HOST,
//   DEVICE_INFO, COPY): from inside CODE_OBJECT_LOAD and CODE_OBJECT_UNLOAD,
//   and outside any event (a tool's own thread, an atexit handler) until
//   SHUTDOWN. Never from inside attach (which runs within the GPU runtime's
//   initialization) or from inside any other event. The GPU runtime raises the
//   code-object events in a state that admits these ops: not within its own
//   initialization and not while holding a lock that one of them takes.
//
// Versioning: every struct starts with `size_t size`, set by the side that
// fills it in to sizeof the struct it was compiled with. Fields are only ever
// appended. Each side reads and writes only the fields that lie within the
// other side's `size`; a field outside it reads as zero. A new feature is a
// new op or event number.
//
//===----------------------------------------------------------------------===//
#ifndef SANITIZER_GPU_RUNTIME_H
#define SANITIZER_GPU_RUNTIME_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Version of this header. The structs carry their own sizes; this is only for
// a GPU runtime that wants to refuse to build against an older header.
#define __GPU_RUNTIME_INTERFACE_VERSION 1

// Return values of attach, ops and events.
enum {
  __GPU_OK = 0,
  __GPU_NOT_SUPPORTED = 1, // unknown op or event
  __GPU_ERROR = 2,         // generic failure
};

// Runtime ops: the tool calls runtime(ctx, op, args).
enum __gpu_op {
  // args: struct __gpu_alloc_args. Allocates a block of `bytes` aligned to
  // max(`align`, page_size) for `alloc_ctx` (the value the runtime passed in
  // the MALLOC event) and returns it in `p`. The first page_size bytes of the
  // block must be readable and writable from the host until the block is
  // freed: the tool keeps its chunk header there.
  __GPU_OP_ALLOC = 1,
  // args: struct __gpu_ptr_args, `p` = a block from ALLOC or RESERVE. Frees
  // it. Must only queue the block: the tool calls it from inside any host
  // free(), with its allocator locks held, possibly on a thread that holds
  // runtime-internal locks. It must not allocate or free host memory, take a
  // lock or call back into the tool.
  __GPU_OP_FREE = 2,
  // args: struct __gpu_ptr_args, `p` = an address inside a block from ALLOC or
  // RESERVE. Returns the block start in `base` and its size in `bytes`, or a
  // failure if `p` is in no live block. Runs with the tool's allocator locks
  // held, and during leak checking with every other thread stopped: it must
  // not allocate or free host memory and must not wait on any lock.
  __GPU_OP_PTR_INFO = 3,
  // args: struct __gpu_iterate_args. Calls `callback` for each loaded code
  // object, outside the runtime's loader locks, until it returns non-zero.
  __GPU_OP_ITERATE_CODE_OBJECTS = 4,
  // args: struct __gpu_symbol_args. Looks up the variable `name` in the code
  // object `code_object` (also from inside its CODE_OBJECT_LOAD event, before
  // freeze); returns its device address and size.
  __GPU_OP_FIND_SYMBOL = 5,
  // args: struct __gpu_doorbell_args. Creates a doorbell the device side
  // rings (the fields of rpc::Doorbell): `value` is a host-visible counter,
  // `mailbox` and `event_id` raise the interrupt that wakes DOORBELL_WAIT;
  // `mailbox` is NULL if no interrupt is available.
  __GPU_OP_DOORBELL_CREATE = 6,
  // args: struct __gpu_doorbell_args. Waits for the doorbell's interrupt or
  // `timeout_us`, whichever comes first; returns __GPU_OK in both cases. The
  // runtime may also wake a pending wait early when it is about to raise
  // __GPU_EVENT_SHUTDOWN; that too returns __GPU_OK with the doorbell's
  // `value` unchanged, so a tool must re-check its own halt flag before it
  // waits again.
  __GPU_OP_DOORBELL_WAIT = 7,
  // args: struct __gpu_ptr_args, `p` = the doorbell handle.
  __GPU_OP_DOORBELL_DESTROY = 8,
  // args: struct __gpu_alloc_args. Reserves `bytes` of GPU virtual address
  // space aligned to max(`align`, page_size) and returns it in `p`; freed with
  // __GPU_OP_FREE. As for ALLOC, the first page_size bytes must be backed and
  // host-accessible until the block is freed.
  __GPU_OP_RESERVE = 9,
  // args: struct __gpu_alloc_args (`alloc_ctx` unused). Allocates `bytes` of
  // host memory aligned to max(`align`, page_size), readable and writable
  // from the host and from every device, coherent without a cache flush (for
  // example a host-device RPC buffer), and returns it in `p`. The block
  // belongs to the GPU runtime: it is never reported to any tool (no MALLOC
  // event) and the tool never frees it; the runtime reclaims it after
  // __GPU_EVENT_SHUTDOWN.
  __GPU_OP_ALLOC_HOST = 10,
  // args: struct __gpu_device_args. Sets `count` to the number of devices and
  // describes device `device` (0 <= device < count). A `device` outside that
  // range fails with `count` still set.
  __GPU_OP_DEVICE_INFO = 11,
  // args: struct __gpu_copy_args. Copies `bytes` from `src` to `dst` (host or
  // device addresses, in any direction) and returns when the copy is done.
  // The runtime raises no event for it.
  __GPU_OP_COPY = 12,
};

// Tool events: the runtime calls tool(tool_ctx, event, args). Events may come
// from several threads at once; the tool serializes them where it needs to.
enum __gpu_event {
  // args: NULL. The runtime is shutting down: the tool stops calling it and
  // forgets ctx. Blocks the tool still holds (live or quarantined) are the
  // runtime's to reclaim. Before raising this event the runtime SHOULD wake
  // any pending __GPU_OP_DOORBELL_WAIT (which then returns __GPU_OK with
  // `value` unchanged) so that a tool tearing down its doorbell waiters here
  // does not wait out the DOORBELL_WAIT timeout. A tool re-checks its own halt
  // flag after each wait returns and does not ring the doorbell back, so the
  // wake need not change `value`.
  __GPU_EVENT_SHUTDOWN = 1,
  // args: struct __gpu_code_object. A code object was loaded and relocated on
  // a device and is not frozen yet.
  __GPU_EVENT_CODE_OBJECT_LOAD = 2,
  // args: struct __gpu_code_object. A code object is about to be destroyed;
  // its variables are still in device memory (FIND_SYMBOL and COPY work).
  __GPU_EVENT_CODE_OBJECT_UNLOAD = 3,
  // args: struct __gpu_alloc_args. Allocate `bytes` of device memory for the
  // application; the tool calls ALLOC with the same `alloc_ctx` and returns
  // the user pointer in `p`. `align` 0 means page_size.
  __GPU_EVENT_MALLOC = 4,
  // args: struct __gpu_alloc_args. Reserve `bytes` of address space for the
  // application; the tool calls RESERVE and returns the user pointer in `p`.
  __GPU_EVENT_RESERVE = 5,
  // args: struct __gpu_ptr_args. The application frees `p` (memory free or
  // address-space release; `bytes` = the size passed to the release call, or
  // 0). `owned` = 1: the pointer is the tool's; it has been checked and
  // quarantined, and the tool calls FREE for the block later (the event
  // returns a failure for an invalid release, which the runtime reports to
  // the application). `owned` = 0: not the tool's, the runtime frees it.
  __GPU_EVENT_FREE = 6,
  // args: struct __gpu_ptr_args. Pointer query for `p`. `owned` = 1: `p` is in
  // the user range of a live allocation of the tool -- at its start or anywhere
  // inside it (and, for a zero-length range, exactly at its start); `base` and
  // `bytes` = that user range and `block` = the block holding it. `owned` = 0
  // with `block` set: `p` is in a block the tool owns but not in a live user
  // range -- the header page or a redzone of a live block, or anywhere in a
  // quarantined (freed, not yet reclaimed) block; `base` = NULL, `bytes` = 0,
  // and the runtime reports `p` as unowned. `owned` = 0 with `block` = NULL:
  // `p` is in no block of the tool and the runtime answers the query itself.
  __GPU_EVENT_PTR_INFO = 7,
  // args: struct __gpu_range_args. The application exports [`dst`,
  // `dst` + `bytes`) for IPC; the runtime exports [`out`, `out` +
  // `out_bytes`) instead (the whole block for a tool allocation).
  __GPU_EVENT_IPC_EXPORT = 8,
  // args: struct __gpu_range_args. An IPC import of `bytes` was mapped at
  // `dst` (the runtime mapped `bytes` + page_size); the tool poisons the
  // header page and the tail and returns the user pointer in `out`.
  __GPU_EVENT_IPC_ATTACH = 9,
  // args: struct __gpu_ptr_args. The application closes the import at user
  // pointer `p`, which must equal the `out` value the matching IPC_ATTACH
  // returned. On success the tool clears the import's shadow and returns
  // __GPU_OK with the mapping to unmap in `base` (the `dst` base that
  // IPC_ATTACH was given) and its full length -- page_size plus the import
  // rounded up to page_size -- in `bytes`. For a `p` the tool has no
  // IPC_ATTACH record of, it returns __GPU_ERROR with `base` = `p` -
  // page_size (the presumed mapping base, one page ahead of the user pointer)
  // and `bytes` = 0; the runtime then unmaps that base itself.
  __GPU_EVENT_IPC_DETACH = 10,
  // args: struct __gpu_copy_args. The application copies `bytes` from `src`
  // to `dst` (host or device addresses); raised before the copy starts. The
  // tool checks both ranges and reports an invalid one as it reports any
  // other bad access. __GPU_OK lets the copy go ahead; a failure asks the
  // runtime to fail the copy. A copy of a 2D or 3D region is raised once per
  // contiguous row.
  __GPU_EVENT_MEMCPY = 11,
};

struct __gpu_attach {
  size_t size;
  // In: filled in by the GPU runtime.
  int (*runtime)(void *ctx, uint32_t op, void *args);
  void *ctx;
  size_t page_size; // GPU page size: a power of two, at least 4096
  // Out: filled in by the tool when it accepts.
  int (*tool)(void *tool_ctx, uint32_t event, void *args);
  void *tool_ctx;
};

// CODE_OBJECT_LOAD and CODE_OBJECT_UNLOAD events, ITERATE_CODE_OBJECTS.
struct __gpu_code_object {
  size_t size;
  uint64_t handle; // stable until its unload event
  int device;      // device index, as __GPU_OP_DEVICE_INFO counts devices
  uint64_t load_base, load_size;
  uint64_t segment_base; // device address of the loaded segment
  // Host copy of the loaded segment, valid and writable until unload. Writes
  // made during CODE_OBJECT_LOAD reach the device at freeze, later ones do not
  // (UBSan relocates report data in place there, as in ROCr's host copy).
  void *host_segment;
  const void *storage; // ELF image; valid only during CODE_OBJECT_LOAD
  uint64_t storage_size;
};

// ALLOC, RESERVE and ALLOC_HOST ops; MALLOC and RESERVE events.
struct __gpu_alloc_args {
  size_t size;
  size_t bytes, align; // in
  void *alloc_ctx;     // in: runtime-private (device, memory kind, flags)
  void *p;             // out
};

// FREE, PTR_INFO and DOORBELL_DESTROY ops; FREE, PTR_INFO and IPC_DETACH
// events.
struct __gpu_ptr_args {
  size_t size;
  void *p;      // in
  void *base;   // out
  size_t bytes; // out (in for the FREE event)
  void *block;  // out: PTR_INFO event
  int owned;    // out: FREE and PTR_INFO events
};

// IPC_EXPORT and IPC_ATTACH events.
struct __gpu_range_args {
  size_t size;
  void *dst;        // in
  size_t bytes;     // in
  void *out;        // out
  size_t out_bytes; // out: IPC_EXPORT
};

// FIND_SYMBOL op.
struct __gpu_symbol_args {
  size_t size;
  uint64_t code_object; // in: __gpu_code_object.handle
  const char *name;     // in
  uint64_t addr, bytes; // out
};

// ITERATE_CODE_OBJECTS op.
struct __gpu_iterate_args {
  size_t size;
  int (*callback)(void *arg, const struct __gpu_code_object *co);
  void *arg;
};

// DOORBELL_CREATE and DOORBELL_WAIT ops.
struct __gpu_doorbell_args {
  size_t size;
  void *handle;        // out: CREATE; in: WAIT
  uint64_t *value;     // out: CREATE
  uint64_t *mailbox;   // out: CREATE; NULL without an interrupt
  uint32_t event_id;   // out: CREATE
  uint64_t timeout_us; // in: WAIT
};

// DEVICE_INFO op.
struct __gpu_device_args {
  size_t size;
  int device;                  // in
  int count;                   // out: number of devices
  uint32_t wavefront_size;     // out: lanes per wavefront
  uint32_t compute_units;      // out
  uint32_t max_threads_per_cu; // out: resident threads per compute unit
  char arch[64]; // out: target ID, NUL-terminated (e.g. "gfx950:xnack+")
};

// COPY op; MEMCPY event.
struct __gpu_copy_args {
  size_t size;
  void *dst;       // in
  const void *src; // in
  size_t bytes;    // in
};

int __asan_gpu_attach(struct __gpu_attach *a);
int __ubsan_gpu_attach(struct __gpu_attach *a);
int __llvm_profile_gpu_attach(struct __gpu_attach *a);

#ifdef __cplusplus
} // extern "C"
#endif

#endif // SANITIZER_GPU_RUNTIME_H
