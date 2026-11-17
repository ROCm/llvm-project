(amdgpu-dma-operations)=

# AMDGPU DMA Operations


## Introduction

DMA (or "Direct Memory Access") operations transfer data between different kinds
of memory directly without occupying registers in the invoking wave. They are
usually {ref}`asynchronous<amdgpu-async-operations>`, and require additional
mechanisms to track completion such as
{ref}`asyncmarks<amdgpu-async-operations>` or {ref}`LDS memory
barriers<amdgpu-lds-memory-barriers>`.

All DMA operations support the same cache modifiers as ordinary load/store
operations from registers. They cannot be performed atomically.

## GFX9 LDS DMA Operations

Each GFX9 DMA instruction has a synchronous counterpart (e.g.,
`@llvm.amdgcn.load.to.lds` for `@llvm.amdgcn.load.async.to.lds`). The
synchronous variants perform the same operation, but the compiler automatically
ensures completion before their effects are used. The asynchronous variants use
{ref}`asyncmarks<amdgpu-asyncmarks>` to track completion.

GFX9 DMA instructions implement volatile (via `aux/cpol` bit 31) and
nontemporal (via metadata) as if they were loads from the global address space.

#### Flat/Global Addressing

```llvm
void @llvm.amdgcn.load[.async].to.lds.pN(
    ptr addrspace(N) %src,      ; base pointer to load from (per-lane)
    ptr addrspace(3) %lds_base, ; LDS base pointer (wave-uniform)
    i32 immarg %size,           ; data byte size (immediate): 1/2/4 (12/16 for gfx950)
    i32 immarg %offset,         ; offset (immediate) applied to both src and LDS address
    i32 immarg %cpol)           ; cache policy (immediate)
```

Loads data from global memory to LDS. The data size can be 1, 2, or 4 bytes
(gfx950 also allows 12 or 16 bytes). The LDS address is implicitly offset by
`4 * lane_id` bytes for sizes up to 4 bytes, and by `16 * lane_id` bytes
for larger sizes.

The `%lds_base` pointer must be wave-uniform.

The source pointer is overloaded on address space. Supported address spaces are
flat (0), global (1), and buffer fat pointer (7).

`@llvm.amdgcn.load[.async].to.lds.p7` (buffer pointer) is lowered to
`@llvm.amdgcn.raw.ptr.buffer.load[.async].lds` before instruction selection.

```llvm
void @llvm.amdgcn.global.load[.async].lds(
    ptr addrspace(1) %src,      ; global base pointer to load from (per-lane)
    ptr addrspace(3) %lds_base, ; LDS base pointer (wave-uniform)
    i32 immarg %size,           ; data byte size (immediate): 1/2/4 (12/16 for gfx950)
    i32 immarg %offset,         ; offset (immediate) applied to both global and LDS address
    i32 immarg %cpol)           ; cache policy (immediate)
```

This is identical to `@llvm.amdgcn.load[.async].to.lds.p1`.

#### Buffer Addressing

```llvm
void @llvm.amdgcn.{raw|struct}[.ptr].buffer.load[.async].lds(
    %rsrc,                      ; buffer resource descriptor (wave-uniform):
                                ;   <4 x i32> or ptr addrspace(8)
    ptr addrspace(3) %lds_base, ; LDS base pointer (wave-uniform)
    i32 immarg %size,           ; data byte size (immediate): 1/2/4 (12/16 for gfx950)
    [i32 %vindex,]              ; buffer index (per-lane, struct variants only)
    i32 %voffset,               ; offset (per-lane, included in bounds checking)
    i32 %soffset,               ; offset (wave-uniform, excluded from bounds checking)
    i32 immarg %offset,         ; offset (immediate, included in bounds checking)
    i32 immarg %cpol)           ; cache policy (immediate)
```

Loads data from a buffer resource to LDS.

The `%lds_base` pointer must be wave-uniform.

The intrinsics differ in two orthogonal ways:

- **raw** vs **struct**: The `struct` variants add a `%vindex` argument for
  indexed buffer addressing.
- **ptr** vs non-ptr: The `ptr` variants use `ptr addrspace(8)` for the
  buffer resource descriptor; the non-ptr variants use `<4 x i32>`.

## GFX1250 DMA Operations

All GFX1250 DMA operations are asynchronous and can use
{ref}`asyncmarks<amdgpu-asyncmarks>` to track completion. Some loads and tensor
operations can also use {ref}`LDS memory barriers<amdgpu-lds-memory-barriers>`
as described below. There are no synchronous variants.

### LDS DMA Operations

GFX1250 LDS DMA instructions implement nontemporal (via metadata) as if they
were loads from the global address space. Tensor DMA instructions do not support
volatile or nontemporal.

#### Global Addressing

```llvm
void @llvm.amdgcn.{global|cluster}.load.async.to.lds.b<N>(
    ptr addrspace(1) %src,      ; global base pointer to load from (per-lane)
    ptr addrspace(3) %lds_base, ; LDS base pointer (per-lane)
    i32 immarg %offset,         ; offset (immediate) applied to both global and LDS address
    i32 immarg %cpol,           ; cache policy (immediate)
    [i32 %mask])                ; workgroup multicast mask, cluster variants only (wave-uniform, in M0)
```

Loads data from global memory to LDS. The `%offset` is applied to both the
global and LDS addresses.

```llvm
void @llvm.amdgcn.global.store.async.from.lds.b<N>(
    ptr addrspace(1) %dst,      ; global base pointer to store to (per-lane)
    ptr addrspace(3) %lds_base, ; LDS base pointer to load from (per-lane)
    i32 immarg %offset,         ; offset (immediate) applied to both global and LDS address
    i32 immarg %cpol)           ; cache policy (immediate)
```

Stores data from LDS to global memory.

The bit-size encoded in the name can be 8, 32, 64 or 128.

(amdgpu-cluster-multicast-dma)=

#### Cluster Multicast Loads

The `.cluster` variant is a *multicast load* that allows workgroups in a
{ref}`cluster <amdgpu-clusters>` to reuse data from the same global load and
write it into their respective LDS. Each lane in a wave supplies its own global
source address and LDS destination address.

The mask is wave-uniform and passed in the `M0` register:

- Bits `[15:0]` are the *workgroup multicast mask*: bit `i` indicates the
  workgroup with cluster index `i`. Each workgroup that wants to participate in
  the multicast must set its own bit and all participating workgroups must
  supply an identical mask. If the mask is all-zero, the operation is performed
  as an ordinary load.
- Bit `[16]` selects the timeout behavior. When clear, a target-defined timeout
  is used: operations arriving within that window may return data from the same
  global load. When set, an *early timeout* is used: outstanding loads are
  completed as soon as data is available.

Completion is tracked using {ref}`asyncmarks<amdgpu-async-operations>`. Each
participating thread receives a copy of the loaded data into its own workgroup's
LDS at `%lds_base` plus `%offset`. In the memory model, this behaves in the same
way as an equivalent non-multicast operation (except as noted in
{ref}`amdgpu-multicast-false-sharing`).

Completion of a multicast load operation does not establish any synchronization
with the participating workgroups. The application must separately synchronize
across the participating workgroups if required.

##### Reuse of Global Load Data

Two multicast load operations are candidates for returning data from the same
global load if they satisfy the following necessary conditions:
- The bytes in global memory accessed by the two operations fall within the
  same naturally aligned range of 256 bytes.
- Either both loads originate from converged dynamic instances in the same wave,
  or they originate from different participating workgroups.

Convergence implies that within a wave, the global load is not reused across two
multicast loads performed by the same thread, or two multicast loads performed
by different threads but at different points in the execution.

Whether the global load is reused for two operations depends on implementation
details such as target-defined matching criteria, timeout, availability of
tracking slots, etc.

##### Target Support

The `cluster` variants are only available on targets that have the
`mcast-load-insts` subtarget feature (e.g., GFX1250). Using them on any other
target is not supported. Note that this feature is distinct from workgroup
cluster support itself: a target may support clusters without providing these
multicast load instructions.

On the `gfx1250-strict` subtarget, the mask is always forced to zero and no
multicast occurs, regardless of the value supplied.

(amdgpu-multicast-false-sharing)=

##### False Sharing on GFX1250 and GFX1251

On `gfx1250` and `gfx1251`, multicast loads are tracked in naturally aligned
blocks of 256 bytes, and the tracking itself is not managed by the usual cache
invalidation mechanisms. It is possible for a multicast load to return stale
data that was originally loaded by a different multicast load accessing the same
block of bytes. This can happen even in a program with no data race, and the
usual release/acquire synchronization may not be sufficient to prevent it. This
behaviour is specific to gfx1250 and gfx1251 architectures.

These stale reads cannot happen in a program that satisfies at least one of the
following sufficient conditions:

1. Memory locations accessed by multicast loads are not modified during the
   lifetime of the dispatch that is executing those loads.
2. The program is race free when assuming that every multicast load is extended
   to an entire naturally aligned block of 256 bytes.

#### Tensor Addressing

```llvm
void @llvm.amdgcn.tensor.{load.to|store.from}.lds(
    <4 x i32> %desc0,          ; D# group 0
    <8 x i32> %desc1,          ; D# group 1
    <4 x i32> %desc2,          ; D# group 2 (zero-init for D# up to 2D)
    <4 x i32> %desc3,          ; D# group 3 (zero-init for D# up to 2D)
    <8 x i32> %desc4,          ; D# group 4 (reserved, use zeroinitializer)
    i32 immarg %cpol)          ; cache policy (immediate)
```

Loads or stores data between global memory and LDS using a tensor descriptor
(D#). The descriptor is split across multiple groups. GFX1250 supports up to 4
descriptor groups; `%desc4` is reserved for future targets and must be
zero-initialized.

The descriptor carries global and LDS addresses in integer vectors. These
intrinsics may access ordinary memory; their effects are not limited to
pointer arguments or inaccessible memory.

Despite the absence of `.async` in their names, these intrinsics are
asynchronous.

The tensor descriptor can encode an optional LDS barrier. A tensor load or
store using such a descriptor performs one {ref}`barrier
arrive<amdgpu-barrier-operations>` when it completes. The barrier is encoded in
the descriptor arguments rather than passed separately to these intrinsics.

All arguments must be wave-uniform.

(amdgpu-lds-dma-scope)=

## The "lds-dma" Scope

The execution scope of the global memory access of a DMA operation depends on
the target. The symbolic string "lds-dma" refers to this scope.

```{list-table}
:header-rows: 1
:align: left

   * - Target
     - "lds-dma" Scope
   * - GFX9+ (before GFX1250)
     - "singlethread"
   * - GFX1250+
     - "cluster"
```

This affects how DMA operations are related to other operations when determining
availability and visibility. Additional {ref}`explicit availability and
visibility<amdgpu-dma-visibility>` operations are often required at the
corresponding "lds-dma" scope to establish
{ref}`location-order<amdgpu-location-order>`.

```{note}
DMA operations take different paths to access global memory on these architectures:
- On GFX9+ (before GFX1250), DMA operations use the same path as ordinary
  global (VMEM) operations.
- On GFX1250+, DMA operations may perform a direct copy
  between global memory and LDS without staging the data in the WGP cache.
```

### Effect on Inclusive A/V Scopes

[This section is informational.]

The execution scope instance of the global memory access performed by a DMA
operation is its "lds-dma" scope instance `L`, and hence that access is not
contained in the subscope instances of `L`. As a result, whether that global
memory access and another operation have *inclusive A/V scopes* depends on the
target-specific mapping of "lds-dma" scope.

Let `X` be an operation performed by a thread and `Y` be a global access
initiated by a DMA operation from a different thread in the same workgroup.
Whether `X` and `Y` have inclusive A/V scopes depends on the target.

When `X` specifies "workgroup" scope:

```llvm
; thread 1, workgroup 1
call @llvm.amdgcn.av.store.b32(%global, %val, !{!"workgroup"}) ; X

; thread 2, workgroup 1
call @llvm.amdgcn.global.load.async.to.lds(%global, %lds)      ; Y
```

```{list-table}
:align: left

   * - GFX9+ (before GFX1250)
     - The execution scope instance of `Y` is the "singlethread" scope instance
       of its initiating thread. The A/V scope instance of `X` ("workgroup")
       contains `Y` through transitivity. But the A/V scope instance of `Y`
       ("lds-dma") does not contain `X`. Hence they do not have inclusive A/V
       scopes.
   * - GFX1250+
     - The execution scope instance of `Y` is the "cluster" scope instance of
       its initiating thread. This also contains `X`, but the A/V scope instance
       of `X` ("workgroup") does not contain `Y`. Hence they do not have
       inclusive A/V scopes.
```

When `X` specifies "lds-dma" scope:

```llvm
; thread 1, workgroup 1
call @llvm.amdgcn.av.store.b32(%global, %val, !{!"lds-dma"})   ; X

; thread 2, workgroup 1
call @llvm.amdgcn.global.load.async.to.lds(%global, %lds)      ; Y
```

```{list-table}
:align: left

   * - GFX9+ (before GFX1250)
     - The A/V scope instances of `X` and `Y` are their respective
       "singlethread" scope instances, and hence they do not have inclusive A/V
       scopes.
   * - GFX1250+
     - The A/V scope instances of `X` and `Y` are the same "cluster" scope
       instance since they both originate from the same cluster. Hence they
       have inclusive A/V scopes.
```

(amdgpu-multiple-scopes)=

## Specifying Multiple Scopes

Since the "lds-dma" scope is variable, writing a portable DMA transfer that
works on every target can lose performance --- the user must choose a
conservative scope that ensures *location-order* on all intended targets.
Instead, the following "multiple scope" syntax allows an operation to specify
the smallest sufficient scope on each target.

Any scope parameter (whether a `syncscope` string on an LLVM instruction or a
scope metadata argument on an intrinsic) may specify `"<scope>;lds-dma"`,
combining a scope with `"lds-dma"`. This resolves to the larger of `<scope>`
and the target-specific scope mapped to `"lds-dma"`. This is orthogonal to
whether the specified scope is `-one-as`; adding the `";lds-dma"` component
merely clamps the minimum scope. E.g., `"workgroup-one-as;lds-dma"` resolves to
the `-one-as` version of the larger of "workgroup" and "lds-dma".

```llvm
call @llvm.amdgcn.av.store.b32(%global, %val, !{!"workgroup;lds-dma"})
```

This operation performs a *store-available* operation at the larger of
"workgroup" or "lds-dma". E.g., this operates at "workgroup" scope on GFX9,
but "cluster" scope on GFX1250.

This is similar to how a DMA operation takes a scope argument, so that the
availability or visibility of its global memory access is expanded to at least
that scope.

(amdgpu-dma-visibility)=

## Explicit Visibility Required

[This section is informational.]

Synchronization across threads does not always ensure the availability or
visibility of global memory accesses performed by DMA operations. This may
require additional operations to be performed by both sides.

### DMA and Its Initiating Thread

DMA operations are not coherent with their initiating thread. When a thread
writes to global memory and then attempts to read the same data back to LDS
using a DMA operation, it may receive stale data. The thread can use a
store-available at "lds-dma" scope to guarantee availability of its own global
store to a subsequent DMA operation that it initiates. The DMA's load-visible
can then observe that write.

```{note}
On GFX9+ (before GFX1250), "lds-dma" maps to "singlethread", and DMA
operations use the same path as ordinary global memory operations. An
`av.store` or `av.load` at "lds-dma" scope degenerates to an ordinary store or
load, and a fence at "lds-dma" scope only constrains compiler reordering. Code
written specifically for these targets can thus assume that DMA operations are
coherent with their initiating thread.
```

```llvm
call @llvm.amdgcn.av.store.b32(%global, %val, !{!"lds-dma"})
call @llvm.amdgcn.global.load.async.to.lds(%global, %lds)
call @llvm.amdgcn.asyncmark(0)
call @llvm.amdgcn.wait.asyncmark(0, 0)
%val_lds = load ptr addrspace(3) %lds
```

Alternatively, the thread can use an ordinary store followed by a release
fence at "lds-dma" scope.

```llvm
store %val, ptr addrspace(1) %global
fence syncscope("lds-dma") release
call @llvm.amdgcn.global.load.async.to.lds(%global, %lds)
call @llvm.amdgcn.asyncmark(0)
call @llvm.amdgcn.wait.asyncmark(0, 0)
%val_lds = load ptr addrspace(3) %lds
```

If a DMA operation writes to global memory, the initiating thread can observe
the write using a load-visible at "lds-dma" scope after the completion wait:

```llvm
call @llvm.amdgcn.global.store.async.from.lds(%global, %lds)
call @llvm.amdgcn.asyncmark(0)
call @llvm.amdgcn.wait.asyncmark(0, 0)
%val = call @llvm.amdgcn.av.load.b32(%global, !{!"lds-dma"})
```

### Handoffs Between Threads

In these examples, thread B's acquire reads the flag value written by thread A's
release. Both are marked `amdgcn-av none`, so neither makes `%global` available
or visible.

```{list-table}
:header-rows: 1

   * - Flag synchronization scope
     - Store to DMA load
     - DMA store to load
   * - "workgroup"
     - `av.store("workgroup;lds-dma")` → DMA load with scope "workgroup"
     - DMA store with scope "workgroup" → `av.load("workgroup;lds-dma")`
   * - "agent"
     - `av.store("agent;lds-dma")` → DMA load with scope "agent"
     - DMA store with scope "agent" → `av.load("agent;lds-dma")`
```

```{note}
On GFX9+ (before GFX1250), `"<scope>;lds-dma"` resolves to `<scope>` for every
scope used in these examples. Code written specifically for these targets can
thus use `<scope>` directly.
```

#### Workgroup Synchronization

The threads are in different waves from the same workgroup. A's `av.store`
makes the data available at `max("workgroup", "lds-dma")`, and B's DMA load
makes it visible.

```llvm
; thread A
call @llvm.amdgcn.av.store.b32(%global, %val, !{!"workgroup;lds-dma"})
store atomic syncscope("workgroup") release %flag, !mmra !{!"amdgcn-av", !"none"}

; thread B
load atomic syncscope("workgroup") acquire %flag, !mmra !{!"amdgcn-av", !"none"}
call @llvm.amdgcn.global.load.async.to.lds(%global, %lds, scope "workgroup")
call @llvm.amdgcn.asyncmark(0)
call @llvm.amdgcn.wait.asyncmark(0, 0)
%val_lds = load ptr addrspace(3) %lds
```

Where DMA stores are supported, the scopes work the same way in reverse. A
requests "workgroup" on its DMA write and waits for completion before setting
the flag. After acquiring the flag, B uses `av.load` at "workgroup;lds-dma" scope
to observe the write.

```llvm
; thread A
call @llvm.amdgcn.global.store.async.from.lds(%global, %lds, scope "workgroup")
call @llvm.amdgcn.asyncmark(0)
call @llvm.amdgcn.wait.asyncmark(0, 0)
store atomic syncscope("workgroup") release %flag, !mmra !{!"amdgcn-av", !"none"}

; thread B
load atomic syncscope("workgroup") acquire %flag, !mmra !{!"amdgcn-av", !"none"}
%val = call @llvm.amdgcn.av.load.b32(%global, !{!"workgroup;lds-dma"})
```

#### Agent Synchronization

The threads are in different workgroups on the same agent. A's `av.store` makes
its write available at `max("agent", "lds-dma")`, and B's DMA load makes it
visible. Although `"agent;lds-dma"` resolves to `"agent"` on current targets,
using the combined scope keeps the pattern uniform and portable if a future
target maps `"lds-dma"` to a wider scope.

```llvm
; thread A
call @llvm.amdgcn.av.store.b32(%global, %val, !{!"agent;lds-dma"})
store atomic syncscope("agent") release %flag, !mmra !{!"amdgcn-av", !"none"}

; thread B
load atomic syncscope("agent") acquire %flag, !mmra !{!"amdgcn-av", !"none"}
call @llvm.amdgcn.global.load.async.to.lds(%global, %lds, scope "agent")
call @llvm.amdgcn.asyncmark(0)
call @llvm.amdgcn.wait.asyncmark(0, 0)
%val_lds = load ptr addrspace(3) %lds
```

In the reverse direction, A requests "agent" on its DMA write and waits for
completion before setting the flag. B observes the write with an `av.load`
at "agent;lds-dma" scope.

```llvm
; thread A
call @llvm.amdgcn.global.store.async.from.lds(%global, %lds, scope "agent")
call @llvm.amdgcn.asyncmark(0)
call @llvm.amdgcn.wait.asyncmark(0, 0)
store atomic syncscope("agent") release %flag, !mmra !{!"amdgcn-av", !"none"}

; thread B
load atomic syncscope("agent") acquire %flag, !mmra !{!"amdgcn-av", !"none"}
%val = call @llvm.amdgcn.av.load.b32(%global, !{!"agent;lds-dma"})
```

For the DMA load, a possible future alternative would be a byte-selective
*make-visible* operation that retrieves the bytes from B's "agent" scope
instance and makes them visible in B's "lds-dma" scope instance, allowing B to
use the default DMA scope. A visibility operation scoped only to B's "lds-dma"
scope instance cannot retrieve a write that is available only at a wider scope.

(amdgpu-dma-memmodel)=

## AMDGPU DMA Memory Model

A dynamic instance `D` of a DMA instruction performs a
{ref}`load-visible<amdgpu-load-visible>` operation on each source location and
a {ref}`store-available<amdgpu-store-available>` operation on each destination
location, including locations specified through tensor descriptors:
- The {ref}`execution scope instance<amdgpu-execution-scope>` of the global
  memory access is the initiating thread's "lds-dma" scope instance. `D` may
  specify an optional scope `S`, which defaults to "lds-dma". The
  {ref}`A/V scope<amdgpu-av-scope>` of the global memory access is
  `M = max("lds-dma", S)`.
- The execution scope instance of the LDS access is the initiating thread's
  "workgroup" scope instance. Its A/V scope is "workgroup".
- When a barrier is specified, the execution scope instance of the release fence
  (`syncscope("workgroup")`) and the barrier arrival is the initiating thread's
  "workgroup" scope instance.

### DMA Expansion

Each dynamic instance `D` of a DMA instruction executes a hypothetical sequence
of instructions, as listed below:

`dma_start<D>`
: A fictitious dynamic instance that represents the start of the sequence
  executed by `D`.

`dma_end<D>`
: A fictitious dynamic instance that represents the end of the sequence
  executed by `D`.

`dma_wait<D>`
: A fictitious dynamic instance that marks the point in *program-order* just after
  `D`.

```{code-block} llvm
global-to-lds(ptr %src, ptr %dst, scope S[, %barrier])               ; dynamic instance D
M = max("lds-dma", S)

dma_start<D>
%tmp = load-visible ptr addrspace(1) %src, M                         ; non-atomic
store-available ptr addrspace(3) %dst, %tmp, "workgroup"             ; non-atomic
; Only when a barrier is specified:
fence syncscope("workgroup") release, !mmra !{!"amdgcn-av", !"none"} ; non-av
barrier-arrive %barrier
dma_end<D>
```

```{code-block} llvm
lds-to-global(ptr %dst, ptr %src, scope S[, %barrier])               ; dynamic instance D
M = max("lds-dma", S)

dma_start<D>
%tmp = load-visible ptr addrspace(3) %src, "workgroup"               ; non-atomic
store-available ptr addrspace(1) %dst, %tmp, M                       ; non-atomic
; Only when a barrier is specified:
fence syncscope("workgroup") release, !mmra !{!"amdgcn-av", !"none"} ; non-av
barrier-arrive %barrier
dma_end<D>
```

The release fence and associated barrier arrival are performed only when a
barrier is specified.

The candidate set for the release fence consists of only the source and
destination bytes accessed by the DMA operation.

### Ordering

In the sequence of instructions executed by `D`, the dynamic instances are
related in *program-order* from top to bottom as listed, starting from
`dma_start<D>` and ending at `dma_end<D>`.

`D` *synchronizes-with\<B\>* `dma_start<D>` for each byte `B` accessed by `D`.

- If `D` is a synchronous DMA instruction:
  - `D` performs a `dma_wait<D>` operation such that:
     - `D` is *program-ordered* before `dma_wait<D>`, and,
     - `dma_wait<D>` is *program-ordered* before any other operation `X` that is
       *program-ordered* after `D`.
     [Informational note --- Thus, `dma_wait<D>` exists *between* `D` and
     anything else performed by the same thread.]
  - `dma_end<D>` *synchronizes-with\<B\>* `dma_wait<D>` for each byte `B`
    accessed by `D`.
- Otherwise, `D` is an asynchronous operation:
  - If `dma_end<D>` is *completed-at* a `wait.asyncmark()` operation `Y`, then
    it *synchronizes-with\<B\>* `Y` for each byte `B` accessed by `D`.
  - If a barrier argument is supplied to `D`, the release fence performed by `D`
    *synchronizes-with* other fences through {ref}`barrier synchronization
    <amdgpu-barrier-memory-model>`.
