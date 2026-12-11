(amdgpu-memmodel)=

# AMDGPU Memory Model

## Introduction

The {ref}`LLVM memory model<memmodel>` provides broad guarantees that are
sufficient to implement inter-thread communication via memory. But in most
communication patterns, not all memory accesses performed by a thread need to be
exposed to other threads. Even when they do need to be exposed, not all threads
may need to observe these memory accesses. This document describes the *AMDGPU
memory model* that allows the user to control how the effect of each write
operation is propagated across threads. The programmer expresses this using
**new intrinsics and metadata** as described below, and the implementation can
then choose a more efficient mechanism to complete them, such as the cache
policy bits in an AMDGPU device.

The AMDGPU memory model defines a transitive *amdgpu-happens-before* relation
for each byte. But *amdgpu-happens-before* by itself is not sufficient to describe
observable executions. Additionally, *availability* and *visibility* are
required to describe how the effects of write operations become observable
in other threads. This requirement is captured by *location-order*.

The AMDGPU-specific intrinsics and metadata opt out of the LLVM memory model,
and can only be explained using the AMDGPU memory model.

## Terminology

Operation
: An action performed by a dynamic instance. A single dynamic instance may
  perform one or more operations, and may be used interchangeably with the
  operations it performs. For example, executing a `store atomic release`
  instruction performs a store operation as well as a release operation.

Memory Access
: An operation that returns or changes the state of memory. For example:
  - non-atomic `load` and `store` instructions
  - load/store operations performed by `atomic` instructions
  - *visibility* and *availability* operations

Side-effects of an Operation
: The candidate set of bytes synchronized by a synchronizing operation or the
  set of bytes accessed by a memory operation.

(amdgpu-synchronizes-with)=

## Memory Synchronization

Whether and how operations performed by a thread on a byte in memory become
visible to operations performed by other threads to the same byte is captured by
the memory consistency model using various relations over operations performed
by those threads. For a byte `B`, the *synchronizes-with\<B\>* relation is a
cross-thread relation that enables the construction of the transitive
{ref}`amdgpu-happens-before<amdgpu-happens-before>` relation which in turn
governs most of the guarantees provided by the memory consistency model.

When an operation `X` *synchronizes-with\<B\>* an operation `Y` for a byte `B`:
- `X` and `Y` are called *synchronizing operations*,
- `X` is called a *release operation*, and,
- `Y` is called an *acquire operation*.

### Synchronizing Operation

A synchronizing operation specifies a candidate set of bytes in memory whose
state it can synchronize across threads (for example, {ref}`MMRA metadata
!"amdgpu-synchronize-as"<amdgpu-fence-as>` is used to restrict synchronization
to specific address spaces). If no such set is specified, then the operation is
assumed to synchronize all bytes.

A synchronizing operation that also performs a memory access (e.g., an atomic
operation) includes the bytes that it accesses in the set of candidate bytes
that it can synchronize.

Examples:

`store atomic release %ptr`
: This atomic store operation can synchronize all bytes in memory, including
  those accessed via the `%ptr` argument.

`load atomic acquire %ptr, !mmra !{!"amdgpu-synchronize-as", !"global"}`
: This atomic load operation can synchronize all bytes in global memory, in
  addition to the ones accessed via the `%ptr` argument.

`fence acquire, !mmra !{!"amdgpu-synchronize-as", !"local"}`
: When suitably paired with an atomic operation, this fence can synchronize all
  bytes within the `local` address space.

### `synchronizes-with<B>`

*synchronizes-with\<B\>* is defined separately for each byte `B` in memory.

For an operation `X` to *synchronize-with\<B\>* an operation `Y`, each must
include `B` in the set of bytes that it can synchronize.

### Target-independent Synchronization

Target-independent LLVM instructions and intrinsics *synchronize-with* each
other under the rules defined by the {ref}`LLVM memory model<memmodel>`.

An operation `X` *synchronizes-with\<B\>* another operation `Y` if and only if:
- `X` *synchronizes-with* `Y` according to those LLVM rules, and,
- Both `X` and `Y` include `B` in the candidate sets of bytes that they can
  synchronize.

For example:

- A `store atomic release` operation that writes to a byte `B` can
  *synchronize-with\<B\>* a `load atomic acquire` that reads the same byte `B`
  when they both satisfy certain conditions.
- A `fence release` that includes `B` in its candidate set can similarly
  *synchronize-with\<B\>* a `fence acquire` operation that also includes `B` in
  its candidate set by pairing with suitable `atomic` operations.

### Target-defined Synchronization

Whether and how target-defined operations *synchronize-with\<B\>* other
operations is defined separately for each operation.

(amdgpu-scopes)=

## Scopes

A *scope* is an abstract description of sets of memory accesses and
synchronizing operations in a multi-threaded execution environment. Each such
set is called an *instance* of that scope, or a *scope instance* for short.

Scopes have the following properties:

- Every operation performed by the program is contained in at least one scope
  instance.
- Two distinct instances of the same scope do not intersect.
- If two scope instances `I1` and `I2` intersect, then their intersection is
  the smaller of `I1` and `I2`.

### LLVM scopes

The LLVM Language Reference defines the following {ref}`scopes<syncscope>`:

*system scope* (empty string "")

: There exists a single instance of this scope that contains the memory accesses
  and synchronizing operations performed by all threads.

"singlethread" scope

: Each compute thread corresponds to a "singlethread" scope instance that
  contains the memory accesses and synchronizing operations performed by that
  thread.

### AMDGPU scopes

The AMDGPU target defines the following scopes:

- *system scope* (same as LLVM)
- "agent" scope
- "cluster" scope (see {ref}`amdgpu-clusters`)
- "workgroup" scope
- "wavefront" scope
- "singlethread" scope (same as LLVM)

These are arranged from largest scope (*system scope*) to smallest scope
("singlethread").

(amdgpu-subscopes)=

### Subscopes

Every scope `S1` other than the *system scope* is a *subscope* of the scope `S2`
one level above it. Every instance `I1` of `S1` is a subset of some instance
`I2` of `S2`. `I1` is said to be a *subscope instance* of `I2`.

The two relations *subscope* and *subscope instance* are transitive.

A scope instance `X` *contains* a scope instance `Y` if `Y` is a subset of
`X`. In particular, every scope instance contains itself.

When an instance `I` of scope `S` contains the "singlethread" scope instance for
a compute thread `T`, `I` is called `T`'s scope instance of `S`.

(amdgpu-threads)=

### Threads

The memory model distinguishes between two kinds of threads:

*Compute threads*
: Workitems in a grid. Each compute thread corresponds to a "singlethread"
  scope instance.

*Anonymous threads*
: Abstract threads used to model operations that execute outside the compute
  thread that initiated them (such as {ref}`asynchronous
  operations<amdgpu-async-operations>`, or other operations defined in the
  future). Each anonymous thread corresponds to a distinct *anonymous scope
  instance* that contains only the operations performed by that anonymous
  thread.

  The smallest named scope instance that contains an anonymous scope instance is
  specified by the operation that creates the anonymous thread. The anonymous
  scope instance is a *subscope instance* of that enclosing scope instance, and
  is not contained in any named subscope instance of it.

Unless specified otherwise, the unadorned term "thread" in AMDGPU documentation
usually refers to a compute thread.

(amdgpu-execution-scope)=

### Execution Scope

Every operation `X` is performed by a {ref}`thread<amdgpu-threads>`. The
*execution scope instance* of `X` is the scope instance corresponding to that
thread:

- For a compute thread, this is its "singlethread" scope instance.
- For an anonymous thread, this is its anonymous scope instance.

`X` is not contained in any subscope instance of its execution scope instance.

(amdgpu-syncscope)=

### Synchronization Scope

Any synchronizing operation `X` has a *synchronization scope* (or `syncscope`),
which defaults to *system scope* if not specified. If the specified `syncscope`
of `X` is smaller than the execution scope of `X`, then the `syncscope` of `X`
is its execution scope instead.

The *syncscope instance* of `X` is the instance of its `syncscope` that contains
`X`.

(amdgpu-av-scope)=

### A/V Scope

The *A/V scope* of an availability/visibility operation `X` is the scope at
which `X` makes writes available or visible:

- The A/V scope of a synchronizing operation is its `syncscope`, unless it is
  removed by `!{!"amdgcn-av", !"none"}` or specified otherwise.
- The A/V scope of other availability/visibility operations is specified
  explicitly (see {ref}`amdgpu-availability-visibility`).

Thus, the A/V scope is not always the same as the `syncscope` of a synchronizing
operation. For example, an atomic access to `addrspace(3)` has A/V scope
"lds-dma" regardless of its `syncscope`, and non-atomic operations such as
`av.store` have an A/V scope but no `syncscope`.

The *A/V scope instance* of `X` is the instance of its A/V scope that contains
`X`.

The symbolic string {ref}`"lds-dma"<amdgpu-lds-dma-scope>` maps to
"workgroup" or "cluster" scope, depending on the target.

(amdgpu-inclusive-scopes)=

### Inclusive Scopes

Two operations `X` and `Y` have *inclusive scopes* if the syncscope instance of
each contains the other.

Two operations `X` and `Y` have *inclusive A/V scopes* if the A/V scope instance
of each contains the other.

(amdgpu-availability-visibility)=

## Availability and Visibility

The AMDGPU memory model is built on top of the {ref}`amdgpu-happens-before`
order, which is very similar to the LLVM {ref}`happens-before<memmodel>` order.
But **amdgpu-happens-before by itself is not sufficient** to reason about memory
consistency. Additionally, the AMDGPU model uses *availability* and *visibility*
to describe how the effects of these operations propagate to other threads.

Availability determines how *far* the effect of a write has been forwarded in
the system relative to that write. Visibility determines how *close* the effect
of the same write has reached relative to an observer operation (typically a
read).

Consider a write `W` that *amdgpu-happens-before\<B\>* a read `R` from the same
byte `B`:

- `R` can potentially observe the effect of `W` **only if W is
  visible** to `R`.
- `W` can potentially be visible to `R` **only if W is first made
  available** to `R`.

:::{note}
We introduce new intrinsics because metadata cannot be used to express the
availability and visibility of ordinary
load/store operations, because the A/V scope is necessary for correctness. In a
hypothetical operation like this:

```llvm
store ptr addrspace(1) %ptr, <4 x i32> %value, !mmra !{!"amdgcn-av", !"workgroup"}
```

If the metadata is dropped or ignored, there is no guarantee that the store
will become available at the intended A/V scope. In implementation terms, the
store may be completed at a nearer cache than the one required for that A/V
scope. A corresponding *load-visible* that does not access the same near
cache will fail to observe this store.
:::

(amdgpu-store-available)=

### store-available

A *store-available* operation `X` writes data to the specified bytes, and
then propagates this effect up to the A/V scope instance `S` of `X` and also all
the subscope instances of `S` that contain `X`.

```llvm
@llvm.amdgcn.av.store.b<N>(%addr, %value, metadata !scope)
```

The `@llvm.amdgcn.av.store.b{8,16,32,64,128}` intrinsics perform a non-atomic
*store-available* operation on `%addr` with A/V scope `!scope`. See
{ref}`amdgpu-av-load-store` for details.

```llvm
store atomic ..., [syncscope("<target-scope>")]
atomicrmw    ..., [syncscope("<target-scope>")]
cmpxchg      ..., [syncscope("<target-scope>")]
```

An atomic instruction that stores to memory performs a *store-available*
operation whose A/V scope is its `syncscope`.

(amdgpu-load-visible)=

### load-visible

A *load-visible* operation `Y` retrieves the state of the specified bytes
from the A/V scope instance `S` of `Y`, and then loads the value at those
bytes. In addition, it makes the retrieved state visible to all subscope
instances of `S` that contain `Y`.

```llvm
%value = @llvm.amdgcn.av.load.b<N>(%addr, metadata !scope)
```

The `@llvm.amdgcn.av.load.b{8,16,32,64,128}` intrinsics perform a non-atomic
*load-visible* operation on `%addr` with A/V scope `!scope`. See
{ref}`amdgpu-av-load-store` for details.

```llvm
%value = load atomic ..., [syncscope("<target-scope>")]
%value = atomicrmw   ..., [syncscope("<target-scope>")]
%value = cmpxchg     ..., [syncscope("<target-scope>")]
```

An atomic instruction that reads from memory performs a *load-visible*
operation whose A/V scope is its `syncscope`.

### addrspace(3) Accesses

Any access to `addrspace(3)` (aka LDS or local) is always a *store-available* or
*load-visible* operation with A/V scope "lds-dma".

Any access to `addrspace(0)` (aka flat or generic) is always a
*store-available* or *load-visible* operation with A/V scope "lds-dma" if the
flat address resolves to `addrspace(3)`.

:::{note}
This is independent of the `syncscope` of an atomic access. For example, even if
a `store atomic` to `addrspace(3)` specifies a smaller `syncscope` such as
"wavefront", the effect of this write is made available at "lds-dma" scope.
However, any *make-available* or *make-visible* operation performed by the same
atomic instruction still has A/V scope equal to its `syncscope`.
:::

### volatile Accesses

```llvm
store volatile ..., ptr addrspace(N) %addr
%value = load volatile ..., ptr addrspace(N) %addr
```

A non-atomic `volatile` access is a *store-available* or *load-visible*
operation with the widest A/V scope supported by its address space:

- "system" scope for `addrspace(1)` (global) and `addrspace(0)` (generic), and
- "lds-dma" scope for `addrspace(3)` (local).

An `atomic volatile` access is not widened in this way. Its availability and
visibility remain limited to its `syncscope`, as described for atomic accesses
above.

:::{note}
The availability and visibility of volatile accesses is specific to AMDGPU, and
orthogonal to the {ref}`base semantics defined in LLVM IR<volatile>`. This fully
specifies the behavior that the {ref}`LLVM memory model<memmodel>` otherwise
leaves target-dependent for `volatile` accesses.
:::

(amdgpu-av-metadata)=

### !"amdgcn-av" metadata

```llvm
!mmra !{!"amdgcn-av", !"none"}
```

The presence of this metadata removes the ability of synchronizing operations to
establish availability and visibility, and essentially creates *non-av* synchronizing
operations.

For a synchronizing operation which itself accesses memory (e.g., `store atomic
release` or `load atomic acquire`), the metadata does not affect the
availability or the visibility of the access performed by the operation itself.
It only affects the synchronization of other memory accesses.

### make-available and make-visible

A *make-available* or *make-visible* operation propagates the state of specified
bytes from or to its A/V scope respectively.

When specified in its definition, a synchronizing operation is also a
*make-available* or *make-visible* operation on the candidate set of bytes that
it can synchronize.

```llvm
store atomic [syncscope("<target-scope>")] <ordering> [, !mmra !{!"amdgcn-av", !"none"}]
load atomic  [syncscope("<target-scope>")] <ordering> [, !mmra !{!"amdgcn-av", !"none"}]
atomicrmw    [syncscope("<target-scope>")] <ordering> [, !mmra !{!"amdgcn-av", !"none"}]
cmpxchg      [syncscope("<target-scope>")] <ordering> [, !mmra !{!"amdgcn-av", !"none"}]
fence        [syncscope("<target-scope>")] <ordering> [, !mmra !{!"amdgcn-av", !"none"}]
```

An `atomic` or `fence` instruction with at least `release` ordering performs a
*make-available* operation whose A/V scope is its `syncscope`, if it is not
marked as `!{!"amdgcn-av", !"none"}`.

An `atomic` or `fence` instruction with at least `acquire` ordering performs a
*make-visible* operation whose A/V scope is its `syncscope`, if it is not
marked as `!{!"amdgcn-av", !"none"}`.

```llvm
; This performs the following operations:
; - The atomic store with `syncscope("agent")`,
; - A store-available operation with A/V scope "agent" on `%ptr`,
; - A make-available operation with A/V scope "agent" that affects previous memory accesses.
store atomic syncscope("agent") release %ptr

; This performs the following operations:
; - The atomic store with `syncscope("agent")`,
; - A store-available operation with A/V scope "agent" on `%ptr`.
; Notably, it does not perform a make-available operation on other memory accesses.
store atomic syncscope("agent") release %ptr, !mmra !{!"amdgcn-av", !"none"}

; This performs the following operations:
; - The atomic load with `syncscope("wavefront")`,
; - A load-visible operation with A/V scope "workgroup" on `%lds_ptr` (because it accesses `addrspace(3)`),
; - A make-visible operation with A/V scope "wavefront" that affects subsequent memory accesses.
%val = load atomic ..., ptr addrspace(3) %lds_ptr syncscope("wavefront") acquire
```

## Ordering

(amdgpu-happens-before)=

### `amdgpu-happens-before<B>`

*amdgpu-happens-before\<B\>* is defined separately for each byte `B` in memory.

An operation `X` *amdgpu-happens-before\<B\>* an operation `Y` if:
- `X` is *program-ordered* before `Y` and `X` and `Y` each include byte `B` in
  their side-effects, or,
- `X` *synchronizes-with\<B\>* `Y`, or,
- There is an operation `Z` such that `X` *amdgpu-happens-before\<B\>* `Z`
  and `Z` *amdgpu-happens-before\<B\>* `Y`.

### Availability Operation

An operation `X` is an *availability operation* on a write `W` to a byte `B` if:

- `X` is `W` itself, and `W` is a *store-available* operation on `B`, or,
- `X` is a *make-available* operation on `B`, the A/V scope instance of `X`
  contains `W`, and:
  - `W` is *program-ordered* before `X`, or,
  - There is an availability operation `Z` on `W` to `B` such that:
    - `Z` *amdgpu-happens-before\<B\>* `X`, and,
    - The A/V scope instance of `Z` contains `X`.

Then `X` makes the effect of `W` on `B` available in the A/V scope instance `S`
of `X` and every subscope instance of `S` that also contains `W`.

### Visibility Operation

An operation `Y` is a *visibility operation* on a write `W` to a byte `B` if `Y`
is a *load-visible* or *make-visible* operation on `B`, and there exists an
operation `X` such that:

- `X` *amdgpu-happens-before\<B\>* `Y`, and,
- `X` makes the effect of `W` on `B` available or visible in a scope instance
  `S` that contains `Y`, and,
- The A/V scope instance of `Y` contains `S`.

Then `Y` makes the effect of `W` on `B` visible in `S` and every subscope
instance of `S` that contains `Y`.

[Informational note --- The "{ref}`contains<amdgpu-subscopes>`" relation is
reflexive over scope instances.]

(amdgpu-location-order)=

### `location-order<B>`

Location order is defined separately for each byte `B` in memory.

A read `R` to a byte `B` is *location-ordered* before an access `Y` to `B` if it
*amdgpu-happens-before\<B\>* `Y`.

A write `W` to a byte `B` is *location-ordered* before an access `Y` to `B` if
`W` is program-ordered before `Y`.

A write `W` to a byte `B` is *location-ordered* before a write `W1` to `B` if
there exists an availability operation `Z` on `W` to `B` such that:

- `Z` *amdgpu-happens-before\<B\>* `W1`, and,
- `Z` makes `W` available in a scope instance that contains `W1`.

A write `W` to a byte `B` is *location-ordered* before a read `Y` to `B` if
there exists a visibility operation `Z` on write `W` to `B` such that:

- `Z` is `Y` itself, or,
- `Z` is *program-ordered* before `Y`.

The AMDGPU memory model overrides the definition of each byte in the
{ref}`LLVM memory model<memmodel>` as follows.

Every (defined) read operation `R` reads a series of bytes written by
(defined) write operations. Each initialized global is assumed to have an
initial *system scoped* atomic write operation that is *location-ordered* before
any other read or write to that same byte.

For each byte `B` of a read `R`, `R` may see any write to `B`, except:

- If a write `W1` is *location-ordered* before a write `W2`, and `W2` is
  *location-ordered* before a read `R`, then `R` may not see `W1`.
- If a read `R` is *location-ordered* before a write `W3`, then `R` may not see
  `W3`.

The value returned by `R` is then defined as follows:

- If no write is *location-ordered* before a read `R`, then `R` returns
  `undef`.
- Otherwise if the set consisting of `R` and all writes that `R` may see
  contains only atomic operations with inclusive scopes that all access the
  exact same set of bytes, then `R` returns the value written by one of those
  writes.
- Otherwise, if `R` may see some write that is not *location-ordered* before
  `R`, then `R` returns `undef`.
- Otherwise, if `R` may see exactly one write `W`, then `R` returns the
  value written by `W`.
- Otherwise, `R` returns `undef`.

## Properties

:::{tip}
This section is informational.
:::

The following properties follow from the definitions above:

1. **amdgpu-happens-before is necessary for location-order, except for initial writes.**
   An access `X` is *location-ordered* before an access `Y` (on byte `B`) only
   if `X` is the initial write of an initialized global or `X`
   *amdgpu-happens-before\<B\>* `Y`.
   For accesses other than initial writes, this follows from the definition of
   location-order, availability, and visibility operations, which always
   require an *amdgpu-happens-before\<B\>* link with the preceding operation in
   the chain.
2. **A write cannot be made available in a scope instance that does not contain it.** The
   definition of an availability operation `X` requires that the A/V scope
   instance of `X` contains `W`. The operation makes `W` available in that scope
   instance and only those subscope instances that also contain `W`.
   Availability therefore cannot reach a scope instance that excludes `W`.
3. **Visibility is bounded by availability.** When a write is available in a
   scope instance, it can be made visible in that scope instance by a visibility
   operation with the corresponding A/V scope. Subsequent *make-visible* operations
   make that write visible into narrower scope instances towards the observer.
4. **A write can be made visible in a scope instance that does not contain it.**
   The definition of a *visibility operation* anchors scope instances to the
   observer (`Y`), not to the original write. The only precondition is that the
   write must already be visible or available in the A/V scope instance `S` of
   `Y` or a subscope instance of `S` that contains `Y`.
5. **Availability and visibility chains.** For a write `W` to be visible to a
   read `R` anywhere in the system, the sufficient condition is a chain of
   *amdgpu-happens-before* edges that include availability and visibility
   operations with inclusive A/V scopes. It is not necessary that `W` and `R`
   themselves have inclusive A/V scopes. Intermediate operations can bridge
   scope gaps that the endpoints cannot satisfy directly. Such a chain passes
   through at least one availability operation and at least one visibility
   operation with inclusive A/V scopes, such that the A/V scope instances of
   both contain `W` and `R`.

(amdgpu-memmodel-temporal-hints)=

## Temporal Hints

`!nontemporal` on a memory access is a *temporal hint*: the accessed data is
not expected to be reused soon, so the implementation may avoid retaining it in
caches.

A temporal hint does not change the value, atomicity, ordering, syncscope, A/V
scope, availability or visibility of an access, and may be dropped. The A/V
scope selects the cache level at which an access completes; the temporal hint
only controls whether the caches retain the data. The two are independent.

:::{note}
The AMDGPU backend currently ignores `!nontemporal` on `atomicrmw` and
`cmpxchg`.
:::

## Comparison of Ordering Relations

[This section is informational.]

```{list-table}
:header-rows: 1
:widths: 25 20 30 25

   * - Purpose
     - C++
     - Vulkan
     - AMDGPU
   * - Intra-thread ordering
     - sequenced-before<br>(transitive)
     - program-order<br>(transitive)
     - program-order<br>(transitive)
   * - Inter-thread synchronization
     - synchronizes-with
     - synchronizes-with
     - synchronizes-with\<B\>
   * - Transitive inter-thread ordering
     - happens-before
     - inter-thread-happens-before\<SC\>
     - amdgpu-happens-before\<B\>
   * - Basis for visibility
     - happens-before<br>(transitive)
     - happens-before<br>(**not** transitive)
     - amdgpu-happens-before\<B\><br>(transitive)
   * - Visibility
     - happens-before
     - location-order
     - location-order\<B\>
```

The above table lines up roughly equivalent ordering relations across the
C++, Vulkan, and AMDGPU memory models.

- In C++, *happens-before* is transitive and serves directly as the basis of
  *visible side effects*.
- In Vulkan, the non-transitive *happens-before* serves as the basis of
  *location-order*.
- In AMDGPU, the transitive, per-byte *amdgpu-happens-before* serves as the
  basis of *location-order*.

The LLVM *happens-before* order implements *location-order* since it includes
every *amdgpu-happens-before\<B\>* and the LLVM atomics and fences are
*make-available* and *make-visible* operations by default. Thus, there exists a
safe-by-default implementation that produces executions that are valid in both
models.

(amdgcn-av-vulkan)=

## The Vulkan Memory Model

[This section is informational.]

The AMDGPU memory model draws heavily on the Vulkan memory model. In
particular, the following instructions play similar roles:

```{list-table}
:header-rows: 1
:widths: 25 20 55

   * - LLVM
     - SPIRV
     - Available/Visible Semantics
   * - `load`
     - `OpLoad NonPrivatePointer`
     - \-
   * - `load-visible`
     - `OpLoad NonPrivatePointer`
     - `MakePointerVisible`
   * - `store`
     - `OpStore NonPrivatePointer`
     - \-
   * - `store-available`
     - `OpStore NonPrivatePointer`
     - `MakePointerAvailable`
   * - `load atomic`
     - `OpAtomicLoad`
     - `MakePointerVisible`. Also `MakeVisible` when order is at least `acquire`.
   * - `load atomic`<br>`!{!"amdgcn-av", !"none"}`
     - `OpAtomicLoad`
     - `MakePointerVisible`
   * - `store atomic`
     - `OpAtomicStore`
     - `MakePointerAvailable`. Also `MakeAvailable` when order is at least `release`.
   * - `store atomic`<br>`!{!"amdgcn-av", !"none"}`
     - `OpAtomicStore`
     - `MakePointerAvailable`
   * - `fence`
     - `OpMemoryBarrier`
     - `MakeAvailable` when order is at least `release`, and `MakeVisible` when order is at least `acquire`.
   * - `fence`<br>`!{!"amdgcn-av", !"none"}`
     - `OpMemoryBarrier`
     - \-
```

:::{note}
The above table is representative only, and does not aim to be exhaustive. In
particular, it does not list composite atomic operations like `rmw` and
`cmpxchg`. The ordering and semantics of these operations can be determined
by combining suitable rules such as:

- "`MakeAvailable` if the order is at least `release`, and the operation
  performs a store",
- "Only if it is not marked as `!{!"amdgcn-av", !"none"}`", etc.
:::

The AMDGPU memory model aims to implement Vulkan's synchronization and
availability/visibility mechanisms, subject to the ordering difference described
below.

1. LLVM fence/atomic ordering operations have `MakeAvailable` / `MakeVisible`
   semantics by default, thus satisfying the availability and visibility chains
   required in Vulkan.
2. The AMDGPU memory model described here makes it possible to opt-out of the
   default `MakeAvailable` and `MakeVisible` semantics, and instead specify it
   on select places including the new *load-visible* and *store-available*
   operations. This expands the subset of the Vulkan memory model that can now
   be expressed in LLVM IR.

### Difference with Vulkan

Vulkan constructs *happens-before* as the union of *program-order* and
*inter-thread-happens-before*. The latter is parameterized over a set of storage
classes, but its union over all possible sets is included in *happens-before*.
This allows a synchronization in one storage class to establish *location-order*
between endpoints that access a different storage class.

AMDGPU instead defines *amdgpu-happens-before\<B\>* as the per-byte transitive
closure of *program-order* restricted to `B` and *synchronizes-with\<B\>*.
*location-order\<B\>* is also per byte, and depends on this
*amdgpu-happens-before\<B\>*. Thus the AMDGPU *location-order* cannot relate
operations on one byte using an *amdgpu-happens-before* relation between
operations on a different byte.
