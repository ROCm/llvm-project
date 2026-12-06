# AMDGPU memory model: scope redesign notes

Working notes for an ongoing design discussion. Nothing in `llvm/docs` has been
edited. The discussion is text only, presented as if it were slides for
approval.

## How to continue

1. Do not edit the docs until the model is approved. Ask before any edit, then
   make small hunks one at a time.
2. Present the model in assertive statements, as if it stood by itself. Do not
   describe what changed.
3. Use one numbering sequence. Sections 1 to 8 are the model. Discrepancies
   keep their D-numbers for the whole discussion, so closed ones leave gaps.
4. Never write a bare "scope" where a role is meant. Write "execution scope",
   "syncscope" or "A/V scope". Bare "scope" is only for the kind itself, e.g.
   the "workgroup" scope.
5. Line references are against commit `a9060d2f7e7e`. The docs are unchanged
   since `f90cd61934b1`.

## Files

- `llvm/docs/AMDGPUMemoryModel.md`
- `llvm/docs/AMDGPUDMAOperations.md`
- `llvm/docs/AMDGPUAsyncOperations.md` (barrier sequence at line 129)
- `llvm/docs/AMDGPUUsage.md` (barrier synchronization at line 8842)

## The three inconsistencies being fixed

- **P1.** A make-visible operation X makes a write W visible in a scope
  instance S and in the subscope instances of S that contain X. But scope
  instances are sets of operations, so "visible in S" reads as visible in every
  subset of S, whether or not it contains X.
- **P2.** The expansion of a DMA operation lives in its "lds-dma" instance,
  which may be "cluster" on GFX1250. The store-available to LDS performed by a
  global-to-lds operation is available at "workgroup", which is smaller. This
  violates property 2 ("a write cannot be made available in a scope that does
  not contain it"). The link between containment and availability must be
  relaxed.
- **P3.** A DMA operation should expand in its own "lds-dma" scope instance,
  which is contained in "cluster" on GFX1250 or "singlethread" on GFX9, as if
  the DMA operation were its own thread.

## Decisions made so far

1. There are three scope roles per operation: execution scope, syncscope and
   A/V scope.
2. Scope instances remain sets, and containment follows sets. Scope instances
   are additionally boundaries for availability and visibility. Do not describe
   scope instances as tree nodes; that only hides the set.
3. Well-formedness rules are wanted, so that the compiler can tell a user
   statically that an instruction does not do what they expect. An ill-formed
   operation is not merely inert.
4. A synchronizing operation is always in the syncscope instance it specifies.
   When a DMA operation is supplied a barrier, it separately initiates the
   barrier sequence in "workgroup" scope, with a synchronizes-with from
   `dma_end<D>` to the start of that sequence.
5. The syncscope instance of the barrier fence is the "workgroup" instance
   where the barrier is reachable. It is not defined by the launching thread.
6. The A/V scope instance of a store-available or load-visible is defined by
   each operation. This is a definition, not a well-formedness constraint.
7. The A/V scope of the DMA global access is `max(S, "lds-dma")`, which always
   encloses the access. The DMA syntax must not force the user to write
   `";lds-dma"`.
8. The make-available, in the user's words: X "takes a scope argument S and
   ensures that every write W that is available at a scope instance S' that
   contains X is made available at any subscope instance of S that contains S',
   including the subscope instance of S that contains X itself."
9. Barriers synchronize all bytes, including a barrier queued as part of a DMA
   operation. The filtering on DMA bytes applies only to the DMA itself.
   Observing the writes of a DMA operation must never be sufficient to
   establish happens-before for bytes that the DMA operation did not access.
10. "lds-dma" names the scope instance that a thread shares with its DMA
    operations: "singlethread" on GFX9 and "cluster" on GFX1250. The set of
    operations executed by one DMA operation has no scope name.
11. A plain write is a store-available that specifies its own execution scope.
    A plain read is a load-visible that specifies its own execution scope.
12. The model has no notion of where an operation "acts" other than its
    execution scope instance. Such a notion is artificial and breaks the clean
    meaning of an execution scope.
13. Write-write *location-order* does not ask where the second write is. It
    compares where the two writes are available.

## Alternatives already rejected

1. Scope instances as nodes of a tree with "contains" meaning "is an
   ancestor". Rejected by decision 2.
2. A fallback rule that resolves a non-enclosing scope to the initiating
   thread's instance. Superseded by decisions 4 to 6.
3. Keeping a non-enclosing make-available expressible but inert. Rejected by
   decision 3.
4. Diagnosing a bare `S` on a DMA instruction that is smaller than "lds-dma".
   Rejected by decision 7.
5. Allowing a synchronizing operation to be outside its syncscope instance, so
   that the barrier fence and arrival could stay in the DMA sequence. Inclusive
   scopes then need a position for the operation that is not its execution
   scope instance; see 10 and 11. Rejected by decisions 4 and 12.
6. Raising the DMA barrier fence to `syncscope("cluster")`. A thread's
   `fence syncscope("workgroup") acquire` would not contain it, so the two
   would not have inclusive scopes.
7. Placing the DMA sequence inside a "workgroup" instance on GFX1250. A write
   available only at the "workgroup" instance would then be on the A/V path of
   the DMA global load, although the DMA engine bypasses the WGP cache.
8. Using "lds-dma" as the name of a per-DMA scope instance, with a separate
   construction for the instance shared with the thread. Rejected by
   decision 10.
9. A separate make-available case for writes that are *program-ordered* before
   it. Superseded by decision 11.
10. Defining inclusive scopes by comparing the two specified instances with
    each other. For an "agent" fence and a "workgroup" fence:

    | Case | Current rule | Each includes the other's | One includes the other's |
    |---|---|---|---|
    | same workgroup | inclusive | not inclusive | inclusive |
    | different workgroups | not inclusive | not inclusive | inclusive |

11. A rule that an operation "acts at" its execution scope instance, or at
    its specified instance when that does not contain it. Rejected by
    decision 12.
12. Write-write *location-order* worded as "available at an instance that
    contains `W1` or is `A(W1)`". It is "acts at" inlined. Rejected by
    decision 13.
13. Executing the DMA LDS access in the "workgroup" instance, like the barrier
    sequence. One DMA sequence would then execute in two scope instances, and
    it cannot be split because the loaded value flows from one access to the
    other. Not chosen.

## The model

Notation: `E(X)` is the execution scope instance of an operation `X`, and
`A(X)` is its A/V scope instance.

### 1. Scopes

- **1.1** A scope instance is a set of operations. Every operation is in at
  least one instance, two instances of the same scope are disjoint, and if two
  instances intersect then one contains the other.
- **1.2** An instance contains an operation by membership and contains another
  instance by subset. A scope *encloses* `X` if one of its instances contains
  `X`.
- **1.3** The scopes are system, "agent", "cluster", "workgroup", "wavefront"
  and "singlethread".
- **1.4** "lds-dma" is "singlethread" on GFX9 and "cluster" on GFX1250.
  `"<scope>;lds-dma"` is the larger of the two scopes.
- **1.5** The *DMA sequence* of a DMA dynamic instance `D` is the set of
  operations that `D` executes, from `dma_start<D>` to `dma_end<D>`, related by
  *program-order*. It is not a scope instance.
- **1.6** Every operation in the DMA sequence of `D` is contained in the
  initiating thread's "lds-dma" scope instance and in no smaller scope
  instance.

### 2. Scope roles

- **2.1** *Execution scope instance*: `E(X)` is the smallest scope instance
  that contains `X`. No IR argument names it. It is the "singlethread" instance
  for an operation performed by a thread, the initiating thread's "lds-dma"
  instance for an operation in a DMA sequence, and a "workgroup" instance for
  an operation in a barrier sequence.
- **2.2** *Syncscope instance*: the instance of the scope named by the
  syncscope argument that contains `X`. It governs atomicity and inclusive
  scopes.
- **2.3** *A/V scope instance*: `A(X)` is the instance at which `X` makes
  writes available, or from which it makes them visible. It is defined by each
  operation.
- **2.4** For a make-available or make-visible operation, `A(X)` is the
  instance of its A/V scope that contains `X`.
- **2.5** For a store-available or load-visible operation, `A(X)` is the
  instance of its A/V scope that contains `X`, unless the operation's
  definition names another instance.
- **2.6** A plain write `W` is a store-available with `A(W) = E(W)`. A plain
  read `R` is a load-visible with `A(R) = E(R)`.
- **2.7** The A/V scope is named by the A/V scope argument of `av.load`,
  `av.store` and DMA instructions. For atomics and fences it is named by the
  syncscope argument, with the exceptions for `addrspace(3)`, `volatile` and
  `amdgcn-av none`.

| Operation | Execution scope | Syncscope instance | A/V scope instance |
|---|---|---|---|
| plain load/store | "singlethread" | none | its execution scope instance |
| `av.load`, `av.store`, non-atomic volatile | "singlethread" | none | named A/V scope |
| atomic access | "singlethread" | its syncscope argument | its syncscope argument ("workgroup" for LDS) |
| fence | "singlethread" | its syncscope argument | its syncscope argument; none if `amdgcn-av none` |
| DMA global access | "lds-dma" | none | `max(S, "lds-dma")` |
| DMA LDS access | "lds-dma" | none | "workgroup" instance where the LDS bytes are reachable |
| barrier sequence fence | "workgroup" | its syncscope argument ("workgroup") | none (non-av) |

### 3. Boundaries

- **3.1** Each scope instance is a boundary for availability and visibility. A
  write `W` to a byte `B` is available or visible *at* a scope instance.
- **3.2** That state belongs to the boundary. It implies nothing about subsets
  of the instance or about the operations in it.
- **3.3** Availability records how far a write has travelled outward from the
  writer. Visibility records how far it has travelled inward toward an
  observer.

### 4. Availability and visibility operations

- **4.1** A store-available `X` makes its write available at `A(X)` and at
  every `I` with `X ∈ I ⊆ A(X)`.
- **4.2** A make-available `X` on `B` acts on every write `W` to `B` that an
  availability operation `Z` made available at some `S'` containing `X`, where
  `Z` *amdgpu-happens-before\<B\>* `X`. It makes `W` available at every `I`
  with `S' ⊆ I ⊆ A(X)`.
- **4.3** An *availability operation* on `W` is `W` itself, or a
  make-available to which 4.2 applies.
- **4.4** A load-visible or make-visible `Y` on `B` is a *visibility operation*
  on `W` if some `X` *amdgpu-happens-before\<B\>* `Y` and `X` made `W`
  available or visible at an instance `S` that is `A(Y)` or satisfies
  `Y ∈ S ⊆ A(Y)`. `Y` then makes `W` visible at `S` and at every `I` with
  `Y ∈ I ⊆ S`.

### 5. Location order

- **5.1** A read `R` is *location-ordered* before an access `Y` if `R`
  *amdgpu-happens-before\<B\>* `Y`.
- **5.2** A write `W` is *location-ordered* before a write `W1` if an
  availability operation `Z` on `W` *amdgpu-happens-before\<B\>* `W1`, and `Z`
  made `W` available at an instance that includes an instance at which `W1` is
  available.
- **5.3** A write `W` is *location-ordered* before a read `R` if `R` is a
  visibility operation on `W`.
- **5.4** Two operations have *inclusive scopes* if the syncscope instance of
  each contains the other.
- **5.5** Two operations have *inclusive A/V scopes* if the A/V scope instance
  of each includes an instance at which the other can make a write available
  or visible.
- **5.6** Which writes a read may see, and the value it returns, follow from
  *location-order* and inclusive scopes.

### 6. Well-formedness

- **6.1** A make-available or make-visible operation is enclosed by its A/V
  scope.
- **6.2** A synchronizing operation is enclosed by its syncscope.
- **6.3** Both are checked statically, by comparing a scope name with the
  scopes that enclose the operation's execution scope on the target.

| Execution scope | Enclosing scopes on GFX9 | Enclosing scopes on GFX1250 |
|---|---|---|
| "singlethread" | "singlethread" and larger | "singlethread" and larger |
| "lds-dma" | "singlethread" and larger | "cluster" and larger |
| "workgroup" | "workgroup" and larger | "workgroup" and larger |

### 7. DMA operations

- **7.1** The DMA sequence of `D` is, in *program-order*: `dma_start<D>`, a
  load-visible on each source byte, a store-available on each destination byte,
  and `dma_end<D>`.
- **7.2** The A/V scope of the global access is `max(S, "lds-dma")`, where `S`
  is the A/V scope argument of `D` and defaults to "lds-dma". Its A/V scope
  instance is the initiating thread's instance of that scope, which contains
  the access on every target.
- **7.3** The A/V scope of the LDS access is "workgroup". Its A/V scope
  instance is the "workgroup" instance where the accessed LDS bytes are
  reachable. On GFX1250 this instance does not contain the access.
- **7.4** When a barrier is specified, `D` also initiates a *barrier sequence*:
  a non-av `fence syncscope("workgroup") release`, then the barrier arrival.
  It executes in the "workgroup" instance where the barrier is reachable, and
  is not part of the DMA sequence. The fence synchronizes all bytes.
- **7.5** `dma_start<D>` and `dma_end<D>` include only the bytes accessed by
  `D`. For each byte `B` accessed by `D`, `D` *synchronizes-with\<B\>*
  `dma_start<D>`, and `dma_end<D>` *synchronizes-with\<B\>* the start of the
  barrier sequence.
- **7.6** Completion is tracked on the end of the barrier sequence when there
  is one, and on `dma_end<D>` otherwise.

### 8. Properties

- **8.1** Availability moves outward only, and covers every boundary between
  its start and `A(X)`.
- **8.2** A make-available acts only on writes that are already available at a
  boundary that contains it. Every write by its own thread is such a write.
- **8.3** Visibility moves inward only, toward the operation that performs it.
  A read observes a write only through a boundary on its own path.
- **8.4** Only a store-available or load-visible can act at a boundary that
  does not contain it, and only at `A(X)`. Its definition must state the direct
  hardware path. The DMA LDS access on GFX1250 is the only such operation.
- **8.5** Synchronization only adds ordering edges. All movement of data goes
  through section 4.
- **8.6** Within a thread, a write that is *program-ordered* before an access
  to the same byte is *location-ordered* before it. This follows from 2.6, 5.2
  and 5.3.
- **8.7** The only edge from `D` into its barrier sequence starts at
  `dma_end<D>`, which includes only the bytes accessed by `D`. Observing the
  writes of `D` therefore never establishes *amdgpu-happens-before* for other
  bytes.
- **8.8** On GFX9, a thread's plain accesses and its DMA sequences specify the
  same "singlethread" instance, so a DMA operation is coherent with its
  initiating thread once the ordering in 7.5 and 7.6 is in place. On GFX1250 it
  is not: the plain access specifies "singlethread" and the DMA global access
  specifies "cluster".

## Discrepancies

Closed: D1 (decision 4: the barrier arrival is a separately initiated
sequence, and P3 covers the data transfer), D2 (decision 9), D4 and D5
(decision 11), D7 (decision 13 and rule 5.2), D11 (the DMA barrier sequence is
the one at `AMDGPUAsyncOperations.md:129`).

- **D3. The DMA sequence is not a scope instance.** P3 therefore holds as "its
  own *program-order*", not "its own scope instance". On GFX9 a DMA sequence
  shares its execution scope instance with its thread, and on GFX1250 all DMA
  sequences in a cluster share one. The alternative is an anonymous scope whose
  instances are the DMA sequences; it gives the same observable results at the
  cost of a nameless seventh scope. Awaiting approval.
- **D6. Rules 6.1 and 6.2 cannot be violated by any instruction in today's
  IR.** Every thread-performed operation is enclosed by every scope it can
  name, and 7.2 always encloses. The static diagnostic has no case to fire on.
- **D8. The anchoring in 7.3 is a proposal.** The alternative is the
  initiating thread's "workgroup" instance. They coincide on current hardware.
- **D9. On GFX9, a "singlethread" instance contains operations its thread does
  not perform.** By 1.6, the DMA sequence is inside it. This is what produces
  8.8, but it departs from the LLVM definition of "singlethread".
- **D10. Rule 4.4 may promise too much for a wider load-visible.** A thread
  can make `W` visible at its own instance with a "workgroup" load-visible,
  and then issue an "agent" load-visible on the same byte. 4.4 makes the second
  read a visibility operation on `W` although `W` is not available at the
  "agent" instance. The same holds in the current document. Not checked against
  the hardware.
- **D12. Rule 7.6 is a proposal.** With a barrier, the asyncmark could instead
  track `dma_end<D>` and leave the arrival to the barrier wait. Not yet
  discussed.

## Open decisions

1. D3: accept the DMA sequence form, or use an anonymous scope?
2. D8: anchor the LDS access on the LDS bytes or on the initiating thread?
3. D12: what does the asyncmark track when a barrier is specified?

## Scenarios checked by hand

None of these was checked mechanically.

1. GFX1250, same thread: `av.store` at "lds-dma" makes `W` available at the
   "cluster" instance. The DMA global load has `A(Y)` = that instance, so 4.4
   applies.
2. GFX1250, same workgroup: `av.store` at "workgroup" by one thread, default
   DMA load by another. `W` is available only at the "workgroup" instance,
   which is not on the load's path. Not visible, as intended.
3. Handoff, `av.store("workgroup;lds-dma")` to a DMA load with `S` =
   "workgroup": both are "workgroup" on GFX9 and "cluster" on GFX1250.
4. Handoff, DMA store with `S` = "workgroup" to `av.load("workgroup;lds-dma")`:
   same scopes, 4.4 applies.
5. GFX1250, a thread's LDS store followed by a DMA LDS store to the same byte:
   5.2 holds because both stores are available at the "workgroup" instance.
6. GFX1250, LDS load of an lds-to-global operation: 4.4 holds with `S = A(Y)`.
7. GFX9, plain global store followed by a DMA load from the same thread: the
   load is a visibility operation on the store, because both specify the
   "singlethread" instance. GFX9 has no DMA store to global memory, so the
   reverse direction of 8.8 applies only to a target that has one and maps
   "lds-dma" to "singlethread".
8. GFX1250, plain global store followed by a DMA load from the same thread:
   not *location-ordered*, because the store is available only at the
   "singlethread" instance.
9. Thread-only equivalence of 4.2 with the current rule: a "workgroup" release
   by T1 followed by an "agent" release by T2 in the same workgroup makes `W`
   available at the "agent", "cluster" and "workgroup" instances. A "workgroup"
   release by T2 in a different workgroup makes nothing available. A plain
   store followed by a release fence in the same thread is covered because the
   store is available at its own "singlethread" instance.
10. Thread-only equivalence of 5.2 and 5.3 with the current rules: the
    *program-order* rule and the "visibility operation *program-ordered*
    before the read" rule both follow, because every read is a load-visible
    whose path includes its own "singlethread" instance.
11. Equivalence of 5.2 with "contains `W1`" for a write inside its A/V scope
    instance: by 4.1 the write is available at its execution scope instance,
    which is the smallest instance containing it, so an instance includes one
    at which `W1` is available exactly when it contains `W1`.
12. A plain store over a value made available elsewhere: T1 stores `W` and
    releases at "agent". T2, in another workgroup, does a non-av acquire and
    then a plain store `W1`. `W` is available at the "agent" instance, which
    includes T2's "singlethread" instance where `W1` is available. So `W` is
    *location-ordered* before `W1`, and a later read by T2 returns `W1`.
13. The barrier sequence fence is in a "workgroup" instance, so it has
    inclusive scopes with a thread's fence exactly as a thread's "workgroup"
    fence would.

## Where the edits would land once approved

1. `AMDGPUMemoryModel.md:119` Scopes: sections 1 and 3.
2. `AMDGPUMemoryModel.md:179` Execution Scope and `:192` A/V Scope: section 2.
   The sentence at `:190` and the clamp at `:205` go away.
3. `AMDGPUMemoryModel.md:213` Inclusive Scopes: 5.5. The inclusive scopes
   sentence at `:217` already matches 5.4.
4. `AMDGPUMemoryModel.md:262` store-available and `:290` load-visible: 2.6,
   4.1 and 4.4.
5. `AMDGPUMemoryModel.md:424` Availability Operation and `:441` Visibility
   Operation: 4.2 to 4.4.
6. `AMDGPUMemoryModel.md:461` location-order: 5.1 to 5.3. The *program-order*
   rule at `:468` becomes property 8.6.
7. `AMDGPUMemoryModel.md:514` Properties: section 8.
8. A new well-formedness section in `AMDGPUMemoryModel.md`: section 6.
9. `AMDGPUDMAOperations.md:241` The "lds-dma" Scope, `:272` Effect on
   Inclusive A/V Scopes, `:384` coherence note, `:530` AMDGPU DMA Memory Model:
   sections 1 and 7, and 8.8.
10. `AMDGPUDMAOperations.md:593` says the candidate set of the barrier fence is
    only the DMA bytes. It contradicts decision 9 and is removed.
11. `AMDGPUDMAOperations.md:543` and the two expansions at `:562` and `:575`:
    the fence and barrier arrival move out of the DMA sequence, per 7.4 and
    7.5.
12. `AMDGPUAsyncOperations.md:129` barrier sequence: also initiated by a DMA
    operation that is supplied a barrier, anchored on the barrier per
    decision 5.
