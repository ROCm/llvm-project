# AMDGPU memory model: scope redesign notes

Working notes for an ongoing design discussion. Nothing in `llvm/docs` has been
edited. The discussion is text only, presented as if it were slides for
approval.

## How to continue

1. Do not edit the docs until the model is approved. Ask before any edit, then
   make small hunks one at a time.
2. Present the model in assertive statements, as if it stood by itself. Do not
   describe what changed.
3. Use one numbering sequence. Sections 1 to 8 are the model, D1 to D10 are the
   remaining discrepancies.
4. Never write a bare "scope" where a role is meant. Write "execution scope",
   "syncscope" or "A/V scope". Bare "scope" is only for the kind itself, e.g.
   the "workgroup" scope.
5. Line references are against commit `f90cd61934b1` ("wip").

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
2. Scope instances remain sets. Containment and syncscopes follow sets. Scope
   instances are additionally boundaries for availability and visibility. Do
   not describe scope instances as tree nodes; that only hides the set.
3. Well-formedness rules are wanted, so that the compiler can tell a user
   statically that an instruction does not do what they expect. An ill-formed
   operation is not merely inert.
4. A synchronizing operation is always enclosed by its syncscope, with no
   exception for DMA.
5. The syncscope instance of the DMA barrier fence is the "workgroup" instance
   where the barrier is reachable. It is not defined by the launching thread.
6. The A/V scope instance of a store-available or load-visible is defined by
   each operation. This is a definition, not a well-formedness constraint.
7. The A/V scope of the DMA global access is `max(S, "lds-dma")`, which always
   encloses the access. The DMA syntax must not force the user to write
   `";lds-dma"`.
8. The hypothetical make-available, in the user's words: X "takes a scope
   argument S and ensures that every write W that is available at a scope
   instance S' that contains X is made available at any subscope instance of S
   that contains S', including the subscope instance of S that contains X
   itself."

## Alternatives already rejected

1. Scope instances as nodes of a tree with "contains" meaning "is an
   ancestor". Rejected by decision 2.
2. A fallback rule that resolves a non-enclosing scope to the initiating
   thread's instance. Superseded by decisions 5 and 6.
3. Keeping a non-enclosing make-available expressible but inert. Rejected by
   decision 3.
4. Diagnosing a bare `S` on a DMA instruction that is smaller than "lds-dma".
   Rejected by decision 7.
5. An exception that lets the DMA barrier fence have a syncscope instance that
   does not contain it. Rejected by decision 4.
6. Raising the DMA barrier fence to `syncscope("cluster")`. A thread's
   `fence syncscope("workgroup") acquire` would not contain it, so the two
   would not have inclusive scopes.
7. Placing `L(D)` inside a "workgroup" instance on GFX1250. A write available
   only at the "workgroup" instance would then be on the A/V path of the DMA
   global load, although the DMA engine bypasses the WGP cache.

## The model

Notation: `E(X)` is the execution scope instance of an operation `X`, `A(X)` is
its A/V scope instance, and `L(D)` is the "lds-dma" instance of a DMA dynamic
instance `D`.

### 1. Scopes

- **1.1** A scope instance is a set of operations. Every operation is in at
  least one instance, two instances of the same scope are disjoint, and if two
  instances intersect then one contains the other.
- **1.2** An instance contains an operation by membership and contains another
  instance by subset. A scope *encloses* `X` if one of its instances contains
  `X`.
- **1.3** The scopes are system, "agent", "cluster", "workgroup", "wavefront",
  "singlethread" and "lds-dma".
- **1.4** Each DMA dynamic instance `D` has its own "lds-dma" instance `L(D)`,
  which contains the data transfer performed by `D`.
- **1.5** On GFX9, `L(D)` is a subset of the initiating thread's "singlethread"
  instance. On GFX1250, it is a subset of the initiating thread's "cluster"
  instance and is disjoint from every "workgroup" instance.

### 2. Three scope roles

- **2.1** *Execution scope instance*: `E(X)` is the smallest scope instance
  that contains `X`. No IR argument names it.
- **2.2** *Syncscope instance*: the instance of the scope named by the
  syncscope argument that contains `X`. It governs atomicity and inclusive
  scopes.
- **2.3** *A/V scope instance*: `A(X)` is the instance at which `X` makes
  writes available, or from which it makes them visible. Each operation defines
  its own.
- **2.4** For a make-available or make-visible operation, `A(X)` is the
  instance of its A/V scope that contains `X`.
- **2.5** For a store-available or load-visible operation, `A(X)` is the
  instance of its A/V scope that contains `X`, unless the operation's
  definition names another instance.
- **2.6** The A/V scope is named by the A/V scope argument of `av.load`,
  `av.store` and DMA instructions. For atomics and fences it is named by the
  syncscope argument, with the exceptions for `addrspace(3)`, `volatile` and
  `amdgcn-av none`.
- **2.7** In a syncscope or A/V scope argument, "lds-dma" resolves to
  "singlethread" on GFX9 and "cluster" on GFX1250. `"<scope>;lds-dma"` resolves
  to the larger of the two.

| Operation | Execution | Syncscope | A/V |
|---|---|---|---|
| plain load/store | thread | none | none |
| `av.load`, `av.store`, volatile | thread | none | named A/V scope |
| atomic access | thread | its syncscope argument | its syncscope argument ("workgroup" for LDS) |
| fence | thread | its syncscope argument | its syncscope argument; none if `amdgcn-av none` |
| DMA global access | `L(D)` | none | `max(S, "lds-dma")`, contains the access |
| DMA LDS access | `L(D)` | none | "workgroup" instance where the LDS bytes are reachable |
| DMA barrier fence | "workgroup" instance where the barrier is reachable | the same instance | none (non-av) |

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
- **4.2** A make-available `X` on `B` makes a write `W` to `B` available as
  follows:
  - **4.2.1** If `W` is *program-ordered* before `X`: at every `I` with
    `W ∈ I ⊆ A(X)`.
  - **4.2.2** If an availability operation `Z` on `W`
    *amdgpu-happens-before\<B\>* `X`, and `Z` made `W` available at some `S'`
    containing `X`: at every `I` with `S' ⊆ I ⊆ A(X)`.
- **4.3** An *availability operation* on `W` is `W` itself when it is a
  store-available, or a make-available to which 4.2.1 or 4.2.2 applies.
- **4.4** A load-visible or make-visible `Y` on `B` is a *visibility operation*
  on `W` if some `X` *amdgpu-happens-before\<B\>* `Y` and `X` made `W`
  available or visible at an instance `S` that is `A(Y)` or satisfies
  `Y ∈ S ⊆ A(Y)`. `Y` then makes `W` visible at `S` and at every `I` with
  `Y ∈ I ⊆ S`.

### 5. Location order

- **5.1** A read `R` is *location-ordered* before an access `Y` if `R`
  *amdgpu-happens-before\<B\>* `Y`.
- **5.2** A write `W` is *location-ordered* before an access `Y` if `W` is
  *program-ordered* before `Y`.
- **5.3** A write `W` is *location-ordered* before a write `W1` if an
  availability operation `Z` on `W` *amdgpu-happens-before\<B\>* `W1`, and `Z`
  made `W` available at an instance that contains `W1` or is `A(W1)`.
- **5.4** A write `W` is *location-ordered* before a read `R` if there is a
  visibility operation `Z` on `W` such that `Z` is `R`, or `Z` is
  *program-ordered* before `R` and made `W` visible at `E(R)`.
- **5.5** Two operations have *inclusive scopes* if the syncscope instance of
  each contains the other.
- **5.6** Two operations have *inclusive A/V scopes* if the A/V scope instance
  of each contains the other operation or is the other's A/V scope instance.
- **5.7** Which writes a read may see, and the value it returns, follow from
  *location-order* and inclusive scopes.

### 6. Well-formedness

- **6.1** A synchronizing operation is enclosed by its syncscope.
- **6.2** A make-available or make-visible operation is enclosed by its A/V
  scope.
- **6.3** Both are checked statically, by comparing a scope name with the
  scopes that enclose the operation's execution scope on the target.

| Execution scope | Enclosing scopes on GFX9 | Enclosing scopes on GFX1250 |
|---|---|---|
| "singlethread" | "singlethread" and larger | "singlethread" and larger |
| "lds-dma" | "lds-dma", "singlethread" and larger | "lds-dma", "cluster" and larger |

### 7. DMA operations

- **7.1** `L(D)` contains, in *program-order*: `dma_start<D>`, a load-visible
  on each source byte, a store-available on each destination byte, and
  `dma_end<D>`.
- **7.2** The A/V scope of the global access is `max(S, "lds-dma")`, where `S`
  is the A/V scope argument of `D` and defaults to "lds-dma". Its A/V scope
  instance contains the access on every target.
- **7.3** The A/V scope of the LDS access is "workgroup". Its A/V scope
  instance is the "workgroup" instance where the accessed LDS bytes are
  reachable. On GFX1250 this instance does not contain the access.
- **7.4** When a barrier is specified, a barrier sequence executes in the
  "workgroup" instance where the barrier is reachable: a non-av
  `fence syncscope("workgroup") release`, then the barrier arrival. That
  instance is both the execution scope instance and the syncscope instance of
  the fence.
- **7.5** `D` *synchronizes-with\<B\>* `dma_start<D>`, and `dma_end<D>`
  *synchronizes-with\<B\>* the start of the barrier sequence, for each byte `B`
  accessed by `D`.
- **7.6** Completion is tracked on the last operation: `dma_end<D>`, or the end
  of the barrier sequence when a barrier is specified.

### 8. Properties

- **8.1** Availability moves outward only, and covers every boundary between
  its start and `A(X)`.
- **8.2** A make-available acts only on writes that are *program-ordered*
  before it or already available at a boundary that contains it.
- **8.3** Visibility moves inward only, toward the operation that performs it.
  A later read benefits only if the write became visible at the read's own
  execution scope instance.
- **8.4** Only a store-available or load-visible can act at a boundary that
  does not contain it, and only at `A(X)`. Its definition must state the direct
  hardware path. The DMA LDS access on GFX1250 is the only such operation.
- **8.5** Synchronization only adds ordering edges. All movement of data goes
  through section 4.

## Remaining discrepancies

- **D1. The barrier arrival is outside `L(D)`.** 6.1 forces 7.4, which
  conflicts with P3. The split is not yet confirmed.
- **D2. The barrier sequence does not match the existing one.** The DMA fence
  synchronizes only the bytes accessed by `D`. The sequence at
  `AMDGPUAsyncOperations.md:140` synchronizes all bytes and is anchored on the
  initiating thread's "workgroup" instance. Reusing it needs a parameter for
  the candidate set and re-anchoring on the barrier.
- **D3. "lds-dma" names two things.** In 1.4 it is the scope whose instances
  are `L(D)`. In 2.7 and 7.2 it resolves to the scope enclosing `L(D)`. One
  needs a different name, or 2.7 must be an explicit resolution rule.
- **D4. Rule 4.2.1 is a separate case for writes that are not available
  anywhere.** The alternative is to say every write is available at its own
  execution scope instance, which folds 4.2.1 into 4.2.2. Not yet chosen.
- **D5. The model does not derive GFX9 coherence.** The note at
  `AMDGPUDMAOperations.md:384` says DMA operations are coherent with their
  initiating thread, yet the model still requires `av.store` and `av.load`.
  The alternative in D4 closes the store-to-DMA-load direction only.
- **D6. Rules 6.1 and 6.2 cannot be violated by any instruction in today's
  IR.** Every thread-performed operation is enclosed by every scope it can
  name, and 7.2 always encloses. The static diagnostic has no case to fire on
  until an instruction can name a scope for an operation in `L(D)`.
- **D7. Rules 5.3 and 5.6 each carry an "or is the A/V scope instance"
  clause.** It exists only for the DMA LDS access on GFX1250.
- **D8. The anchoring in 7.3 is a proposal.** The alternative is the
  initiating thread's "workgroup" instance. They coincide on current hardware.
- **D9. On GFX9, a "singlethread" instance contains operations its thread does
  not perform.** By 1.5, `L(D)` is inside it, which departs from the LLVM
  definition of "singlethread".
- **D10. Rule 5.4 may promise too much for a wider load-visible.** A thread
  can make `W` visible at its own instance with a "workgroup" load-visible,
  and then issue an "agent" load-visible on the same byte. 5.4 orders `W`
  before the second read although `W` is not available at the "agent"
  instance. The same holds in the current document. Not checked against the
  hardware.

## Open decisions

1. D1: is the barrier arrival outside `L(D)` acceptable?
2. D3: one name or two for "lds-dma"?
3. D4: keep rule 4.2.1, or make every write available at its own execution
   scope instance?
4. D8: anchor the LDS access on the LDS bytes or on the initiating thread?

## Scenarios checked by hand

None of these was checked mechanically.

1. GFX1250, same thread: `av.store` at "lds-dma" makes `W` available at the
   "cluster" instance. The DMA global load has `A(Y)` = that instance, so 4.4
   applies.
2. GFX1250, same workgroup: `av.store` at "workgroup" by one thread, default
   DMA load by another. `W` is available only at the "workgroup" instance,
   which is not on the load's path. Not visible, as intended.
3. Handoff, `av.store("workgroup;lds-dma")` to a DMA load with `S` =
   "workgroup": both resolve to "workgroup" on GFX9 and "cluster" on GFX1250.
4. Handoff, DMA store with `S` = "workgroup" to `av.load("workgroup;lds-dma")`:
   same resolution, 4.4 applies.
5. GFX1250, a thread's LDS store followed by a DMA LDS store to the same byte:
   5.3 holds through the "is `A(W1)`" clause.
6. GFX1250, LDS load of an lds-to-global operation: 4.4 holds with `S = A(Y)`.
7. A make-available whose A/V scope instance does not contain it makes nothing
   available under 4.2. A make-visible of that kind followed by a plain read is
   blocked by 5.4.
8. Thread-only equivalence of 4.2.2 with the current rule: a "workgroup"
   release by T1 followed by an "agent" release by T2 in the same workgroup
   makes `W` available at the "agent", "cluster" and "workgroup" instances. A
   "workgroup" release by T2 in a different workgroup makes nothing available.

## Where the edits would land once approved

1. `AMDGPUMemoryModel.md:119` Scopes: sections 1 to 3.
2. `AMDGPUMemoryModel.md:179` Execution Scope and `:192` A/V Scope: section 2.
   The clamp at `:205` goes away.
3. `AMDGPUMemoryModel.md:213` Inclusive Scopes: 5.5 and 5.6.
4. `AMDGPUMemoryModel.md:262` store-available and `:290` load-visible: 4.1 and
   4.4.
5. `AMDGPUMemoryModel.md:424` Availability Operation and `:441` Visibility
   Operation: 4.2 to 4.4.
6. `AMDGPUMemoryModel.md:461` location-order: 5.1 to 5.4.
7. `AMDGPUMemoryModel.md:514` Properties: section 8.
8. A new well-formedness section in `AMDGPUMemoryModel.md`: section 6.
9. `AMDGPUDMAOperations.md:241` The "lds-dma" Scope, `:272` Effect on
   Inclusive A/V Scopes, `:530` AMDGPU DMA Memory Model: section 7.
10. `AMDGPUAsyncOperations.md:129` barrier sequence: 7.4 and D2.
