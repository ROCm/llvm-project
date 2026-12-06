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
5. Line references are against commit `c4a195658d07`. The docs are unchanged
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
    operations: "singlethread" on GFX9 and "cluster" on GFX1250.
11. A plain write is a store-available that specifies its own execution scope.
    A plain read is a load-visible that specifies its own execution scope.
12. The model has no notion of where an operation "acts" other than its
    execution scope instance. Such a notion is artificial and breaks the clean
    meaning of an execution scope.
13. Write-write *location-order* does not ask where the second write is. It
    compares where the two writes are available.
14. When an operation's definition names a scope instance, the instance is
    bound to the resource acted upon (the accessed LDS bytes, the barrier), not
    to the initiating thread. The accessed bytes are what truly constrain the
    scope instance.
15. A DMA operation is itself a thread, although not a normal program thread.
    This anonymous thread has an anonymous scope instance, which is a child of
    the "lds-dma" scope instance. The reason is to keep the model clean.
16. The barrier sequence is also an anonymous thread with an anonymous scope
    instance.
17. On a target where "lds-dma" is "singlethread", a "singlethread" instance
    contains the anonymous threads of its DMA operations as well as its program
    thread. This is intentional.
18. The asyncmark always tracks `dma_end<D>`. It is inserted by the user and is
    not part of the DMA expansion.
19. A reader sees a write that is available or visible at any boundary from
    itself out to its A/V scope instance. This is scope inclusion on the reader
    side. Requiring the write to be at the A/V scope instance itself loses
    valid executions.
20. A rule is complete in itself, or says clearly that it is necessary but not
    sufficient. No "only precondition" sentence is appended to a rule. Where an
    A/V scope instance might not contain its operation, an informational note
    says so at the point of use.
21. The terms stay "A/V scope" and "A/V scope instance". "Boundary" describes
    what a scope instance is for availability and visibility; it does not
    replace the terms. The comparison with Vulkan's memory domain is recorded
    as a proposal for informational text.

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
14. Describing a DMA sequence as a plain set of operations that executes
    directly in the "lds-dma" instance, with no scope instance of its own. It
    gives the same observable results. Rejected by decision 15.
15. Tracking the end of the barrier sequence with the asyncmark. Rejected by
    decision 18.
16. Requiring a visibility operation to find the write at its A/V scope
    instance itself. A "workgroup" release followed by an "agent" acquire in
    the same workgroup would synchronize but not make the data visible, and the
    *program-order* rule would have to be restored as a separate rule. Rejected
    by decision 19.
17. Renaming "A/V scope instance" to "A/V boundary". Not adopted, by
    decision 21.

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
- **1.3** The named scopes are system, "agent", "cluster", "workgroup",
  "wavefront" and "singlethread".
- **1.4** "lds-dma" is "singlethread" on GFX9 and "cluster" on GFX1250.
  `"<scope>;lds-dma"` is the larger of the two scopes.
- **1.5** An *anonymous thread* is a sequence of operations, related by
  *program-order*, that no program thread performs. Its operations form an
  *anonymous scope instance*. Anonymous scope instances are pairwise disjoint.
- **1.6** The *DMA sequence* of a DMA dynamic instance `D`, from `dma_start<D>`
  to `dma_end<D>`, is an anonymous thread. Its anonymous scope instance is
  contained in the initiating thread's "lds-dma" scope instance and in no
  smaller named scope instance.
- **1.7** A *barrier sequence* is an anonymous thread. Its anonymous scope
  instance is contained in the "workgroup" instance where the barrier is
  reachable and in no smaller named scope instance.

### 2. Scope roles

- **2.1** *Execution scope instance*: `E(X)` is the smallest scope instance
  that contains `X`. No IR argument names it. It is the "singlethread" instance
  for an operation performed by a program thread, and the anonymous scope
  instance for an operation in an anonymous thread.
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
| DMA global access | anonymous, in "lds-dma" | none | `max(S, "lds-dma")` |
| DMA LDS access | anonymous, in "lds-dma" | none | "workgroup" instance where the LDS bytes are reachable |
| barrier sequence fence | anonymous, in "workgroup" | its syncscope argument ("workgroup") | none (non-av) |

### 3. Boundaries

- **3.1** Each scope instance is a boundary for availability and visibility. A
  write `W` to a byte `B` is available or visible *at* a scope instance.
- **3.2** That state belongs to the boundary. It implies nothing about subsets
  of the instance or about the operations in it.
- **3.3** Availability records how far a write has travelled outward from the
  writer. Visibility records how far it has travelled inward toward an
  observer.

### 4. Availability and visibility operations

- **4.1** A store-available `X` makes its write available at `A(X)`. If `A(X)`
  contains `X`, it also makes the write available at every `I` with
  `X ∈ I ⊊ A(X)`.

  [Informational note --- `A(X)` need not contain `X`, by 2.5. Such a write is
  available at `A(X)` alone. The DMA LDS access on GFX1250 is the only one
  today.]
- **4.2** A make-available `X` on `B` acts on every write `W` to `B` that an
  availability operation `Z` made available at some `S'` containing `X`, where
  `Z` *amdgpu-happens-before\<B\>* `X`. It makes `W` available at every `I`
  with `S' ⊆ I ⊆ A(X)`.
- **4.3** An *availability operation* on `W` is `W` itself, or a
  make-available to which 4.2 applies.
- **4.4** A load-visible or make-visible `Y` *retrieves from* `A(Y)`. If `A(Y)`
  contains `Y`, it also retrieves from every `I` with `Y ∈ I ⊊ A(Y)`.

  [Informational note --- `A(Y)` need not contain `Y`: by 2.5 a load-visible
  may name an A/V scope instance that it is not in. Such an operation retrieves
  from `A(Y)` alone. The DMA LDS access on GFX1250 is the only one today. A
  make-visible is always in its A/V scope instance, by 2.4.]
- **4.5** A load-visible or make-visible `Y` on `B` is a *visibility operation*
  on `W` if some `X` *amdgpu-happens-before\<B\>* `Y`, and `X` made `W`
  available or visible at an instance `I` from which `Y` retrieves. `Y` then
  makes `W` visible at `I` and at every subscope instance of `I` that
  contains `Y`.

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
  named scopes that enclose the operation on the target.
- **6.4** No instruction in today's IR can violate 6.1 or 6.2, because a
  program thread is enclosed by every scope it can name. The rules constrain
  the definitions of new operations.

| Operation is in | Enclosing named scopes on GFX9 | Enclosing named scopes on GFX1250 |
|---|---|---|
| a program thread | "singlethread" and larger | "singlethread" and larger |
| a DMA sequence | "singlethread" and larger | "cluster" and larger |
| a barrier sequence | "workgroup" and larger | "workgroup" and larger |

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
  It is an anonymous thread of its own (1.7), not part of the DMA sequence.
  The fence synchronizes all bytes.
- **7.5** `dma_start<D>` and `dma_end<D>` include only the bytes accessed by
  `D`. For each byte `B` accessed by `D`, `D` *synchronizes-with\<B\>*
  `dma_start<D>`, and `dma_end<D>` *synchronizes-with\<B\>* the start of the
  barrier sequence.
- **7.6** The asyncmark tracks `dma_end<D>`, with or without a barrier. It is
  inserted by the user and is not part of the DMA sequence. The barrier arrival
  is observed through a barrier wait.

### 8. Properties

- **8.1** Availability moves outward only, and covers every boundary between
  its start and `A(X)`.
- **8.2** A make-available acts only on writes that are already available at a
  boundary that contains it. Every write by its own thread is such a write.
- **8.3** Visibility moves inward only, toward the operation that performs it.
  A read observes a write only at an instance it retrieves from.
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
- **8.8** On GFX9, the A/V scope instance of a DMA global access is the
  initiating thread's "singlethread" instance, which is also the A/V scope
  instance of that thread's plain accesses. A DMA operation is therefore
  coherent with its initiating thread once the ordering in 7.5 and 7.6 is in
  place. On GFX1250 it is not: the plain access specifies "singlethread" and
  the DMA global access specifies "cluster".
- **8.9** On a target where "lds-dma" is "singlethread", a "singlethread"
  instance contains the anonymous threads of its DMA sequences as well as its
  program thread. This is intentional, and it is what produces 8.8.

## Discrepancies

Closed:

- D1: decision 4. The barrier arrival is a separately initiated sequence, and
  P3 covers the data transfer.
- D2: decision 9.
- D3: decision 15.
- D4 and D5: decision 11.
- D6: not a discrepancy. Recorded as rule 6.4.
- D7: decision 13 and rule 5.2.
- D8: decision 14.
- D9: decision 17. Recorded as property 8.9.
- D10: not a discrepancy. A wider reader seeing a write that is available only
  at a narrower boundary is intended, by decision 19.
- D11: the DMA barrier sequence is the one at `AMDGPUAsyncOperations.md:129`.
- D12: decision 18.
- D13 (whether the barrier sequence is an anonymous thread): decision 16.

Open: none.

## Open decisions

None. The model is ready to be approved for the doc edits.

## Proposals for informational text

### Boundary and memory domain

Source: the Memory Model appendix of the Vulkan specification,
<https://docs.vulkan.org/spec/latest/appendices/memorymodel.html>, sections
"Availability and Visibility" and "Availability and Visibility Semantics".

Vulkan tracks availability per *memory domain* and says that each memory domain
is the dual of a scope. This model has no separate object: a scope instance is
a set of operations, and the same scope instance is also the boundary at which
a write is available or visible. A Vulkan memory domain corresponds to a scope
instance viewed as a boundary.

| | Vulkan | This model |
|---|---|---|
| A write is available | to a memory domain | at a scope instance |
| A write is visible | to an (agent, reference) pair | at a scope instance |
| A write before any A/V operation | available to no memory domain, visible to its own (agent, reference) | available at its own execution scope instance (2.6) |
| Smaller instances | an operation that uses the domain of scope instance S also uses the domain of every smaller scope instance that is a subset of S and includes the agent | 4.1 and 4.4: every subscope instance of the A/V scope instance that contains the operation |
| A visibility operation finds the write | available in any domain in its source scope | at any instance it retrieves from (4.5, decision 19) |
| An operation outside the instance it names | not expressible: the agent is in its scope instance | allowed for a store-available or load-visible (2.5) |
| Movement between unrelated places | memory domain operations, e.g. host to device | none |

The fourth and fifth rows are the Vulkan counterpart of decision 19: a reader
with a wider scope also sees a write that is available only in a smaller
domain that includes the reader.

Proposed text for the Vulkan section at `AMDGPUMemoryModel.md:572`:

```markdown
### Boundaries and Memory Domains

Vulkan tracks the availability of a write per *memory domain*, and defines each
memory domain as the dual of a scope. The AMDGPU memory model does not
introduce a separate object. A scope instance is a set of operations, and the
same scope instance is also the boundary at which a write is available or
visible. A Vulkan memory domain corresponds to an AMDGPU scope instance viewed
as a boundary.

The two models differ as follows:

- Vulkan tracks visibility per (agent, reference) pair. The AMDGPU memory model
  tracks visibility at scope instances, in the same way as availability.
- In Vulkan, an agent is always in the scope instance whose memory domain it
  uses. In the AMDGPU memory model, a *store-available* or *load-visible*
  operation may name an A/V scope instance that does not contain it.
- Vulkan has memory domain operations that move a write between unrelated
  domains, such as host and device. The AMDGPU memory model has none.
```

## Scenarios checked by hand

None of these was checked mechanically.

1. GFX1250, same thread: `av.store` at "lds-dma" makes `W` available at the
   "cluster" instance. The DMA global load has `A(Y)` = that instance, so 4.5
   applies.
2. GFX1250, same workgroup: `av.store` at "workgroup" by one thread, default
   DMA load by another. `W` is available only at the "workgroup" instance,
   which is not on the load's path. Not visible, as intended.
3. Handoff, `av.store("workgroup;lds-dma")` to a DMA load with `S` =
   "workgroup": both are "workgroup" on GFX9 and "cluster" on GFX1250.
4. Handoff, DMA store with `S` = "workgroup" to `av.load("workgroup;lds-dma")`:
   same scopes, 4.5 applies.
5. GFX1250, a thread's LDS store followed by a DMA LDS store to the same byte:
   5.2 holds because both stores are available at the "workgroup" instance.
6. GFX1250, LDS load of an lds-to-global operation: by 4.4 it retrieves from
   `A(Y)` alone, where the thread's LDS store is available, so 4.5 applies.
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
    that retrieves from its own "singlethread" instance.
11. Equivalence of 5.2 with "contains `W1`" for a write inside its A/V scope
    instance: by 4.1 the write is available at its execution scope instance,
    which is the smallest instance containing it, so an instance includes one
    at which `W1` is available exactly when it contains `W1`.
12. A plain store over a value made available elsewhere: T1 stores `W` and
    releases at "agent". T2, in another workgroup, does a non-av acquire and
    then a plain store `W1`. `W` is available at the "agent" instance, which
    includes T2's "singlethread" instance where `W1` is available. So `W` is
    *location-ordered* before `W1`, and a later read by T2 returns `W1`.
13. The anonymous scope instance of a barrier sequence is inside a "workgroup"
    instance, so its fence has inclusive scopes with a thread's fence exactly
    as a thread's "workgroup" fence would.
14. The anonymous scope instance of a DMA sequence adds one boundary between
    its global access and that access's A/V scope instance, and likewise for
    its LDS access on GFX9. Only the sequence's own operations are on that
    boundary, so scenarios 1 to 8 are unchanged.
15. Reader wider than writer: T1 does `av.store` at "workgroup", and T2 in the
    same workgroup synchronizes and does `av.load` at "agent". The load
    retrieves from the "workgroup" instance, where `W` is available, so it sees
    `W`. The same holds for a "workgroup" release followed by an "agent"
    acquire and a plain load.
16. Own write at a wider scope: a thread does a plain store and then
    `load atomic syncscope("agent")` on the same byte. The load retrieves from
    the thread's "singlethread" instance, where the store is available, so 8.6
    holds without a separate *program-order* rule.

## Where the edits would land once approved

1. `AMDGPUMemoryModel.md:119` Scopes: sections 1 and 3.
2. `AMDGPUMemoryModel.md:179` Execution Scope and `:192` A/V Scope: section 2.
   The sentence at `:190` and the clamp at `:205` go away.
3. `AMDGPUMemoryModel.md:213` Inclusive Scopes: 5.5. The inclusive scopes
   sentence at `:217` already matches 5.4.
4. `AMDGPUMemoryModel.md:262` store-available and `:290` load-visible: 2.6,
   4.1 and 4.4, each with its informational note.
5. `AMDGPUMemoryModel.md:424` Availability Operation and `:441` Visibility
   Operation: 4.2, 4.3 and 4.5.
6. `AMDGPUMemoryModel.md:461` location-order: 5.1 to 5.3. The *program-order*
   rule at `:468` becomes property 8.6.
7. `AMDGPUMemoryModel.md:514` Properties: section 8. The "only precondition"
   sentence of property 4 at `:531` is deleted, per decision 20.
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
    decision 5. The execution scope sentence at `:136` becomes 1.7.
13. `AMDGPUMemoryModel.md:179` Execution Scope and `AMDGPUDMAOperations.md:536`:
    anonymous threads and their anonymous scope instances, per 1.5 to 1.7 and
    2.1.
14. `AMDGPUMemoryModel.md:572` The Vulkan Memory Model: the proposed
    "Boundaries and Memory Domains" subsection.
