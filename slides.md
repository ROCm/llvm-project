# AMDGPU memory model: scope rewrite (slides)

Plan for a presentation to the wider team. The model itself is recorded in
`rewrite-notes.md`; rule numbers below refer to that file.

- Audience: experts who work on the same model. No recap of availability and
  visibility is needed.
- Each slide below starts as an outline of the points it has to make. The
  outline is replaced by the slide text once that slide is drafted and agreed.
- Backup slides are not presented; they are mentioned verbally and shown only
  if asked.

Status: slides 1 to 8 have agreed text. Slides 9 to 11 are drafts.
Slides 12 to 14 and B1 to B6 are outlines.

Style for slide text: few words, and follow-on sentences as sub-bullets.

## Main slides

### 1. The problem

1. Visibility is stated on sets, but is not a property of a set.
   - A make-visible `X` makes `W` visible in `S`, and in the subscope
     instances of `S` that contain `X`.
   - The rule fails to leave out the subscope instances without `X`.
     - A scope instance is a set.
     - A write that is visible in `S` is also visible in subscope instances
       that do not contain `X`.

2. A DMA operation makes a write available where the rules forbid it.
   - The DMA expansion lives in the "lds-dma" instance.
     - "cluster" on GFX1250.
   - Its LDS store is available at "workgroup", which is smaller.
   - Property 2: "A write cannot be made available in a scope that does not
     contain it."

3. DMA handoff:
   - Two threads synchronize in the same workgroup.
   - The producer performs a store-available; the consumer reads using DMA.
   - `av.store` at "workgroup" reaches the DMA on GFX9, but GFX1250 needs
     "cluster".

### 2. The proposal

- Decouple containment from availability and visibility.
  - Containment only says where an operation is.
- Availability and visibility are state *at* a scope instance. *(fixes 1)*
  - An operation names that instance.
  - It need not be inside it.
- A DMA operation is an anonymous thread with its own scope instance.
  *(fixes 2)*
  - Operations inside a DMA can name A/V scope instances that do not contain
    it.
  - On GFX1250, the LDS access names a "workgroup" instance.
- `";lds-dma"` selects an A/V scope that reaches the DMA on each target.
  *(fixes 3)*
  - Use `av.store("workgroup;lds-dma")` and pass `S = "workgroup"` to the DMA.
  - The threads still synchronize at "workgroup".

### 3. Three scope roles

- Execution scope instance: where the operation is.
  - The smallest scope instance that contains it.
  - The only role defined by containment.
- Syncscope instance: who it synchronizes with.
  - Named by the syncscope argument.
  - Always contains the operation.
- A/V scope instance: where its writes are available, or where it reads from.
  - Defined by each operation.
  - Need not contain the operation.

### 4. Scope roles: examples

| Operation | Execution | Syncscope | A/V |
|---|---|---|---|
| plain load/store | thread | none | same as execution |
| `av.load`, `av.store` | thread | none | A/V scope argument |
| atomic, fence | thread | syncscope argument | syncscope argument |
| DMA global access | DMA | none | `max(S, "lds-dma")` |
| DMA LDS access | DMA | none | "workgroup" of the LDS bytes |
| barrier fence | barrier sequence | "workgroup" | none |

### 5. Availability and visibility are "at" a scope instance

- A scope instance is a set of operations, and also a boundary.
  - A write is available or visible *at* the boundary.
  - This says nothing about subsets of the instance.
- Availability moves outward from the writer.
- Visibility moves inward toward the reader.

### 6. DMA expansion (GFX1250)

```llvm
global-to-lds(%src, %dst, scope S)
M = max("lds-dma", S)

dma_start<D>
%tmp = load-visible ptr addrspace(1) %src, M
store-available ptr addrspace(3) %dst, %tmp, "workgroup"
dma_end<D>
```

- One program-ordered sequence executes in two scope instances.
  - The global load executes in "cluster".
  - The LDS store executes in "workgroup".
- Put it all in "cluster", and the LDS store breaks property 2.
  - It is available at "workgroup", which does not contain it.
- Keep the LDS store in "workgroup", and the DMA is not one thread.

### 7. DMA as an anonymous thread (GFX1250)

- The whole DMA sequence executes in one anonymous scope instance.
  - Inside the initiating thread's "cluster" instance; outside every
    "workgroup" instance.
- Each access has its own A/V scope instance.
  - Global load: `max(S, "lds-dma")`, which contains the DMA.
  - LDS store: the "workgroup" instance where the bytes are reachable.
    - The write is available only at that instance, even though the store
      executes outside it.
- LDS-to-global reverses the accesses, not the A/V scope instances.

### 8. The barrier sequence is its own anonymous thread

```llvm
mbar_begin<D>
non-av fence syncscope("workgroup") release
barrier-arrive %barrier
mbar_end<D>
```

- The sequence executes inside the "workgroup" instance where the barrier is
  reachable.
  - The fence has inclusive scopes with "workgroup" thread fences there and
    synchronizes all bytes.
- `dma_end<D>` *synchronizes-with* `mbar_begin<D>` only for bytes the DMA
  accesses.
  - The asyncmark tracks `dma_end<D>`, not `mbar_end<D>`.

### 9. Global-to-LDS DMA with a barrier

```llvm
global-to-lds(%src, %dst, scope S, barrier %barrier)
```

**DMA sequence**

```llvm
M = max("lds-dma", S)

dma_start<D>
%tmp = load-visible ptr addrspace(1) %src, M
store-available ptr addrspace(3) %dst, %tmp, "workgroup"
dma_end<D>
```

**Barrier sequence**

```llvm
mbar_begin<D>
non-av fence syncscope("workgroup") release
barrier-arrive %barrier
mbar_end<D>
```

- `dma_end<D>` *synchronizes-with* `mbar_begin<D>` only for bytes the DMA
  accesses.

### 10. DMA handoff

- A handoff between a thread and a DMA must reach both "lds-dma" and the scope
  the two threads synchronize at.
- "lds-dma" is "singlethread" on GFX9 and "cluster" on GFX1250.
  - Any fixed scope is too narrow on one target or too wide on the other.
- Allow  `"<scope>;lds-dma"` on any scope argument.
  - Implementation chooses the  larger of the two scopes.
  - Orthogonal to `-one-as`.
- DMA instructions do this implicitly:
  - The global access uses `max(S, "lds-dma")`.

| Scope argument | GFX9 | GFX1250 |
|---|---|---|
| `"workgroup;lds-dma"` | `"workgroup"` | `"cluster"` |
| `"agent;lds-dma"` | `"agent"` | `"agent"` |

### 11. DMA handoff: store to DMA load

```llvm
; Producer
av.store(%global, %val, "workgroup;lds-dma")
non-av store atomic syncscope("workgroup") release %flag, 1

; Consumer
non-av load atomic syncscope("workgroup") acquire %flag until 1
global-to-lds(%global, %lds, scope "workgroup")
asyncmark(0)
wait.asyncmark(0, 0)
%val = load %lds
```

### 12. DMA handoff: DMA store to load

```llvm
; Producer (%lds holds the payload)
lds-to-global(%lds, %global, scope "workgroup")
asyncmark(0)
wait.asyncmark(0, 0)
non-av store atomic syncscope("workgroup") release %flag, 1

; Consumer
non-av load atomic syncscope("workgroup") acquire %flag until 1
%val = av.load(%global, "workgroup;lds-dma")
```

### 13. What falls out

- GFX9: a DMA operation with the default scope is coherent with its initiating
  thread, with no `av.store`. GFX1250: it is not.
- Observing a DMA's writes never establishes happens-before for bytes it did
  not access.
- On GFX9 a "singlethread" instance contains its DMA threads, by design.

### 14. What does not change, and what we need from you

- Programs without DMA behave as they do today.
- The scenarios were checked by hand only, and not against the lowering tables
  or hardware.
- The specific questions for the team.

## Backup slides

### B1. Plain accesses are A/V operations

- A plain write is a store-available at its own execution scope instance, and
  a plain read is a load-visible there.
- The program-order rule becomes a consequence, not a separate rule.
- This is what gives DMA coherence on GFX9 (slide 13).

### B2. The rules, restated

- Availability moves outward, from where a write already is up to the A/V
  scope instance.
- A reader retrieves from its A/V scope instance and from the instances
  between itself and it, as today.
- Write-write ordering compares where the two writes are available.

### B3. Well-formedness

- A synchronizing operation is enclosed by its syncscope; a make-available or
  make-visible is enclosed by its A/V scope.
- No instruction in today's IR can violate these; they constrain new operation
  definitions.

### B4. Vulkan memory domains

- A memory domain is a scope instance viewed as a boundary.
- The comparison table from `rewrite-notes.md`.

### B5. Alternatives considered

- Tree of scope instances, relaxed syncscope, strict reader, and why each was
  dropped.

### B6. Worked scenarios

- The hand-checked cases from `rewrite-notes.md`, for questions.
