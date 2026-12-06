# AMDGPU memory model: scope rewrite (slides)

Plan for a presentation to the wider team. The model itself is recorded in
`rewrite-notes.md`; rule numbers below refer to that file.

- Audience: experts who work on the same model. No recap of availability and
  visibility is needed.
- Each slide below starts as an outline of the points it has to make. The
  outline is replaced by the slide text once that slide is drafted and agreed.
- Backup slides are not presented; they are mentioned verbally and shown only
  if asked.

Status: slides 1 to 6 have agreed text. Slides 7 to 11 and B1 to B6 are
outlines.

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
%tmp = load-visible %src, M
store-available %dst, %tmp, "workgroup"
dma_end<D>
```

- One program-ordered sequence executes in two scope instances.
  - The global load executes in "cluster".
  - The LDS store executes in "workgroup".
- Put it all in "cluster", and the LDS store breaks property 2.
  - It is available at "workgroup", which does not contain it.
- Keep the LDS store in "workgroup", and the DMA is not one thread.

### 7. DMA as an anonymous thread (GFX1250)

- The DMA sequence is an anonymous thread.
  - It has its own anonymous scope instance.
  - That instance is inside "cluster", and outside every "workgroup".
- The whole sequence executes there.
- Each access names its A/V scope instance.
  - Global access: `max(S, "lds-dma")`, which contains the DMA.
  - LDS access: the "workgroup" where the LDS bytes are reachable, which does
    not contain the DMA.
- Property 2 goes away.
  - A store-available is available at the A/V scope instance it names.

### 8. The barrier sequence is its own anonymous thread

- It sits inside the "workgroup" instance where the barrier is reachable, so
  its fence has inclusive scopes with thread fences.
- `dma_end<D>` *synchronizes-with* its start, only for the bytes the DMA
  accessed.
- The fence synchronizes all bytes, and the asyncmark always tracks
  `dma_end<D>`.

### 9. `";lds-dma"`: the smallest sufficient scope on each target

- The problem: "lds-dma" is "singlethread" on GFX9 and "cluster" on GFX1250. A
  handoff between a thread and a DMA must reach both "lds-dma" and the scope
  the two threads synchronize at. Any fixed scope is too narrow on one target
  or too wide on the other.
- The syntax: any syncscope or A/V scope argument may be `"<scope>;lds-dma"`,
  which means the larger of the two scopes. It is orthogonal to `-one-as`.
- DMA instructions do this implicitly: the global access uses
  `max(S, "lds-dma")`, so the user never writes `";lds-dma"` there.
- A small table: `"workgroup;lds-dma"` is "workgroup" on GFX9 and "cluster" on
  GFX1250; `"agent;lds-dma"` is "agent" on both.
- One handoff example: `av.store("workgroup;lds-dma")` feeding a DMA load with
  `S` = "workgroup".

### 10. What falls out

- GFX9: a DMA operation with the default scope is coherent with its initiating
  thread, with no `av.store`. GFX1250: it is not.
- Observing a DMA's writes never establishes happens-before for bytes it did
  not access.
- On GFX9 a "singlethread" instance contains its DMA threads, by design.

### 11. What does not change, and what we need from you

- Programs without DMA behave as they do today.
- The scenarios were checked by hand only, and not against the lowering tables
  or hardware.
- The specific questions for the team.

## Backup slides

### B1. Plain accesses are A/V operations

- A plain write is a store-available at its own execution scope instance, and
  a plain read is a load-visible there.
- The program-order rule becomes a consequence, not a separate rule.
- This is what gives DMA coherence on GFX9 (slide 10).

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
