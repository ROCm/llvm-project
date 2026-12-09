# Continuation Summary: AMDGPU DMA & Memory Model Docs

- **Branch:** `users/ssahasra/memmodel-for-dma`
- **Relevant files:**
  1. `llvm/docs/AMDGPUAsyncOperations.md`
  2. `llvm/docs/AMDGPUDMAOperations.md`
  3. `llvm/docs/AMDGPUMemoryModel.md`

---

## 1. Completed Changes

### 1.1 `"lds-dma"` Scope Mapping (`7128e6e026a4`)

1. Changed the `"lds-dma"` scope mapping on GFX9+ (before GFX1250) from `"singlethread"` to `"workgroup"` (leaving GFX1250+ mapped to `"cluster"`).
2. Updated inclusive A/V scope examples in `llvm/docs/AMDGPUDMAOperations.md` and removed the pre-GFX1250 singlethread coherence note.
3. Removed the `";lds-dma"` multiple-scope syntax (`(amdgpu-multiple-scopes)=`) from `llvm/docs/AMDGPUMemoryModel.md` and `llvm/docs/AMDGPUDMAOperations.md`, since with `"lds-dma"` in `["workgroup", "cluster"]`, every `max(S, "lds-dma")` reduces to either `"lds-dma"` (for scopes `<= "workgroup"`) or `S` directly (for `"cluster"`, `"agent"`, `"system"`).
4. Simplified handoff examples in `llvm/docs/AMDGPUDMAOperations.md` to use `"lds-dma"` (and default DMA scope) for workgroup handoffs and `"agent"` directly for agent handoffs.

### 1.2 Asynchronous LDS Barrier Arrive

1. Renamed section `(amdgpu-lds-memory-barriers)=` from `## LDS Memory Barriers` to `## Asynchronous LDS Barrier Arrive`, and updated references across `llvm/docs/AMDGPUAsyncOperations.md` and `llvm/docs/AMDGPUDMAOperations.md` to use the phrase *"asynchronous LDS barrier arrive"*.
2. Unified both forms of asynchronous LDS barrier arrive under `(amdgpu-lds-memory-barriers)=`:
   1. Passing a barrier to a DMA instruction (e.g., via a tensor descriptor).
   2. Executing `@llvm.amdgcn.ds.atomic.async.barrier.arrive.b64`.
3. In either case, each dynamic instance `D` expands to an asynchronous sequence executing in its own **anonymous thread**, whose **execution scope instance** is an anonymous scope instance contained in the initiating compute thread's `"workgroup"` scope instance.
4. Renamed start markers from `*_start` to `*_begin`:
   1. `async_start<D>` / `async_end<D>` → `async_mbar_begin<D>` / `async_mbar_end<D>`.
   2. `dma_start<D>` → `dma_begin<D>`.
   3. Replaced `E<I>` with `dma_end<I>`.
5. Removed the inlined `fence` + `barrier-arrive` lines from `### DMA Expansion` in `llvm/docs/AMDGPUDMAOperations.md`, replacing them with a reference to `(amdgpu-lds-memory-barriers)=` and a *synchronizes-with\<B\>* edge from `dma_end<D>` to `async_mbar_begin<D>`.
6. Factored out the common `dma_end` *synchronizes-with* `async_mbar_begin<D>` and barrier fence synchronization statement in `### Using Barriers` (`llvm/docs/AMDGPUAsyncOperations.md:188`).

### 1.3 LDS (`addrspace(3)`) A/V Scope

1. Updated all read/write operations on LDS (`addrspace(3)`, flat accesses resolving to `addrspace(3)`, volatile `addrspace(3)` accesses, and DMA LDS accesses) to have A/V scope `"lds-dma"` instead of `"workgroup"`:
   1. `llvm/docs/AMDGPUMemoryModel.md:223`, `:335-350`, `:363`.
   2. `llvm/docs/AMDGPUDMAOperations.md:496`, `:524`, `:533`.

### 1.4 Compute Threads, Anonymous Threads, and Execution Scope

1. Added subsection `(amdgpu-threads)=` / `### Threads` in `llvm/docs/AMDGPUMemoryModel.md:179`:
   1. **Compute threads:** workitems in a grid or threads running on the host; each corresponds to a `"singlethread"` scope instance.
   2. **Anonymous threads:** abstract threads modeling operations executing outside the initiating compute thread (not limited to DMA/barriers; future operations may also use them). Each corresponds to a distinct *anonymous scope instance* contained in a named enclosing scope instance specified by the initiating operation, and not contained in any named subscope instance of that enclosing scope.
2. Kept **execution scope** as standard terminology (`llvm/docs/AMDGPUMemoryModel.md:204`):
   1. Compute thread → its `"singlethread"` scope instance.
   2. Anonymous thread → its anonymous scope instance.
3. Updated `llvm/docs/AMDGPUDMAOperations.md:242` (`## The "lds-dma" Scope`), `:275` (`### Effect on Inclusive A/V Scopes`), and `:498` (`### DMA Expansion`) so DMA expansions execute in an anonymous thread whose execution scope instance is contained in the initiating thread's `"lds-dma"` scope instance.

---

## 2. Design Constraints & Wording Conventions

1. `"execution scope"` remains standard terminology (an anonymous thread's execution scope instance is its anonymous scope instance).
2. An operation `X` is **always** contained in its A/V scope instance — do not weaken `### A/V Scope` to suggest otherwise.
3. Keep synchronization direction wording strict: `dma_end<D>` *synchronizes-with* `async_mbar_begin<D>` (not "synchronized with `dma_end<D>`").
4. Define the anonymous thread's enclosing scope instance via the initiating compute thread (e.g., *"the initiating compute thread's `"workgroup"` scope instance"*), not via barrier accessibility.
5. Keep sentences concise and split long sentences.

---

## 3. Pending Next Steps

When verifying the properties in `llvm/docs/AMDGPUMemoryModel.md`, the five properties in `## Properties` (`:532`) still hold once anonymous scope instances are treated as subscope instances of their enclosing named scope instance. Three small inconsistencies remain to be resolved:

1. **`"singlethread"` scope (`llvm/docs/AMDGPUMemoryModel.md:144`):** still says *"Each thread corresponds to a `"singlethread"` scope instance"*; update to distinguish *compute threads*.
2. **Subscope definition for anonymous scope instances (`llvm/docs/AMDGPUMemoryModel.md:165`, `:197`):** `### Subscopes` currently only defines *subscope instance* along the named scope chain. Because `store-available` (`:290`), `load-visible` (`:315`), `Availability Operation` (`:460`), `Visibility Operation` (`:473`), and Properties 2 & 4 (`:551`, `:561`) propagate across *subscope instances*, `### Subscopes` or `### Threads` should explicitly state that an anonymous scope instance is a *subscope instance* of its enclosing named scope instance (which also keeps scope property 3 at `:132` well-defined).
3. **`### A/V Scope` (`llvm/docs/AMDGPUMemoryModel.md:227-229`):** the second sentence (*"If the A/V scope of `X` is smaller than its execution scope, then the A/V scope instance of `X` is its execution scope instance instead"*) is left over from before anonymous execution scope instances existed; decide whether to remove it (since `X` is always contained in its A/V scope instance and no named scope is smaller than an anonymous or `"singlethread"` execution scope instance).
4. **Property 5 (`llvm/docs/AMDGPUMemoryModel.md:562`):** optionally tighten the last sentence (pre-existing minor imprecision: `A/V(Y)` must contain `W` and `R`, though it does not strictly need to contain `X` if `X` is a wider `make-available` in another workgroup).
