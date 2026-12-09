// A GPU runtime with a host-memory backend that attaches to AddressSanitizer
// through <sanitizer/gpu_runtime.h>, as a runtime without the HSA API would.
#include <dlfcn.h>
#include <sanitizer/gpu_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>

namespace fake {
struct Block {
  char *base;
  size_t size;
  bool reserved;
  bool queued;
};
static Block blocks[256];
static size_t page_size = 4096;
static int allocs, reserves, ptr_infos, frees_queued, frees_done;
static int frees_in_host_free; // FREE ops while in_host_free is set
static bool in_host_free;
static void *last_alloc_ctx;
static size_t last_alloc_bytes, last_alloc_align;
static int (*tool)(void *, uint32_t, void *);
static void *tool_ctx;
static const char kRuntimeCtx[] = "fake runtime";

static Block *Find(const void *p) {
  for (Block &b : blocks)
    if (b.base && (const char *)p >= b.base &&
        (const char *)p < b.base + b.size)
      return &b;
  return nullptr;
}

static void *Map(size_t bytes, size_t align, bool reserved) {
  if (align < page_size)
    align = page_size;
  size_t size = (bytes + page_size - 1) & ~(page_size - 1);
  char *p = (char *)mmap(nullptr, size + align, PROT_READ | PROT_WRITE,
                         MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (p == MAP_FAILED)
    return nullptr;
  char *base = (char *)(((uintptr_t)p + align - 1) & ~(uintptr_t)(align - 1));
  if (base != p)
    munmap(p, base - p);
  if (size_t tail = (p + size + align) - (base + size))
    munmap(base + size, tail);
  for (Block &b : blocks)
    if (!b.base) {
      b = {base, size, reserved, false};
      return base;
    }
  return nullptr;
}

static void Unmap(Block *b) {
  munmap(b->base, b->size);
  *b = {};
}

// Frees the queued blocks, as the runtime would on its next call.
static void DrainQueue() {
  for (Block &b : blocks)
    if (b.base && b.queued) {
      Unmap(&b);
      ++frees_done;
    }
}

static int Runtime(void *ctx, uint32_t op, void *args) {
  if (ctx != kRuntimeCtx)
    return __GPU_ERROR;
  switch (op) {
  case __GPU_OP_ALLOC:
  case __GPU_OP_RESERVE: {
    __gpu_alloc_args *a = (__gpu_alloc_args *)args;
    const bool reserve = op == __GPU_OP_RESERVE;
    last_alloc_ctx = a->alloc_ctx;
    last_alloc_bytes = a->bytes;
    last_alloc_align = a->align;
    a->p = Map(a->bytes, a->align, reserve);
    if (!a->p)
      return __GPU_ERROR;
    ++(reserve ? reserves : allocs);
    return __GPU_OK;
  }
  case __GPU_OP_FREE: {
    // Only queues: no allocation, no lock, no call back into the tool.
    __gpu_ptr_args *a = (__gpu_ptr_args *)args;
    Block *b = Find(a->p);
    if (!b || b->base != a->p || b->queued)
      return __GPU_ERROR;
    b->queued = true;
    ++frees_queued;
    if (in_host_free)
      ++frees_in_host_free;
    return __GPU_OK;
  }
  case __GPU_OP_PTR_INFO: {
    __gpu_ptr_args *a = (__gpu_ptr_args *)args;
    ++ptr_infos;
    Block *b = Find(a->p);
    if (!b || b->queued)
      return __GPU_ERROR;
    a->base = b->base;
    a->bytes = b->size;
    return __GPU_OK;
  }
  default:
    return __GPU_NOT_SUPPORTED;
  }
}

static int (*AttachFn())(__gpu_attach *) {
  return (int (*)(__gpu_attach *))dlsym(RTLD_DEFAULT, "__asan_gpu_attach");
}

static __gpu_attach AttachArgs(size_t page = 4096) {
  __gpu_attach a;
  memset(&a, 0, sizeof(a));
  a.size = sizeof(a);
  a.runtime = Runtime;
  a.ctx = (void *)kRuntimeCtx;
  a.page_size = page;
  return a;
}

// Attaches as a runtime does at its initialization; returns false on decline.
static bool Attach(size_t page = 4096) {
  int (*attach)(__gpu_attach *) = AttachFn();
  if (!attach)
    return false;
  __gpu_attach a = AttachArgs(page);
  if (attach(&a) != 0 || !a.tool)
    return false;
  page_size = page;
  tool = a.tool;
  tool_ctx = a.tool_ctx;
  return true;
}

static int Event(uint32_t event, void *args) {
  return tool(tool_ctx, event, args);
}

static void Shutdown() {
  DrainQueue();
  Event(__GPU_EVENT_SHUTDOWN, nullptr);
}

static void *Malloc(size_t bytes, void *alloc_ctx = nullptr) {
  __gpu_alloc_args a;
  memset(&a, 0, sizeof(a));
  a.size = sizeof(a);
  a.bytes = bytes;
  a.alloc_ctx = alloc_ctx;
  return Event(__GPU_EVENT_MALLOC, &a) == __GPU_OK ? a.p : nullptr;
}

static void *Reserve(size_t bytes, size_t align = 0) {
  __gpu_alloc_args a;
  memset(&a, 0, sizeof(a));
  a.size = sizeof(a);
  a.bytes = bytes;
  a.align = align;
  return Event(__GPU_EVENT_RESERVE, &a) == __GPU_OK ? a.p : nullptr;
}

// The FREE event; frees memory ASan does not own itself. Returns the event's
// status, owned in *owned.
static int Free(void *p, size_t bytes = 0, int *owned = nullptr) {
  __gpu_ptr_args a;
  memset(&a, 0, sizeof(a));
  a.size = sizeof(a);
  a.p = p;
  a.bytes = bytes;
  a.owned = -1;
  int status = Event(__GPU_EVENT_FREE, &a);
  if (owned)
    *owned = a.owned;
  if (status == __GPU_OK && !a.owned)
    if (Block *b = Find(p))
      Unmap(b);
  return status;
}

static __gpu_ptr_args PtrInfo(const void *p) {
  __gpu_ptr_args a;
  memset(&a, 0, sizeof(a));
  a.size = sizeof(a);
  a.p = (void *)p;
  a.owned = -1;
  if (Event(__GPU_EVENT_PTR_INFO, &a) != __GPU_OK)
    a.owned = -2;
  return a;
}

// An application copy: the MEMCPY event, then the copy itself.
static int Memcpy(void *dst, const void *src, size_t bytes) {
  __gpu_copy_args a;
  memset(&a, 0, sizeof(a));
  a.size = sizeof(a);
  a.dst = dst;
  a.src = src;
  a.bytes = bytes;
  int status = Event(__GPU_EVENT_MEMCPY, &a);
  if (status == __GPU_OK)
    memmove(dst, src, bytes);
  return status;
}
} // namespace fake
