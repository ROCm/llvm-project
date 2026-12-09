// UBSan device reports through a GPU runtime attached with
// <sanitizer/gpu_runtime.h>: the RPC client is planted through the code
// object's host segment at CODE_OBJECT_LOAD, the report data is read through
// it, the server thread sleeps in DOORBELL_WAIT, and SHUTDOWN stops it. The
// RPC buffer and the device limits come from the ALLOC_HOST and DEVICE_INFO
// ops. The test plays both the runtime and the device (an rpc::Client on the
// host). With -DHIP_TRAPS the process also defines the HIP functions the tool
// used to call, and they abort: the tool calls no HIP.

// RUN: %clangxx -fsanitize=undefined -shared-libsan -rdynamic -I%crt_src/lib -I%crt_src/../libc %s -ldl -lpthread -o %t
// RUN: %run %t 2>&1 | FileCheck %s
// RUN: %clangxx -fsanitize=undefined -shared-libsan -rdynamic -DHIP_TRAPS -I%crt_src/lib -I%crt_src/../libc %s -ldl -lpthread -o %t-hip
// RUN: %run %t-hip 2>&1 | FileCheck %s

// REQUIRES: target={{.*linux.*}}, ubsan-standalone, ubsan-offload

#include "shared/rpc.h"
#include "ubsan/ubsan_offload_packet.h"
#include <atomic>
#include <dlfcn.h>
#include <sanitizer/gpu_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#ifdef HIP_TRAPS
extern "C" int hipDeviceGetAttribute(int *, int, int) { abort(); }
extern "C" int hipHostMalloc(void **, size_t, unsigned) { abort(); }
extern "C" int hipHostFree(void *) { abort(); }
#endif

static std::atomic<int> host_allocs, device_infos;
static void *host_buffer;

static std::atomic<int> reports;
extern "C" void __ubsan_on_report() { ++reports; }

// A loaded code object: the segment lives at a device address, the runtime
// keeps its host copy.
static const uint64_t kSegmentBase = 0x7e0000000000ull;
static const uint64_t kSegmentSize = 0x10000;
static const uint64_t kClientOff = 0x1000, kDataOff = 0x2000, kFileOff = 0x3000,
                      kTypeOff = 0x3100;
alignas(4096) static char segment[kSegmentSize], other_segment[kSegmentSize];
static const char elf[64] = "\x7f"
                            "ELF";

static std::atomic<uint64_t> bell;
static std::atomic<int> waits, destroys, finds;

static int Runtime(void *, uint32_t op, void *args) {
  switch (op) {
  case __GPU_OP_ALLOC_HOST: {
    __gpu_alloc_args *a = (__gpu_alloc_args *)args;
    ++host_allocs;
    // Owned by the runtime: the tool never frees it.
    a->p = host_buffer = aligned_alloc(4096, (a->bytes + 4095) & ~size_t(4095));
    return a->p ? __GPU_OK : __GPU_ERROR;
  }
  case __GPU_OP_DEVICE_INFO: {
    __gpu_device_args *a = (__gpu_device_args *)args;
    ++device_infos;
    a->count = 1;
    if (a->device != 0)
      return __GPU_ERROR;
    // One lane, like the host-side client.
    a->wavefront_size = 1;
    a->compute_units = 2;
    a->max_threads_per_cu = 2;
    strcpy(a->arch, "gfx950");
    return __GPU_OK;
  }
  case __GPU_OP_FIND_SYMBOL: {
    __gpu_symbol_args *a = (__gpu_symbol_args *)args;
    ++finds;
    if (a->code_object != 1 || strcmp(a->name, "__llvm_rpc_client"))
      return __GPU_ERROR;
    a->addr = kSegmentBase + kClientOff;
    a->bytes = sizeof(rpc::Client);
    return __GPU_OK;
  }
  case __GPU_OP_DOORBELL_CREATE: {
    __gpu_doorbell_args *a = (__gpu_doorbell_args *)args;
    a->handle = (void *)0x42;
    a->value = (uint64_t *)&bell;
    a->mailbox = nullptr; // no interrupt: the waiter sleeps to its timeout
    a->event_id = 0;
    return __GPU_OK;
  }
  case __GPU_OP_DOORBELL_WAIT: {
    __gpu_doorbell_args *a = (__gpu_doorbell_args *)args;
    ++waits;
    if (a->handle != (void *)0x42 || a->timeout_us == 0)
      return __GPU_ERROR;
    usleep(1000);
    return __GPU_OK;
  }
  case __GPU_OP_DOORBELL_DESTROY:
    ++destroys;
    return __GPU_OK;
  default:
    return __GPU_NOT_SUPPORTED;
  }
}

static int (*tool)(void *, uint32_t, void *);
static void *tool_ctx;

static int Attach() {
  auto attach =
      (int (*)(__gpu_attach *))dlsym(RTLD_DEFAULT, "__ubsan_gpu_attach");
  if (!attach)
    return -1;
  __gpu_attach a;
  memset(&a, 0, sizeof(a));
  a.size = sizeof(a);
  a.runtime = Runtime;
  a.page_size = 4096;
  int status = attach(&a);
  tool = a.tool;
  tool_ctx = a.tool_ctx;
  return status;
}

static __gpu_code_object CodeObject(uint64_t handle) {
  __gpu_code_object co;
  memset(&co, 0, sizeof(co));
  co.size = sizeof(co);
  co.handle = handle;
  co.device = 0;
  co.load_base = co.segment_base = kSegmentBase + (handle - 1) * kSegmentSize;
  co.load_size = kSegmentSize;
  co.host_segment = handle == 1 ? segment : other_segment;
  co.storage = elf;
  co.storage_size = sizeof(elf);
  return co;
}

// What the device code would do: report a signed overflow at device.hip:12:3.
static void DeviceReport() {
  struct {
    uint64_t file;
    uint32_t line, column;
    uint64_t type;
  } data = {kSegmentBase + kFileOff, 12, 3, kSegmentBase + kTypeOff};
  memcpy(segment + kDataOff, &data, sizeof(data));
  strcpy(segment + kFileOff, "device.hip");
  const uint16_t type[2] = {0 /* integer */, (5 << 1) | 1 /* signed i32 */};
  memcpy(segment + kTypeOff, type, sizeof(type));
  strcpy(segment + kTypeOff + sizeof(type), "'int'");

  __ubsan_offload_report r;
  memset(&r, 0, sizeof(r));
  r.data = kSegmentBase + kDataOff;
  r.val0 = 0x7fffffff;
  r.val1 = 1;
  r.kind = UBSAN_OFFLOAD_add_overflow;
  rpc::Client *client = reinterpret_cast<rpc::Client *>(segment + kClientOff);
  auto port = client->open<SANITIZER_OFFLOAD_UBSAN>();
  port.send([&](rpc::Buffer *b, uint32_t) { memcpy(b->data, &r, sizeof(r)); });
  // The port closes when it goes out of scope.
}

static bool WaitForReports(int n) {
  for (int i = 0; i < 5000 && reports < n; ++i)
    usleep(1000);
  return reports >= n;
}

int main() {
  // CHECK: attach: 0
  printf("attach: %d\n", Attach());
  // CHECK: unknown event: 1, MALLOC: 1
  printf("unknown event: %d, MALLOC: %d\n",
         tool(tool_ctx, 1000, nullptr) == __GPU_NOT_SUPPORTED,
         tool(tool_ctx, __GPU_EVENT_MALLOC, nullptr) == __GPU_NOT_SUPPORTED);

  // A code object without a client gets none.
  __gpu_code_object co = CodeObject(2);
  // CHECK: no client: status 0, host allocs 0
  int status = tool(tool_ctx, __GPU_EVENT_CODE_OBJECT_LOAD, &co);
  printf("no client: status %d, host allocs %d\n", status, (int)host_allocs);
  co = CodeObject(1);
  co.size = offsetof(__gpu_code_object, storage);
  // CHECK: short code object: error 1
  printf("short code object: error %d\n",
         tool(tool_ctx, __GPU_EVENT_CODE_OBJECT_LOAD, &co) == __GPU_ERROR);

  struct {
    __gpu_code_object co;
    uint64_t canary;
  } big = {CodeObject(1), 0xfeed};
  big.co.size = sizeof(big);
  status = tool(tool_ctx, __GPU_EVENT_CODE_OBJECT_LOAD, &big.co);
  bool planted = false;
  for (size_t i = 0; i + sizeof(void *) <= sizeof(rpc::Client); ++i) {
    void *p;
    memcpy(&p, segment + kClientOff + i, sizeof(p));
    planted |= p == host_buffer && p;
  }
  // CHECK: load: status 0, canary 1, host allocs 1, device info 1, client planted 1
  printf("load: status %d, canary %d, host allocs %d, device info %d, client "
         "planted %d\n",
         status, big.canary == 0xfeed, (int)host_allocs, device_infos > 0,
         planted);
  fflush(stdout);

  DeviceReport();
  // CHECK: device.hip:12:3: runtime error: signed integer overflow: 2147483647 + 1 cannot be represented in type 'int'
  bool got = WaitForReports(1);
  // CHECK: report: 1, server waited 1
  printf("report: %d, server waited %d\n", got, waits > 0);

  co = CodeObject(1);
  status = tool(tool_ctx, __GPU_EVENT_CODE_OBJECT_UNLOAD, &co);
  // CHECK: unload: 0
  printf("unload: %d\n", status);

  // SHUTDOWN joins the server thread; it makes no op call. The RPC buffer and
  // the doorbell are the runtime's to reclaim.
  status = tool(tool_ctx, __GPU_EVENT_SHUTDOWN, nullptr);
  int w = waits;
  usleep(300000);
  // CHECK: shutdown: 0, no waits after 1, destroys 0
  printf("shutdown: %d, no waits after %d, destroys %d\n", status, waits == w,
         (int)destroys);

  // Attach again, as after a re-initialization of the runtime.
  memset(segment + kClientOff, 0, sizeof(rpc::Client));
  // CHECK: re-attach: 0
  printf("re-attach: %d\n", Attach());
  co = CodeObject(1);
  status = tool(tool_ctx, __GPU_EVENT_CODE_OBJECT_LOAD, &co);
  // CHECK: load after re-attach: status 0, host allocs 2
  printf("load after re-attach: status %d, host allocs %d\n", status,
         (int)host_allocs);
  fflush(stdout);
  DeviceReport();
  // CHECK: device.hip:12:3: runtime error: signed integer overflow
  got = WaitForReports(2);
  // CHECK: second report: 1
  printf("second report: %d\n", got);
  tool(tool_ctx, __GPU_EVENT_CODE_OBJECT_UNLOAD, &co);
  tool(tool_ctx, __GPU_EVENT_SHUTDOWN, nullptr);
  return 0;
}
