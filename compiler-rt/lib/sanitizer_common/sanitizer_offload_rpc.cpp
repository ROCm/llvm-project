//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Host RPC server for device sanitizer reports. One server, many opcode
// handlers. Prefers liboffload's server when present. Otherwise plants a
// client on each executable's empty __llvm_rpc_client, sharing one buffer
// per device.
//
//===----------------------------------------------------------------------===//

#include "sanitizer_offload_rpc.h"

#include <dlfcn.h>
#include <pthread.h>

#include "sanitizer_allocator_internal.h"
#include "sanitizer_atomic.h"
#include "sanitizer_common.h"
#include "sanitizer_libc.h"
#include "sanitizer_mutex.h"
#include "sanitizer_offload.h"
#include "sanitizer_placement_new.h"
#include "sanitizer_posix.h"
#include "shared/rpc.h"

namespace __sanitizer {
namespace {

struct DeviceRpc {
  void* Buffer;
  rpc::Server* Server;
  u32 Ports;
  u32 Lanes;
};

struct Rpc {
  Offload::Doorbell Bell{};
  InternalMmapVectorNoCtor<DeviceRpc> Slots{};
  InternalMmapVectorNoCtor<Offload::Handler> Handlers{};
  void* Thread{};
  bool Liboffload{};
  bool RegisteredLiboffload{};
  atomic_uint8_t Halt{};
  Mutex Mtx{};
  Mutex HandlerMtx{};
};

Rpc State;

Rpc& GetRpc() { return State; }

u32 Dispatch(Rpc& R, void* PortPtr, u32 Lanes) {
  Lock L(&R.HandlerMtx);
  for (uptr I = 0; I < R.Handlers.size(); ++I) {
    u32 Status = R.Handlers[I](PortPtr, Lanes);
    if (Status != rpc::RPC_UNHANDLED_OPCODE)
      return Status;
  }
  return rpc::RPC_UNHANDLED_OPCODE;
}

bool TryLiboffload(Rpc& R) {
  using RegisterFn = void (*)(u32 (*)(void*, u32));
  auto Register = reinterpret_cast<RegisterFn>(
      dlsym(RTLD_DEFAULT, "__tgt_register_rpc_callback"));
  if (!Register) {
    R.Liboffload = false;
    return false;
  }
  if (!R.RegisteredLiboffload) {
    Register([](void* Port, u32 Lanes) -> u32 {
      return Dispatch(GetRpc(), Port, Lanes);
    });
    R.RegisteredLiboffload = true;
    VReport(1, "%s: device reports through the offload runtime's server\n",
            SanitizerToolName);
  }
  R.Liboffload = true;
  return true;
}

void DrainSlot(DeviceRpc& D) {
  if (!D.Server)
    return;
  while (auto Port = D.Server->try_open(D.Lanes)) {
    if (Dispatch(GetRpc(), &*Port, D.Lanes) == rpc::RPC_UNHANDLED_OPCODE)
      VReport(1, "%s: unexpected opcode 0x%x on the report channel\n",
              SanitizerToolName, Port->get_opcode());
  }
}

void DrainAll(Rpc& R) {
  for (uptr I = 0; I < R.Slots.size(); ++I) DrainSlot(R.Slots[I]);
}

void FailRpc() {
  Report("ERROR: %s: failed to start device RPC\n", SanitizerToolName);
  Die();
}

void PlantSignal(Rpc& R, void* Buffer) {
  auto* Bell = reinterpret_cast<rpc::Doorbell*>(static_cast<u8*>(Buffer) +
                                                rpc::Server::doorbell_offset());
  Bell->value = reinterpret_cast<uint64_t*>(R.Bell.Value);
  Bell->mailbox = reinterpret_cast<uint64_t*>(R.Bell.Mailbox);
  Bell->event_id = R.Bell.Event;
}

// The buffer and server of device slot I, created on first use with Alloc.
template <typename AllocFn>
DeviceRpc& EnsureSlot(Rpc& R, uptr I, u32 Lanes, u32 MaxWaves, AllocFn Alloc) {
  while (R.Slots.size() <= I) {
    DeviceRpc Empty = {};
    R.Slots.push_back(Empty);
  }
  DeviceRpc& Slot = R.Slots[I];
  if (Slot.Buffer)
    return Slot;
  Slot.Lanes = Lanes;
  Slot.Ports = MaxWaves;
  if (Slot.Ports > rpc::MAX_PORT_COUNT)
    Slot.Ports = rpc::MAX_PORT_COUNT;
  const uptr Bytes = rpc::Server::allocation_size(Slot.Lanes, Slot.Ports);
  void* Buffer = nullptr;
  if (!Alloc(Bytes, &Buffer) || !Buffer)
    FailRpc();
  internal_memset(Buffer, 0, Bytes);
  PlantSignal(R, Buffer);
  Slot.Buffer = Buffer;
  Slot.Server = new (InternalAlloc(sizeof(rpc::Server)))
      rpc::Server(Slot.Ports, Slot.Buffer);
  VReport(1, "%s: serving device reports on GPU %zu, %u ports, %u lanes\n",
          SanitizerToolName, I, Slot.Ports, Slot.Lanes);
  return Slot;
}

// Builds the client for Slot and hands its bytes to Install.
template <typename InstallFn>
bool InstallClient(const DeviceRpc& Slot, InstallFn Install) {
  auto* Client = new (InternalAlloc(sizeof(rpc::Client)))
      rpc::Client(Slot.Ports, Slot.Buffer);
  const bool Installed = Install(Client, sizeof(*Client));
  Client->~Client();
  InternalFree(Client);
  return Installed;
}

void StartThread(Rpc& R, Offload& O, void* (*Loop)(void*)) {
  if (R.Thread)
    return;
  if (atomic_load_relaxed(&R.Halt) ||
      !(R.Thread = internal_start_thread(Loop, &O)))
    FailRpc();
}

}  // namespace

int internal_pthread_create(void* Th, void* Attr, void* (*Callback)(void*),
                            void* Param) {
  return pthread_create(reinterpret_cast<pthread_t*>(Th),
                        reinterpret_cast<const pthread_attr_t*>(Attr), Callback,
                        Param);
}

int internal_pthread_join(void* Th, void** Ret) {
  return pthread_join(reinterpret_cast<pthread_t>(Th), Ret);
}

void* OffloadRpc::ServerLoop(void* Arg) {
  Offload& O = *static_cast<Offload*>(Arg);
  Rpc& R = GetRpc();
  for (;;) {
    if (!atomic_load_relaxed(&R.Halt))
      O.WaitDoorbell(R.Bell);
    Lock L(&R.Mtx);
    DrainAll(R);
    if (atomic_load_relaxed(&R.Halt))
      break;
  }
  return nullptr;
}

void OffloadRpc::RegisterHandler(Offload::Handler Fn) {
  Rpc& R = GetRpc();
  Lock L(&R.HandlerMtx);
  for (uptr I = 0; I < R.Handlers.size(); ++I)
    if (R.Handlers[I] == Fn)
      return;
  R.Handlers.push_back(Fn);
}

void OffloadRpc::Flush() {
  Rpc& R = GetRpc();
  Lock L(&R.Mtx);
  if (R.Liboffload)
    return;
  DrainAll(R);
}

void OffloadRpc::Start(Offload& O, hsa_executable_t Exec) {
  Rpc& R = GetRpc();
  Lock L(&R.Mtx);
  if (!O.Ready() || atomic_load_relaxed(&R.Halt))
    return;
  if (TryLiboffload(R))
    return;

  if (!R.Bell.Handle && !O.CreateDoorbell(&R.Bell))
    FailRpc();

  for (uptr I = 0; I < O.Devices().size(); ++I) {
    const Offload::Device& D = O.Devices()[I];
    u64 Addr = 0;
    if (!O.Lookup(Exec, "__llvm_rpc_client", D.Agent, &Addr))
      continue;

    const DeviceRpc& Slot =
        EnsureSlot(R, I, D.Lanes, D.MaxWaves, [&](uptr Bytes, void** Out) {
          for (const Offload::MemoryPool& P : O.Pools()) {
            if (O.IsCpu(P.Agent) && P.HostAccess &&
                (P.Flags & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_FINE_GRAINED))
              return O.Alloc(P, Bytes, Out);
          }
          return false;
        });
    if (!InstallClient(Slot, [&](const void* Client, uptr Size) {
          return O.Copy(reinterpret_cast<void*>(Addr), Client, Size);
        }))
      FailRpc();

    StartThread(R, O, ServerLoop);
  }
}

void OffloadRpc::StartCodeObject(Offload& O, const __gpu_code_object& Co) {
  Rpc& R = GetRpc();
  Lock L(&R.Mtx);
  if (!O.Ready() || atomic_load_relaxed(&R.Halt))
    return;
  if (TryLiboffload(R))
    return;

  // No client: the code object has no device sanitizer reports.
  u64 Addr = 0, Bytes = 0;
  if (!O.FindSymbol(Co.handle, "__llvm_rpc_client", &Addr, &Bytes))
    return;
  // The client reaches the device with the segment at freeze.
  if (!Co.host_segment || Addr < Co.segment_base ||
      Addr + sizeof(rpc::Client) > Co.load_base + Co.load_size ||
      (Bytes && Bytes < sizeof(rpc::Client)))
    FailRpc();
  u32 Lanes = 0, MaxWaves = 0;
  if (!O.GpuDevice(Co.device, &Lanes, &MaxWaves))
    FailRpc();
  if (!R.Bell.Handle && !O.CreateDoorbell(&R.Bell))
    FailRpc();

  const DeviceRpc& Slot =
      EnsureSlot(R, Co.device, Lanes, MaxWaves,
                 [&](uptr Size, void** Out) { return O.AllocHost(Size, Out); });
  InstallClient(Slot, [&](const void* Client, uptr Size) {
    internal_memcpy(
        static_cast<char*>(Co.host_segment) + (Addr - Co.segment_base), Client,
        Size);
    return true;
  });

  StartThread(R, O, ServerLoop);
}

void OffloadRpc::Stop(Offload& O) {
  Rpc& R = GetRpc();
  void* Join = nullptr;
  {
    Lock L(&R.Mtx);
    R.Liboffload = false;
    atomic_store_relaxed(&R.Halt, 1);
    if (R.Thread) {
      if (R.Bell.Handle)
        O.RingDoorbell(R.Bell);
      Join = R.Thread;
      R.Thread = nullptr;
    }
  }
  if (Join)
    internal_join_thread(Join);

  Lock L(&R.Mtx);
  if (R.Thread)
    return;
  // A GPU runtime stops in its SHUTDOWN event, where no op or HIP call is
  // made: the RPC buffers and the doorbell are the runtime's to reclaim.
  const bool Hsa = !O.UsesGpuRuntime();
  for (uptr I = 0; I < R.Slots.size(); ++I) {
    if (R.Slots[I].Server) {
      R.Slots[I].Server->~Server();
      InternalFree(R.Slots[I].Server);
    }
    if (R.Slots[I].Buffer && Hsa)
      O.Free(R.Slots[I].Buffer);
  }
  R.Slots.clear();
  if (R.Bell.Handle) {
    if (Hsa)
      O.DestroyDoorbell(R.Bell);
    R.Bell = {};
  }
  atomic_store_relaxed(&R.Halt, 0);
}

}  // namespace __sanitizer
