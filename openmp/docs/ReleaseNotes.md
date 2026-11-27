# OpenMP 21.0.0 Release Notes

:::{warning}
These are in-progress notes for the upcoming LLVM 19.0.0 release.
Release notes for previous releases can be found on
[the Download Page](https://releases.llvm.org/download.html).
:::

## Introduction

This document contains the release notes for the OpenMP runtime, release 19.0.0.
Here we describe the status of OpenMP, including major improvements
from the previous release. All OpenMP releases may be downloaded
from the [LLVM releases web site](https://llvm.org/releases/).

## Non-comprehensive list of changes in this release

- Removed the standalone build mode. It is redundant with the runtimes default
  build.

- `LIBOMPTARGET_INFO` and offloading error messages now report the full path to
  the source file instead of only the base filename

- The AMDGPU plugin orders a kernel after the previous operation of its stream
  with the dispatch packet's BARRIER bit instead of a barrier-AND packet when
  both are on the same queue (`LIBOMPTARGET_AMDGPU_KERNEL_BARRIER_BIT=false`
  restores the barrier-AND packet).

- The AMDGPU plugin places kernel arguments in device memory on discrete gfx94x
  and gfx950 devices, and in coarse-grained host memory elsewhere, instead of
  the fine-grained kernarg pool, which the GPU does not cache
  (`LIBOMPTARGET_AMDGPU_KERNARG_MEMORY=fine|coarse|device`).

- The AMDGPU plugin can use agent-scope memory fences between dependent kernels
  on a stream, with system-scope releases where results leave the device
  (`LIBOMPTARGET_AMDGPU_AGENT_SCOPE_FENCES`, default off).

- libomptarget can issue `nowait` target constructs on in-order device queues
  owned by the encountering task, keyed by an address (pseudo-streams; new entry
  points `__tgt_target_kernel_stream`,
  `__tgt_target_data_{begin,end,update}_stream_mapper`,
  `__tgt_target_stream_wait` and `__tgt_target_task_finish`). Compilers use them
  with `-fopenmp-pseudo-streams`. `LIBOMPTARGET_PSEUDO_STREAM_MAX_PENDING`
  bounds the work a stream holds before it is completed.

### Device Runtime

- Changed the OpenMP DeviceRTL to use 'generic' IR. The
  `LIBOMPTARGET_DEVICE_ARCHITECTURES` CMake argument is now unused and will
  always build support for AMDGPU and NVPTX targets.
- Updated the offloading entry format but retained backwards compatibility with
  the old format.
- The LLVM_ENABLE_PROJECTS=openmp build mode has been removed.

