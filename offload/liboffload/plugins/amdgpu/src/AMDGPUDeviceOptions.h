//===- AMDGPUDeviceOptions.h - AMDGPU per-device options --------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef OFFLOAD_PLUGIN_AMDGPU_AMDGPUDEVICEOPTIONS_H
#define OFFLOAD_PLUGIN_AMDGPU_AMDGPUDEVICEOPTIONS_H

#include "DeviceOptions.h"

#include "llvm/ADT/StringRef.h"

#include <string>

namespace llvm::offload::plugin {

/// Runtime options of an AMDGPU device.
struct AMDGPUDeviceOptionsTy {
  /// Use ROCm 5.7 interface for multiple SDMA engines.
  DeviceOptionTy<bool> UseMultipleSdmaEngines{
      "LIBOMPTARGET_AMDGPU_USE_MULTIPLE_SDMA_ENGINES", false};

  /// Where kernel arguments live: "fine" (fine-grained host memory, the HSA
  /// kernarg pool), "coarse" (coarse-grained host memory) or "device"
  /// (coarse-grained device memory the host writes through the PCIe BAR).
  DeviceOptionTy<std::string> KernargMemory{
      "LIBOMPTARGET_AMDGPU_KERNARG_MEMORY", "coarse"};

  /// Use agent-scope fences between dependent kernels on a stream, with
  /// system-scope releases where the stream's results leave the device.
  DeviceOptionTy<bool> AgentScopeFences{
      "LIBOMPTARGET_AMDGPU_AGENT_SCOPE_FENCES", false};

  AMDGPUDeviceOptionsTy() = default;

  /// Initialize the options with the defaults for the architecture. Values set
  /// through environment variables override the architecture defaults.
  AMDGPUDeviceOptionsTy(StringRef Arch, bool IsAPU) {
    // Adjust the defaults here for specific architectures.
    if (Arch == "gfx90a" || Arch == "gfx950" || (Arch == "gfx942" && !IsAPU))
      UseMultipleSdmaEngines = true;

    // As ROCclr does: kernel arguments in device memory on discrete gfx94x and
    // gfx950, and in coarse-grained host memory elsewhere.
    if (!IsAPU && (Arch.starts_with("gfx94") || Arch == "gfx950"))
      KernargMemory = std::string("device");

    // Read the environment variables after the architecture defaults are set so
    // that values set by the user take precedence.
    UseMultipleSdmaEngines.readFromEnv();
    KernargMemory.readFromEnv();
    AgentScopeFences.readFromEnv();
  }
};

} // namespace llvm::offload::plugin

#endif // OFFLOAD_PLUGIN_AMDGPU_AMDGPUDEVICEOPTIONS_H
