//===-- OpenMP/AMDGPUSupport.h - AMDGPU-specific device support -*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Downstream: liboffload helpers for AMDGPU-specific features that the
// liboffload API doesn't expose. Gate their use with the BackendConfig flags.
//
//===----------------------------------------------------------------------===//

#ifndef OMPTARGET_OPENMP_AMDGPUSUPPORT_H
#define OMPTARGET_OPENMP_AMDGPUSUPPORT_H

#include "OffloadAPI.h"

#include <cstdint>

struct __tgt_device_image;

namespace llvm::offload::tmp {

/// Report why \p Image is incompatible with \p Platform's devices (XNACK).
void __ol_tgt_CheckInvalidImage(ol_platform_handle_t Platform,
                                __tgt_device_image *Image);

/// Whether \p Device is an APU.
bool __ol_tgt_IsAPU(ol_device_handle_t Device);

/// Diagnose the zero-copy configuration of \p Device.
void __ol_tgt_ZeroCopySanityChecksAndDiag(ol_device_handle_t Device,
                                          bool IsUnifiedSharedMemory,
                                          bool IsAutoZeroCopy,
                                          bool IsEagerMaps);

/// Prefault [\p Ptr, \p Ptr + \p Size) in the GPU page table of \p Device.
void __ol_tgt_PrepopulatePageTable(ol_device_handle_t Device, void *Ptr,
                                   int64_t Size);

} // namespace llvm::offload::tmp

#endif // OMPTARGET_OPENMP_AMDGPUSUPPORT_H
