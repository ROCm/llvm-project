//===- AMDGPUMachineCycleUtils.h - Machine cycle helpers --------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
/// \file
/// Various utility functions for picking cycle-aware dominating insertion
/// points during code generation.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIB_TARGET_AMDGPU_AMDGPUMACHINECYCLEUTILS_H
#define LLVM_LIB_TARGET_AMDGPU_AMDGPUMACHINECYCLEUTILS_H

#include "llvm/ADT/ArrayRef.h"
#include "llvm/CodeGen/MachineCycleAnalysis.h"

namespace llvm {

class MachineBasicBlock;
class MachineDominatorTree;

namespace AMDGPU {

/// Find a block that dominates all entries of cycle \p C in \p MCI, using
/// \p MDT.
MachineBasicBlock *getCycleDomBB(const MachineCycleInfo &MCI,
                                 const MachineDominatorTree &MDT, CycleRef C);

/// Find the nearest common dominator of \p Blocks, hoisted out of its
/// outermost cycle in \p MCI so the result is loop-invariant, using \p MDT.
MachineBasicBlock *getLoopInvariantDomBB(const MachineCycleInfo &MCI,
                                         const MachineDominatorTree &MDT,
                                         ArrayRef<MachineBasicBlock *> Blocks);

} // end namespace AMDGPU
} // end namespace llvm

#endif // LLVM_LIB_TARGET_AMDGPU_AMDGPUMACHINECYCLEUTILS_H
