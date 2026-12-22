//===- AMDGPUMachineCycleUtils.cpp - Machine cycle helpers ----------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "AMDGPUMachineCycleUtils.h"
#include "llvm/ADT/iterator_range.h"
#include "llvm/CodeGen/MachineBasicBlock.h"
#include "llvm/CodeGen/MachineDominators.h"

using namespace llvm;

MachineBasicBlock *AMDGPU::getCycleDomBB(const MachineCycleInfo &MCI,
                                         const MachineDominatorTree &MDT,
                                         CycleRef C) {
  // If the insertion point lands on a cycle entry, move it to a block that
  // dominates all entries.
  if (MCI.isReducible(C)) {
    if (auto *IDom = MDT.getNode(MCI.getHeader(C))->getIDom())
      return IDom->getBlock();
    llvm_unreachable("Expected cycle to have an IDom.");
    return nullptr;
  }

  ArrayRef<MachineBasicBlock *> Entries = MCI.getEntries(C);
  assert(!Entries.empty() && "Expected cycle to have at least one entry.");
  MachineBasicBlock *EntryBB = Entries[0];
  for (unsigned I = 1; I < Entries.size(); ++I)
    EntryBB = MDT.findNearestCommonDominator(EntryBB, Entries[I]);
  return EntryBB;
}

MachineBasicBlock *
AMDGPU::getLoopInvariantDomBB(const MachineCycleInfo &MCI,
                              const MachineDominatorTree &MDT,
                              ArrayRef<MachineBasicBlock *> Blocks) {
  assert(!Blocks.empty());
  MachineBasicBlock *L =
      MDT.findNearestCommonDominator(llvm::iterator_range(Blocks));

  CycleRef C = MCI.getTopLevelParentCycle(L);
  if (!C)
    return L;
  return getCycleDomBB(MCI, MDT, C);
}
