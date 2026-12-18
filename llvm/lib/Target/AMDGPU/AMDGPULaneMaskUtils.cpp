//===- AMDGPULaneMaskUtils.cpp -----------------------------------*- C++ -*-==//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "AMDGPULaneMaskUtils.h"

#include "GCNSubtarget.h"
#include "MCTargetDesc/AMDGPUMCTargetDesc.h"
#include "SIRegisterInfo.h"
#include "llvm/CodeGen/MachineFunction.h"
#include "llvm/CodeGen/MachineInstr.h"
#include "llvm/CodeGen/MachineRegisterInfo.h"

using namespace llvm;

/// Check whether the register could be a lane-mask register.
///
/// It does not distinguish between lane-masks and scalar registers that happen
/// to have the right bitsize.
bool AMDGPULaneMaskUtils::maybeLaneMask(Register Reg) const {
  MachineRegisterInfo &MRI = MF.getRegInfo();
  const GCNSubtarget &ST = MF.getSubtarget<GCNSubtarget>();
  const SIInstrInfo *TII = ST.getInstrInfo();
  return TII->getRegisterInfo().isSGPRReg(MRI, Reg) &&
         TII->getRegisterInfo().getRegSizeInBits(Reg, MRI) ==
             ST.getWavefrontSize();
}

/// Determine whether the lane-mask register \p Reg is a wave-wide constant.
/// If so, the value is stored in \p Val.
bool AMDGPULaneMaskUtils::isConstantLaneMask(
    Register Reg, bool &Val, MachineBasicBlock &MBB,
    MachineBasicBlock::iterator MBBIter) const {
  MachineInstr *MI = nullptr;
  for (;;) {
    MI = getRegisterInfo().getDomVRegDefInBasicBlock(Reg, MBB, MBBIter);
    if (!MI)
      return false;

    if (MI->getOpcode() == AMDGPU::IMPLICIT_DEF)
      return true;

    if (MI->getOpcode() != AMDGPU::COPY)
      break;

    Reg = MI->getOperand(1).getReg();
    if (!Register::isVirtualRegister(Reg))
      return false;
    if (!maybeLaneMask(Reg))
      return false;
    MBBIter = MI->getIterator();
  }

  if (MI->getOpcode() != LMC.MovOpc)
    return false;

  if (!MI->getOperand(1).isImm())
    return false;

  int64_t Imm = MI->getOperand(1).getImm();
  if (Imm == 0) {
    Val = false;
    return true;
  }
  if (Imm == -1) {
    Val = true;
    return true;
  }

  return false;
}

/// Create a virtual lanemask register.
Register AMDGPULaneMaskUtils::createLaneMaskReg() const {
  MachineRegisterInfo &MRI = MF.getRegInfo();
  return MRI.createVirtualRegister(LMC.LaneMaskRC);
}

/// Classify \p Reg by its relationship to EXEC.
LaneMaskKind
AMDGPULaneMaskUtils::classifyLaneMask(Register Reg, MachineBasicBlock &MBB,
                                      MachineBasicBlock::iterator I,
                                      AMDGPULaneMaskAnalysis *LMA) const {
  if (Reg == LMC.ExecReg)
    return LaneMaskKind::Exec;

  bool Val = false;
  if (isConstantLaneMask(Reg, Val, MBB, I))
    return Val ? LaneMaskKind::Exec : LaneMaskKind::Zero;

  if (LMA && LMA->isSubsetOfExec(Reg, MBB, I))
    return LaneMaskKind::Subset;

  return LaneMaskKind::None;
}

/// Conservatively determine whether the \p Reg is a subset of EXEC for
/// \p UseBlock, i.e. it returns true if it can statically prove that
/// (Reg & EXEC) == Reg when used in \p UseBlock.
bool AMDGPULaneMaskAnalysis::isSubsetOfExec(Register Reg,
                                         MachineBasicBlock &UseBlock,
                                         MachineBasicBlock::iterator I,
                                         unsigned RemainingDepth) {
  MachineInstr *DefInstr = nullptr;
  const AMDGPU::LaneMaskConstants &LMC = LMU.getLaneMaskConsts();

  for (;;) {
    if (!Register::isVirtualRegister(Reg)) {
      if (Reg == LMC.ExecReg &&
          (!DefInstr || DefInstr->getParent() == &UseBlock))
        return true;
      return false;
    }

    DefInstr =
        LMU.getRegisterInfo().getDomVRegDefInBasicBlock(Reg, UseBlock, I);
    if (!DefInstr)
      return false;
    if (DefInstr->getOpcode() == AMDGPU::COPY) {
      Reg = DefInstr->getOperand(1).getReg();
      I = DefInstr->getIterator();
      continue;
    }

    if (DefInstr->getOpcode() == LMC.MovOpc) {
      if (DefInstr->getOperand(1).isImm() &&
          DefInstr->getOperand(1).getImm() == 0)
        return true;
      return false;
    }

    break;
  }

  if (DefInstr->getParent() != &UseBlock)
    return false;

  // V_CMP_xx always return a subset of EXEC.
  if (DefInstr->isCompare() &&
      (SIInstrInfo::isVOPC(*DefInstr) || SIInstrInfo::isVOP3(*DefInstr)))
    return true;

  if (!RemainingDepth--)
    return false;

  bool LikeOr = DefInstr->getOpcode() == LMC.OrOpc ||
                DefInstr->getOpcode() == LMC.XorOpc ||
                DefInstr->getOpcode() == LMC.CSelectOpc;
  bool IsAnd = DefInstr->getOpcode() == LMC.AndOpc;
  bool IsAndN2 = DefInstr->getOpcode() == LMC.AndN2Opc;
  if (LikeOr || IsAnd || IsAndN2) {
    const MachineOperand &Op1 = DefInstr->getOperand(1);
    bool FirstIsSubset = (Op1.isImm() && Op1.getImm() == 0) ||
                         (Op1.isReg() && isSubsetOfExec(Op1.getReg(), UseBlock,
                                                        DefInstr->getIterator(),
                                                        RemainingDepth));
    if (!FirstIsSubset && (LikeOr || IsAndN2))
      return false;

    if (FirstIsSubset && (IsAnd || IsAndN2))
      return true;

    const MachineOperand &Op2 = DefInstr->getOperand(2);
    bool SecondIsSubset =
        (Op2.isImm() && Op2.getImm() == 0) ||
        (Op2.isReg() &&
         isSubsetOfExec(Op2.getReg(), UseBlock, DefInstr->getIterator(),
                        RemainingDepth));
    if (!SecondIsSubset)
      return false;

    return true;
  }

  return false;
}
