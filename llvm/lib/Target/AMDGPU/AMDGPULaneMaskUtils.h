//===- AMDGPULaneMaskUtils.h - Exec/lane mask helper functions -*- C++ -*--===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
/// \file
/// Various utility functions for dealing with lane masks during code
/// generation.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIB_TARGET_AMDGPU_UTILS_AMDGPULANEMASKUTILS_H
#define LLVM_LIB_TARGET_AMDGPU_UTILS_AMDGPULANEMASKUTILS_H

#include "GCNSubtarget.h"
#include "SIRegisterInfo.h"
#include "llvm/CodeGen/MachineBasicBlock.h"
#include "llvm/CodeGen/Register.h"

namespace llvm {

class AMDGPULaneMaskAnalysis;
class GCNSubtarget;
class MachineFunction;

namespace AMDGPU {

class LaneMaskConstants {
public:
  const Register ExecReg;
  const Register VccReg;
  const unsigned AndOpc;
  const unsigned AndTermOpc;
  const unsigned AndN1SaveExecOpc; // GFX9+ only
  const unsigned AndN2Opc;
  const unsigned AndN2SaveExecOpc;
  const unsigned AndN2TermOpc;
  const unsigned AndN2WrExecOpc; // GFX10+ (HasNoSdstCMPX) only
  const unsigned AndSaveExecOpc;
  const unsigned AndSaveExecTermOpc;
  const unsigned BfmOpc;
  const unsigned CMovOpc;
  const unsigned CmpLgOpc; // GFX8+ only in wave64
  const unsigned CSelectOpc;
  const unsigned MovOpc;
  const unsigned MovTermOpc;
  const unsigned NotOpc;
  const unsigned OrOpc;
  const unsigned OrN2Opc;
  const unsigned OrTermOpc;
  const unsigned OrSaveExecOpc;
  const unsigned XorOpc;
  const unsigned XorTermOpc;
  const unsigned WQMOpc;
  const TargetRegisterClass *LaneMaskRC;

  constexpr LaneMaskConstants(bool IsWave32)
      : ExecReg(IsWave32 ? AMDGPU::EXEC_LO : AMDGPU::EXEC),
        VccReg(IsWave32 ? AMDGPU::VCC_LO : AMDGPU::VCC),
        AndOpc(IsWave32 ? AMDGPU::S_AND_B32 : AMDGPU::S_AND_B64),
        AndTermOpc(IsWave32 ? AMDGPU::S_AND_B32_term : AMDGPU::S_AND_B64_term),
        AndN1SaveExecOpc(IsWave32 ? AMDGPU::S_ANDN1_SAVEEXEC_B32
                                  : AMDGPU::S_ANDN1_SAVEEXEC_B64),
        AndN2Opc(IsWave32 ? AMDGPU::S_ANDN2_B32 : AMDGPU::S_ANDN2_B64),
        AndN2SaveExecOpc(IsWave32 ? AMDGPU::S_ANDN2_SAVEEXEC_B32
                                  : AMDGPU::S_ANDN2_SAVEEXEC_B64),
        AndN2TermOpc(IsWave32 ? AMDGPU::S_ANDN2_B32_term
                              : AMDGPU::S_ANDN2_B64_term),
        AndN2WrExecOpc(IsWave32 ? AMDGPU::S_ANDN2_WREXEC_B32
                                : AMDGPU::S_ANDN2_WREXEC_B64),
        AndSaveExecOpc(IsWave32 ? AMDGPU::S_AND_SAVEEXEC_B32
                                : AMDGPU::S_AND_SAVEEXEC_B64),
        AndSaveExecTermOpc(IsWave32 ? AMDGPU::S_AND_SAVEEXEC_B32_term
                                    : AMDGPU::S_AND_SAVEEXEC_B64_term),
        BfmOpc(IsWave32 ? AMDGPU::S_BFM_B32 : AMDGPU::S_BFM_B64),
        CMovOpc(IsWave32 ? AMDGPU::S_CMOV_B32 : AMDGPU::S_CMOV_B64),
        CmpLgOpc(IsWave32 ? AMDGPU::S_CMP_LG_U32 : AMDGPU::S_CMP_LG_U64),
        CSelectOpc(IsWave32 ? AMDGPU::S_CSELECT_B32 : AMDGPU::S_CSELECT_B64),
        MovOpc(IsWave32 ? AMDGPU::S_MOV_B32 : AMDGPU::S_MOV_B64),
        MovTermOpc(IsWave32 ? AMDGPU::S_MOV_B32_term : AMDGPU::S_MOV_B64_term),
        NotOpc(IsWave32 ? AMDGPU::S_NOT_B32 : AMDGPU::S_NOT_B64),
        OrOpc(IsWave32 ? AMDGPU::S_OR_B32 : AMDGPU::S_OR_B64),
        OrN2Opc(IsWave32 ? AMDGPU::S_ORN2_B32 : AMDGPU::S_ORN2_B64),
        OrTermOpc(IsWave32 ? AMDGPU::S_OR_B32_term : AMDGPU::S_OR_B64_term),
        OrSaveExecOpc(IsWave32 ? AMDGPU::S_OR_SAVEEXEC_B32
                               : AMDGPU::S_OR_SAVEEXEC_B64),
        XorOpc(IsWave32 ? AMDGPU::S_XOR_B32 : AMDGPU::S_XOR_B64),
        XorTermOpc(IsWave32 ? AMDGPU::S_XOR_B32_term : AMDGPU::S_XOR_B64_term),
        WQMOpc(IsWave32 ? AMDGPU::S_WQM_B32 : AMDGPU::S_WQM_B64),
        LaneMaskRC(IsWave32 ? &AMDGPU::SReg_32RegClass
                            : &AMDGPU::SReg_64RegClass) {}

  static inline const LaneMaskConstants &get(const GCNSubtarget &ST);
};

static constexpr LaneMaskConstants LaneMaskConstants32 =
    LaneMaskConstants(/*IsWave32=*/true);
static constexpr LaneMaskConstants LaneMaskConstants64 =
    LaneMaskConstants(/*IsWave32=*/false);

inline const LaneMaskConstants &LaneMaskConstants::get(const GCNSubtarget &ST) {
  unsigned WavefrontSize = ST.getWavefrontSize();
  assert(WavefrontSize == 32 || WavefrontSize == 64);
  return WavefrontSize == 32 ? LaneMaskConstants32 : LaneMaskConstants64;
}

} // end namespace AMDGPU

/// How a lane mask relates to EXEC is derived for an arbitrary register using
/// \ref AMDGPULaneMaskUtils::classifyLaneMask.
enum class LaneMaskKind {
  None,   ///< Superset/unknown; emit Reg & EXEC.
  Zero,   ///< LaneMask is 0
  Subset, ///< LaneMask is subset of EXEC, therefore EXEC masking can be skipped
  Exec,   ///< LaneMask is EXEC
};

/// \brief Helper class for lane-mask related tasks.
class AMDGPULaneMaskUtils {
private:
  MachineFunction &MF;
  const AMDGPU::LaneMaskConstants &LMC;

public:
  AMDGPULaneMaskUtils() = delete;
  explicit AMDGPULaneMaskUtils(MachineFunction &MF)
      : MF(MF),
        LMC(AMDGPU::LaneMaskConstants::get(MF.getSubtarget<GCNSubtarget>())) {}

  const AMDGPU::LaneMaskConstants &getLaneMaskConsts() const { return LMC; }

  const SIRegisterInfo &getRegisterInfo() const {
    return *MF.getSubtarget<GCNSubtarget>().getRegisterInfo();
  }

  bool maybeLaneMask(Register Reg) const;
  bool isConstantLaneMask(Register Reg, bool &Val, MachineBasicBlock &MBB,
                          MachineBasicBlock::iterator I) const;

  Register createLaneMaskReg() const;

  /// Classify \p Reg by its relationship to EXEC at \p I in \p MBB.
  LaneMaskKind classifyLaneMask(Register Reg, MachineBasicBlock &MBB,
                                MachineBasicBlock::iterator I,
                                AMDGPULaneMaskAnalysis *LMA = nullptr) const;
};

/// Lazy analyses of lane masks.
class AMDGPULaneMaskAnalysis {
private:
  AMDGPULaneMaskUtils LMU;

public:
  AMDGPULaneMaskAnalysis(MachineFunction &MF) : LMU(MF) {}

  bool isSubsetOfExec(Register Reg, MachineBasicBlock &UseBlock,
                      MachineBasicBlock::iterator I,
                      unsigned RemainingDepth = 5);
};

} // namespace llvm

#endif // LLVM_LIB_TARGET_AMDGPU_UTILS_AMDGPULANEMASKUTILS_H
