//===- AMDGPUFetchWindowPlacement.cpp - Place loops in fetch windows ------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
/// \file
/// GFX940-family targets (gfx942, gfx950) coalesce consecutive VMEM instructions
/// only within the fetch window where the run starts and the next one. Where an
/// innermost loop sits within the window affects runs of VMEM instructions in
/// that loop: a run that does not start on a window boundary can spill into a
/// third window and stall on issue. Branch-target fetch crossings are not
/// modeled here.
///
/// This pass runs after all code size changes. It computes exact byte offsets,
/// scores the eight 4-byte shifts of each innermost loop by the frequency
/// weighted cost above, and inserts the chosen number of s_nop in a block that
/// precedes the loop in layout. A shallower loop is preferred, and the coldest
/// block breaks a tie. The search stops at an aligned block, which would absorb
/// a pad placed before it. A pad block that is itself in a loop gets at most
/// one s_nop: a longer chain would run on every iteration of that loop, and the
/// trip count is not known. A shift that would move a block hotter than the
/// loop being placed is refused when that block is not part of an innermost
/// loop scored later. The 32-byte header alignment from
/// SITargetLowering::getPrefLoopAlignment is dropped for loops handled here.
/// Loops with a user requested alignment (llvm.loop.align, -align-loops) are
/// left alone, and no shift may break a later user requested alignment.
///
//===----------------------------------------------------------------------===//

#include "AMDGPU.h"
#include "GCNSubtarget.h"
#include "SIInstrInfo.h"
#include "SIMachineFunctionInfo.h"
#include "llvm/CodeGen/MachineBlockFrequencyInfo.h"
#include "llvm/CodeGen/MachineBranchProbabilityInfo.h"
#include "llvm/CodeGen/MachineCycleAnalysis.h"
#include "llvm/CodeGen/MachineDominators.h"
#include "llvm/CodeGen/MachineFunctionPass.h"
#include "llvm/CodeGen/MachineLoopInfo.h"
#include "llvm/InitializePasses.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/raw_ostream.h"

using namespace llvm;

#define DEBUG_TYPE "amdgpu-fetch-window-placement"

static cl::opt<bool>
    EnablePlacement("amdgpu-enable-fetch-window-placement",
                    cl::desc("Place innermost loops within the 32-byte "
                             "instruction fetch window (GFX940 family)"),
                    cl::init(true), cl::Hidden);

static cl::opt<unsigned>
    MaxLoopBytes("amdgpu-fetch-window-max-loop-bytes",
                 cl::desc("Largest innermost loop considered for placement"),
                 cl::init(4096), cl::Hidden);

static cl::opt<unsigned> EntryPadForTesting(
    "amdgpu-fetch-window-entry-pad-for-testing",
    cl::desc("Insert this many s_nop at kernel entry before placement"),
    cl::init(0), cl::Hidden);

namespace {

constexpr unsigned FetchWindow = 32;
constexpr unsigned NopBytes = 4;
constexpr double VMEMSpillCost = 2.0;
constexpr double CostSlack = 1.0;

/// The placement itself, shared by the legacy and new pass manager wrappers.
class AMDGPUFetchWindowPlacementImpl {
public:
  /// Places loops in \p MF and returns true if the function changed. \p Skip
  /// is set for functions the pass must leave alone. \p GetAnalyses returns the
  /// MachineLoopInfo and MachineBlockFrequencyInfo of \p MF. It is called only
  /// once the pass has decided to act, so the analyses are computed only where
  /// they are used.
  template <typename GetAnalysesT>
  bool run(MachineFunction &MF, bool Skip, GetAnalysesT GetAnalyses);

private:
  const SIInstrInfo *TII = nullptr;
  const MachineLoopInfo *MLI = nullptr;
  const SIMachineFunctionInfo *MFInfo = nullptr;
  const MachineBlockFrequencyInfo *MBFI = nullptr;
  DenseMap<const MachineBasicBlock *, unsigned> Offset;
  SmallPtrSet<const MachineBasicBlock *, 8> UserAligned;
  SmallPtrSet<const MachineBasicBlock *, 32> InnerBlocks;

  unsigned size(const MachineInstr &MI) const;
  bool hasUserAlignment(const MachineBasicBlock &MBB) const;
  void computeOffsets(MachineFunction &MF);
  bool branchesInRange(const MachineFunction &MF) const;
  unsigned endOfLayoutPred(const MachineBasicBlock &MBB) const;
  double cost(const MachineLoop &L, MachineBasicBlock *First,
              MachineBasicBlock *Last, unsigned Shift, bool KeepAlign) const;
  const MachineBasicBlock *hotCodeMoved(const MachineLoop &L,
                                        const MachineBasicBlock &PadMBB) const;
  bool placeLoop(MachineLoop &L, MachineBasicBlock *&Fence);
};

} // end anonymous namespace

unsigned AMDGPUFetchWindowPlacementImpl::size(const MachineInstr &MI) const {
  return MI.isBundle() ? 0 : TII->getInstSizeInBytes(MI);
}

unsigned AMDGPUFetchWindowPlacementImpl::endOfLayoutPred(
    const MachineBasicBlock &MBB) const {
  if (MBB.getIterator() == MBB.getParent()->begin())
    return 0;
  const MachineBasicBlock &Prev = *std::prev(MBB.getIterator());
  unsigned Off = Offset.lookup(&Prev);
  for (const MachineInstr &MI : Prev.instrs())
    Off += size(MI);
  return Off;
}

static unsigned alignPad(unsigned Off, const MachineBasicBlock &MBB) {
  unsigned A = MBB.getAlignment().value();
  unsigned Pad = alignTo(Off, A) - Off;
  unsigned Max = MBB.getMaxBytesForAlignment();
  return (Max && Pad > Max) ? 0 : Pad;
}

void AMDGPUFetchWindowPlacementImpl::computeOffsets(MachineFunction &MF) {
  unsigned Off = 0;
  for (MachineBasicBlock &MBB : MF) {
    Off += alignPad(Off, MBB);
    Offset[&MBB] = Off;
    for (const MachineInstr &MI : MBB.instrs())
      Off += size(MI);
  }
}

/// The compiler's own loop alignment on GFX950 is the fetch-window alignment
/// from SITargetLowering, with a one-s_nop cap. The lowering records that
/// alignment when it applies the cap. A block is user-aligned unless its
/// current alignment and cap still match that record, so a user's (32, 4)
/// request is not mistaken for the compiler's.
bool AMDGPUFetchWindowPlacementImpl::hasUserAlignment(
    const MachineBasicBlock &MBB) const {
  if (MBB.getAlignment() == Align(1))
    return false;
  std::optional<Align> Recorded = MFInfo->getFetchWindowLoopAlign(MBB);
  return !(Recorded && *Recorded == MBB.getAlignment() &&
           MBB.getMaxBytesForAlignment() == NopBytes);
}

/// The llvm.loop.align value of \p L, or 0 if there is none.
static unsigned getLoopAlignMetadata(const MachineLoop &L) {
  MDNode *LoopID = L.getLoopID();
  if (!LoopID)
    return 0;
  // The verifier checks the shape of llvm.loop.align, but accepts an empty node
  // or a null operand next to it, so do not assume either.
  for (const MDOperand &MDO : drop_begin(LoopID->operands()))
    if (auto *MD = dyn_cast_or_null<MDNode>(MDO))
      if (MD->getNumOperands() == 2 &&
          MD->getOperand(0).equalsStr("llvm.loop.align"))
        if (auto *Val =
                mdconst::dyn_extract_or_null<ConstantInt>(MD->getOperand(1)))
          return Val->getZExtValue();
  return 0;
}

/// Cost of the layout range [First, Last] when shifted by \p Shift bytes.
/// Block alignment inside the range is re-evaluated at the new offsets; the
/// alignment of \p First is ignored unless \p KeepAlign is set.
double AMDGPUFetchWindowPlacementImpl::cost(const MachineLoop &L,
                                        MachineBasicBlock *First,
                                        MachineBasicBlock *Last, unsigned Shift,
                                        bool KeepAlign) const {
  double HeaderFreq = MBFI->getBlockFreq(L.getHeader()).getFrequency();
  if (HeaderFreq == 0)
    HeaderFreq = 1;
  double C = 0;
  unsigned Off = endOfLayoutPred(*First) + Shift;
  for (auto I = First->getIterator();; ++I) {
    MachineBasicBlock &MBB = *I;
    if (&MBB != First || KeepAlign)
      Off += alignPad(Off, MBB);
    double W = L.contains(&MBB)
                   ? MBFI->getBlockFreq(&MBB).getFrequency() / HeaderFreq
                   : 0;
    SmallVector<const MachineInstr *, 64> Insts;
    for (const MachineInstr &MI : MBB.instrs())
      if (size(MI))
        Insts.push_back(&MI);
    bool InRun = false;
    unsigned RunLen = 0, RunWindow = 0;
    for (auto [Idx, MIp] : enumerate(Insts)) {
      const MachineInstr &MI = *MIp;
      unsigned Sz = size(MI);
      // The load/store unit combines one consecutive VMEM run across the fetch
      // window where the run starts and the next window. Those two windows are
      // 64 bytes. A run that starts at the first byte can use all 64. A run
      // that starts later still has only those two windows, so it reaches a
      // third window sooner, and each instruction from there on stalls on
      // issue. A single VMEM has nothing to combine with, so RunLen > 1 leaves
      // it free.
      if (SIInstrInfo::isVMEM(MI)) {
        if (!InRun) {
          InRun = true;
          RunLen = 0;
          RunWindow = Off / FetchWindow;
        }
        ++RunLen;
        if (RunLen > 1 && (Off + Sz - 1) / FetchWindow > RunWindow + 1)
          C += W * VMEMSpillCost;
      } else {
        InRun = false;
      }
      Off += Sz;
    }
    if (&MBB == Last)
      break;
  }
  return C;
}

/// The first block after \p PadMBB that padding there moves and that is
/// hotter than the header of \p L, or null. Blocks of innermost loops are
/// re-scored when those loops are placed, so they do not count.
const MachineBasicBlock *
AMDGPUFetchWindowPlacementImpl::hotCodeMoved(const MachineLoop &L,
                                         const MachineBasicBlock &PadMBB) const {
  BlockFrequency HeaderFreq = MBFI->getBlockFreq(L.getHeader());
  for (const MachineBasicBlock &MBB :
       make_range(std::next(PadMBB.getIterator()), PadMBB.getParent()->end())) {
    if (MBB.getAlignment() >= Align(FetchWindow) &&
        !MBB.getMaxBytesForAlignment())
      return nullptr;
    if (!InnerBlocks.contains(&MBB) && MBFI->getBlockFreq(&MBB) > HeaderFreq)
      return &MBB;
  }
  return nullptr;
}

/// Whether every PC-relative branch of \p MF reaches its target with the
/// current offsets. A branch that BranchRelaxation left short may be within a
/// few bytes of its range, and the padding added here counts against it.
bool AMDGPUFetchWindowPlacementImpl::branchesInRange(
    const MachineFunction &MF) const {
  // No branch spans more than the whole function, so a function that is shorter
  // than the branch reach needs no further check. This is the common case.
  const MachineBasicBlock &Back = MF.back();
  int64_t Size = Offset.lookup(&Back);
  for (const MachineInstr &MI : Back.instrs())
    Size += size(MI);
  if (TII->isBranchOffsetInRange(AMDGPU::S_BRANCH, Size) &&
      TII->isBranchOffsetInRange(AMDGPU::S_BRANCH, -Size))
    return true;

  for (const MachineBasicBlock &MBB : MF) {
    unsigned Off = Offset.lookup(&MBB);
    for (const MachineInstr &MI : MBB.instrs()) {
      if (MI.isBranch() && (TII->isSOPP(MI) || TII->isSOPK(MI)) &&
          MI.getNumOperands() && MI.getOperand(0).isMBB() &&
          !TII->isBranchOffsetInRange(
              MI.getOpcode(), int64_t(Offset.lookup(MI.getOperand(0).getMBB())) -
                                  int64_t(Off)))
        return false;
      Off += size(MI);
    }
  }
  return true;
}

bool AMDGPUFetchWindowPlacementImpl::placeLoop(MachineLoop &L,
                                           MachineBasicBlock *&Fence) {
  MachineFunction &MF = *L.getHeader()->getParent();
  MachineBasicBlock *First = nullptr, *Last = nullptr;
  for (MachineBasicBlock &MBB : MF) {
    if (!L.contains(&MBB))
      continue;
    if (!First)
      First = &MBB;
    Last = &MBB;
  }
  if (Fence && Offset.lookup(First) <= Offset.lookup(Fence))
    return false;
  unsigned Bytes = Offset.lookup(Last) - Offset.lookup(First);
  for (const MachineInstr &MI : Last->instrs())
    Bytes += size(MI);

  // Padding goes into a block between the previous placed loop and this one,
  // so earlier placements are not disturbed. A block in a shallower loop is
  // preferred, because a pad inside a loop runs on every iteration of it; the
  // coldest block wins at the same depth. An aligned block in between would
  // absorb the padding, so do not look past one.
  MachineBasicBlock *PadMBB = nullptr;
  auto Stop = Fence ? Fence->getIterator() : MF.end();
  for (auto I = First->getIterator(); I != MF.begin();) {
    --I;
    if (I == Stop)
      break;
    if (!PadMBB || MLI->getLoopDepth(&*I) < MLI->getLoopDepth(PadMBB) ||
        (MLI->getLoopDepth(&*I) == MLI->getLoopDepth(PadMBB) &&
         MBFI->getBlockFreq(&*I) < MBFI->getBlockFreq(PadMBB)))
      PadMBB = &*I;
    if (I->getAlignment() > Align(1))
      break;
  }
  Fence = Last;
  if (!PadMBB || Bytes > MaxLoopBytes)
    return false;

  // Never move a loop whose alignment the user asked for.
  if (getLoopAlignMetadata(L) || UserAligned.contains(First)) {
    LLVM_DEBUG(dbgs() << "fetch-window: " << MF.getName() << " loop "
                      << printMBBReference(*L.getHeader())
                      << " user-aligned, skip\n");
    return false;
  }

  // The model does not resolve differences below CostSlack, so act only on a
  // larger gain and then take the least padding within CostSlack of the best.
  // A pad inside a loop is limited to one s_nop. More than that runs on every
  // iteration of the enclosing loop, and a chain that long is not safe on
  // gfx950. One s_nop is the same cap the header alignment already uses.
  unsigned PadDepth = MLI->getLoopDepth(PadMBB);
  unsigned MaxNops = PadDepth ? 1 : FetchWindow / NopBytes - 1;
  double Base = cost(L, First, Last, 0, /*KeepAlign=*/true);
  SmallVector<double, 8> Costs;
  for (unsigned S = 0; S < FetchWindow; S += NopBytes)
    Costs.push_back(cost(L, First, Last, S, /*KeepAlign=*/false));
  double Best = Costs[0];
  for (unsigned Idx = 1; Idx <= MaxNops; ++Idx)
    Best = std::min(Best, Costs[Idx]);
  unsigned BestShift = ~0u;
  if (Base > Best + CostSlack)
    for (unsigned Idx = 0; Idx <= MaxNops; ++Idx)
      if (Costs[Idx] <= Best + CostSlack) {
        BestShift = Idx * NopBytes;
        break;
      }

  LLVM_DEBUG({
    dbgs() << "fetch-window: " << MF.getName() << " loop "
           << printMBBReference(*L.getHeader()) << " first "
           << printMBBReference(*First) << " @" << Offset.lookup(First)
           << " bytes=" << Bytes << " base=" << Base << " cost=[";
    for (double C : Costs)
      dbgs() << ' ' << C;
    dbgs() << " ] shift="
           << (BestShift == ~0u ? std::string("keep")
                                : std::to_string(BestShift))
           << " pad-in " << printMBBReference(*PadMBB) << " depth=" << PadDepth
           << '\n';
  });
  if (BestShift == ~0u)
    return false;

  // The score only sees this loop. Padding also moves the code after it,
  // which can be hotter and is not scored again.
  const MachineBasicBlock *Hot = hotCodeMoved(L, *PadMBB);
  if (Hot) {
    LLVM_DEBUG(dbgs() << "fetch-window: " << MF.getName() << " loop "
                      << printMBBReference(*L.getHeader()) << " moves hotter "
                      << printMBBReference(*Hot) << ", skip\n");
    return false;
  }

  // With -max-bytes-for-alignment the shift can make a later user-aligned
  // block miss its alignment. Undo the shift if it does.
  SmallVector<const MachineBasicBlock *, 4> Capped;
  for (const MachineBasicBlock &MBB :
       make_range(std::next(PadMBB->getIterator()), MF.end()))
    if (UserAligned.contains(&MBB) && MBB.getMaxBytesForAlignment() &&
        isAligned(MBB.getAlignment(), Offset.lookup(&MBB)))
      Capped.push_back(&MBB);

  Align OldAlign = First->getAlignment();
  unsigned OldMaxBytes = First->getMaxBytesForAlignment();
  First->setAlignment(Align(1), 0);
  DebugLoc DL;
  auto InsertPt = PadMBB->getFirstTerminator();
  SmallVector<MachineInstr *, 8> Nops;
  for (unsigned N = 0; N < BestShift / NopBytes; ++N)
    Nops.push_back(
        BuildMI(*PadMBB, InsertPt, DL, TII->get(AMDGPU::S_NOP)).addImm(0));
  computeOffsets(MF);

  // Branch relaxation ran before this pass. The padding must not push a branch
  // that was in range out of it.
  bool BreaksAlign = any_of(Capped, [&](const MachineBasicBlock *MBB) {
    return !isAligned(MBB->getAlignment(), Offset.lookup(MBB));
  });
  if (BreaksAlign || !branchesInRange(MF)) {
    LLVM_DEBUG(dbgs() << "fetch-window: " << MF.getName() << " loop "
                      << printMBBReference(*L.getHeader())
                      << (BreaksAlign ? " shift breaks a user alignment, undo\n"
                                      : " shift breaks a branch range, undo\n"));
    for (MachineInstr *MI : Nops)
      MI->eraseFromParent();
    First->setAlignment(OldAlign, OldMaxBytes);
    computeOffsets(MF);
    return false;
  }
  return true;
}

template <typename GetAnalysesT>
bool AMDGPUFetchWindowPlacementImpl::run(MachineFunction &MF, bool Skip,
                                         GetAnalysesT GetAnalyses) {
  const GCNSubtarget &ST = MF.getSubtarget<GCNSubtarget>();
  const SIMachineFunctionInfo *MFI = MF.getInfo<SIMachineFunctionInfo>();
  if (EntryPadForTesting && MFI->isEntryFunction()) {
    MachineBasicBlock &Entry = MF.front();
    for (unsigned N = 0; N < EntryPadForTesting; ++N)
      BuildMI(Entry, Entry.begin(), DebugLoc(),
              ST.getInstrInfo()->get(AMDGPU::S_NOP))
          .addImm(0);
  }

  // -align-loops is a user request for every loop.
  if (!EnablePlacement || !ST.hasGFX940Insts() ||
      MF.getTarget().Options.LoopAlignment || Skip)
    return EntryPadForTesting != 0;

  // Offsets are only known modulo the function alignment, and the kernarg
  // preload prologue is inserted after this pass.
  if (!MFI->isEntryFunction() || MFI->getNumKernargPreloadedSGPRs())
    return false;

  TII = ST.getInstrInfo();
  MFInfo = MFI;
  // The size of inline asm is an estimate, so the offsets would not be exact.
  for (const MachineBasicBlock &MBB : MF)
    for (const MachineInstr &MI : MBB.instrs())
      if (MI.isInlineAsm())
        return false;

  auto [LI, BFI] = GetAnalyses();
  MLI = &LI;
  MBFI = &BFI;

  // MachineBlockPlacement takes the larger of llvm.loop.align and the fetch
  // window alignment, but the latter caps the padding at one s_nop. Lift the
  // cap so the user request always holds; any alignment works for 4 bytes.
  bool Changed = false;
  UserAligned.clear();
  for (MachineBasicBlock &MBB : MF) {
    if (MBB.getAlignment() == Align(1))
      continue;
    const MachineLoop *L = MLI->getLoopFor(&MBB);
    if (L && getLoopAlignMetadata(*L) > NopBytes && !hasUserAlignment(MBB)) {
      MBB.setMaxBytesForAlignment(0);
      Changed = true;
    }
    if (hasUserAlignment(MBB))
      UserAligned.insert(&MBB);
  }

  SmallVector<MachineLoop *, 8> Inner;
  for (MachineLoop *L : MLI->getLoopsInPreorder())
    if (L->isInnermost())
      Inner.push_back(L);
  if (Inner.empty())
    return Changed;

  computeOffsets(MF);
  auto LayoutStart = [&](MachineLoop *L) {
    unsigned Min = ~0u;
    for (MachineBasicBlock *MBB : L->blocks())
      Min = std::min(Min, Offset.lookup(MBB));
    return Min;
  };
  llvm::sort(Inner, [&](MachineLoop *A, MachineLoop *B) {
    return LayoutStart(A) < LayoutStart(B);
  });

  InnerBlocks.clear();
  for (MachineLoop *L : Inner)
    InnerBlocks.insert_range(L->blocks());

  MachineBasicBlock *Fence = nullptr;
  for (MachineLoop *L : Inner)
    Changed |= placeLoop(*L, Fence);
  Offset.clear();
  return Changed;
}

namespace {
class AMDGPUFetchWindowPlacementLegacy : public MachineFunctionPass {
public:
  static char ID;

  AMDGPUFetchWindowPlacementLegacy() : MachineFunctionPass(ID) {}

  StringRef getPassName() const override {
    return "AMDGPU Fetch Window Placement";
  }

  void getAnalysisUsage(AnalysisUsage &AU) const override {
    AU.setPreservesCFG();
    MachineFunctionPass::getAnalysisUsage(AU);
  }

  bool runOnMachineFunction(MachineFunction &MF) override {
    // The loop and block frequency analyses are built here and not required
    // in getAnalysisUsage. The legacy pass manager would compute a required
    // analysis for every function, and this pass only uses them in gfx950
    // kernels. The new pass manager version requests them the same way, after
    // the pass has decided to act.
    std::optional<MachineDominatorTree> MDT;
    std::optional<MachineLoopInfo> MLI;
    std::optional<MachineBranchProbabilityInfo> MBPI;
    std::optional<MachineCycleInfo> MCI;
    std::optional<MachineBlockFrequencyInfo> MBFI;
    AMDGPUFetchWindowPlacementImpl Impl;
    return Impl.run(MF, skipFunction(MF.getFunction()), [&] {
      MDT.emplace(MF);
      MLI.emplace(*MDT);
      MBPI.emplace();
      MCI.emplace();
      MCI->compute(MF);
      MBFI.emplace(MF, *MBPI, *MCI);
      return std::pair<MachineLoopInfo &, MachineBlockFrequencyInfo &>(*MLI,
                                                                       *MBFI);
    });
  }
};
} // end anonymous namespace

PreservedAnalyses
AMDGPUFetchWindowPlacementPass::run(MachineFunction &MF,
                                    MachineFunctionAnalysisManager &MFAM) {
  AMDGPUFetchWindowPlacementImpl Impl;
  if (!Impl.run(MF, MF.getFunction().hasOptNone(), [&MF, &MFAM] {
        return std::pair<MachineLoopInfo &, MachineBlockFrequencyInfo &>(
            MFAM.getResult<MachineLoopAnalysis>(MF),
            MFAM.getResult<MachineBlockFrequencyAnalysis>(MF));
      }))
    return PreservedAnalyses::all();
  auto PA = getMachineFunctionPassPreservedAnalyses();
  PA.preserveSet<CFGAnalyses>();
  return PA;
}

char AMDGPUFetchWindowPlacementLegacy::ID = 0;
char &llvm::AMDGPUFetchWindowPlacementID = AMDGPUFetchWindowPlacementLegacy::ID;

INITIALIZE_PASS(AMDGPUFetchWindowPlacementLegacy, DEBUG_TYPE,
                "AMDGPU Fetch Window Placement", false, false)
