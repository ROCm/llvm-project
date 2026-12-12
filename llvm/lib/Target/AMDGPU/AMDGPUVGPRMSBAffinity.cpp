//===- AMDGPUVGPRMSBAffinity.cpp - VGPR MSB-group allocation hints --------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
/// \file
/// On gfx1250 a wave may use 1024 VGPRs, but an instruction only addresses
/// v0-v255; VGPRs 256-1023 are reached via per-slot MSB bits set by
/// S_SET_VGPR_MSB, which AMDGPULowerVGPREncoding emits whenever a slot's MSB
/// group changes between consecutive instructions.
///
/// This pre-RA pass (run after the scheduler fixes the order) records a desired
/// MSB group per virtual register; SIRegisterInfo's allocation-hint hook then
/// biases the greedy allocator toward it. The hint is soft, so it can never
/// make allocation fail. Steps: build a schedule-driven affinity graph (edges
/// between vregs that would cause a mode switch), cluster it under a per-group
/// register-pressure cap, and pack the clusters into MSB groups.
//
//===----------------------------------------------------------------------===//

#include "AMDGPUVGPRMSBAffinity.h"
#include "AMDGPU.h"
#include "GCNSubtarget.h"
#include "SIInstrInfo.h"
#include "SIMachineFunctionInfo.h"
#include "SIRegisterInfo.h"
#include "Utils/AMDGPUBaseInfo.h"
#include "llvm/ADT/APInt.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/Sequence.h"
#include "llvm/CodeGen/LiveIntervals.h"
#include "llvm/CodeGen/MachineFunctionPass.h"
#include "llvm/CodeGen/MachineLoopInfo.h"
#include "llvm/CodeGen/MachineRegisterInfo.h"
#include "llvm/CodeGen/SlotIndexes.h"
#include "llvm/InitializePasses.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/Debug.h"
#include <chrono>
#include <climits>
#include <cmath>
#include <functional>
#include <map>
#include <string>
#include <limits>
#include <optional>
#include <queue>

using namespace llvm;

#define DEBUG_TYPE "amdgpu-vgpr-msb-affinity-hints"

static cl::opt<bool> EnableVGPRMSBAffinity(
    "amdgpu-vgpr-msb-affinity", cl::Hidden, cl::init(false),
    cl::desc("Bias VGPR allocation into 256-VGPR MSB groups to reduce "
             "S_SET_VGPR_MSB insertions (gfx1250)"));

static cl::opt<unsigned> BenefitPct(
    "amdgpu-vgpr-msb-affinity-benefit-pct", cl::Hidden, cl::init(75),
    cl::desc("Commit only if predicted plan switches < this % of the no-hint "
             "switches (self-benefit gate; 0 disables it)"));

static cl::opt<unsigned> MinBaseSwitch(
    "amdgpu-vgpr-msb-affinity-min-base-switch", cl::Hidden, cl::init(500),
    cl::desc("Skip when the naive baseline switch weight is below "
             "this"));

static cl::opt<bool> ProfilePack(
    "amdgpu-vgpr-msb-affinity-profile-pack", cl::Hidden, cl::init(true),
    cl::desc("Plan MSB groups against each group's per-point register "
             "pressure, refine the plan by local moves, and commit the "
             "values that fit instead of dropping an over-subscribed plan"));

static cl::opt<unsigned> GroupSlack(
    "amdgpu-vgpr-msb-affinity-group-slack", cl::Hidden, cl::init(16),
    cl::desc("Registers per MSB group the profile plan leaves free for "
             "tuple alignment and allocation order"));

static cl::opt<unsigned> RefinePasses(
    "amdgpu-vgpr-msb-affinity-refine-passes", cl::Hidden, cl::init(8),
    cl::desc("Maximum local-move passes over the profile plan"));

static cl::list<unsigned> LevelCaps(
    "amdgpu-vgpr-msb-affinity-level-caps", cl::Hidden, cl::CommaSeparated,
    cl::desc("Footprint caps (ascending) of the cluster levels the profile "
             "plan searches over"),
    cl::list_init<unsigned>({16, 64, 160}));


static cl::opt<bool> AssignRegs(
    "amdgpu-vgpr-msb-affinity-assign-regs", cl::Hidden, cl::init(true),
    cl::desc("With the profile plan, pick a conflict-free physical register "
             "in the planned MSB group for every VGPR vreg and hint it, so "
             "the allocator realizes the plan instead of fragmenting the "
             "groups"));

static cl::opt<unsigned> LongPct(
    "amdgpu-vgpr-msb-affinity-long-pct", cl::Hidden, cl::init(25),
    cl::desc("Register assignment places values live over more than this "
             "percent of the function first"));

static cl::opt<unsigned> RegRefinePasses(
    "amdgpu-vgpr-msb-affinity-reg-refine-passes", cl::Hidden, cl::init(8),
    cl::desc("Maximum passes moving single vregs between MSB groups on the "
             "switch model after register assignment"));

static cl::opt<unsigned> AnnealMoves(
    "amdgpu-vgpr-msb-affinity-anneal-moves", cl::Hidden, cl::init(0),
    cl::desc("Annealing moves per cluster at every level of the profile "
             "plan (0: no annealing)"));

static cl::opt<double> AnnealTemp(
    "amdgpu-vgpr-msb-affinity-anneal-temp", cl::Hidden, cl::init(64.0),
    cl::desc("Initial annealing temperature, in objective units"));

static cl::opt<unsigned> AssignOrder(
    "amdgpu-vgpr-msb-affinity-assign-order", cl::Hidden, cl::init(0),
    cl::desc("After the long-lived values: 0 = wide tuples first, each "
             "width in start order; 1 = start order"));

static cl::opt<unsigned> PairNeighbours(
    "amdgpu-vgpr-msb-affinity-pair-neighbours", cl::Hidden, cl::init(0),
    cl::desc("Finest-level search also moves a value together with each of "
             "its this many heaviest neighbours"));

static cl::opt<unsigned> RegAnnealMoves(
    "amdgpu-vgpr-msb-affinity-reg-anneal-moves", cl::Hidden, cl::init(0),
    cl::desc("Annealing moves per cluster at every level of the register "
             "assignment search (0: no annealing)"));

static cl::opt<bool> RegAnnealSwap(
    "amdgpu-vgpr-msb-affinity-reg-anneal-swap", cl::Hidden, cl::init(true),
    cl::desc("Register-level annealing also swaps clusters between groups"));

static cl::opt<unsigned> PlanStarts(
    "amdgpu-vgpr-msb-affinity-plan-starts", cl::Hidden, cl::init(1),
    cl::desc("Profile plans tried with different annealing seeds; the one "
             "whose register assignment the switch model scores lowest is "
             "committed"));

static cl::opt<bool> ModelTransparentAddr(
    "amdgpu-vgpr-msb-affinity-model-transparent-addr", cl::Hidden,
    cl::init(false),
    cl::desc("Experiment: the switch model ignores hot DS load addresses"));

static cl::opt<unsigned> AssignRounds(
    "amdgpu-vgpr-msb-affinity-assign-rounds", cl::Hidden, cl::init(8),
    cl::desc("Register assignment rounds; each moves the vregs that found no "
             "register to the front"));

static cl::opt<unsigned> SwitchScale(
    "amdgpu-vgpr-msb-affinity-switch-scale", cl::Hidden, cl::init(4),
    cl::desc("Register refinement objective: weight of a switch relative to "
             "one mismatched operand slot"));

namespace {

// Debug-only phase timer.
struct PhaseClock {
  std::chrono::steady_clock::time_point Start = std::chrono::steady_clock::now();
  double lap() {
    auto Now = std::chrono::steady_clock::now();
    double S = std::chrono::duration<double>(Now - Start).count();
    Start = Now;
    return S;
  }
};

// Number of operand slots an S_SET_VGPR_MSB covers: src0, src1, src2, dst.
constexpr unsigned NumMSBSlots = 4;
constexpr unsigned MSBGroupSize = 256;
constexpr unsigned NumMSBGroups = 4;
// Skip the plan when a group's planned load exceeds this percent of its cap.
// Greedy can split the live ranges that do not fit, so a mild overflow still
// gets allocated; a severe one does not.
constexpr unsigned OverflowPct = 125;

// Live-range segments of one value group.
using SegmentVec = SmallVector<std::pair<SlotIndex, SlotIndex>, 2>;

// Weighted, undirected affinity graph over virtual-register indices. An edge's
// weight is the S_SET_VGPR_MSB cost paid if its two vregs land in different MSB
// groups; FirstOrdinal (earliest program point) is a deterministic clustering
// tie-break.
class AffinityGraph {
public:
  // Canonical (order-independent) key for the edge between vreg indices A and
  // B.
  static uint64_t makeKey(uint32_t A, uint32_t B) {
    if (A > B)
      std::swap(A, B);
    return (static_cast<uint64_t>(A) << HalfWidth) | B;
  }
  static uint32_t lowEnd(uint64_t Key) { return Key >> HalfWidth; }
  static uint32_t highEnd(uint64_t Key) { return Key & HalfMask; }

  // Accumulate Weight on the edge (A, B) and remember its earliest Ordinal.
  void addEdge(uint32_t A, uint32_t B, uint64_t Weight, unsigned Ordinal) {
    if (A == B)
      return;
    uint64_t Key = makeKey(A, B);
    Weights[Key] += Weight;
    FirstOrdinal.try_emplace(Key, Ordinal);
  }

  bool empty() const { return Weights.empty(); }
  unsigned size() const { return Weights.size(); }
  unsigned firstOrdinal(uint64_t Key) const { return FirstOrdinal.lookup(Key); }
  const DenseMap<uint64_t, uint64_t> &edges() const { return Weights; }

private:
  static constexpr unsigned HalfWidth = sizeof(uint32_t) * CHAR_BIT;
  static constexpr uint64_t HalfMask = (UINT64_C(1) << HalfWidth) - 1;

  DenseMap<uint64_t, uint64_t> Weights;
  DenseMap<uint64_t, unsigned> FirstOrdinal;
};

// Union-find over vreg indices that greedily merges the heaviest affinity
// edges, refusing a merge whose footprint would exceed a cap (one MSB group's
// pressure limit). Footprints come from an injected functor so it stays
// decoupled from LiveIntervals.
class ClusterForest {
public:
  using FootprintFn = function_ref<int(ArrayRef<Register>)>;

  ClusterForest(unsigned NumNodes, FootprintFn ComputeFootprint)
      : Parent(NumNodes), Rank(NumNodes, 0), Epoch(NumNodes, 0),
        Footprint(NumNodes, -1), Nodes(NumNodes),
        ComputeFootprint(ComputeFootprint) {
    for (unsigned I = 0; I < NumNodes; ++I)
      Parent[I] = I;
  }

  // Seed the singleton cluster for node Idx with register Reg.
  void addNode(unsigned Idx, Register Reg) { Nodes[Idx].push_back(Reg); }

  // Path compression only caches, hence const.
  unsigned find(unsigned X) const {
    while (Parent[X] != X) {
      Parent[X] = Parent[Parent[X]];
      X = Parent[X];
    }
    return X;
  }

  ArrayRef<Register> nodes(unsigned Root) const { return Nodes[Root]; }

  // Cached simultaneously-live footprint of the cluster rooted at Root.
  int footprintOf(unsigned Root) {
    if (Footprint[Root] < 0)
      Footprint[Root] = ComputeFootprint(Nodes[Root]);
    return Footprint[Root];
  }

  // Greedily merge edges heaviest-first (ties broken by smallest footprint
  // delta, then earliest ordinal, then key for determinism), refusing a merge
  // that would push the merged footprint past MergeCap. Each refused edge is a
  // cut.
  void clusterByWeight(const AffinityGraph &Graph, unsigned MergeCap);

private:
  // Exact union footprint of two clusters (time-aware peak of their nodes).
  int unionFootprint(unsigned RootA, unsigned RootB) {
    SmallVector<Register, 16> Both(Nodes[RootA].begin(), Nodes[RootA].end());
    Both.append(Nodes[RootB].begin(), Nodes[RootB].end());
    return ComputeFootprint(Both);
  }
  // Rank-union RootB into RootA (the higher-rank root is kept), fold nodes and
  // bump the kept root's epoch so stale queue items are detected.
  void mergeInto(unsigned RootA, unsigned RootB, int MergedFootprint) {
    if (Rank[RootA] < Rank[RootB])
      std::swap(RootA, RootB);
    Parent[RootB] = RootA;
    if (Rank[RootA] == Rank[RootB])
      ++Rank[RootA];
    Nodes[RootA].append(Nodes[RootB].begin(), Nodes[RootB].end());
    Nodes[RootB].clear();
    Footprint[RootA] = MergedFootprint;
    Footprint[RootB] = -1;
    ++Epoch[RootA];
  }

  mutable SmallVector<unsigned, 0> Parent;
  SmallVector<unsigned, 0> Rank;
  SmallVector<uint64_t, 0> Epoch;
  SmallVector<int, 0> Footprint; // cached per-root footprint, -1 = stale.
  SmallVector<SmallVector<Register, 4>, 0> Nodes;
  FootprintFn ComputeFootprint;
};

// Exact form of the switch simulation for local search: per instruction, the
// (current, previous) occupant of every constrained operand slot, so the
// s_set_vgpr_msb weight of an MSB-group assignment and the change from moving
// one vreg are cheap to evaluate. An occupant reference is a vreg index (>= 0)
// or a fixed group G encoded as -(G + 1) (a physical VGPR, or the group 0 the
// mode resets to).
class SwitchModel {
public:
  using GroupFn = function_ref<int(int)>;

  void addInsn(uint64_t Freq, ArrayRef<std::pair<int, int>> Slots) {
    unsigned Id = Insns.size();
    Insns.push_back({Freq, SmallVector<std::pair<int, int>, 4>(Slots)});
    for (auto [Cur, Prev] : Slots)
      for (int Ref : {Cur, Prev}) {
        if (Ref < 0)
          continue;
        SmallVector<unsigned, 4> &O = Occ[Ref];
        if (O.empty() || O.back() != Id) {
          O.push_back(Id);
          Weight[Ref] += Freq;
        }
      }
  }

  uint64_t weightOf(unsigned V) const { return Weight.lookup(V); }

  uint64_t cost(GroupFn GroupOf) const {
    uint64_t C = 0;
    for (const Insn &I : Insns)
      if (switches(I, GroupOf, -1, 0))
        C += I.Freq;
    return C;
  }

  // Change of the search objective if vreg V moved to group G: per
  // instruction SwitchScale for a switch plus one per mismatched slot, so a
  // move that fixes one of several mismatched slots still counts as progress.
  int64_t moveDelta(unsigned V, int G, GroupFn GroupOf,
                    unsigned SwitchScale) const {
    int64_t D = 0;
    auto It = Occ.find(V);
    if (It == Occ.end())
      return 0;
    for (unsigned Id : It->second) {
      const Insn &I = Insns[Id];
      int64_t Old = score(I, GroupOf, -1, 0, SwitchScale);
      int64_t New = score(I, GroupOf, static_cast<int>(V), G, SwitchScale);
      D += (New - Old) * static_cast<int64_t>(I.Freq);
    }
    return D;
  }

  // Change of the search objective if every vreg in Vs moved to group G.
  // Grp maps a vreg index to its group; -1 is "not planned yet" and never
  // counts as a mismatch.
  int64_t setMoveDelta(ArrayRef<unsigned> Vs, int G, MutableArrayRef<int> Grp,
                       unsigned SwitchScale) {
    if (Mark.size() != Insns.size())
      Mark.assign(Insns.size(), 0);
    ++Epoch;
    Touched.clear();
    for (unsigned V : Vs) {
      auto It = Occ.find(V);
      if (It == Occ.end())
        continue;
      for (unsigned Id : It->second)
        if (Mark[Id] != Epoch) {
          Mark[Id] = Epoch;
          Touched.push_back(Id);
        }
    }
    if (Touched.empty())
      return 0;
    auto Score = [&]() {
      int64_t Sum = 0;
      for (unsigned Id : Touched) {
        const Insn &I = Insns[Id];
        int64_t Mismatch = 0;
        for (auto [Cur, Prev] : I.Slots) {
          int GC = Cur < 0 ? -Cur - 1 : Grp[Cur];
          int GP = Prev < 0 ? -Prev - 1 : Grp[Prev];
          Mismatch += GC >= 0 && GP >= 0 && GC != GP;
        }
        if (Mismatch)
          Sum += (SwitchScale + Mismatch) * static_cast<int64_t>(I.Freq);
      }
      return Sum;
    };
    int64_t Old = Score();
    Saved.clear();
    for (unsigned V : Vs) {
      Saved.push_back(Grp[V]);
      Grp[V] = G;
    }
    int64_t New = Score();
    for (unsigned I = 0; I < Vs.size(); ++I)
      Grp[Vs[I]] = Saved[I];
    return New - Old;
  }

private:
  struct Insn {
    uint64_t Freq;
    SmallVector<std::pair<int, int>, 4> Slots;
  };

  SmallVector<uint64_t, 0> Mark;
  uint64_t Epoch = 0;
  SmallVector<unsigned, 0> Touched;
  SmallVector<int, 0> Saved;

  static bool switches(const Insn &I, GroupFn GroupOf, int OverV, int OverG) {
    auto G = [&](int Ref) {
      return Ref >= 0 && Ref == OverV ? OverG : GroupOf(Ref);
    };
    for (auto [Cur, Prev] : I.Slots)
      if (G(Cur) != G(Prev))
        return true;
    return false;
  }

  static int64_t score(const Insn &I, GroupFn GroupOf, int OverV, int OverG,
                       unsigned SwitchScale) {
    auto G = [&](int Ref) {
      return Ref >= 0 && Ref == OverV ? OverG : GroupOf(Ref);
    };
    int64_t Mismatch = 0;
    for (auto [Cur, Prev] : I.Slots)
      Mismatch += G(Cur) != G(Prev);
    return Mismatch ? SwitchScale + Mismatch : 0;
  }

  SmallVector<Insn, 0> Insns;
  DenseMap<unsigned, SmallVector<unsigned, 4>> Occ;
  DenseMap<unsigned, uint64_t> Weight;
};

class AMDGPUVGPRMSBAffinity {
public:
  bool run(MachineFunction &MF, LiveIntervals *LIS, MachineLoopInfo *MLI);

private:
  // Cluster packing strategy: pack hottest-first into the lowest group that
  // fits (Compact) or into the least-loaded group so clusters spread and every
  // used group keeps slack for the soft hints (Balanced).
  enum class PackMode { Compact, Balanced };
  // Scope the self-benefit gate is scored over: the whole function, or only the
  // in-loop (recurring) switches.
  enum class GateScope { WholeFunction, LoopOnly };

  // Build the affinity graph, cluster, pack into MSB groups and commit hints
  // for one region (a set of blocks). Vregs already in \p Assigned (hinted by a
  // hotter region) are skipped; newly hinted vregs are added to it.
  void processRegion(ArrayRef<MachineBasicBlock *> Blocks,
                     ArrayRef<Register> AllVGPRs, unsigned EffMSBGroups,
                     unsigned VGPRBudget, PackMode Mode, GateScope Scope,
                     DenseSet<unsigned> &Assigned, SIMachineFunctionInfo &MFI);

  AffinityGraph buildAffinityGraph(ArrayRef<MachineBasicBlock *> Blocks) const;

  SmallVector<unsigned, 0> collectHotRoots(const ClusterForest &Forest,
                                           const AffinityGraph &Graph) const;

  void packClusters(const ClusterForest &Forest, ArrayRef<unsigned> Roots,
                    unsigned EffMSBGroups, unsigned VGPRBudget, PackMode Mode,
                    MutableArrayRef<unsigned> MSBLoad,
                    DenseMap<unsigned, unsigned> &ClusterMSB) const;

  // Profile plan: place value units (value groups) into MSB groups so that each
  // group's simultaneously-live dwords stay under its cap at every program
  // point, maximizing the affinity weight kept inside groups. Seeds with the
  // hot clusters (whole when they fit, else unit by unit), then moves single
  // units while that gains weight. Units that fit nowhere stay unplanned.
  // Returns vreg index -> MSB group.
  DenseMap<unsigned, unsigned>
  planByProfile(const ClusterForest &Forest, ArrayRef<unsigned> Roots,
                const AffinityGraph &Graph, ArrayRef<Register> AllVGPRs,
                unsigned EffMSBGroups, unsigned VGPRBudget,
                MutableArrayRef<unsigned> MSBLoad);

  // Pick a physical register for every VGPR vreg by first fit over the exact
  // live ranges (in start order), inside the vreg's planned MSB group when it
  // has room and in any group otherwise; respects reserved registers, live
  // physical VGPRs, tuple alignment (via the class) and the VA_VDST anti-hints.
  // Records the chosen register as the allocation hint and its group as the
  // MSB affinity. Returns the number of vregs hinted.
  unsigned assignPhysRegs(ArrayRef<Register> AllVGPRs,
                          const DenseMap<unsigned, unsigned> &Plan,
                          DenseSet<unsigned> &Assigned,
                          SIMachineFunctionInfo &MFI, bool Commit,
                          uint64_t &Cost);

  // The switch model of the whole function, mirroring simSwitchWeight.
  SwitchModel buildSwitchModel() const;

  // Per-group register cap. For power-of-two occupancy VGPRBudget is a whole
  // number of 256-groups so every cap is 256; at a fractional occupancy the
  // last group holds only VGPRBudget - (EffMSBGroups-1)*256 registers. Clamp to
  // [1, 256] so a fractional group is never over-packed (which drops a wave).
  static unsigned groupCap(unsigned Group, unsigned VGPRBudget) {
    int Cap =
        static_cast<int>(VGPRBudget) - static_cast<int>(Group * MSBGroupSize);
    return static_cast<unsigned>(std::max(1, std::min<int>(MSBGroupSize, Cap)));
  }

  const SIInstrInfo *TII = nullptr;
  const SIRegisterInfo *TRI = nullptr;
  MachineRegisterInfo *MRI = nullptr;
  LiveIntervals *LIS = nullptr;
  MachineLoopInfo *MLI = nullptr;
  const GCNSubtarget *STI = nullptr;
  MachineFunction *CurMF = nullptr;
  // Vregs the switch model treats as matching any slot state (values that get
  // a copy in every MSB group).
  DenseSet<unsigned> Transparent;
  // Coarser cluster levels of the profile plan (unit indices), cached.
  SmallVector<SmallVector<SmallVector<unsigned, 4>, 0>, 4> UnitLevels;
  // Seed of the profile plan's annealing.
  uint64_t PlanSeed = 0;
  // Nested clusters of the last profile plan, finest (value groups) first.
  SmallVector<SmallVector<SmallVector<Register, 4>, 0>, 4> PlanLevels;

  // Per-block edge weight: a loop-depth proxy for trip count, so an
  // innermost-loop transition outweighs straight-line code by orders of
  // magnitude.
  uint64_t blockFreq(const MachineBasicBlock &MBB) const {
    unsigned Depth = MLI ? MLI->getLoopDepth(&MBB) : 0;
    return 1ull << std::min(4u * Depth, 40u);
  }

  // Value-group union-find (mutable for path compression): vregs that coalesce
  // to one physreg must be counted once in the footprint. See buildValueGroups.
  mutable SmallVector<unsigned, 0> VGParent;

  bool isVGPRVirtReg(Register Reg) const {
    return Reg.isVirtual() && TRI->isVGPRClass(MRI->getRegClass(Reg));
  }

  unsigned dwords(Register Reg) const {
    // Integer-divide by 32 (a 16-bit vreg -> 0): rounding up over-counts
    // lo16/hi16 pairs that share a dword and worsens True16 plans. The
    // footprint only feeds soft hints, so the undercount is acceptable.
    return TRI->getRegSizeInBits(*MRI->getRegClass(Reg)) / 32;
  }

  // Record the MSB-group affinity and also a concrete physreg hint in that
  // group: the latter marks a known preference so greedy colors the vreg early
  // and it claims its group before contention. Existing (copy) hints win.
  void recordMSB(SIMachineFunctionInfo &MFI, Register Reg, unsigned MSB) {
    MFI.setVGPRMSBAffinity(Reg, MSB);
    if (MRI->getRegAllocationHint(Reg).second)
      return;
    const TargetRegisterClass *RC = MRI->getRegClass(Reg);
    for (MCPhysReg P : *RC) {
      if (!MRI->isReserved(P) && (TRI->getHWRegIndex(P) >> 8) == MSB) {
        MRI->setRegAllocationHint(Reg, 0, P);
        return;
      }
    }
  }

  unsigned vgFind(unsigned X) const {
    while (VGParent[X] != X) {
      VGParent[X] = VGParent[VGParent[X]];
      X = VGParent[X];
    }
    return X;
  }

  void buildValueGroups(MachineFunction &MF);

  // Peak simultaneously-live VGPR dwords in \p Regs, merging the live ranges of
  // a value group so a coalescing value is counted once.
  unsigned maxSimultaneousDwords(ArrayRef<Register> Regs) const;

  // Natural (no-hint) MSB-group assignment for the self-benefit baseline: a
  // linear scan placing each vreg in the lowest free column run and freeing
  // columns as live ranges end -- an approximation of what the allocator does
  // unhinted.
  DenseMap<unsigned, int> computeNaiveMSB(ArrayRef<Register> Regs,
                                          unsigned EffMSBGroups) const;

  // Predicted freq-weighted s_set_vgpr_msb count for a vreg->MSB-group map,
  // simulated like AMDGPULowerVGPREncoding: walk the stream with sticky
  // per-slot state (reset per block), charging blockFreq per instruction that
  // changes a slot's group.
  uint64_t simSwitchWeight(ArrayRef<MachineBasicBlock *> Blocks,
                           function_ref<int(Register)> MsbOf,
                           bool LoopOnly = false) const;
};

} // namespace

void ClusterForest::clusterByWeight(const AffinityGraph &Graph,
                                    unsigned MergeCap) {
  struct Item {
    uint64_t Weight;
    int Delta;
    unsigned Ordinal;
    uint64_t Key;
    unsigned RootA, RootB;
    uint64_t EpochA, EpochB;
    // Max-heap ordering: an Item that should be processed first must compare
    // "greater" than the others.
    bool operator<(const Item &O) const {
      if (Weight != O.Weight)
        return Weight < O.Weight; // higher weight first
      if (Delta != O.Delta)
        return Delta > O.Delta; // smaller footprint delta first
      if (Ordinal != O.Ordinal)
        return Ordinal > O.Ordinal; // earlier program order first
      return Key > O.Key;           // lower key first (determinism)
    }
  };
  std::priority_queue<Item> Queue;
  // (Re-)evaluate the merge for an edge against the current forest and
  // enqueue it. Endpoints already in the same cluster are dropped.
  auto PushEdge = [&](uint64_t Key, uint64_t Weight) {
    unsigned RootA = find(AffinityGraph::lowEnd(Key));
    unsigned RootB = find(AffinityGraph::highEnd(Key));
    if (RootA == RootB)
      return;
    int Merged = unionFootprint(RootA, RootB);
    int Delta = Merged - std::max(footprintOf(RootA), footprintOf(RootB));
    Queue.push({Weight, Delta, Graph.firstOrdinal(Key), Key, RootA, RootB,
                Epoch[RootA], Epoch[RootB]});
  };
  for (auto &[Key, Weight] : Graph.edges())
    PushEdge(Key, Weight);
  while (!Queue.empty()) {
    Item Top = Queue.top();
    Queue.pop();
    unsigned RootA = find(AffinityGraph::lowEnd(Top.Key));
    unsigned RootB = find(AffinityGraph::highEnd(Top.Key));
    if (RootA == RootB)
      continue;
    // A touched cluster changed since this item was pushed -> its delta/roots
    // are stale, so re-evaluate and re-enqueue rather than act on it.
    if (RootA != Top.RootA || RootB != Top.RootB ||
        Epoch[RootA] != Top.EpochA || Epoch[RootB] != Top.EpochB) {
      PushEdge(Top.Key, Top.Weight);
      continue;
    }
    int Merged = unionFootprint(RootA, RootB);
    if (Merged > static_cast<int>(MergeCap))
      continue; // Refuse: this edge becomes a cut.
    mergeInto(RootA, RootB, Merged);
  }
}

void AMDGPUVGPRMSBAffinity::buildValueGroups(MachineFunction &MF) {
  unsigned N = MRI->getNumVirtRegs();
  VGParent.resize(N);
  for (unsigned I = 0; I < N; ++I)
    VGParent[I] = I;
  auto UnionVGroup = [&](Register A, Register B) {
    if (!isVGPRVirtReg(A) || !isVGPRVirtReg(B))
      return;
    unsigned RootA = vgFind(A.virtRegIndex()), RootB = vgFind(B.virtRegIndex());
    if (RootA != RootB)
      VGParent[RootA] = RootB;
  };
  for (MachineBasicBlock &MBB : MF) {
    for (MachineInstr &MI : MBB) {
      // Coalesce tied def/use pairs (e.g. the WMMA accumulator src2 tied to
      // dst). General COPYs are intentionally *not* unioned: they connect
      // distinct values and would collapse unrelated footprints.
      for (unsigned I = 0, E = MI.getNumOperands(); I < E; ++I) {
        const MachineOperand &MO = MI.getOperand(I);
        if (MO.isReg() && MO.isUse() && MO.isTied()) {
          unsigned DefIdx = MI.findTiedOperandIdx(I);
          const MachineOperand &Def = MI.getOperand(DefIdx);
          if (Def.isReg())
            UnionVGroup(MO.getReg(), Def.getReg());
        }
      }
      // Coalesce the accumulator chain dst <- src2, but only when src2 is
      // itself produced by a matrix op -- i.e. this instruction threads one
      // accumulator through a sequence of them (an unrolled K-loop, acc0 ->
      // acc1 -> ...), so the footprint counts that accumulator once. A lone
      // matrix op whose src2 comes from elsewhere keeps dst and src2 distinct.
      if (SIInstrInfo::isWMMA(MI) || TII->isMAI(MI)) {
        const MachineOperand *D =
            TII->getNamedOperand(MI, AMDGPU::OpName::vdst);
        const MachineOperand *S2 =
            TII->getNamedOperand(MI, AMDGPU::OpName::src2);
        if (D && D->isReg() && S2 && S2->isReg() && S2->getReg().isVirtual()) {
          MachineInstr *Src2Def = MRI->getUniqueVRegDef(S2->getReg());
          if (Src2Def &&
              (SIInstrInfo::isWMMA(*Src2Def) || TII->isMAI(*Src2Def)))
            UnionVGroup(D->getReg(), S2->getReg());
        }
      }
    }
  }
}

unsigned
AMDGPUVGPRMSBAffinity::maxSimultaneousDwords(ArrayRef<Register> Regs) const {
  DenseMap<unsigned, SegmentVec> ByGroup;
  DenseMap<unsigned, int> GroupSize;
  for (Register Reg : Regs) {
    if (!LIS->hasInterval(Reg))
      continue;
    unsigned Group = vgFind(Reg.virtRegIndex());
    GroupSize[Group] = std::max<int>(GroupSize[Group], dwords(Reg));
    SegmentVec &Segs = ByGroup[Group];
    for (const LiveRange::Segment &S : LIS->getInterval(Reg))
      Segs.emplace_back(S.start, S.end);
  }
  // Coalesce each group's segments into maximal intervals and turn them into
  // +Width/-Width events, so a group that is live across several of its
  // members' ranges is still charged its width once.
  SmallVector<std::pair<SlotIndex, int>, 64> Events;
  for (auto &[Group, Segs] : ByGroup) {
    llvm::sort(Segs);
    int Width = GroupSize[Group];
    SlotIndex CurStart, CurEnd;
    bool Open = false;
    auto Flush = [&] {
      Events.emplace_back(CurStart, Width);
      Events.emplace_back(CurEnd, -Width);
    };
    for (auto &[Start, End] : Segs) {
      if (Open && Start <= CurEnd) {
        CurEnd = std::max(CurEnd, End); // overlaps: extend the open interval
      } else {
        if (Open) // gap: close the previous interval
          Flush();
        CurStart = Start;
        CurEnd = End;
        Open = true;
      }
    }
    if (Open)
      Flush();
  }
  llvm::sort(Events, [](const std::pair<SlotIndex, int> &A,
                        const std::pair<SlotIndex, int> &B) {
    return A.first < B.first || (A.first == B.first && A.second < B.second);
  });
  int Cur = 0, Max = 0;
  for (auto &[_, Delta] : Events) {
    Cur += Delta;
    Max = std::max(Max, Cur);
  }
  return Max;
}

DenseMap<unsigned, int>
AMDGPUVGPRMSBAffinity::computeNaiveMSB(ArrayRef<Register> Regs,
                                       unsigned EffMSBGroups) const {
  DenseMap<unsigned, int> MSB;
  const unsigned Cols = EffMSBGroups * MSBGroupSize;
  SmallVector<Register, 0> Order(Regs.begin(), Regs.end());
  llvm::stable_sort(Order, [&](Register A, Register B) {
    return LIS->getInterval(A).beginIndex() < LIS->getInterval(B).beginIndex();
  });
  SmallVector<bool, 0> Free(Cols, true);
  // Active allocations: (endIndex, startCol, width) to reclaim columns.
  SmallVector<std::tuple<SlotIndex, unsigned, unsigned>, 0> Active;
  for (Register R : Order) {
    SlotIndex Begin = LIS->getInterval(R).beginIndex();
    // Reclaim columns of ranges that ended before this def.
    for (unsigned I = 0; I < Active.size();) {
      if (std::get<0>(Active[I]) <= Begin) {
        unsigned StartCol = std::get<1>(Active[I]);
        unsigned RunWidth = std::get<2>(Active[I]);
        for (unsigned Col = StartCol; Col < StartCol + RunWidth; ++Col)
          Free[Col] = true;
        Active[I] = Active.back();
        Active.pop_back();
      } else
        ++I;
    }
    unsigned Width = dwords(R);
    // Lowest free run of Width columns.
    int Start = -1;
    for (unsigned Col = 0, Run = 0; Col < Cols; ++Col) {
      Run = Free[Col] ? Run + 1 : 0;
      if (Run == Width) {
        Start = static_cast<int>(Col + 1 - Width);
        break;
      }
    }
    int Group;
    if (Start < 0) {
      // No contiguous run fits: reserve Width columns in the least-occupied
      // MSB group so this vreg's footprint stays visible (otherwise the
      // baseline looks artificially uncongested and skews the self-benefit
      // comparison).
      unsigned BestGroup = 0, BestFreeCount = 0;
      for (unsigned Cand = 0; Cand < EffMSBGroups; ++Cand) {
        unsigned FreeCount = 0;
        for (unsigned Col = Cand * MSBGroupSize;
             Col < (Cand + 1) * MSBGroupSize; ++Col)
          FreeCount += Free[Col];
        if (FreeCount >= BestFreeCount) {
          BestFreeCount = FreeCount;
          BestGroup = Cand;
        }
      }
      for (unsigned Col = BestGroup * MSBGroupSize, Reserved = 0;
           Col < (BestGroup + 1) * MSBGroupSize && Reserved < Width; ++Col)
        if (Free[Col]) {
          Free[Col] = false;
          ++Reserved;
        }
      Group = static_cast<int>(BestGroup);
    } else {
      for (unsigned Col = Start; Col < Start + Width; ++Col)
        Free[Col] = false;
      Active.emplace_back(LIS->getInterval(R).endIndex(),
                          static_cast<unsigned>(Start), Width);
      Group = Start / static_cast<int>(MSBGroupSize);
    }
    MSB[R.virtRegIndex()] = Group;
  }
  return MSB;
}

uint64_t
AMDGPUVGPRMSBAffinity::simSwitchWeight(ArrayRef<MachineBasicBlock *> Blocks,
                                       function_ref<int(Register)> MsbOf,
                                       bool LoopOnly) const {
  uint64_t Sw = 0;
  for (MachineBasicBlock *MBBp : Blocks) {
    MachineBasicBlock &MBB = *MBBp;
    // Realizability/relevance: only in-loop switches recur every iteration
    // and dominate runtime cost; prologue/epilogue switches fire once.
    // Scoring the gate on loop blocks only keeps the plan from trading a loop
    // win for one-time out-of-loop churn (which the whole-function total
    // misranks).
    if (LoopOnly && (!MLI || MLI->getLoopDepth(&MBB) == 0))
      continue;
    uint64_t Freq = blockFreq(MBB);
    // Mode is reset to group 0 at a block header (and again at a call /
    // terminator / VGPR inline asm), matching AMDGPULowerVGPREncoding.
    int Last[NumMSBSlots] = {0, 0, 0, 0};
    for (MachineInstr &MI : MBB) {
      if (MI.isMetaInstruction())
        continue;
      if (MI.isTerminator() || MI.isCall() ||
          (MI.isInlineAsm() && TII->hasVGPRUses(MI))) {
        Last[0] = Last[1] = Last[2] = Last[3] = 0;
        continue;
      }
      auto Ops = AMDGPU::getVGPRLoweringOperandTables(MI.getDesc());
      if (!Ops.first)
        continue;
      int Need[NumMSBSlots] = {-1, -1, -1, -1};
      for (unsigned S = 0; S < NumMSBSlots; ++S) {
        const MachineOperand *MO = TII->getNamedOperand(MI, Ops.first[S]);
        if ((!MO || !MO->isReg() || !MO->getReg()) && Ops.second)
          MO = TII->getNamedOperand(MI, Ops.second[S]);
        if (!MO || !MO->isReg() || !MO->getReg())
          continue;
        Register R = MO->getReg();
        if (isVGPRVirtReg(R))
          Need[S] = std::max(0, MsbOf(R));
        else if (R.isPhysical() && TRI->isVGPR(*MRI, R))
          Need[S] = static_cast<int>(TRI->getHWRegIndex(R) >> 8);
      }
      bool Changed = false;
      for (unsigned S = 0; S < NumMSBSlots; ++S)
        if (Need[S] >= 0 && Last[S] != Need[S])
          Changed = true;
      if (Changed)
        Sw += Freq;
      for (unsigned S = 0; S < NumMSBSlots; ++S)
        if (Need[S] >= 0)
          Last[S] = Need[S];
    }
  }
  return Sw;
}

bool AMDGPUVGPRMSBAffinity::run(MachineFunction &MF, LiveIntervals *LISIn,
                                MachineLoopInfo *MLIIn) {
  if (!EnableVGPRMSBAffinity)
    return false;

  const GCNSubtarget &ST = MF.getSubtarget<GCNSubtarget>();
  if (!ST.has1024AddressableVGPRs() || !LISIn)
    return false;

  // Only steer compute kernels; graphics shaders are out of scope for the
  // 1024-VGPR / s_set_vgpr_msb MSB grouping this pass targets.
  if (!AMDGPU::isCompute(MF.getFunction().getCallingConv()))
    return false;

  TII = ST.getInstrInfo();
  TRI = ST.getRegisterInfo();
  MRI = &MF.getRegInfo();
  LIS = LISIn;
  MLI = MLIIn;
  STI = &ST;
  CurMF = &MF;

  LLVM_DEBUG(dbgs() << "*** AMDGPUVGPRMSBAffinity on " << MF.getName()
                    << " ***\n");

  // Coalesce vregs that will share one physreg so the footprint counts them
  // once.
  buildValueGroups(MF);

  Transparent.clear();
  if (ModelTransparentAddr) {
    for (unsigned I = 0, E = MRI->getNumVirtRegs(); I != E; ++I) {
      Register R = Register::index2VirtReg(I);
      if (MRI->reg_nodbg_empty(R) || !isVGPRVirtReg(R) || dwords(R) != 1)
        continue;
      unsigned DSUses = 0, Other = 0;
      for (MachineInstr &UseMI : MRI->use_nodbg_instructions(R)) {
        if (TII->isDS(UseMI) && UseMI.mayLoad() && MLI &&
            MLI->getLoopDepth(UseMI.getParent()) > 0)
          ++DSUses;
        else
          ++Other;
      }
      if (DSUses >= 32)
        Transparent.insert(I);
    }
    LLVM_DEBUG(dbgs() << "  transparent DS addresses: " << Transparent.size()
                      << "\n");
  }

  // If the whole function fits one 256-VGPR group, no S_SET_VGPR_MSB is ever
  // needed and partitioning would only inflate the VGPR count.
  SmallVector<Register, 0> AllVGPRs;
  for (unsigned I = 0, E = MRI->getNumVirtRegs(); I != E; ++I) {
    Register R = Register::index2VirtReg(I);
    if (!MRI->reg_nodbg_empty(R) && isVGPRVirtReg(R))
      AllVGPRs.push_back(R);
  }
  LLVM_DEBUG({
    std::map<std::string, unsigned> Hist;
    for (Register R : AllVGPRs)
      ++Hist[TRI->getRegClassName(MRI->getRegClass(R))];
    for (auto &[N, C] : Hist)
      dbgs() << "  class " << N << ": " << C << "\n";
    unsigned Copies = 0;
    for (MachineBasicBlock &MBB : MF)
      for (MachineInstr &MI : MBB)
        Copies += MI.isCopy();
    dbgs() << "  copies: " << Copies << "\n";
  });
  LLVM_DEBUG({
    // Experiment: dataflow components (VGPR operands of one instruction
    // joined), ignoring hub values with many uses.
    unsigned N = MRI->getNumVirtRegs();
    SmallVector<unsigned, 0> Par(N);
    for (unsigned I = 0; I < N; ++I)
      Par[I] = I;
    std::function<unsigned(unsigned)> Find = [&](unsigned X) {
      while (Par[X] != X)
        X = Par[X] = Par[Par[X]];
      return X;
    };
    for (unsigned HubUses : {8u, 16u, 64u}) {
      for (unsigned I = 0; I < N; ++I)
        Par[I] = I;
      for (MachineBasicBlock &MBB : MF)
        for (MachineInstr &MI : MBB) {
          int First = -1;
          for (const MachineOperand &MO : MI.operands()) {
            if (!MO.isReg() || !isVGPRVirtReg(MO.getReg()))
              continue;
            Register R = MO.getReg();
            unsigned Uses = 0;
            for (auto &U : MRI->use_nodbg_operands(R)) {
              (void)U;
              ++Uses;
            }
            if (Uses > HubUses)
              continue;
            unsigned X = Find(R.virtRegIndex());
            if (First < 0)
              First = X;
            else
              Par[X] = Find(First);
          }
        }
      DenseMap<unsigned, SmallVector<Register, 0>> Comp;
      for (Register R : AllVGPRs)
        Comp[Find(R.virtRegIndex())].push_back(R);
      SmallVector<std::pair<unsigned, unsigned>, 0> Sz;
      for (auto &[K, V] : Comp)
        Sz.emplace_back(maxSimultaneousDwords(V), V.size());
      llvm::sort(Sz, std::greater<>());
      dbgs() << "  components(hub>" << HubUses << "): " << Sz.size()
             << " top(fp,n):";
      for (unsigned I = 0; I < std::min<size_t>(12, Sz.size()); ++I)
        dbgs() << " " << Sz[I].first << "," << Sz[I].second;
      dbgs() << "\n";
    }
  });
  unsigned GlobalFP = maxSimultaneousDwords(AllVGPRs);
  LLVM_DEBUG(dbgs() << "  early-check GlobalFP=" << GlobalFP << "\n");
  if (GlobalFP <= MSBGroupSize) {
    LLVM_DEBUG(dbgs() << "  -> return: footprint fits one group\n");
    return false;
  }

  // Baseline occupancy: min of the VGPR-limited estimate and MFI's non-VGPR
  // limit.
  SIMachineFunctionInfo *MFI = MF.getInfo<SIMachineFunctionInfo>();
  unsigned VOcc =
      STI->getOccupancyWithNumVGPRs(GlobalFP, MFI->getDynamicVGPRBlockSize());
  unsigned BaseOcc = std::min(VOcc, MFI->getOccupancy());
  LLVM_DEBUG(dbgs() << "  early-check BaseOcc=" << BaseOcc << " (VOcc=" << VOcc
                    << " MFI=" << MFI->getOccupancy() << ")\n");
  assert(BaseOcc && "occupancy of a compute kernel is at least one");

  // As many MSB groups as occupancy allows (NumMSBGroups/BaseOcc), but at least
  // what the footprint needs; extra groups cost only VGPRs, free under the occ
  // limit.
  unsigned Needed = (GlobalFP + MSBGroupSize - 1) / MSBGroupSize;
  const unsigned EffMSBGroups =
      std::min(NumMSBGroups, std::max(Needed, NumMSBGroups / BaseOcc));

  unsigned VGPRBudget =
      STI->getMaxNumVGPRs(BaseOcc, MFI->getDynamicVGPRBlockSize());

  LLVM_DEBUG(dbgs() << "  GlobalFP(true RP)=" << GlobalFP << " BaseOcc="
                    << BaseOcc << " EffMSBGroups=" << EffMSBGroups
                    << " VGPRBudget=" << VGPRBudget << "\n");

  DenseSet<unsigned> Assigned;
  SmallVector<MachineBasicBlock *, 16> Blocks;
  for (MachineBasicBlock &MBB : MF)
    Blocks.push_back(&MBB);

  auto TryStage = [&](PackMode Mode, GateScope Scope) {
    processRegion(Blocks, AllVGPRs, EffMSBGroups, VGPRBudget, Mode, Scope,
                  Assigned, *MFI);
    return !Assigned.empty();
  };

  // Compact packing handles most kernels; fall back to balanced packing with an
  // in-loop gate only when compact commits nothing (it recovers near-full occ-1
  // and fractional occ-3 kernels without disturbing the rest).
  if (!TryStage(PackMode::Compact, GateScope::WholeFunction))
    TryStage(PackMode::Balanced, GateScope::LoopOnly);

  return false;
}

// An edge weight is the block frequency summed over the points where the two
// vregs occupy the same MSB slot back to back -- where a mode switch is paid
// unless they share a MSB group.
AffinityGraph AMDGPUVGPRMSBAffinity::buildAffinityGraph(
    ArrayRef<MachineBasicBlock *> Blocks) const {
  AffinityGraph Graph;

  // Add the edge (A, B), scaling its weight by the operand width (capped at 8)
  // so a wide value -- e.g. the WMMA accumulator -- that alternates in a slot
  // outweighs a scalar doing the same.
  auto AddScaledEdge = [&](Register A, Register B, uint64_t Weight,
                           unsigned Ordinal) {
    if (A.virtRegIndex() == B.virtRegIndex())
      return;
    unsigned Width = std::min({dwords(A), dwords(B), 8u});
    Weight *= std::max(1u, Width);
    Graph.addEdge(A.virtRegIndex(), B.virtRegIndex(), Weight, Ordinal);
  };

  unsigned Ordinal = 0; // Monotonic instruction ordinal (program order).
  for (MachineBasicBlock *MBBp : Blocks) {
    MachineBasicBlock &MBB = *MBBp;
    uint64_t Freq = blockFreq(MBB);

    // Sticky per-slot state, reset at each block (the lowering pass resets the
    // mode at block boundaries).
    Register LastInSlot[NumMSBSlots];
    bool PrevDsRead = false;   // Previous real instr was a ds_read.
    unsigned PrevDsDstLen = 0; // That ds_read's vdst tuple width (dwords).

    for (MachineInstr &MI : MBB) {
      if (MI.isMetaInstruction())
        continue;
      ++Ordinal;
      bool ThisDsRead = TII->isDS(MI) && MI.mayLoad();

      // A VGPR-to-VGPR COPY is likely coalesced by the allocator (its copy hint
      // outranks ours), landing both in one MSB group; add an edge so our plan
      // agrees. Weight Freq*144 matches a single-slot boundary so the copy is
      // not under-weighted.
      if (MI.isCopy()) {
        const MachineOperand &Dst = MI.getOperand(0), &Src = MI.getOperand(1);
        if (Dst.isReg() && Src.isReg() && isVGPRVirtReg(Dst.getReg()) &&
            isVGPRVirtReg(Src.getReg()))
          AddScaledEdge(Dst.getReg(), Src.getReg(), Freq * 144, Ordinal);
      }

      auto Ops = AMDGPU::getVGPRLoweringOperandTables(MI.getDesc());
      if (!Ops.first) {
        PrevDsRead = ThisDsRead;
        continue;
      }

      // Width of this instruction's dst tuple (vdst = slot 3), used to scale
      // the src0 boost at a ds_read boundary ("boost to dst len").
      unsigned ThisDstLen = 0;
      if (const MachineOperand *D = TII->getNamedOperand(MI, Ops.first[3])) {
        if ((!D->isReg() || !D->getReg()) && Ops.second)
          D = TII->getNamedOperand(MI, Ops.second[3]);
        if (D && D->isReg() && D->getReg() && isVGPRVirtReg(D->getReg()))
          ThisDstLen = dwords(D->getReg());
      }

      // Per-slot edges, not deduplicated: a tied accumulator drives both src2
      // and dst and so contributes 2*Freq to its pair, intentionally
      // emphasizing the accumulator/dst chain over single-slot src0/src1 edges.
      SmallVector<std::tuple<Register, Register, unsigned>, 4> Changed;
      for (unsigned Slot = 0; Slot < NumMSBSlots; ++Slot) {
        const MachineOperand *MO = TII->getNamedOperand(MI, Ops.first[Slot]);
        if ((!MO || !MO->isReg() || !MO->getReg()) && Ops.second)
          MO = TII->getNamedOperand(MI, Ops.second[Slot]);
        if (!MO || !MO->isReg() || !MO->getReg())
          continue; // Slot not constrained: stays sticky.

        Register R = MO->getReg();
        if (isVGPRVirtReg(R)) {
          if (LastInSlot[Slot] && LastInSlot[Slot] != R)
            Changed.emplace_back(LastInSlot[Slot], R, Slot);
          LastInSlot[Slot] = R;
        } else if (R.isPhysical() && TRI->isVGPR(*MRI, R)) {
          // A physical VGPR pins the slot to a fixed MSB group; break the run
          // so we do not attract vregs across it.
          LastInSlot[Slot] = Register();
        }
        // SGPR / immediate operands leave the slot sticky.
      }
      // Charge the boundary once (one s_set_vgpr_msb covers all changed slots)
      // and distribute its cost across the k changed slots as weight/k, so
      // co-locating a slot that is the sole changer (k=1) is valued fully while
      // batched multi-slot boundaries are discounted. Base 144 = 12^2 keeps the
      // per-slot weight integral for k in 1..4.
      if (!Changed.empty()) {
        uint64_t BoundaryWeight = (Freq * 144) / Changed.size();
        bool DsBoundary = PrevDsRead || ThisDsRead;
        // Boost factor for the src0 edge at a ds_read boundary: the ds_read's
        // dst tuple width ("boost to dst len").
        unsigned DstLen = ThisDsRead ? ThisDstLen : PrevDsDstLen;
        // Isolation count for the src0 gate excludes the dst slot: a ds_read
        // writes a fresh tile in the dst slot, so a WMMA->ds_read boundary
        // looks like it changes dst (different vregs) even though both tiles
        // usually land in the same group post-RA. Counting dst would
        // misclassify these as multi-slot and skip the boost, leaving the
        // ds_read address stranded in another group (the src0 g0<->g1 flip).
        // Count only src0/src1/src2.
        unsigned ChangedNonDst = 0;
        for (auto &[LhsReg, RhsReg, Slot] : Changed)
          if (Slot != 3)
            ++ChangedNonDst;
        for (auto &[LhsReg, RhsReg, Slot] : Changed) {
          uint64_t SlotWeight = BoundaryWeight;
          // Only boost src0 when it is the sole non-dst changer at the
          // boundary: co-locating the address removes a switch only then; on a
          // boundary where src1/src2 also change, the switch is paid anyway.
          // Boost by the ds_read dst width, capped at 2.
          if (Slot == 0 && DsBoundary && ChangedNonDst <= 1)
            SlotWeight *= std::max(1u, std::min(DstLen, 2u));
          AddScaledEdge(LhsReg, RhsReg, SlotWeight, Ordinal);
        }
      }
      PrevDsRead = ThisDsRead;
      if (ThisDsRead)
        PrevDsDstLen = ThisDstLen;
    }
  }
  return Graph;
}

// Cluster roots carrying real (loop-level) affinity, hottest-first.
SmallVector<unsigned, 0>
AMDGPUVGPRMSBAffinity::collectHotRoots(const ClusterForest &Forest,
                                       const AffinityGraph &Graph) const {
  // Cluster weight = total internal affinity (how costly it is to split).
  DenseMap<unsigned, uint64_t> ClusterWeight;
  for (auto &[Key, Weight] : Graph.edges()) {
    unsigned RootA = Forest.find(AffinityGraph::lowEnd(Key));
    unsigned RootB = Forest.find(AffinityGraph::highEnd(Key));
    if (RootA == RootB)
      ClusterWeight[RootA] += Weight;
  }

  // Only steer clusters that carry real (loop-level) affinity. Cold registers
  // with no significant same-slot neighbours are left unhinted so the allocator
  // packs them naturally instead of being forced into a MSB group.
  uint64_t MaxWeight = 0;
  for (const auto &[_, Weight] : ClusterWeight)
    MaxWeight = std::max(MaxWeight, Weight);
  uint64_t WeightCutoff = MaxWeight / 4;

  SmallVector<unsigned, 0> Roots;
  const unsigned N = MRI->getNumVirtRegs();
  for (unsigned I = 0; I < N; ++I)
    if (Forest.find(I) == I && !Forest.nodes(I).empty() &&
        ClusterWeight.lookup(I) > WeightCutoff)
      Roots.push_back(I);
  // Sort hottest-first: the most important clusters are placed first. First-fit
  // then puts them in the low MSB groups -- which matters because group 0 is
  // special: AMDGPULowerVGPREncoding resets the mode to all-zero at
  // non-fall-through block entries (including the loop header every iteration),
  // so a value in group 0 needs no switch right after a reset. Keeping the
  // hottest clusters in group 0 therefore minimizes switches.
  llvm::stable_sort(Roots, [&](unsigned A, unsigned B) {
    return ClusterWeight.lookup(A) > ClusterWeight.lookup(B);
  });
  return Roots;
}

// Pack the hottest-first Roots into EffMSBGroups groups. A group's load is the
// peak simultaneously-live footprint of its clusters, not the sum of their
// peaks, so time-disjoint clusters (e.g. successive prefetch tiles) share a
// group instead of each reserving 256 registers -- this is what keeps the VGPR
// count from ballooning on software-pipelined kernels.
void AMDGPUVGPRMSBAffinity::packClusters(
    const ClusterForest &Forest, ArrayRef<unsigned> Roots,
    unsigned EffMSBGroups, unsigned VGPRBudget, PackMode Mode,
    MutableArrayRef<unsigned> MSBLoad,
    DenseMap<unsigned, unsigned> &ClusterMSB) const {
  SmallVector<SmallVector<Register, 0>, 8> GroupNodes(EffMSBGroups);
  for (unsigned Root : Roots) {
    ArrayRef<Register> RootNodes = Forest.nodes(Root);
    // Compact: first-fit into the lowest group that fits (keeps hot clusters in
    // group 0, which is reset-free after the loop header). Balanced: place in
    // the group that minimizes the resulting load, so clusters spread across
    // all groups and every used group keeps slack for the soft hints.
    std::optional<unsigned> Best;
    unsigned BestLoad = 0;
    unsigned BestResult = std::numeric_limits<unsigned>::max();
    for (unsigned Group = 0; Group < EffMSBGroups; ++Group) {
      SmallVector<Register, 16> Combined(GroupNodes[Group].begin(),
                                         GroupNodes[Group].end());
      Combined.append(RootNodes.begin(), RootNodes.end());
      unsigned Load = maxSimultaneousDwords(Combined);
      if (Mode == PackMode::Compact) {
        if (Load <= groupCap(Group, VGPRBudget)) {
          Best = Group;
          BestLoad = Load;
          break; // lowest MSB group that fits
        }
      } else if (Load <= groupCap(Group, VGPRBudget) && Load < BestResult) {
        BestResult = Load;
        Best = Group;
        BestLoad = Load;
      }
    }
    if (!Best) {
      // No MSB group fits this cluster within capacity; over-subscribe the
      // least-loaded one (the soft hint may spill).
      Best = llvm::min_element(MSBLoad) - MSBLoad.begin();
      GroupNodes[*Best].append(RootNodes.begin(), RootNodes.end());
      BestLoad = maxSimultaneousDwords(GroupNodes[*Best]);
    } else {
      GroupNodes[*Best].append(RootNodes.begin(), RootNodes.end());
    }
    MSBLoad[*Best] = BestLoad;
    ClusterMSB[Root] = *Best;
  }
}

DenseMap<unsigned, unsigned> AMDGPUVGPRMSBAffinity::planByProfile(
    const ClusterForest &Forest, ArrayRef<unsigned> Roots,
    const AffinityGraph &Graph, ArrayRef<Register> AllVGPRs,
    unsigned EffMSBGroups, unsigned VGPRBudget,
    MutableArrayRef<unsigned> MSBLoad) {
  // Program points: every block start and every (non-debug) instruction.
  SmallVector<SlotIndex, 0> Points;
  for (MachineBasicBlock &MBB : *CurMF) {
    Points.push_back(LIS->getMBBStartIdx(&MBB));
    for (MachineInstr &MI : MBB)
      if (!MI.isDebugInstr())
        Points.push_back(LIS->getInstructionIndex(MI));
  }
  llvm::sort(Points);
  Points.erase(llvm::unique(Points), Points.end());
  const unsigned NumPoints = Points.size();
  if (!NumPoints)
    return {};
  // A segment [S, E) occupies the points in [lower_bound(S), lower_bound(E)):
  // a value defined at instruction i is live from point i+1 and a value killed
  // at instruction j up to point j, so a def may reuse its killed operand's
  // register. A dead def still takes one point.
  auto PointOf = [&](SlotIndex Idx) {
    return static_cast<unsigned>(llvm::lower_bound(Points, Idx) -
                                 Points.begin());
  };

  struct Unit {
    SmallVector<Register, 2> Regs;
    SmallVector<std::pair<unsigned, unsigned>, 2> Ranges;
    unsigned Width = 0;
    uint64_t Heat = 0;
    int Group = -1;
    SmallVector<std::pair<unsigned, uint64_t>, 4> Adj;
  };
  SmallVector<Unit, 0> Units;
  DenseMap<unsigned, unsigned> UnitOfRoot; // value-group root -> unit
  DenseMap<unsigned, unsigned> UnitOfReg;  // vreg index -> unit
  for (Register R : AllVGPRs) {
    if (!LIS->hasInterval(R))
      continue;
    auto [It, New] = UnitOfRoot.try_emplace(vgFind(R.virtRegIndex()),
                                            Units.size());
    if (New)
      Units.emplace_back();
    Unit &U = Units[It->second];
    UnitOfReg[R.virtRegIndex()] = It->second;
    U.Regs.push_back(R);
    U.Width = std::max(U.Width, dwords(R));
    for (const LiveRange::Segment &Seg : LIS->getInterval(R)) {
      unsigned A = std::min(PointOf(Seg.start), NumPoints - 1);
      unsigned B = std::min(std::max(PointOf(Seg.end), A + 1), NumPoints);
      U.Ranges.emplace_back(A, B);
    }
  }
  for (Unit &U : Units) {
    llvm::sort(U.Ranges);
    SmallVector<std::pair<unsigned, unsigned>, 2> Merged;
    for (auto [A, B] : U.Ranges) {
      if (!Merged.empty() && A <= Merged.back().second)
        Merged.back().second = std::max(Merged.back().second, B);
      else
        Merged.emplace_back(A, B);
    }
    U.Ranges = std::move(Merged);
  }
  for (auto &[Key, Weight] : Graph.edges()) {
    auto ItA = UnitOfReg.find(AffinityGraph::lowEnd(Key));
    auto ItB = UnitOfReg.find(AffinityGraph::highEnd(Key));
    if (ItA == UnitOfReg.end() || ItB == UnitOfReg.end() ||
        ItA->second == ItB->second)
      continue;
    Units[ItA->second].Adj.emplace_back(ItB->second, Weight);
    Units[ItB->second].Adj.emplace_back(ItA->second, Weight);
    Units[ItA->second].Heat += Weight;
    Units[ItB->second].Heat += Weight;
  }

  // Per-group, per-point load of the planned units.
  SmallVector<SmallVector<unsigned, 0>, 4> Load(
      EffMSBGroups, SmallVector<unsigned, 0>(NumPoints, 0));
  SmallVector<unsigned, 4> Cap(EffMSBGroups);
  for (unsigned G = 0; G < EffMSBGroups; ++G) {
    unsigned C = groupCap(G, VGPRBudget);
    Cap[G] = C > GroupSlack ? C - GroupSlack : 1;
  }
  auto Fits = [&](const Unit &U, unsigned G) {
    for (auto [A, B] : U.Ranges)
      for (unsigned P = A; P < B; ++P)
        if (Load[G][P] + U.Width > Cap[G])
          return false;
    return true;
  };
  auto Place = [&](Unit &U, int G) {
    if (U.Group >= 0)
      for (auto [A, B] : U.Ranges)
        for (unsigned P = A; P < B; ++P)
          Load[U.Group][P] -= U.Width;
    U.Group = G;
    if (G >= 0)
      for (auto [A, B] : U.Ranges)
        for (unsigned P = A; P < B; ++P)
          Load[G][P] += U.Width;
  };
  // Multilevel search on the switch model. Coarsen the affinity graph into
  // nested clusters (heaviest edges first, under growing footprint caps),
  // place the coarsest clusters, then at every level, coarse to fine, move
  // whole clusters to the group that lowers the model's objective while every
  // group stays under its cap. Moving a cluster at once crosses the plateaus
  // that single-value moves cannot (shifting a run of a slot's occupants from
  // one group to another).
  SwitchModel Model = buildSwitchModel();
  SmallVector<int, 0> Grp(MRI->getNumVirtRegs(), -1);
  auto SetGroup = [&](unsigned UI, int G) {
    Place(Units[UI], G);
    for (Register R : Units[UI].Regs)
      Grp[R.virtRegIndex()] = G;
  };

  using Cluster = SmallVector<unsigned, 4>; // unit ids
  SmallVector<SmallVector<Cluster, 0>, 4> Levels; // finest first
  {
    SmallVector<Cluster, 0> Singles;
    for (unsigned UI = 0; UI < Units.size(); ++UI)
      Singles.push_back({UI});
    Levels.push_back(std::move(Singles));
  }
  PhaseClock Clock;
  // The cluster levels do not depend on the search, so a multi-start plan
  // computes them once.
  if (UnitLevels.empty()) {
    auto ComputeFootprintFn = [this](ArrayRef<Register> Regs) {
      return static_cast<int>(maxSimultaneousDwords(Regs));
    };
    ClusterForest LevelForest(MRI->getNumVirtRegs(), ComputeFootprintFn);
    for (Register R : AllVGPRs)
      LevelForest.addNode(R.virtRegIndex(), R);
    for (unsigned LevelCap : LevelCaps) {
      LevelForest.clusterByWeight(Graph, LevelCap);
      DenseMap<unsigned, unsigned> IdxOfRoot;
      SmallVector<Cluster, 0> L;
      for (unsigned UI = 0; UI < Units.size(); ++UI) {
        unsigned Root =
            LevelForest.find(Units[UI].Regs.front().virtRegIndex());
        auto [It, New] = IdxOfRoot.try_emplace(Root, L.size());
        if (New)
          L.emplace_back();
        L[It->second].push_back(UI);
      }
      UnitLevels.push_back(std::move(L));
    }
  }
  Levels.append(UnitLevels.begin(), UnitLevels.end());

  PlanLevels.clear();
  for (const auto &L : Levels) {
    SmallVector<SmallVector<Register, 4>, 0> RL;
    for (const Cluster &C : L) {
      SmallVector<Register, 4> Regs;
      for (unsigned UI : C)
        Regs.append(Units[UI].Regs.begin(), Units[UI].Regs.end());
      RL.push_back(std::move(Regs));
    }
    PlanLevels.push_back(std::move(RL));
  }

  SmallVector<unsigned, 0> VList;
  auto VregsOf = [&](const Cluster &C) {
    VList.clear();
    for (unsigned UI : C)
      for (Register R : Units[UI].Regs)
        VList.push_back(R.virtRegIndex());
    return ArrayRef<unsigned>(VList);
  };
  // Put every unit of C into G if all fit; otherwise leave C where it was.
  auto TryMove = [&](const Cluster &C, int G) {
    SmallVector<int, 4> Old;
    for (unsigned UI : C)
      Old.push_back(Units[UI].Group);
    for (unsigned UI : C)
      SetGroup(UI, -1);
    unsigned Done = 0;
    for (; Done < C.size(); ++Done) {
      if (!Fits(Units[C[Done]], G))
        break;
      SetGroup(C[Done], G);
    }
    if (Done == C.size())
      return true;
    for (unsigned I = 0; I < Done; ++I)
      SetGroup(C[I], -1);
    for (unsigned I = 0; I < C.size(); ++I)
      SetGroup(C[I], Old[I]);
    return false;
  };
  // Peak load of group G over the points of the units in C.
  auto PeakOver = [&](const Cluster &C, unsigned G) {
    unsigned Peak = 0;
    for (unsigned UI : C)
      for (auto [A, B] : Units[UI].Ranges)
        for (unsigned P = A; P < B; ++P)
          Peak = std::max(Peak, Load[G][P]);
    return Peak;
  };

  // The heaviest distinct neighbours of a unit.
  auto TopNeighbours = [&](unsigned UI) {
    DenseMap<unsigned, uint64_t> W;
    for (auto [V, Wt] : Units[UI].Adj)
      W[V] += Wt;
    SmallVector<std::pair<uint64_t, unsigned>, 8> Sorted;
    for (auto [V, Wt] : W)
      Sorted.emplace_back(Wt, V);
    llvm::sort(Sorted, [](auto &A, auto &B) {
      return A.first != B.first ? A.first > B.first : A.second < B.second;
    });
    SmallVector<unsigned, 4> Top;
    for (unsigned I = 0; I < std::min<size_t>(PairNeighbours, Sorted.size());
         ++I)
      Top.push_back(Sorted[I].second);
    return Top;
  };
  unsigned Moves = 0, Passes = 0;
  LLVM_DEBUG(dbgs() << "  time levels " << Clock.lap() << "\n");
  for (int LI = Levels.size() - 1; LI >= 0; --LI) {
    SmallVector<Cluster, 0> &L = Levels[LI];
    SmallVector<uint64_t, 0> Heat(L.size(), 0);
    for (unsigned CI = 0; CI < L.size(); ++CI)
      for (unsigned UI : L[CI])
        Heat[CI] += Units[UI].Heat;
    SmallVector<unsigned, 0> Order(L.size());
    for (unsigned CI = 0; CI < L.size(); ++CI)
      Order[CI] = CI;
    llvm::stable_sort(Order,
                      [&](unsigned A, unsigned B) { return Heat[A] > Heat[B]; });
    // Place clusters none of whose units is placed yet: the group with the
    // best objective (ties: the least loaded), if the cluster fits.
    for (unsigned CI : Order) {
      Cluster &C = L[CI];
      if (llvm::any_of(C, [&](unsigned UI) { return Units[UI].Group >= 0; }))
        continue;
      SmallVector<std::tuple<int64_t, unsigned, unsigned>, 4> Cands;
      for (unsigned G = 0; G < EffMSBGroups; ++G)
        Cands.emplace_back(Model.setMoveDelta(VregsOf(C), G, Grp, SwitchScale),
                           PeakOver(C, G), G);
      llvm::sort(Cands);
      for (auto [D, Peak, G] : Cands)
        if (TryMove(C, G))
          break;
    }
    // Local search: move whole clusters.
    for (unsigned Pass = 0; Pass < RefinePasses; ++Pass, ++Passes) {
      unsigned Moved = 0;
      for (unsigned CI : Order) {
        Cluster &C = L[CI];
        int Cur = Units[C.front()].Group;
        if (Cur < 0 || llvm::any_of(C, [&](unsigned UI) {
              return Units[UI].Group != Cur;
            }))
          continue;
        SmallVector<std::pair<int64_t, unsigned>, 4> Cands;
        for (unsigned G = 0; G < EffMSBGroups; ++G) {
          if (static_cast<int>(G) == Cur)
            continue;
          int64_t D = Model.setMoveDelta(VregsOf(C), G, Grp, SwitchScale);
          if (D < 0)
            Cands.emplace_back(D, G);
        }
        llvm::sort(Cands);
        for (auto [D, G] : Cands)
          if (TryMove(C, G)) {
            ++Moved;
            break;
          }
      }
      // Pair moves on the finest level: a unit together with one of its
      // heaviest neighbours in the same group. They cross the plateau where
      // two values alternate in a slot with two others (A B C D A B C D ...)
      // and only moving C and D together removes switches.
      if (LI == 0 && PairNeighbours) {
        for (unsigned CI : Order) {
          unsigned V = L[CI].front();
          int Cur = Units[V].Group;
          if (Cur < 0)
            continue;
          for (unsigned NU : TopNeighbours(V)) {
            if (Units[NU].Group != Cur || Units[V].Group != Cur)
              continue;
            Cluster Pair = {V, NU};
            SmallVector<std::pair<int64_t, unsigned>, 4> Cands;
            for (unsigned G = 0; G < EffMSBGroups; ++G) {
              if (static_cast<int>(G) == Cur)
                continue;
              int64_t D =
                  Model.setMoveDelta(VregsOf(Pair), G, Grp, SwitchScale);
              if (D < 0)
                Cands.emplace_back(D, G);
            }
            llvm::sort(Cands);
            bool Done = false;
            for (auto [D, G] : Cands)
              if (TryMove(Pair, G)) {
                ++Moved;
                Done = true;
                break;
              }
            if (Done)
              break;
          }
        }
      }
      Moves += Moved;
      if (!Moved)
        break;
    }
    // Annealing: random single-cluster moves, accepting a worse one with
    // probability exp(-delta / T) while T cools geometrically. A fixed seed
    // keeps the result deterministic. The best plan seen is restored.
    if (AnnealMoves && L.size() > 1) {
      uint64_t Rng = 0x9E3779B97F4A7C15ull ^ (LI + 1) ^ (PlanSeed << 20);
      auto Next = [&]() {
        Rng ^= Rng << 13;
        Rng ^= Rng >> 7;
        Rng ^= Rng << 17;
        return Rng;
      };
      const uint64_t Iters = static_cast<uint64_t>(AnnealMoves) * L.size();
      const double T0 = AnnealTemp, T1 = 0.5;
      const double Cool = std::pow(T1 / T0, 1.0 / static_cast<double>(Iters));
      double T = T0;
      int64_t CurObj = 0, BestObj = 0;
      SmallVector<int, 0> Best;
      for (const Unit &U : Units)
        Best.push_back(U.Group);
      unsigned Accepted = 0;
      for (uint64_t It = 0; It < Iters; ++It, T *= Cool) {
        Cluster &C = L[Next() % L.size()];
        int Cur = Units[C.front()].Group;
        if (Cur < 0)
          continue;
        int G = static_cast<int>(Next() % (EffMSBGroups - 1));
        if (G >= Cur)
          ++G;
        int64_t D = Model.setMoveDelta(VregsOf(C), G, Grp, SwitchScale);
        if (D > 0) {
          double U01 = static_cast<double>(Next() >> 11) * 0x1.0p-53;
          if (U01 >= std::exp(-static_cast<double>(D) / T))
            continue;
        }
        if (!TryMove(C, G))
          continue;
        ++Accepted;
        CurObj += D;
        if (CurObj < BestObj) {
          BestObj = CurObj;
          for (unsigned UI = 0; UI < Units.size(); ++UI)
            Best[UI] = Units[UI].Group;
        }
      }
      // Restore the best plan: unplace the units that differ, then place.
      for (unsigned UI = 0; UI < Units.size(); ++UI)
        if (Units[UI].Group != Best[UI])
          SetGroup(UI, -1);
      for (unsigned UI = 0; UI < Units.size(); ++UI)
        if (Units[UI].Group != Best[UI])
          SetGroup(UI, Best[UI]);
      LLVM_DEBUG(dbgs() << "  level " << LI << " anneal: accepted=" << Accepted
                        << " best delta=" << BestObj << "\n");
    }
    LLVM_DEBUG({
      auto GroupOf = [&](int Ref) -> int {
        return Ref < 0 ? -Ref - 1 : std::max(0, Grp[Ref]);
      };
      unsigned Unpl = 0;
      for (const Unit &U : Units)
        Unpl += U.Group < 0;
      dbgs() << "  level " << LI << ": clusters=" << L.size()
             << " model=" << Model.cost(GroupOf) << " unplacedUnits=" << Unpl
             << "\n";
    });
  }
  SmallVector<unsigned, 0> Order;
  for (unsigned UI = 0; UI < Units.size(); ++UI)
    Order.push_back(UI);

  DenseMap<unsigned, unsigned> Plan;
  unsigned Unplaced = 0;
  uint64_t Kept = 0, Cut = 0;
  for (unsigned UI : Order) {
    const Unit &U = Units[UI];
    if (U.Group < 0) {
      ++Unplaced;
      continue;
    }
    for (Register R : U.Regs)
      Plan[R.virtRegIndex()] = U.Group;
    for (auto [V, W] : U.Adj) {
      if (Units[V].Group == U.Group)
        Kept += W;
      else
        Cut += W;
    }
  }
  for (unsigned G = 0; G < EffMSBGroups; ++G)
    MSBLoad[G] = *llvm::max_element(Load[G]);
  LLVM_DEBUG(dbgs() << "  profile plan: points=" << NumPoints
                    << " units=" << Units.size() << " candidates="
                    << Order.size() << " unplaced=" << Unplaced
                    << " levels=" << Levels.size() << " refinePasses=" << Passes << " moves=" << Moves
                    << " keptW=" << Kept / 2 << " cutW=" << Cut << "\n");
  return Plan;
}

SwitchModel AMDGPUVGPRMSBAffinity::buildSwitchModel() const {
  SwitchModel Model;
  constexpr int Group0 = -1; // fixed group 0
  for (MachineBasicBlock &MBB : *CurMF) {
    uint64_t Freq = blockFreq(MBB);
    int Prev[NumMSBSlots] = {Group0, Group0, Group0, Group0};
    for (MachineInstr &MI : MBB) {
      if (MI.isMetaInstruction())
        continue;
      if (MI.isTerminator() || MI.isCall() ||
          (MI.isInlineAsm() && TII->hasVGPRUses(MI))) {
        std::fill(std::begin(Prev), std::end(Prev), Group0);
        continue;
      }
      auto Ops = AMDGPU::getVGPRLoweringOperandTables(MI.getDesc());
      if (!Ops.first)
        continue;
      SmallVector<std::pair<int, int>, 4> Slots;
      for (unsigned S = 0; S < NumMSBSlots; ++S) {
        const MachineOperand *MO = TII->getNamedOperand(MI, Ops.first[S]);
        if ((!MO || !MO->isReg() || !MO->getReg()) && Ops.second)
          MO = TII->getNamedOperand(MI, Ops.second[S]);
        if (!MO || !MO->isReg() || !MO->getReg())
          continue;
        Register R = MO->getReg();
        int Cur;
        if (isVGPRVirtReg(R) && Transparent.count(R.virtRegIndex()))
          continue; // A per-group copy will match the slot's state.
        if (isVGPRVirtReg(R))
          Cur = static_cast<int>(R.virtRegIndex());
        else if (R.isPhysical() && TRI->isVGPR(*MRI, R))
          Cur = -static_cast<int>(TRI->getHWRegIndex(R) >> 8) - 1;
        else
          continue;
        if (Cur != Prev[S] && (Cur >= 0 || Prev[S] >= 0))
          Slots.emplace_back(Cur, Prev[S]);
        Prev[S] = Cur;
      }
      if (!Slots.empty())
        Model.addInsn(Freq, Slots);
    }
  }
  return Model;
}

unsigned AMDGPUVGPRMSBAffinity::assignPhysRegs(
    ArrayRef<Register> AllVGPRs, const DenseMap<unsigned, unsigned> &Plan,
    DenseSet<unsigned> &Assigned, SIMachineFunctionInfo &MFI, bool Commit,
    uint64_t &Cost) {
  Cost = std::numeric_limits<uint64_t>::max();
  // Timeline: every distinct live-range endpoint, so half-open segments
  // overlap exactly when their point ranges do.
  SmallVector<SlotIndex, 0> Points;
  SmallVector<Register, 0> Regs;
  for (Register R : AllVGPRs)
    if (LIS->hasInterval(R) && !LIS->getInterval(R).empty())
      Regs.push_back(R);
  for (Register R : Regs)
    for (const LiveRange::Segment &Seg : LIS->getInterval(R)) {
      Points.push_back(Seg.start);
      Points.push_back(Seg.end);
    }
  // Live physical VGPRs (arguments, ABI registers) block their columns.
  const unsigned NumCols = NumMSBGroups * MSBGroupSize;
  SmallVector<std::pair<unsigned, const LiveRange *>, 0> PhysRanges;
  for (MCPhysReg P : AMDGPU::VGPR_32RegClass) {
    unsigned Col = TRI->getHWRegIndex(P);
    if (Col >= NumCols)
      continue;
    for (MCRegUnit Unit : TRI->regunits(P)) {
      const LiveRange &LR = LIS->getRegUnit(Unit);
      if (LR.empty())
        continue;
      PhysRanges.emplace_back(Col, &LR);
      for (const LiveRange::Segment &Seg : LR) {
        Points.push_back(Seg.start);
        Points.push_back(Seg.end);
      }
    }
  }
  llvm::sort(Points);
  Points.erase(llvm::unique(Points), Points.end());
  const unsigned NumPoints = Points.size();
  auto PointOf = [&](SlotIndex Idx) {
    return static_cast<unsigned>(llvm::lower_bound(Points, Idx) -
                                 Points.begin());
  };
  SmallVector<BitVector, 0> Busy(NumCols, BitVector(NumPoints));
  for (auto [Col, LR] : PhysRanges)
    for (const LiveRange::Segment &Seg : *LR)
      Busy[Col].set(PointOf(Seg.start), PointOf(Seg.end));

  using RangeVec = SmallVector<std::pair<unsigned, unsigned>, 2>;
  DenseMap<unsigned, RangeVec> RangesOf;
  for (Register R : Regs) {
    RangeVec &RV = RangesOf[R.virtRegIndex()];
    for (const LiveRange::Segment &Seg : LIS->getInterval(R))
      RV.emplace_back(PointOf(Seg.start), PointOf(Seg.end));
  }
  llvm::stable_sort(Regs, [&](Register A, Register B) {
    const RangeVec &RA = RangesOf[A.virtRegIndex()];
    const RangeVec &RB = RangesOf[B.virtRegIndex()];
    // Long-lived values first (longest first): they pin whole columns. Then
    // wide tuples (they need aligned contiguous runs), each width in start
    // order.
    auto Span = [&](const RangeVec &RV) {
      unsigned N = 0;
      for (auto [S, E] : RV)
        N += E - S;
      return N;
    };
    unsigned SA = Span(RA), SB = Span(RB);
    bool LongA = SA * 100 > NumPoints * LongPct,
         LongB = SB * 100 > NumPoints * LongPct;
    if (LongA != LongB)
      return LongA;
    if (LongA && SA != SB)
      return SA > SB;
    if (AssignOrder == 1 && RA.front().first != RB.front().first)
      return RA.front().first < RB.front().first;
    if (dwords(A) != dwords(B))
      return dwords(A) > dwords(B);
    return RA.front().first < RB.front().first;
  });

  // Copy partners: a vreg prefers the register its COPY partner got, so the
  // copy can be removed.
  DenseMap<unsigned, SmallVector<Register, 2>> Partners;
  for (MachineBasicBlock &MBB : *CurMF)
    for (MachineInstr &MI : MBB) {
      if (!MI.isCopy())
        continue;
      Register D = MI.getOperand(0).getReg(), S = MI.getOperand(1).getReg();
      if (MI.getOperand(0).getSubReg() || MI.getOperand(1).getSubReg() ||
          !isVGPRVirtReg(D) || !isVGPRVirtReg(S))
        continue;
      Partners[D.virtRegIndex()].push_back(S);
      Partners[S.virtRegIndex()].push_back(D);
    }
  // Anti-hints, both ways: avoid the registers of the vregs this one should
  // not share a register with (VA_VDST hazards).
  DenseMap<unsigned, SmallVector<Register, 2>> Anti;
  for (Register R : Regs)
    for (Register A : MRI->getRegAllocationAntiHints(R))
      if (A.isVirtual()) {
        Anti[R.virtRegIndex()].push_back(A);
        Anti[A.virtRegIndex()].push_back(R);
      }

  DenseMap<unsigned, MCPhysReg> Chosen;
  DenseMap<unsigned, unsigned> WidthOf; // physreg -> dwords
  auto ColsOf = [&](MCPhysReg P, unsigned &First, unsigned &Count) {
    First = TRI->getHWRegIndex(P);
    auto [It, New] = WidthOf.try_emplace(P, 0);
    if (New)
      It->second =
          TRI->getRegSizeInBits(*TRI->getMinimalPhysRegClass(P)) / 32;
    Count = It->second;
  };
  auto IsFree = [&](MCPhysReg P, const RangeVec &RV) {
    unsigned First, Count;
    ColsOf(P, First, Count);
    if (First + Count > NumCols)
      return false;
    for (unsigned C = First; C < First + Count; ++C)
      for (auto [A, B] : RV)
        if (Busy[C].find_first_in(A, B) != -1)
          return false;
    return true;
  };
  auto Overlaps = [&](MCPhysReg P, MCPhysReg Q) {
    unsigned FP, CP, FQ, CQ;
    ColsOf(P, FP, CP);
    ColsOf(Q, FQ, CQ);
    return FP < FQ + CQ && FQ < FP + CP;
  };

  // Can vreg R take physreg P (in MSB group Group, or any if Group < 0)?
  auto Usable = [&](Register R, MCPhysReg P, int Group) {
    const TargetRegisterClass *RC = MRI->getRegClass(R);
    if (MRI->isReserved(P) || !RC->contains(P))
      return false;
    unsigned First, Count;
    ColsOf(P, First, Count);
    // Keep a tuple inside one MSB group.
    if ((First >> 8) != ((First + Count - 1) >> 8))
      return false;
    if (Group >= 0 && static_cast<int>(First >> 8) != Group)
      return false;
    for (Register A : Anti.lookup(R.virtRegIndex())) {
      auto It = Chosen.find(A.virtRegIndex());
      if (It != Chosen.end() && Overlaps(It->second, P))
        return false;
    }
    return IsFree(P, RangesOf[R.virtRegIndex()]);
  };
  // First fit, trying naturally aligned positions (start a multiple of the
  // width) first so narrow values do not fragment the slots wide tuples need.
  // A COPY partner's register comes first so the copy can be removed.
  auto FirstFit = [&](Register R, int Group) -> MCPhysReg {
    for (Register Q : Partners.lookup(R.virtRegIndex())) {
      auto It = Chosen.find(Q.virtRegIndex());
      if (It != Chosen.end() && Usable(R, It->second, Group))
        return It->second;
    }
    unsigned Width = std::max(1u, dwords(R));
    for (unsigned Pass = 0; Pass < 2; ++Pass)
      for (MCPhysReg P : *MRI->getRegClass(R)) {
        bool Aligned = TRI->getHWRegIndex(P) % Width == 0;
        if (Aligned == (Pass == 0) && Usable(R, P, Group))
          return P;
      }
    return 0;
  };
  auto Mark = [&](Register R, MCPhysReg P, bool Set) {
    unsigned First, Count;
    ColsOf(P, First, Count);
    for (unsigned C = First; C < First + Count; ++C)
      for (auto [A, B] : RangesOf[R.virtRegIndex()]) {
        if (Set)
          Busy[C].set(A, B);
        else
          Busy[C].reset(A, B);
      }
  };

  // First fit in order. A vreg that finds no register is moved to the front
  // and the assignment redone; if some still fail after a few rounds, nothing
  // is committed, since an unplanned vreg would make greedy evict planned ones
  // and could spill.
  unsigned InGroup = 0, OtherGroup = 0, Failed = 0, Skipped = 0, Rounds = 0;
  SmallVector<Register, 0> Placed;
  const SmallVector<BitVector, 0> InitialBusy = Busy;
  SmallVector<Register, 0> Work;
  for (Register R : Regs) {
    if (Assigned.count(R.virtRegIndex()))
      continue;
    if (MRI->getRegAllocationHint(R).first != 0) {
      ++Skipped; // Leave target-specific (sched pin, 16-bit pair) hints alone.
      continue;
    }
    Work.push_back(R);
  }
  for (;; ++Rounds) {
    InGroup = OtherGroup = Failed = 0;
    Placed.clear();
    Chosen.clear();
    Busy = InitialBusy;
    SmallVector<Register, 0> FailedRegs;
    for (Register R : Work) {
      auto PlanIt = Plan.find(R.virtRegIndex());
      int Want = PlanIt == Plan.end() ? -1 : static_cast<int>(PlanIt->second);
      MCPhysReg Pick = Want >= 0 ? FirstFit(R, Want) : 0;
      bool Fallback = false;
      if (!Pick) {
        Pick = FirstFit(R, -1);
        Fallback = Pick && Want >= 0;
      }
      if (!Pick) {
        ++Failed;
        FailedRegs.push_back(R);
        continue;
      }
      Mark(R, Pick, true);
      Chosen[R.virtRegIndex()] = Pick;
      Placed.push_back(R);
      if (Fallback)
        ++OtherGroup;
      else if (Want >= 0)
        ++InGroup;
    }
    if (FailedRegs.empty() || Rounds + 1 >= AssignRounds)
      break;
    SmallVector<Register, 0> Next(FailedRegs.begin(), FailedRegs.end());
    DenseSet<unsigned> IsFailed;
    for (Register R : FailedRegs)
      IsFailed.insert(R.virtRegIndex());
    for (Register R : Work)
      if (!IsFailed.count(R.virtRegIndex()))
        Next.push_back(R);
    Work = std::move(Next);
  }
  if (Failed) {
    LLVM_DEBUG(dbgs() << "  assign regs: " << Failed
                      << " vregs found no register after " << Rounds + 1
                      << " rounds; nothing committed\n");
    return 0;
  }

  // Refine on the switch model: move single vregs to a free register in the
  // MSB group that lowers the simulated s_set_vgpr_msb weight most.
  SwitchModel Model = buildSwitchModel();
  auto GroupOf = [&](int Ref) -> int {
    if (Ref < 0)
      return -Ref - 1;
    auto It = Chosen.find(static_cast<unsigned>(Ref));
    return It == Chosen.end() ? 0 : TRI->getHWRegIndex(It->second) >> 8;
  };
  uint64_t Before = Model.cost(GroupOf);
  // Search on the switch model with exact register feasibility: at every
  // level of the plan's clusters (coarse to fine), move whole clusters to free
  // registers in the group that lowers the objective, then anneal. Every state
  // is a conflict-free assignment, so the result is what greedy gets.
  SmallVector<int, 0> Grp(MRI->getNumVirtRegs(), -1);
  for (auto &[V, P] : Chosen)
    Grp[V] = TRI->getHWRegIndex(P) >> 8;
  // Move the vregs of C1 to group G1 and those of C2 (may be empty) to G2,
  // all or nothing.
  SmallVector<Register, 16> MoveRegs;
  SmallVector<int, 16> MoveTo;
  SmallVector<MCPhysReg, 16> MoveOld;
  auto MoveClusters = [&](ArrayRef<Register> C1, int G1, ArrayRef<Register> C2,
                          int G2) {
    MoveRegs.clear();
    MoveTo.clear();
    MoveOld.clear();
    for (Register R : C1) {
      MoveRegs.push_back(R);
      MoveTo.push_back(G1);
    }
    for (Register R : C2) {
      MoveRegs.push_back(R);
      MoveTo.push_back(G2);
    }
    for (Register R : MoveRegs) {
      MoveOld.push_back(Chosen[R.virtRegIndex()]);
      Mark(R, MoveOld.back(), false);
      Chosen.erase(R.virtRegIndex());
    }
    unsigned Done = 0;
    for (; Done < MoveRegs.size(); ++Done) {
      MCPhysReg P = FirstFit(MoveRegs[Done], MoveTo[Done]);
      if (!P)
        break;
      Mark(MoveRegs[Done], P, true);
      Chosen[MoveRegs[Done].virtRegIndex()] = P;
    }
    if (Done == MoveRegs.size()) {
      for (unsigned I = 0; I < MoveRegs.size(); ++I)
        Grp[MoveRegs[I].virtRegIndex()] = MoveTo[I];
      return true;
    }
    for (unsigned I = 0; I < Done; ++I) {
      Mark(MoveRegs[I], Chosen[MoveRegs[I].virtRegIndex()], false);
      Chosen.erase(MoveRegs[I].virtRegIndex());
    }
    for (unsigned I = 0; I < MoveRegs.size(); ++I) {
      Mark(MoveRegs[I], MoveOld[I], true);
      Chosen[MoveRegs[I].virtRegIndex()] = MoveOld[I];
    }
    return false;
  };
  auto MoveCluster = [&](ArrayRef<Register> C, int G) {
    return MoveClusters(C, G, {}, 0);
  };
  SmallVector<unsigned, 0> VList;
  auto Indices = [&](ArrayRef<Register> C) {
    VList.clear();
    for (Register R : C)
      VList.push_back(R.virtRegIndex());
    return ArrayRef<unsigned>(VList);
  };
  unsigned ClusterMoves = 0, Annealed = 0;
  for (int LI = PlanLevels.size() - 1; LI >= 0 && RegRefinePasses; --LI) {
    // Clusters of this level restricted to the placed vregs.
    SmallVector<SmallVector<Register, 4>, 0> L;
    for (const auto &C : PlanLevels[LI]) {
      SmallVector<Register, 4> In;
      for (Register R : C)
        if (Chosen.count(R.virtRegIndex()))
          In.push_back(R);
      if (!In.empty())
        L.push_back(std::move(In));
    }
    auto Uniform = [&](ArrayRef<Register> C) {
      int G0 = Grp[C.front().virtRegIndex()];
      return llvm::all_of(
          C, [&](Register R) { return Grp[R.virtRegIndex()] == G0; });
    };
    for (unsigned Pass = 0; Pass < RegRefinePasses; ++Pass) {
      unsigned Moved = 0;
      for (auto &C : L) {
        if (!Uniform(C))
          continue;
        int Cur = Grp[C.front().virtRegIndex()];
        SmallVector<std::pair<int64_t, int>, 4> Cands;
        for (int G = 0; G < static_cast<int>(NumMSBGroups); ++G) {
          if (G == Cur)
            continue;
          int64_t D = Model.setMoveDelta(Indices(C), G, Grp, SwitchScale);
          if (D < 0)
            Cands.emplace_back(D, G);
        }
        llvm::sort(Cands);
        for (auto [D, G] : Cands)
          if (MoveCluster(C, G)) {
            ++Moved;
            break;
          }
      }
      ClusterMoves += Moved;
      if (!Moved)
        break;
    }
    if (RegAnnealMoves && L.size() > 1) {
      uint64_t Rng = 0xD1B54A32D192ED03ull ^ (LI + 1);
      auto Next = [&]() {
        Rng ^= Rng << 13;
        Rng ^= Rng >> 7;
        Rng ^= Rng << 17;
        return Rng;
      };
      const uint64_t Iters = static_cast<uint64_t>(RegAnnealMoves) * L.size();
      const double T0 = AnnealTemp, T1 = 0.5;
      const double Cool = std::pow(T1 / T0, 1.0 / static_cast<double>(Iters));
      double T = T0;
      int64_t CurObj = 0, BestObj = 0;
      DenseMap<unsigned, MCPhysReg> Best = Chosen;
      for (uint64_t It = 0; It < Iters; ++It, T *= Cool) {
        auto &C = L[Next() % L.size()];
        if (!Uniform(C))
          continue;
        int Cur = Grp[C.front().virtRegIndex()];
        int G = static_cast<int>(Next() % (NumMSBGroups - 1));
        if (G >= Cur)
          ++G;
        // Every other move is a swap with a random cluster of group G, which
        // stays feasible when the groups are full.
        ArrayRef<Register> Other;
        if (RegAnnealSwap && (It & 1)) {
          auto &C2 = L[Next() % L.size()];
          if (!Uniform(C2) || Grp[C2.front().virtRegIndex()] != G)
            continue;
          Other = C2;
        }
        int64_t D = Model.setMoveDelta(Indices(C), G, Grp, SwitchScale);
        if (!Other.empty()) {
          // Evaluate the second half with C already in G.
          SmallVector<int, 8> SavedG;
          for (Register R : C) {
            SavedG.push_back(Grp[R.virtRegIndex()]);
            Grp[R.virtRegIndex()] = G;
          }
          D += Model.setMoveDelta(Indices(Other), Cur, Grp, SwitchScale);
          for (unsigned I = 0; I < C.size(); ++I)
            Grp[C[I].virtRegIndex()] = SavedG[I];
        }
        if (D > 0) {
          double U01 = static_cast<double>(Next() >> 11) * 0x1.0p-53;
          if (U01 >= std::exp(-static_cast<double>(D) / T))
            continue;
        }
        if (!MoveClusters(C, G, Other, Cur))
          continue;
        ++Annealed;
        CurObj += D;
        if (CurObj < BestObj) {
          BestObj = CurObj;
          Best = Chosen;
        }
      }
      // Restore the best assignment seen.
      for (Register R : Placed) {
        unsigned VI = R.virtRegIndex();
        if (Chosen[VI] != Best[VI])
          Mark(R, Chosen[VI], false);
      }
      for (Register R : Placed) {
        unsigned VI = R.virtRegIndex();
        if (Chosen[VI] != Best[VI]) {
          Chosen[VI] = Best[VI];
          Mark(R, Best[VI], true);
          Grp[VI] = TRI->getHWRegIndex(Best[VI]) >> 8;
        }
      }
    }
    LLVM_DEBUG(dbgs() << "  reg level " << LI << ": clusters=" << L.size()
                      << " model=" << Model.cost(GroupOf) << "\n");
  }
  unsigned Passes = 0, Moves = 0;
  if (RegRefinePasses) {
    SmallVector<Register, 0> Order(Placed.begin(), Placed.end());
    llvm::stable_sort(Order, [&](Register A, Register B) {
      return Model.weightOf(A.virtRegIndex()) >
             Model.weightOf(B.virtRegIndex());
    });
    for (; Passes < RegRefinePasses; ++Passes) {
      unsigned Moved = 0;
      for (Register R : Order) {
        unsigned VI = R.virtRegIndex();
        if (!Model.weightOf(VI))
          continue;
        MCPhysReg Cur = Chosen[VI];
        int CurGroup = TRI->getHWRegIndex(Cur) >> 8;
        // Delta of every candidate group.
        SmallVector<std::pair<int64_t, int>, 4> Cands;
        for (int G = 0; G < static_cast<int>(NumMSBGroups); ++G) {
          if (G == CurGroup)
            continue;
          int64_t D = Model.moveDelta(VI, G, GroupOf, SwitchScale);
          if (D < 0)
            Cands.emplace_back(D, G);
        }
        if (Cands.empty())
          continue;
        llvm::sort(Cands);
        Mark(R, Cur, false);
        Chosen.erase(VI);
        MCPhysReg Pick = 0;
        for (auto [D, G] : Cands)
          if ((Pick = FirstFit(R, G)))
            break;
        if (!Pick)
          Pick = Cur;
        else
          ++Moved;
        Mark(R, Pick, true);
        Chosen[VI] = Pick;
      }
      Moves += Moved;
      if (!Moved)
        break;
    }
  }
  uint64_t After = Model.cost(GroupOf);

  Cost = After;
  unsigned NumHinted = 0, CopyReuse = 0;
  for (Register R : Commit ? ArrayRef<Register>(Placed) : ArrayRef<Register>()) {
    MCPhysReg Pick = Chosen[R.virtRegIndex()];
    for (Register Q : Partners.lookup(R.virtRegIndex())) {
      auto It = Chosen.find(Q.virtRegIndex());
      if (It != Chosen.end() && It->second == Pick) {
        ++CopyReuse;
        break;
      }
    }
    MFI.setVGPRPlannedReg(R, Pick);
    MFI.setVGPRMSBAffinity(R, TRI->getHWRegIndex(Pick) >> 8);
    LLVM_DEBUG(dbgs() << "    pick " << printReg(R, TRI) << " -> "
                      << printReg(Pick, TRI) << " " << LIS->getInterval(R)
                      << "\n");
    Assigned.insert(R.virtRegIndex());
    ++NumHinted;
  }
  LLVM_DEBUG(dbgs() << "  assign regs: points=" << NumPoints << " hinted="
                    << NumHinted << " inPlannedGroup=" << InGroup
                    << " otherGroup=" << OtherGroup << " skipped=" << Skipped
                    << " rounds=" << Rounds + 1 << " copyReuse=" << CopyReuse << "\n  reg refine: passes="
                    << Passes << " moves=" << Moves << " model loop cost "
                    << Before << " -> " << After << " clusterMoves="
                    << ClusterMoves << " annealed=" << Annealed << "\n");
  return NumHinted;
}

void AMDGPUVGPRMSBAffinity::processRegion(
    ArrayRef<MachineBasicBlock *> Blocks, ArrayRef<Register> AllVGPRs,
    unsigned EffMSBGroups, unsigned VGPRBudget, PackMode Mode, GateScope Scope,
    DenseSet<unsigned> &Assigned, SIMachineFunctionInfo &MFI) {
  const unsigned N = MRI->getNumVirtRegs();

  // Cluster capacity: normally a full group (256). With balanced packing, when
  // the footprint leaves spare room across the groups, cap at
  // ceil(FP/EffGroups) so clusters spread and every used group keeps slack for
  // the soft hints.
  unsigned MergeCap = MSBGroupSize;
  if (Mode == PackMode::Balanced) {
    assert(EffMSBGroups && "packing needs at least one MSB group");
    unsigned FP = maxSimultaneousDwords(AllVGPRs);
    unsigned Balanced = (FP + EffMSBGroups - 1) / EffMSBGroups;
    MergeCap = std::min<unsigned>(MSBGroupSize, std::max(1u, Balanced));
  }

  LLVM_DEBUG({
    // Hub values: many in-loop uses.
    SmallVector<std::pair<unsigned, Register>, 0> Hubs;
    for (Register R : AllVGPRs) {
      unsigned InLoop = 0;
      for (MachineInstr &UseMI : MRI->use_nodbg_instructions(R))
        InLoop += MLI && MLI->getLoopDepth(UseMI.getParent()) > 0;
      if (InLoop >= 16)
        Hubs.emplace_back(InLoop, R);
    }
    llvm::sort(Hubs, std::greater<>());
    for (auto [N, R] : Hubs) {
      MachineInstr *Def = MRI->getUniqueVRegDef(R);
      dbgs() << "  hub " << printReg(R, TRI) << " "
             << TRI->getRegClassName(MRI->getRegClass(R)) << " loopUses=" << N
             << " defInLoop="
             << (Def && MLI && MLI->getLoopDepth(Def->getParent()) > 0)
             << " firstUse=";
      for (MachineInstr &UseMI : MRI->use_nodbg_instructions(R)) {
        dbgs() << TII->getName(UseMI.getOpcode());
        break;
      }
      dbgs() << "\n";
    }
  });
  LLVM_DEBUG({
    // Model cost of the sched.bank layout given in the input, if any.
    unsigned Banked = 0;
    SmallVector<int, 0> BankGrp(MRI->getNumVirtRegs(), 0);
    for (Register R : AllVGPRs) {
      auto H = MRI->getRegAllocationHint(R);
      if ((H.first == AMDGPURI::BankHint || H.first == AMDGPURI::StrictBankHint) &&
          H.second.id() < 4) {
        BankGrp[R.virtRegIndex()] = H.second.id();
        ++Banked;
      }
    }
    if (Banked) {
      SwitchModel M = buildSwitchModel();
      auto BankOf = [&](int Ref) { return Ref < 0 ? -Ref - 1 : BankGrp[Ref]; };
      dbgs() << "  sched.bank layout: banked=" << Banked << "/"
             << AllVGPRs.size() << " model=" << M.cost(BankOf) << "\n";
    }
  });
  PhaseClock Clock;
  AffinityGraph Graph = buildAffinityGraph(Blocks);
  LLVM_DEBUG(dbgs() << "  time graph " << Clock.lap() << "\n");
  if (Graph.empty())
    return;

  auto ComputeFootprintFn = [this](ArrayRef<Register> Regs) {
    return static_cast<int>(maxSimultaneousDwords(Regs));
  };
  ClusterForest Forest(N, ComputeFootprintFn);
  for (Register R : AllVGPRs)
    Forest.addNode(R.virtRegIndex(), R);
  Forest.clusterByWeight(Graph, MergeCap);
  LLVM_DEBUG(dbgs() << "  time cluster " << Clock.lap() << "\n");

  SmallVector<unsigned, 0> Roots = collectHotRoots(Forest, Graph);
  SmallVector<unsigned, 8> MSBLoad(EffMSBGroups, 0);
  // Plan: vreg index -> MSB group.
  DenseMap<unsigned, unsigned> Plan;
  unsigned NumClusters = Roots.size();
  bool Infeasible = false;
  if (ProfilePack) {
    // Every group stays under its cap by construction.
    Plan = planByProfile(Forest, Roots, Graph, AllVGPRs, EffMSBGroups,
                         VGPRBudget, MSBLoad);
  } else {
    DenseMap<unsigned, unsigned> ClusterMSB;
    packClusters(Forest, Roots, EffMSBGroups, VGPRBudget, Mode, MSBLoad,
                 ClusterMSB);
    for (unsigned Root : Roots)
      for (Register R : Forest.nodes(Root))
        Plan[R.virtRegIndex()] = ClusterMSB[Root];
    // Skip a *severely* over-subscribed plan. A group a little over its cap
    // is still fine: greedy splits the live ranges that do not fit. Past
    // cap*OverflowPct/100 splitting no longer rescues it and the hints are
    // dropped. Per group so a fractional last group is not over-packed.
    Infeasible = llvm::any_of(llvm::seq(0u, EffMSBGroups), [&](unsigned G) {
      return MSBLoad[G] * 100 > groupCap(G, VGPRBudget) * OverflowPct;
    });
  }

  // Self-benefit gate: on an already MSB-coherent schedule our partition can
  // *raise* the switch count, so commit only if the plan's predicted switches
  // beat the natural no-hint layout on this same schedule. Both sims share the
  // naive groups for unhinted vregs, isolating the effect of our hints.
  bool LoopOnly = Scope == GateScope::LoopOnly;
  bool NoBenefit = false;
  uint64_t PlanSw = 0, BaseSw = 0;
  if (!Infeasible && BenefitPct) {
    DenseMap<unsigned, int> NaiveMSB = computeNaiveMSB(AllVGPRs, EffMSBGroups);
    auto NaiveOf = [&](Register R) {
      return NaiveMSB.lookup(R.virtRegIndex());
    };
    auto PlanOf = [&](Register R) {
      auto It = Plan.find(R.virtRegIndex());
      return It != Plan.end() ? static_cast<int>(It->second) : NaiveOf(R);
    };
    BaseSw = simSwitchWeight(Blocks, NaiveOf, LoopOnly);
    PlanSw = simSwitchWeight(Blocks, PlanOf, LoopOnly);
    LLVM_DEBUG(dbgs() << "  gate(" << (LoopOnly ? "loop-only" : "whole-fn")
                      << ") planSw=" << PlanSw << " baseSw=" << BaseSw << "\n");
    // Commit only if the plan predicts a large enough win over the naive layout
    // on this exact schedule. Compute the products in 128 bits so the
    // comparison can't overflow on a huge function where the freq-weighted sums
    // are large.
    APInt PlanScaled = APInt(128, PlanSw) * APInt(128, 100);
    APInt BaseScaled = APInt(128, BaseSw) * APInt(128, BenefitPct.getValue());
    NoBenefit = PlanScaled.uge(BaseScaled);
    // Require a minimum absolute baseline cost. A small baseline means the loop
    // is already near-coherent; the predictor over-estimates its few switches
    // and the plan's "win" does not survive real allocation, so committing
    // regresses (e.g. an already-coherent occ-1 GEMM loop). Leave those to the
    // allocator.
    if (MinBaseSwitch && BaseSw < MinBaseSwitch)
      NoBenefit = true;
  }

  unsigned NumAssigned = 0;
  if (!Infeasible && !NoBenefit && ProfilePack && AssignRegs) {
    LLVM_DEBUG(dbgs() << "  time plan " << Clock.lap() << "\n");
    // Multi-start: plan with several annealing seeds, keep the one whose
    // conflict-free assignment the model scores lowest.
    uint64_t Cost = 0;
    if (PlanStarts > 1) {
      uint64_t BestCost = std::numeric_limits<uint64_t>::max(), BestSeed = 0;
      for (uint64_t Seed = 0; Seed < PlanStarts; ++Seed) {
        PlanSeed = Seed;
        SmallVector<unsigned, 8> Load(EffMSBGroups, 0);
        DenseMap<unsigned, unsigned> P =
            planByProfile(Forest, Roots, Graph, AllVGPRs, EffMSBGroups,
                          VGPRBudget, Load);
        assignPhysRegs(AllVGPRs, P, Assigned, MFI, /*Commit=*/false, Cost);
        LLVM_DEBUG(dbgs() << "  start " << Seed << ": cost " << Cost << "\n");
        if (Cost < BestCost) {
          BestCost = Cost;
          BestSeed = Seed;
        }
      }
      PlanSeed = BestSeed;
      Plan = planByProfile(Forest, Roots, Graph, AllVGPRs, EffMSBGroups,
                           VGPRBudget, MSBLoad);
    }
    NumAssigned = assignPhysRegs(AllVGPRs, Plan, Assigned, MFI,
                                 /*Commit=*/true, Cost);
    LLVM_DEBUG(dbgs() << "  time assign " << Clock.lap() << "\n");
  } else if (!Infeasible && !NoBenefit) {
    // Commit in vreg order so the physreg hints are deterministic.
    for (Register R : AllVGPRs) {
      auto It = Plan.find(R.virtRegIndex());
      if (It == Plan.end())
        continue;
      // A hotter (deeper) region already fixed this vreg's MSB group; don't
      // re-hint it to a different MSB group.
      if (!Assigned.insert(R.virtRegIndex()).second)
        continue;
      recordMSB(MFI, R, It->second);
      ++NumAssigned;
    }
  }

  LLVM_DEBUG({
    SmallVector<int, 0> FPs;
    for (unsigned Root : Roots)
      FPs.push_back(Forest.footprintOf(Root));
    llvm::sort(FPs, std::greater<int>());
    int Over = 0;
    for (int F : FPs)
      if (F > static_cast<int>(MSBGroupSize))
        ++Over;
    dbgs() << "  edges=" << Graph.size() << " clusters=" << NumClusters
           << " vregsAssigned=" << NumAssigned << " clustersOver256=" << Over
           << " planSw=" << PlanSw << " baseSw=" << BaseSw
           << (Infeasible ? " INFEASIBLE(skipped)"
                          : (NoBenefit ? " NO-BENEFIT(skipped)" : ""))
           << "\n  cluster FPs:";
    for (int F : FPs)
      dbgs() << ' ' << F;
    {
      DenseMap<unsigned, int> NaiveMSB =
          computeNaiveMSB(AllVGPRs, EffMSBGroups);
      auto NaiveOf = [&](Register R) {
        return NaiveMSB.lookup(R.virtRegIndex());
      };
      auto PlanOf = [&](Register R) {
        auto It = Plan.find(R.virtRegIndex());
        return It != Plan.end() ? static_cast<int>(It->second) : NaiveOf(R);
      };
      dbgs() << "\n  sim(loop-only) naive=" << simSwitchWeight(Blocks, NaiveOf, true)
             << " plan=" << simSwitchWeight(Blocks, PlanOf, true)
             << " planned vregs=" << Plan.size();
    }
    dbgs() << "\n  MSB group loads:";
    for (unsigned Group = 0; Group < EffMSBGroups; ++Group)
      dbgs() << " [" << Group << "]=" << MSBLoad[Group];
    dbgs() << "\n";
  });
}

namespace {
class AMDGPUVGPRMSBAffinityLegacy : public MachineFunctionPass {
public:
  static char ID;

  AMDGPUVGPRMSBAffinityLegacy() : MachineFunctionPass(ID) {}

  bool runOnMachineFunction(MachineFunction &MF) override {
    LiveIntervals &LIS = getAnalysis<LiveIntervalsWrapperPass>().getLIS();
    MachineLoopInfo &MLI = getAnalysis<MachineLoopInfoWrapperPass>().getLI();
    return AMDGPUVGPRMSBAffinity().run(MF, &LIS, &MLI);
  }

  StringRef getPassName() const override { return "AMDGPU VGPR MSB Affinity"; }

  void getAnalysisUsage(AnalysisUsage &AU) const override {
    AU.addRequired<LiveIntervalsWrapperPass>();
    AU.addRequired<MachineLoopInfoWrapperPass>();
    AU.setPreservesAll();
    MachineFunctionPass::getAnalysisUsage(AU);
  }
};
} // namespace

char AMDGPUVGPRMSBAffinityLegacy::ID = 0;

char &llvm::AMDGPUVGPRMSBAffinityLegacyID = AMDGPUVGPRMSBAffinityLegacy::ID;

INITIALIZE_PASS_BEGIN(AMDGPUVGPRMSBAffinityLegacy, DEBUG_TYPE,
                      "AMDGPU VGPR MSB Affinity", false, false)
INITIALIZE_PASS_DEPENDENCY(LiveIntervalsWrapperPass)
INITIALIZE_PASS_DEPENDENCY(MachineLoopInfoWrapperPass)
INITIALIZE_PASS_END(AMDGPUVGPRMSBAffinityLegacy, DEBUG_TYPE,
                    "AMDGPU VGPR MSB Affinity", false, false)

FunctionPass *llvm::createAMDGPUVGPRMSBAffinityLegacyPass() {
  return new AMDGPUVGPRMSBAffinityLegacy();
}

PreservedAnalyses
AMDGPUVGPRMSBAffinityPass::run(MachineFunction &MF,
                               MachineFunctionAnalysisManager &MFAM) {
  auto *LIS = &MFAM.getResult<LiveIntervalsAnalysis>(MF);
  auto *MLI = &MFAM.getResult<MachineLoopAnalysis>(MF);
  AMDGPUVGPRMSBAffinity().run(MF, LIS, MLI);
  // Only allocation hints are recorded; no IR change.
  return PreservedAnalyses::all();
}
