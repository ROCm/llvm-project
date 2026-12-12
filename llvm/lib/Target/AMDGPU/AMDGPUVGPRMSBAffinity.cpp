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
    "amdgpu-vgpr-msb-affinity-group-slack", cl::Hidden, cl::init(12),
    cl::desc("Registers per MSB group the profile plan leaves free for "
             "tuple alignment and allocation order"));

static cl::opt<unsigned> RefinePasses(
    "amdgpu-vgpr-msb-affinity-refine-passes", cl::Hidden, cl::init(8),
    cl::desc("Maximum local-move passes over the profile plan"));

static cl::list<unsigned> LevelCaps(
    "amdgpu-vgpr-msb-affinity-level-caps", cl::Hidden, cl::CommaSeparated,
    cl::desc("Footprint caps (ascending) of the cluster levels the profile "
             "plan searches over"),
    cl::list_init<unsigned>({8, 32, 96, 200}));


static cl::opt<unsigned> LongPct(
    "amdgpu-vgpr-msb-affinity-long-pct", cl::Hidden, cl::init(25),
    cl::desc("Register assignment places values live over more than this "
             "percent of the function first"));

static cl::opt<unsigned> RegRefinePasses(
    "amdgpu-vgpr-msb-affinity-reg-refine-passes", cl::Hidden, cl::init(8),
    cl::desc("Maximum passes moving single vregs between MSB groups on the "
             "switch model after register assignment"));

static cl::opt<unsigned> AnnealMoves(
    "amdgpu-vgpr-msb-affinity-anneal-moves", cl::Hidden, cl::init(100),
    cl::desc("Annealing moves per cluster at every level of the profile "
             "plan (0: no annealing)"));

static cl::opt<double> AnnealTemp(
    "amdgpu-vgpr-msb-affinity-anneal-temp", cl::Hidden, cl::init(200.0),
    cl::desc("Initial annealing temperature, in objective units"));

static cl::opt<unsigned> AssignRounds(
    "amdgpu-vgpr-msb-affinity-assign-rounds", cl::Hidden, cl::init(8),
    cl::desc("Register assignment rounds; each moves the vregs that found no "
             "register to the front"));

static cl::opt<unsigned> SwitchScale(
    "amdgpu-vgpr-msb-affinity-switch-scale", cl::Hidden, cl::init(4),
    cl::desc("Register refinement objective: weight of a switch relative to "
             "one mismatched operand slot"));

static cl::opt<bool> ExposedModel(
    "amdgpu-vgpr-msb-affinity-exposed-model", cl::Hidden, cl::init(true),
    cl::desc("Weight a planned mode change by whether it is exposed: after a "
             "DS instruction that the lowering cannot hoist it over, instead "
             "of after an instruction it issues with"));

static cl::opt<unsigned> ExposedWeight(
    "amdgpu-vgpr-msb-affinity-exposed-weight", cl::Hidden, cl::init(20),
    cl::desc("Model weight of an exposed mode change"));

static cl::opt<unsigned> FusedWeight(
    "amdgpu-vgpr-msb-affinity-fused-weight", cl::Hidden, cl::init(1),
    cl::desc("Model weight of a mode change that issues with the instruction "
             "before it"));

static cl::opt<bool> ReplicateDSAddr(
    "amdgpu-vgpr-msb-affinity-replicate-ds-addr", cl::Hidden, cl::init(true),
    cl::desc("Give each hot loop-invariant DS load address a copy in every "
             "MSB group, so each DS load can use the copy in the group of "
             "its neighbours (profile plan only)"));

static cl::opt<unsigned> ReplicateMinUses(
    "amdgpu-vgpr-msb-affinity-replicate-min-uses", cl::Hidden, cl::init(32),
    cl::desc("In-loop DS load uses an address needs to be replicated"));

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

// Range-add / range-max over program points (lazy segment tree): one MSB
// group's planned load.
class LoadProfile {
public:
  explicit LoadProfile(unsigned N) : N(N), Max(4 * N, 0), Add(4 * N, 0) {}

  // Add \p V to every point in [A, B).
  void add(unsigned A, unsigned B, int V) { add(1, 0, N, A, B, V); }
  // Maximum over [A, B).
  int max(unsigned A, unsigned B) const { return max(1, 0, N, A, B); }
  int max() const { return Max[1]; }

private:
  void add(unsigned Node, unsigned L, unsigned R, unsigned A, unsigned B,
           int V) {
    if (B <= L || R <= A)
      return;
    if (A <= L && R <= B) {
      Max[Node] += V;
      Add[Node] += V;
      return;
    }
    unsigned M = (L + R) / 2;
    add(2 * Node, L, M, A, B, V);
    add(2 * Node + 1, M, R, A, B, V);
    Max[Node] = std::max(Max[2 * Node], Max[2 * Node + 1]) + Add[Node];
  }
  int max(unsigned Node, unsigned L, unsigned R, unsigned A,
          unsigned B) const {
    if (B <= L || R <= A)
      return std::numeric_limits<int>::min();
    if (A <= L && R <= B)
      return Max[Node];
    unsigned M = (L + R) / 2;
    return std::max(max(2 * Node, L, M, A, B), max(2 * Node + 1, M, R, A, B)) +
           Add[Node];
  }

  unsigned N;
  SmallVector<int, 0> Max, Add;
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
  using SlotRef = std::pair<unsigned, int>; // (operand slot, occupant)

  // An instruction of the model: Slots holds the (current, previous)
  // occupants of the slots whose occupant changes here; Need every slot it
  // uses. A mode change in front of it is exposed (it cannot issue with the
  // instruction before it) if a DS instruction precedes it, unless the
  // lowering can hoist the change over that run of DS instructions (Chain,
  // their slots) to after an instruction it fuses with: only when every slot
  // both use agrees. Blocked: the run cannot be crossed at all.
  struct Insn {
    uint64_t Freq;
    SmallVector<std::pair<int, int>, 4> Slots;
    SmallVector<SlotRef, 4> Need;
    SmallVector<SlotRef, 4> Chain;
    bool HasChain = false;
    bool Blocked = false;
  };

  SwitchModel(unsigned ExposedW, unsigned FusedW)
      : ExposedW(ExposedW), FusedW(FusedW) {}

  void addInsn(Insn I) {
    unsigned Id = Insns.size();
    auto Note = [&](int Ref) {
      if (Ref < 0)
        return;
      SmallVector<unsigned, 4> &O = Occ[Ref];
      if (O.empty() || O.back() != Id) {
        O.push_back(Id);
        Weight[Ref] += I.Freq;
      }
    };
    for (auto [Cur, Prev] : I.Slots) {
      Note(Cur);
      Note(Prev);
    }
    // Need and Chain only matter for the exposure of a switch here.
    if (I.HasChain && !I.Blocked) {
      for (auto [S, Ref] : I.Need)
        Note(Ref);
      for (auto [S, Ref] : I.Chain)
        Note(Ref);
    }
    Insns.push_back(std::move(I));
  }

  uint64_t weightOf(unsigned V) const { return Weight.lookup(V); }

  // Weighted mode changes: ExposedW per exposed change, FusedW per one that
  // issues with the instruction before it.
  uint64_t cost(GroupFn GroupOf) const {
    uint64_t C = 0;
    for (const Insn &I : Insns)
      C += I.Freq * score(I, GroupOf, 0);
    return C;
  }

  // Change of the search objective if vreg V moved to group G: per
  // instruction with a mode change, its weight times SwitchScale plus one per
  // mismatched slot, so a move that fixes one of several mismatched slots
  // still counts as progress.
  int64_t moveDelta(unsigned V, int G, GroupFn GroupOf,
                    unsigned SwitchScale) const {
    int64_t D = 0;
    auto It = Occ.find(V);
    if (It == Occ.end())
      return 0;
    auto Over = [&](int Ref) {
      return Ref >= 0 && static_cast<unsigned>(Ref) == V ? G : GroupOf(Ref);
    };
    for (unsigned Id : It->second) {
      const Insn &I = Insns[Id];
      int64_t Old = score(I, GroupOf, SwitchScale);
      int64_t New = score(I, Over, SwitchScale);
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
    auto Lookup = [&](int Ref) { return Ref < 0 ? -Ref - 1 : Grp[Ref]; };
    auto Score = [&]() {
      int64_t Sum = 0;
      for (unsigned Id : Touched)
        Sum += score(Insns[Id], Lookup, SwitchScale) *
               static_cast<int64_t>(Insns[Id].Freq);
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
  SmallVector<uint64_t, 0> Mark;
  uint64_t Epoch = 0;
  SmallVector<unsigned, 0> Touched;
  SmallVector<int, 0> Saved;
  unsigned ExposedW, FusedW;

  // Groups come from G; a negative group is unknown and matches anything.
  template <typename GroupLookup>
  bool exposed(const Insn &I, GroupLookup G) const {
    if (!I.HasChain)
      return false;
    if (I.Blocked)
      return true;
    for (auto [SC, RC] : I.Chain)
      for (auto [SN, RN] : I.Need) {
        if (SC != SN)
          continue;
        int GC = G(RC), GN = G(RN);
        if (GC >= 0 && GN >= 0 && GC != GN)
          return true;
      }
    return false;
  }

  template <typename GroupLookup>
  int64_t score(const Insn &I, GroupLookup G, unsigned SwitchScale) const {
    int64_t Mismatch = 0;
    for (auto [Cur, Prev] : I.Slots) {
      int GC = G(Cur), GP = G(Prev);
      Mismatch += GC >= 0 && GP >= 0 && GC != GP;
    }
    if (!Mismatch)
      return 0;
    int64_t W = exposed(I, G) ? ExposedW : FusedW;
    return W * (SwitchScale ? SwitchScale + Mismatch : 1);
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
  planByProfile(const AffinityGraph &Graph, ArrayRef<Register> AllVGPRs,
                unsigned EffMSBGroups, unsigned VGPRBudget,
                MutableArrayRef<unsigned> MSBLoad);

  // Pick a physical register for every VGPR vreg by first fit over the exact
  // live ranges (in start order), inside the vreg's planned MSB group when it
  // has room and in any group otherwise; respects reserved registers, live
  // physical VGPRs, tuple alignment (via the class) and the VA_VDST anti-hints.
  // Records the chosen register as the allocation hint and its group as the
  // MSB affinity. Returns the number of vregs hinted.
  // The hints are recorded only if \p ShouldCommit accepts the final
  // assignment (given as vreg -> MSB group).
  unsigned assignPhysRegs(ArrayRef<Register> AllVGPRs,
                          const DenseMap<unsigned, unsigned> &Plan,
                          DenseSet<unsigned> &Assigned,
                          SIMachineFunctionInfo &MFI,
                          function_ref<bool(function_ref<int(Register)>)>
                              ShouldCommit);

  // processRegion for the profile plan: plan, assign registers, gate on the
  // simulated switches of the final assignment, commit.
  void processRegionProfile(ArrayRef<MachineBasicBlock *> Blocks,
                            ArrayRef<Register> AllVGPRs, unsigned EffMSBGroups,
                            unsigned VGPRBudget, DenseSet<unsigned> &Assigned,
                            SIMachineFunctionInfo &MFI);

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
  // Per-group copies of replicated DS load addresses: the address, and its
  // copy for each MSB group (the plan pins copy G to group G).
  SmallVector<std::pair<Register, SmallVector<Register, 4>>, 0> Replicas;
  // Copy vreg index -> pinned MSB group.
  DenseMap<unsigned, unsigned> PinnedGroup;

  // Create the address copies and spread the in-loop DS uses over them.
  void replicateDSAddresses(MachineFunction &MF);
  // Point each replicated DS use at the copy in the group the next user of
  // its operand slot needs; drop copies left without uses. GroupOf gives the
  // final MSB group of a vreg.
  void selectReplicas(function_ref<int(Register)> GroupOf);
  // Undo replicateDSAddresses (nothing was committed).
  void undoReplicas();
  void recomputeInterval(Register R) {
    LIS->removeInterval(R);
    LIS->createAndComputeVirtRegInterval(R);
  }

  // Registers per group the current profile plan leaves free.
  unsigned CurSlack = 0;
  // Set when the last assignPhysRegs found no register for some vreg.
  bool AssignFailed = false;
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


  // If the whole function fits one 256-VGPR group, no S_SET_VGPR_MSB is ever
  // needed and partitioning would only inflate the VGPR count.
  SmallVector<Register, 0> AllVGPRs;
  for (unsigned I = 0, E = MRI->getNumVirtRegs(); I != E; ++I) {
    Register R = Register::index2VirtReg(I);
    if (!MRI->reg_nodbg_empty(R) && isVGPRVirtReg(R))
      AllVGPRs.push_back(R);
  }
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

  if (ProfilePack) {
    Replicas.clear();
    PinnedGroup.clear();
    bool Changed = false;
    if (ReplicateDSAddr && EffMSBGroups == NumMSBGroups && MLI) {
      replicateDSAddresses(MF);
      if (!Replicas.empty()) {
        Changed = true;
        buildValueGroups(MF);
        AllVGPRs.clear();
        for (unsigned I = 0, E = MRI->getNumVirtRegs(); I != E; ++I) {
          Register R = Register::index2VirtReg(I);
          if (!MRI->reg_nodbg_empty(R) && isVGPRVirtReg(R))
            AllVGPRs.push_back(R);
        }
      }
    }
    processRegionProfile(Blocks, AllVGPRs, EffMSBGroups, VGPRBudget, Assigned,
                         *MFI);
    if (Changed && Assigned.empty()) {
      undoReplicas();
      Changed = false;
    }
    return Changed;
  }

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
        ItA->second == ItB->second ||
        PinnedGroup.count(AffinityGraph::lowEnd(Key)) ||
        PinnedGroup.count(AffinityGraph::highEnd(Key)))
      continue;
    Units[ItA->second].Adj.emplace_back(ItB->second, Weight);
    Units[ItB->second].Adj.emplace_back(ItA->second, Weight);
    Units[ItA->second].Heat += Weight;
    Units[ItB->second].Heat += Weight;
  }

  // Per-group, per-point load of the planned units.
  SmallVector<LoadProfile, 4> Load(EffMSBGroups, LoadProfile(NumPoints));
  SmallVector<unsigned, 4> Cap(EffMSBGroups);
  for (unsigned G = 0; G < EffMSBGroups; ++G) {
    unsigned C = groupCap(G, VGPRBudget);
    Cap[G] = C > CurSlack ? C - CurSlack : 1;
  }
  auto Fits = [&](const Unit &U, unsigned G) {
    for (auto [A, B] : U.Ranges)
      if (Load[G].max(A, B) + static_cast<int>(U.Width) >
          static_cast<int>(Cap[G]))
        return false;
    return true;
  };
  auto Place = [&](Unit &U, int G) {
    if (U.Group >= 0)
      for (auto [A, B] : U.Ranges)
        Load[U.Group].add(A, B, -static_cast<int>(U.Width));
    U.Group = G;
    if (G >= 0)
      for (auto [A, B] : U.Ranges)
        Load[G].add(A, B, U.Width);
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
  // Address copies are pinned to their groups and never moved.
  SmallVector<bool, 0> UnitPinned(Units.size(), false);
  for (unsigned UI = 0; UI < Units.size(); ++UI)
    for (Register R : Units[UI].Regs) {
      auto It = PinnedGroup.find(R.virtRegIndex());
      if (It != PinnedGroup.end() && It->second < EffMSBGroups) {
        SetGroup(UI, It->second);
        UnitPinned[UI] = true;
      }
    }

  using Cluster = SmallVector<unsigned, 4>; // unit ids
  SmallVector<SmallVector<Cluster, 0>, 4> Levels; // finest first
  {
    SmallVector<Cluster, 0> Singles;
    for (unsigned UI = 0; UI < Units.size(); ++UI)
      Singles.push_back({UI});
    Levels.push_back(std::move(Singles));
  }
  PhaseClock Clock;
  // Coarsen: merge units along the heaviest affinity edges, refusing a merge
  // whose peak footprint would exceed the level's cap. Each cluster keeps its
  // sorted load-change events, so a union's exact peak is one merge walk. The
  // caps grow from level to level on the same forest, so the levels nest.
  {
    using EventVec = SmallVector<std::pair<unsigned, int>, 0>;
    const unsigned NU = Units.size();
    SmallVector<unsigned, 0> CParent(NU);
    SmallVector<EventVec, 0> CEvents(NU);
    SmallVector<int, 0> CPeak(NU);
    SmallVector<uint64_t, 0> CEpoch(NU, 0);
    for (unsigned UI = 0; UI < NU; ++UI) {
      CParent[UI] = UI;
      int W = Units[UI].Width;
      for (auto [A, B] : Units[UI].Ranges) {
        CEvents[UI].emplace_back(A, W);
        CEvents[UI].emplace_back(B, -W);
      }
      llvm::sort(CEvents[UI]);
      CPeak[UI] = W;
    }
    auto CFind = [&](unsigned X) {
      while (CParent[X] != X)
        X = CParent[X] = CParent[CParent[X]];
      return X;
    };
    // Peak of the union of two event lists; Out (optional) receives the
    // merged list.
    auto UnionPeak = [](const EventVec &L, const EventVec &R, EventVec *Out) {
      int Cur = 0, Peak = 0;
      unsigned I = 0, J = 0;
      while (I < L.size() || J < R.size()) {
        const std::pair<unsigned, int> &E =
            J == R.size() || (I < L.size() && L[I] < R[J]) ? L[I++] : R[J++];
        Cur += E.second;
        Peak = std::max(Peak, Cur);
        if (Out)
          Out->push_back(E);
      }
      return Peak;
    };
    // Unit-level edges.
    DenseMap<uint64_t, uint64_t> UEdges;
    for (unsigned UI = 0; UI < NU; ++UI)
      for (auto [V, W] : Units[UI].Adj)
        if (UI < V)
          UEdges[AffinityGraph::makeKey(UI, V)] += W;
    struct Item {
      uint64_t Weight;
      int Delta;
      uint64_t Key;
      unsigned RootA, RootB;
      uint64_t EpochA, EpochB;
      bool operator<(const Item &O) const {
        if (Weight != O.Weight)
          return Weight < O.Weight; // heavier first
        if (Delta != O.Delta)
          return Delta > O.Delta; // smaller footprint growth first
        return Key > O.Key;       // determinism
      }
    };
    for (unsigned LevelCap : LevelCaps) {
      std::priority_queue<Item> Queue;
      auto Push = [&](uint64_t Key, uint64_t Weight) {
        unsigned RA = CFind(AffinityGraph::lowEnd(Key));
        unsigned RB = CFind(AffinityGraph::highEnd(Key));
        if (RA == RB)
          return;
        int Peak = UnionPeak(CEvents[RA], CEvents[RB], nullptr);
        if (Peak > static_cast<int>(LevelCap))
          return; // Clusters only grow, so this edge stays a cut.
        Queue.push({Weight, Peak - std::max(CPeak[RA], CPeak[RB]), Key, RA, RB,
                    CEpoch[RA], CEpoch[RB]});
      };
      for (auto &[Key, Weight] : UEdges)
        Push(Key, Weight);
      while (!Queue.empty()) {
        Item Top = Queue.top();
        Queue.pop();
        unsigned RA = CFind(AffinityGraph::lowEnd(Top.Key));
        unsigned RB = CFind(AffinityGraph::highEnd(Top.Key));
        if (RA == RB)
          continue;
        if (RA != Top.RootA || RB != Top.RootB || CEpoch[RA] != Top.EpochA ||
            CEpoch[RB] != Top.EpochB) {
          Push(Top.Key, Top.Weight);
          continue;
        }
        EventVec Merged;
        int Peak = UnionPeak(CEvents[RA], CEvents[RB], &Merged);
        if (Peak > static_cast<int>(LevelCap))
          continue;
        if (CEvents[RA].size() < CEvents[RB].size())
          std::swap(RA, RB);
        CParent[RB] = RA;
        CEvents[RA] = std::move(Merged);
        CEvents[RB].clear();
        CPeak[RA] = Peak;
        ++CEpoch[RA];
      }
      DenseMap<unsigned, unsigned> IdxOfRoot;
      SmallVector<Cluster, 0> L;
      for (unsigned UI = 0; UI < NU; ++UI) {
        auto [It, New] = IdxOfRoot.try_emplace(CFind(UI), L.size());
        if (New)
          L.emplace_back();
        L[It->second].push_back(UI);
      }
      Levels.push_back(std::move(L));
    }
  }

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
    if (llvm::any_of(C, [&](unsigned UI) { return UnitPinned[UI]; }))
      return false;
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
    int Peak = 0;
    for (unsigned UI : C)
      for (auto [A, B] : Units[UI].Ranges)
        Peak = std::max(Peak, Load[G].max(A, B));
    return Peak;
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
      Moves += Moved;
      if (!Moved)
        break;
    }
    // Annealing: random single-cluster moves, accepting a worse one with
    // probability exp(-delta / T) while T cools geometrically. A fixed seed
    // keeps the result deterministic. The best plan seen is restored.
    if (AnnealMoves && L.size() > 1) {
      uint64_t Rng = 0x9E3779B97F4A7C15ull ^ (LI + 1);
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
    MSBLoad[G] = Load[G].max();
  LLVM_DEBUG(dbgs() << "  profile plan: points=" << NumPoints
                    << " units=" << Units.size() << " candidates="
                    << Order.size() << " unplaced=" << Unplaced
                    << " levels=" << Levels.size() << " refinePasses=" << Passes << " moves=" << Moves
                    << " keptW=" << Kept / 2 << " cutW=" << Cut << "\n");
  return Plan;
}

// Mirrors canFuseSetVGPRMSB in AMDGPULowerVGPREncoding (and canMSBSetFuse of
// the gfx1250 performance simulator, llvm/llvm-project#229922) for the
// instructions present before register allocation: whether an
// S_SET_VGPR_MSB right after \p MI issues together with it.
static bool canFuseSetVGPRMSB(const SIInstrInfo &TII, const MachineInstr &MI) {
  unsigned Opc = MI.getOpcode();
  if (Opc == AMDGPU::S_DELAY_ALU || Opc == AMDGPU::S_BARRIER ||
      TII.isBarrierStart(Opc) || Opc == AMDGPU::S_BARRIER_WAIT ||
      TII.isWaitcnt(Opc) || Opc == AMDGPU::S_WAITCNT_DEPCTR || MI.isBranch())
    return false;
  if (TII.isXDLWMMA(MI) || SIInstrInfo::usesTENSOR_CNT(MI))
    return true;
  if (SIInstrInfo::isDS(MI))
    return false;
  if (SIInstrInfo::isVMEM(MI))
    return MI.mayLoad() || MI.mayStore();
  return SIInstrInfo::isSMRD(MI) || SIInstrInfo::isSALU(MI) ||
         SIInstrInfo::isTRANS(MI) || SIInstrFlags::isVALU(MI);
}

SwitchModel AMDGPUVGPRMSBAffinity::buildSwitchModel() const {
  SwitchModel Model(ExposedWeight, ExposedModel ? FusedWeight : ExposedWeight);
  constexpr int Group0 = -1; // fixed group 0
  // The occupant of each slot MI uses; false if MI has no MSB fields.
  auto NeedOf = [&](const MachineInstr &MI,
                    SmallVectorImpl<SwitchModel::SlotRef> &Need) {
    auto Ops = AMDGPU::getVGPRLoweringOperandTables(MI.getDesc());
    if (!Ops.first)
      return false;
    for (unsigned S = 0; S < NumMSBSlots; ++S) {
      const MachineOperand *MO = TII->getNamedOperand(MI, Ops.first[S]);
      if ((!MO || !MO->isReg() || !MO->getReg()) && Ops.second)
        MO = TII->getNamedOperand(MI, Ops.second[S]);
      if (!MO || !MO->isReg() || !MO->getReg())
        continue;
      Register R = MO->getReg();
      if (isVGPRVirtReg(R))
      {
        // A replicated address matches whatever group its slot needs.
        if (PinnedGroup.count(R.virtRegIndex()))
          continue;
        Need.emplace_back(S, static_cast<int>(R.virtRegIndex()));
      }
      else if (R.isPhysical() && TRI->isVGPR(*MRI, R))
        Need.emplace_back(S, -static_cast<int>(TRI->getHWRegIndex(R) >> 8) - 1);
    }
    return true;
  };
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
      SwitchModel::Insn I;
      I.Freq = Freq;
      if (!NeedOf(MI, I.Need))
        continue;
      for (auto [S, Cur] : I.Need) {
        if (Cur != Prev[S] && (Cur >= 0 || Prev[S] >= 0))
          I.Slots.emplace_back(Cur, Prev[S]);
        Prev[S] = Cur;
      }
      if (I.Slots.empty())
        continue;
      // The run of non-fusable instructions in front of MI, as
      // AMDGPULowerVGPREncoding's placeAfterFusable walks it.
      if (ExposedModel) {
        bool ReachedFusable = false;
        for (auto It = MI.getIterator(); It != MBB.begin();) {
          --It;
          const MachineInstr &P = *It;
          if (P.isMetaInstruction())
            continue;
          if (P.isInlineAsm() || P.isTerminator() || P.isCall()) {
            I.HasChain = I.Blocked = true;
            break;
          }
          if (canFuseSetVGPRMSB(*TII, P)) {
            ReachedFusable = true;
            break;
          }
          I.HasChain = true;
          if (SIInstrInfo::isVMEM(P) || SIInstrInfo::isSMRD(P)) {
            I.Blocked = true;
            break;
          }
          SmallVector<SwitchModel::SlotRef, 4> PNeed;
          if (NeedOf(P, PNeed))
            I.Chain.append(PNeed.begin(), PNeed.end());
          else if (TII->hasVGPRUses(P)) {
            I.Blocked = true;
            break;
          }
        }
        // At the block start nothing precedes the change to fuse with.
        if (!ReachedFusable)
          I.HasChain = I.Blocked = true;
      }
      Model.addInsn(std::move(I));
    }
  }
  return Model;
}

unsigned AMDGPUVGPRMSBAffinity::assignPhysRegs(
    ArrayRef<Register> AllVGPRs, const DenseMap<unsigned, unsigned> &Plan,
    DenseSet<unsigned> &Assigned, SIMachineFunctionInfo &MFI,
    function_ref<bool(function_ref<int(Register)>)> ShouldCommit) {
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
    // the rest in start order (wider first on ties), the order in which first
    // fit packs intervals best.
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
    if (RA.front().first != RB.front().first)
      return RA.front().first < RB.front().first;
    return dwords(A) > dwords(B);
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
  AssignFailed = Failed;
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
  unsigned ClusterMoves = 0;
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

  bool Commit = ShouldCommit([&](Register R) {
    auto It = Chosen.find(R.virtRegIndex());
    return It == Chosen.end() ? 0
                              : static_cast<int>(TRI->getHWRegIndex(It->second) >>
                                                 8);
  });
  if (Commit && !Replicas.empty()) {
    selectReplicas([&](Register R) {
      auto It = Chosen.find(R.virtRegIndex());
      return It == Chosen.end()
                 ? -1
                 : static_cast<int>(TRI->getHWRegIndex(It->second) >> 8);
    });
    // A copy whose live range grew past what was planned keeps only its
    // group affinity; one without uses is gone.
    for (auto &[A, Copies] : Replicas)
      for (Register C : Copies) {
        auto It = Chosen.find(C.virtRegIndex());
        if (It == Chosen.end())
          continue;
        if (!LIS->hasInterval(C) || MRI->reg_nodbg_empty(C)) {
          Chosen.erase(It);
          continue;
        }
        const RangeVec &Old = RangesOf[C.virtRegIndex()];
        bool Covered = true;
        for (const LiveRange::Segment &Seg : LIS->getInterval(C)) {
          unsigned A0 = PointOf(Seg.start), B0 = PointOf(Seg.end);
          if (A0 >= NumPoints || Points[A0] != Seg.start ||
              B0 >= NumPoints || Points[B0] != Seg.end) {
            Covered = false;
            break;
          }
          Covered &= llvm::any_of(Old, [&](std::pair<unsigned, unsigned> R) {
            return R.first <= A0 && B0 <= R.second;
          });
        }
        if (!Covered) {
          MFI.setVGPRMSBAffinity(C, TRI->getHWRegIndex(It->second) >> 8);
          Assigned.insert(C.virtRegIndex());
          Chosen.erase(It);
        }
      }
  }
  unsigned NumHinted = 0, CopyReuse = 0;
  for (Register R : Commit ? ArrayRef<Register>(Placed) : ArrayRef<Register>()) {
    if (!Chosen.count(R.virtRegIndex()))
      continue;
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
    Assigned.insert(R.virtRegIndex());
    ++NumHinted;
  }
  LLVM_DEBUG(dbgs() << "  assign regs: points=" << NumPoints << " hinted="
                    << NumHinted << " inPlannedGroup=" << InGroup
                    << " otherGroup=" << OtherGroup << " skipped=" << Skipped
                    << " rounds=" << Rounds + 1 << " copyReuse=" << CopyReuse << "\n  reg refine: passes="
                    << Passes << " moves=" << Moves << " model loop cost "
                    << Before << " -> " << After << " clusterMoves="
                    << ClusterMoves << "\n");
  return NumHinted;
}

void AMDGPUVGPRMSBAffinity::replicateDSAddresses(MachineFunction &MF) {
  const unsigned NumRegs = MRI->getNumVirtRegs();
  for (unsigned I = 0; I < NumRegs; ++I) {
    Register A = Register::index2VirtReg(I);
    if (MRI->reg_nodbg_empty(A) || !isVGPRVirtReg(A) || dwords(A) != 1 ||
        !LIS->hasInterval(A))
      continue;
    MachineInstr *Def = MRI->getUniqueVRegDef(A);
    if (!Def || MLI->getLoopFor(Def->getParent()))
      continue;
    SmallVector<MachineOperand *, 0> LoopUses;
    for (MachineOperand &MO : MRI->use_nodbg_operands(A)) {
      MachineInstr &UseMI = *MO.getParent();
      if (!SIInstrInfo::isDS(UseMI) || !UseMI.mayLoad() || UseMI.mayStore() ||
          !MLI->getLoopFor(UseMI.getParent()) || MO.getSubReg() ||
          TII->getNamedOperand(UseMI, AMDGPU::OpName::addr) != &MO)
        continue;
      LoopUses.push_back(&MO);
    }
    if (LoopUses.size() < ReplicateMinUses)
      continue;
    MachineBasicBlock &MBB = *Def->getParent();
    MachineBasicBlock::iterator InsertPt =
        Def->isPHI() ? MBB.getFirstNonPHI() : std::next(Def->getIterator());
    SmallVector<Register, 4> Copies;
    for (unsigned G = 0; G < NumMSBGroups; ++G) {
      Register C = MRI->createVirtualRegister(MRI->getRegClass(A));
      MachineInstr *CopyMI =
          BuildMI(MBB, InsertPt, Def->getDebugLoc(),
                  TII->get(TargetOpcode::COPY), C)
              .addReg(A);
      LIS->InsertMachineInstrInMaps(*CopyMI);
      Copies.push_back(C);
      PinnedGroup[C.virtRegIndex()] = G;
    }
    // Spread the uses so every copy is live where the address was.
    for (unsigned K = 0; K < LoopUses.size(); ++K) {
      LoopUses[K]->setReg(Copies[K % NumMSBGroups]);
      LoopUses[K]->setIsKill(false);
    }
    recomputeInterval(A);
    for (Register C : Copies)
      LIS->createAndComputeVirtRegInterval(C);
    LLVM_DEBUG(dbgs() << "  replicated DS address " << printReg(A, TRI)
                      << " (" << LoopUses.size() << " in-loop uses)\n");
    Replicas.emplace_back(A, std::move(Copies));
  }
}

void AMDGPUVGPRMSBAffinity::selectReplicas(
    function_ref<int(Register)> GroupOf) {
  DenseMap<unsigned, unsigned> ReplicaOf; // copy -> index in Replicas
  for (unsigned I = 0; I < Replicas.size(); ++I)
    for (Register C : Replicas[I].second)
      ReplicaOf[C.virtRegIndex()] = I;
  // The group the occupant of slot S of MI needs, or -1 if MI does not use
  // the slot or uses a replicated address in it.
  auto SlotGroup = [&](const MachineInstr &MI, unsigned S,
                       const MachineOperand **Out) -> int {
    *Out = nullptr;
    auto Ops = AMDGPU::getVGPRLoweringOperandTables(MI.getDesc());
    if (!Ops.first)
      return -1;
    const MachineOperand *MO = TII->getNamedOperand(MI, Ops.first[S]);
    if ((!MO || !MO->isReg() || !MO->getReg()) && Ops.second)
      MO = TII->getNamedOperand(MI, Ops.second[S]);
    if (!MO || !MO->isReg() || !MO->getReg())
      return -1;
    *Out = MO;
    Register R = MO->getReg();
    if (R.isVirtual() && ReplicaOf.count(R.virtRegIndex()))
      return -1;
    if (isVGPRVirtReg(R))
      return GroupOf(R);
    if (R.isPhysical() && TRI->isVGPR(*MRI, R))
      return TRI->getHWRegIndex(R) >> 8;
    return -1;
  };
  unsigned Rewritten = 0;
  for (MachineBasicBlock &MBB : *CurMF) {
    int State[NumMSBSlots] = {0, 0, 0, 0};
    for (auto It = MBB.begin(), E = MBB.end(); It != E; ++It) {
      MachineInstr &MI = *It;
      if (MI.isMetaInstruction())
        continue;
      if (MI.isTerminator() || MI.isCall() || MI.isInlineAsm()) {
        std::fill(std::begin(State), std::end(State), 0);
        continue;
      }
      for (unsigned S = 0; S < NumMSBSlots; ++S) {
        const MachineOperand *MO;
        int G = SlotGroup(MI, S, &MO);
        if (G >= 0) {
          State[S] = G;
          continue;
        }
        if (!MO || !MO->getReg().isVirtual())
          continue;
        auto RI = ReplicaOf.find(MO->getReg().virtRegIndex());
        if (RI == ReplicaOf.end())
          continue;
        // The group the next user of this slot needs, else the current one.
        int Want = State[S];
        for (auto N = std::next(It); N != E; ++N) {
          if (N->isMetaInstruction())
            continue;
          if (N->isTerminator() || N->isCall() || N->isInlineAsm())
            break;
          const MachineOperand *NMO;
          int NG = SlotGroup(*N, S, &NMO);
          if (NG >= 0) {
            Want = NG;
            break;
          }
        }
        Register Pick;
        for (Register C : Replicas[RI->second].second)
          if (GroupOf(C) == Want) {
            Pick = C;
            break;
          }
        if (!Pick)
          continue; // No copy landed in that group; keep the spread one.
        const_cast<MachineOperand *>(MO)->setReg(Pick);
        State[S] = Want;
        ++Rewritten;
      }
    }
  }
  // Recompute the copies' live ranges; delete the ones left without uses.
  for (auto &[A, Copies] : Replicas)
    for (Register C : Copies) {
      if (MRI->use_nodbg_empty(C)) {
        MachineInstr *CopyMI = MRI->getUniqueVRegDef(C);
        LIS->RemoveMachineInstrFromMaps(*CopyMI);
        CopyMI->eraseFromParent();
        LIS->removeInterval(C);
        continue;
      }
      recomputeInterval(C);
    }
  LLVM_DEBUG(dbgs() << "  replicas: rewrote " << Rewritten
                    << " DS address uses\n");
}

void AMDGPUVGPRMSBAffinity::undoReplicas() {
  for (auto &[A, Copies] : Replicas) {
    for (Register C : Copies) {
      for (MachineOperand &MO :
           llvm::make_early_inc_range(MRI->use_nodbg_operands(C)))
        MO.setReg(A);
      MachineInstr *CopyMI = MRI->getUniqueVRegDef(C);
      LIS->RemoveMachineInstrFromMaps(*CopyMI);
      CopyMI->eraseFromParent();
      LIS->removeInterval(C);
    }
    recomputeInterval(A);
  }
  Replicas.clear();
  PinnedGroup.clear();
}

void AMDGPUVGPRMSBAffinity::processRegionProfile(
    ArrayRef<MachineBasicBlock *> Blocks, ArrayRef<Register> AllVGPRs,
    unsigned EffMSBGroups, unsigned VGPRBudget, DenseSet<unsigned> &Assigned,
    SIMachineFunctionInfo &MFI) {
  PhaseClock Clock;
  AffinityGraph Graph = buildAffinityGraph(Blocks);
  if (Graph.empty())
    return;
  SmallVector<unsigned, 8> MSBLoad(EffMSBGroups, 0);
  CurSlack = GroupSlack;
  DenseMap<unsigned, unsigned> Plan =
      planByProfile(Graph, AllVGPRs, EffMSBGroups, VGPRBudget, MSBLoad);
  LLVM_DEBUG(dbgs() << "  time plan " << Clock.lap() << "\n");

  // Self-benefit gate on the weighted mode changes the final assignment
  // predicts (block-frequency weighted, so the loops dominate), against the
  // natural no-hint layout. The assignment is realized exactly,
  // so the prediction is tighter than for a group-only plan and the default
  // threshold is looser (90%) unless one is given.
  const unsigned Pct =
      BenefitPct.getNumOccurrences() ? BenefitPct.getValue() : 90;
  uint64_t BaseSw = 0, PlanSw = 0;
  bool Gated = Pct || MinBaseSwitch;
  // Scored with the plan's switch model (exposed mode changes weigh more).
  SwitchModel GateModel = buildSwitchModel();
  if (Gated) {
    DenseMap<unsigned, int> NaiveMSB = computeNaiveMSB(AllVGPRs, EffMSBGroups);
    BaseSw = GateModel.cost([&](int Ref) {
      return Ref < 0 ? -Ref - 1 : NaiveMSB.lookup(static_cast<unsigned>(Ref));
    });
  }
  bool Committed = false;
  auto ShouldCommit = [&](function_ref<int(Register)> MsbOf) {
    if (!Gated)
      return Committed = true;
    PlanSw = GateModel.cost([&](int Ref) {
      return Ref < 0 ? -Ref - 1 : MsbOf(Register::index2VirtReg(Ref));
    });
    if (MinBaseSwitch && BaseSw < MinBaseSwitch)
      return false;
    APInt PlanScaled = APInt(128, PlanSw) * APInt(128, 100);
    APInt BaseScaled = APInt(128, BaseSw) * APInt(128, Pct);
    if (Pct && PlanScaled.uge(BaseScaled))
      return false;
    return Committed = true;
  };
  unsigned NumAssigned =
      assignPhysRegs(AllVGPRs, Plan, Assigned, MFI, ShouldCommit);
  // A plan whose registers cannot all be assigned is too dense: plan again
  // with more room per group.
  for (unsigned Retry = 0; AssignFailed && Retry < 3; ++Retry) {
    CurSlack += 8;
    LLVM_DEBUG(dbgs() << "  replanning with group slack " << CurSlack
                      << "\n");
    Plan = planByProfile(Graph, AllVGPRs, EffMSBGroups, VGPRBudget, MSBLoad);
    NumAssigned = assignPhysRegs(AllVGPRs, Plan, Assigned, MFI, ShouldCommit);
  }
  LLVM_DEBUG({
    dbgs() << "  time assign " << Clock.lap() << "\n";
    dbgs() << "  profile: edges=" << Graph.size()
           << " vregsAssigned=" << NumAssigned << " planSw=" << PlanSw
           << " baseSw=" << BaseSw << (Committed ? "" : " NO-BENEFIT(skipped)")
           << "\n  planned MSB group peaks:";
    for (unsigned Group = 0; Group < EffMSBGroups; ++Group)
      dbgs() << " [" << Group << "]=" << MSBLoad[Group];
    dbgs() << "\n";
  });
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

  AffinityGraph Graph = buildAffinityGraph(Blocks);
  if (Graph.empty())
    return;

  auto ComputeFootprintFn = [this](ArrayRef<Register> Regs) {
    return static_cast<int>(maxSimultaneousDwords(Regs));
  };
  ClusterForest Forest(N, ComputeFootprintFn);
  for (Register R : AllVGPRs)
    Forest.addNode(R.virtRegIndex(), R);
  Forest.clusterByWeight(Graph, MergeCap);

  SmallVector<unsigned, 0> Roots = collectHotRoots(Forest, Graph);
  SmallVector<unsigned, 8> MSBLoad(EffMSBGroups, 0);
  // Plan: vreg index -> MSB group.
  DenseMap<unsigned, unsigned> Plan;
  unsigned NumClusters = Roots.size();
  bool Infeasible = false;
  {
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
  if (!Infeasible && !NoBenefit) {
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
