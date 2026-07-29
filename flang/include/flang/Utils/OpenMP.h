//===-- include/flang/Utils/OpenMP.h ----------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef FORTRAN_UTILS_OPENMP_H_
#define FORTRAN_UTILS_OPENMP_H_

#include "mlir/Dialect/OpenMP/OpenMPDialect.h"
#include "mlir/IR/IRMapping.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLFunctionalExtras.h"

#include <vector>

namespace mlir {
class RewriterBase;
} // namespace mlir

namespace fir {
class FirOpBuilder;
class RecordType;
} // namespace fir

namespace Fortran::utils::openmp {
// TODO We can probably move the stuff inside `Support/OpenMP-utils.h/.cpp` here
// as well.

/// Create an `omp.map.info` op. See OpenMPOps.td for map operand semantics.
///
/// \param builder        - Operation builder.
/// \param loc            - Source location of the created op.
/// \param baseAddr       - Variable address. Box values are converted to their
/// data address with `fir.box_addr`.
/// \param varPtrPtr      - Optional address of the mapped pointer, used for
/// descriptor base-address maps.
/// \param name           - Name identifying the mapped object.
/// \param bounds         - Bounds selecting the mapped elements or section.
/// \param members        - Child map entries of a structured map.
/// \param membersIndex   - Placement indices of the child map entries.
/// \param mapType        - Map type and modifier flags.
/// \param mapCaptureType - Capture kind of the mapped variable.
/// \param retTy          - Result type. Replaced by the data address type when
/// \p baseAddr is a box value.
/// \param partialMap     - Whether the record is mapped only through selected
/// components rather than in its entirety.
/// \param mapperId       - Optional declare mapper symbol reference.
/// \param varPtrTy       - Pointer type used to derive the `var_ptr` type
/// attribute. Defaults to \p retTy after box conversion. Set this when an
/// opaque map result must retain the type of its FIR variable pointer.
mlir::omp::MapInfoOp createMapInfoOp(mlir::OpBuilder &builder,
    mlir::Location loc, mlir::Value baseAddr, mlir::Value varPtrPtr,
    llvm::StringRef name, llvm::ArrayRef<mlir::Value> bounds,
    llvm::ArrayRef<mlir::Value> members, mlir::ArrayAttr membersIndex,
    mlir::omp::ClauseMapFlags mapType,
    mlir::omp::VariableCaptureKind mapCaptureType, mlir::Type retTy,
    bool partialMap = false,
    mlir::FlatSymbolRefAttr mapperId = mlir::FlatSymbolRefAttr(),
    mlir::Type varPtrTy = mlir::Type());

/// For an mlir value that does not have storage, allocate temporary storage
/// (outside the target region), store the value in that storage, and map the
/// storage to the target region.
///
/// \param firOpBuilder - Operation builder.
/// \param targetOp     - Target op to which the temporary value is mapped.
/// \param val          - Temp value that should be mapped to the target region.
/// \param name         - A string used to identify the created `omp.map.info`
/// op.
///
/// \returns The loaded mapped value inside the target region.
mlir::Value mapTemporaryValue(fir::FirOpBuilder &firOpBuilder,
    mlir::omp::TargetOp targetOp, mlir::Value val,
    llvm::StringRef name = "tmp.map");

/// For values used inside a target region but defined outside, either clone
/// these value inside the target region or map them to the region. This
/// function first tries to clone values (if they are defined by
/// memory-effect-free ops, otherwise, the values are mapped.
///
/// \param firOpBuilder - Operation builder.
/// \param targetOp     - The target that needs to be extended by clones and/or
/// maps.
void cloneOrMapRegionOutsiders(
    fir::FirOpBuilder &firOpBuilder, mlir::omp::TargetOp targetOp);

using RecordMemberMapperMangler =
    std::function<void(std::string &mapperId, llvm::StringRef memberName)>;

/// Build the canonical symbol name for a derived type's default mapper from
/// the FIR record type. This matches the compiler-generated name shape used by
/// explicit default declare mapper lowering.
std::string getCanonicalDefaultDeclareMapperName(fir::RecordType recordType);

mlir::FlatSymbolRefAttr getOrGenImplicitDefaultDeclareMapper(
    fir::FirOpBuilder &firOpBuilder, mlir::Location loc,
    fir::RecordType recordType, llvm::StringRef mapperNameStr,
    RecordMemberMapperMangler mangler = {},
    bool emitAllocatableMemberMaps = true);

/// Shape information for a value live-in to a region that will be mapped to a
/// target device. Captured from the defining `hlfir.declare`/`fir.declare` (if
/// any) so that a matching declare can be regenerated inside the target region.
/// When the live-in is not a shaped declare (e.g. an array-section
/// `hlfir.designate` result), the extents can instead be recovered from the
/// value's FIR type by calling `materializeExtents`.
struct LiveInShapeInfo {
  // Note: We use `std::vector` (rather than `llvm::SmallVector` as usual) to
  // interface more easily `ShapeShiftOp::getOrigins()` which returns
  // `std::vector`.
  std::vector<mlir::Value> startIndices;
  std::vector<mlir::Value> extents;

  /// Read shape info from the live-in's defining `hlfir.declare`/`fir.declare`
  /// when it has an explicit `fir.shape`/`fir.shape_shift`. Side-effect free:
  /// if no such shape exists, `startIndices`/`extents` are left empty.
  explicit LiveInShapeInfo(mlir::Value liveIn);

  /// If the constructor found no explicit shape, recover the array extents from
  /// `liveIn`'s FIR type, emitting the ops needed to describe them via
  /// `builder` (descriptor reads for boxes, integer constants for static
  /// extents). No-op when extents are already populated or cannot be recovered
  /// (e.g. dynamic raw arrays).
  void materializeExtents(fir::FirOpBuilder &builder, mlir::Value liveIn);

  bool isShapedValue() const {
    return !extents.empty() || !startIndices.empty();
  }
  bool isShapeShiftedValue() const {
    return !startIndices.empty() && !extents.empty();
  }
  bool isShiftedValue() const {
    return !startIndices.empty() && extents.empty();
  }
};

using LiveInShapeInfoMap = llvm::DenseMap<mlir::Value, LiveInShapeInfo>;

/// Build an `omp.map.info` op that maps a value defined outside a target
/// region (a "live-in") into the region. Handles trivial scalars, character
/// types, arrays, and Fortran derived types (using an implicit declare
/// mapper for records with allocatable components).
mlir::omp::MapInfoOp genMapInfoOpForLiveIn(fir::FirOpBuilder &builder,
    mlir::Value liveIn, bool isReductionVar = false);

/// The two SSA handles a device-side declare exposes for a mapped live-in. For
/// an `hlfir.declare` these are its two distinct results (`originalBase` and
/// `base`); for a single-result declare such as `fir.declare` both fields alias
/// that one result, so callers can treat either uniformly.
struct LiveInDeclareResult {
  mlir::Value originalBase;
  mlir::Value base;
};

/// Factory that emits the device-side declare op for a mapped live-in inside
/// the target region. `genTargetOpFromLiveIns` rebuilds the live-in's `shape`
/// (with its extents/origins already mapped into the region) and hands it,
/// along with the region block argument (`liveInArg`) and the live-in's `name`,
/// to this callback -- which owns the choice of declare flavor. For example,
/// `DoConcurrentConversion` (before HLFIR-to-FIR) emits `hlfir.declare`, while
/// `LowerWorkdistribute` (after HLFIR-to-FIR) emits `fir.declare`; emitting
/// `hlfir.declare` that late would leave HLFIR ops that fail FIR-to-LLVM
/// legalization.
using LiveInDeclareBuilder = llvm::function_ref<LiveInDeclareResult(
    fir::FirOpBuilder &builder, mlir::Location loc, mlir::Value liveInArg,
    llvm::StringRef name, mlir::Value shape)>;

/// Create an `omp.target` op whose region maps the given `liveIns` (matched
/// 1:1 with `clauseOps.mapVars`) by emitting a device-side declare for each via
/// `declareBuilder`, populating `mapper` so users of the live-ins inside the
/// region see the device-side declares, and cloning/mapping any remaining
/// outsiders.
///
/// `loopNestClauseOps`'s loop bounds/steps are also remapped through `mapper`.
mlir::omp::TargetOp genTargetOpFromLiveIns(mlir::Location loc,
    mlir::RewriterBase &rewriter, mlir::IRMapping &mapper,
    llvm::ArrayRef<mlir::Value> liveIns,
    mlir::omp::TargetExtOperands &clauseOps,
    mlir::omp::LoopNestOperands &loopNestClauseOps,
    const LiveInShapeInfoMap &liveInShapeInfoMap,
    LiveInDeclareBuilder declareBuilder);

} // namespace Fortran::utils::openmp

#endif // FORTRAN_UTILS_OPENMP_H_
