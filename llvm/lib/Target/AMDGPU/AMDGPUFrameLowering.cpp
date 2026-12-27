//===----------------------- AMDGPUFrameLowering.cpp ----------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//==-----------------------------------------------------------------------===//
//
// Interface to describe a layout of a stack frame on a AMDGPU target machine.
//
//===----------------------------------------------------------------------===//

#include "AMDGPUFrameLowering.h"
#include "GCNSubtarget.h"
#include "llvm/CodeGen/MachineFunction.h"
#include "llvm/CodeGen/MachineModuleInfo.h"
#include "llvm/IR/DebugInfoMetadata.h"
#include "llvm/Target/TargetMachine.h"

using namespace llvm;
AMDGPUFrameLowering::AMDGPUFrameLowering(StackDirection D, Align StackAl,
                                         int LAO, Align TransAl)
    : TargetFrameLowering(D, StackAl, LAO, TransAl) {}

AMDGPUFrameLowering::~AMDGPUFrameLowering() = default;

DIExpression *AMDGPUFrameLowering::lowerFIArgToFPArg(const MachineFunction &MF,
                                                     const DIExpression *Expr,
                                                     uint64_t ArgIndex,
                                                     StackOffset Offset) const {
  const DataLayout &DL = MF.getDataLayout();
  LLVMContext &Context = MF.getFunction().getParent()->getContext();
  const auto &ST = MF.getSubtarget<GCNSubtarget>();
  DIExprBuilder Builder(*Expr);
  for (auto &&I = Builder.begin(); I != Builder.end(); ++I) {
    if (auto *Arg = std::get_if<DIOp::Arg>(&*I)) {
      if (Arg->getIndex() != ArgIndex)
        continue;

      Type *ResultType = Arg->getResultType();
      // Weird case: we expect a pointer but on optimized builds it may not be
      // the case.
      if (!ResultType->isPointerTy())
        return Expr->getPoisoned();

      // A frame index addresses an object in the stack address space, whatever
      // the type of the argument says. Build the address there and convert it
      // to the type of the argument, as the conversion keeps track of the
      // address space the object really lives in. The argument has a different
      // address space when the debug record describes a cast of an alloca.
      unsigned StackAddrSpace = DL.getAllocaAddrSpace();
      Type *StackType = ResultType->getPointerAddressSpace() == StackAddrSpace
                            ? ResultType
                            : PointerType::get(Context, StackAddrSpace);

      unsigned PointerSizeInBits = DL.getPointerSizeInBits(StackAddrSpace);
      auto *IntTy = IntegerType::get(Context, PointerSizeInBits);
      ConstantData *WavefrontSizeLog2 = static_cast<ConstantData *>(
          ConstantInt::get(IntTy, ST.getWavefrontSizeLog2(), false));
      ConstantData *C = ConstantInt::get(IntTy, Offset.getFixed(), true);
      SmallVector<DIOp::Variant> FL = {DIOp::Reinterpret(IntTy)};
      if (!ST.hasFlatScratchEnabled())
        FL.append({DIOp::Constant(WavefrontSizeLog2), DIOp::LShr()});
      FL.append({DIOp::Constant(C), DIOp::Add(), DIOp::Reinterpret(StackType)});
      if (StackType != ResultType)
        FL.append({DIOp::Convert(ResultType)});
      I = Builder.insert(++I, FL);
    }
  }
  return Builder.intoExpression();
}
