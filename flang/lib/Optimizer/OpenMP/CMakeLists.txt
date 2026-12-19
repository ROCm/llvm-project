add_flang_library(FlangOpenMPTransforms
  AutomapToTargetData.cpp
  DoConcurrentConversion.cpp
  FlattenMultiDimensionalArrays.cpp
  GenericLoopConversion.cpp
  GlobalFiltering.cpp
  MapsForPrivatizedSymbols.cpp
  MapInfoFinalization.cpp
  LowerWorkdistribute.cpp
  LowerWorkshare.cpp
  LowerNontemporal.cpp
  SimdOnly.cpp
  UnimplementedDeviceCheck.cpp

  DEPENDS
  FlangOpenMPPassesIncGen

  LINK_LIBS
  FIRAnalysis
  FIRBuilder
  FIRCodeGenDialect
  FIRDialect
  FIRDialectSupport
  FIRSupport
  FortranSupport
  HLFIRDialect
  FortranUtils

  MLIR_LIBS
  MLIRAnalysisBase
  MLIRArithDialect
  MLIRControlFlowDialect
  MLIRFuncDialect
  MLIRMathTransforms
  MLIRLLVMDialect
  MLIROpenMPDialect
  MLIROpenMPTransforms
  MLIRIR
  MLIRPass
  MLIRTransformUtils
)

add_subdirectory(Support)
