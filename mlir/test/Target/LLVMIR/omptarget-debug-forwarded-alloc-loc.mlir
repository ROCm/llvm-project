// RUN: mlir-translate -mlir-to-llvmir %s | FileCheck %s

module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<"dlti.alloca_memory_space", 5 : ui32>>, llvm.target_triple = "amdgcn-amd-amdhsa", omp.is_gpu = true, omp.is_target_device = true} {
  llvm.func @_QQmain(%arg0: !llvm.ptr) {
    %0 = omp.map.info var_ptr(%arg0 : !llvm.ptr, i32) map_clauses(tofrom) capture(ByRef) name("") -> !llvm.ptr
    omp.target kernel_type(generic) map_entries(%0 -> %arg1 : !llvm.ptr) {
      %2 = llvm.load %arg1 : !llvm.ptr -> i32 loc(unknown)
      omp.parallel {
        %3 = llvm.add %2, %2 : i32 loc(#loc1)
        llvm.store %3, %arg1 : i32, !llvm.ptr loc(#loc1)
        omp.terminator
      } loc(#loc4)
      omp.terminator
    } loc(#loc3)
    llvm.return
  } loc(#loc2)
}
#file = #llvm.di_file<"target.f90" in "">
#cu = #llvm.di_compile_unit<id = distinct[0]<>,
 sourceLanguage = DW_LANG_Fortran95, file = #file, isOptimized = false,
 emissionKind = LineTablesOnly>
#sp_ty = #llvm.di_subroutine_type<callingConvention = DW_CC_normal>
#sp = #llvm.di_subprogram<id = distinct[1]<>, compileUnit = #cu, scope = #file,
 name = "_QQmain", file = #file, subprogramFlags = "Definition", type = #sp_ty>
#sp1 = #llvm.di_subprogram<id = distinct[2]<>, compileUnit = #cu, scope = #file,
 name = "__omp_offloading_target", file = #file, subprogramFlags = "Definition",
 type = #sp_ty>
#loc1 = loc("target.f90":12:5)
#loc2 = loc(fused<#sp>[#loc1])
#loc3 = loc(fused<#sp1>[#loc1])
#loc4 = loc("target.f90":14:7)

// The buffer that forwards a non-pointer value into the parallel region is
// allocated in device shared memory in the block before the region. That
// block can start with an instruction without a debug location, such as one
// that only the debug information uses, so the runtime calls take the
// location of the parallel construct.

// CHECK: define {{.*}}@__omp_offloading_{{.*}} !dbg ![[SP:[0-9]+]] {
// CHECK: call {{.*}}@__kmpc_alloc_shared(i64 4), !dbg ![[PAR:[0-9]+]]
// CHECK: call void @__kmpc_free_shared(ptr {{.*}}, i64 4), !dbg ![[PAR]]
// CHECK-DAG: ![[SP]] = distinct !DISubprogram(name: "__omp_offloading_target"
// CHECK-DAG: ![[PAR]] = !DILocation(line: 14, column: 7, scope: ![[SP]])
