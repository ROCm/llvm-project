; Verify that expanding a ConstantExpr LDS addrspacecast reused by multiple
; instructions keeps the DebugLoc of the first expansion, instead of
; overwriting it with a later user's location (which creates a premature
; is_stmt for the later line when the cast is lowered before earlier stores).
;
; RUN: opt -S -mtriple=amdgcn-amd-amdhsa -passes=amdgpu-lower-module-lds \
; RUN:   --amdgpu-lower-module-lds-strategy=module < %s | FileCheck %s

@lds = addrspace(3) global ptr poison, align 8

define amdgpu_kernel void @kernel(ptr %p, ptr %q, ptr %cap) !dbg !5 {
; CHECK-LABEL: define amdgpu_kernel void @kernel(
; The shared addrspacecast must carry the store's location (line 2), not the
; later load's (line 4), because it is placed before the store.
; CHECK: [[CAST:%.*]] = addrspacecast {{.*}} !dbg ![[STORE_LOC:[0-9]+]]
; CHECK-NEXT: store ptr %p, ptr [[CAST]], align 8, !dbg ![[STORE_LOC]]
; CHECK: store i32 1, ptr %cap, align 4, !dbg ![[CAP_LOC:[0-9]+]]
; CHECK: load ptr, ptr [[CAST]], align 8, !dbg ![[LOAD_LOC:[0-9]+]]
;
; CHECK-DAG: ![[STORE_LOC]] = !DILocation(line: 2,
; CHECK-DAG: ![[CAP_LOC]] = !DILocation(line: 3,
; CHECK-DAG: ![[LOAD_LOC]] = !DILocation(line: 4,
entry:
  store ptr %p, ptr addrspacecast (ptr addrspace(3) @lds to ptr), align 8, !dbg !9
  store i32 1, ptr %cap, align 4, !dbg !10
  %0 = load ptr, ptr addrspacecast (ptr addrspace(3) @lds to ptr), align 8, !dbg !11
  store ptr %q, ptr %0, align 8, !dbg !12
  ret void, !dbg !13
}

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!2, !3}

!0 = distinct !DICompileUnit(language: DW_LANG_C_plus_plus, file: !1, isOptimized: false, runtimeVersion: 0, emissionKind: FullDebug)
!1 = !DIFile(filename: "repro.hip", directory: "/")
!2 = !{i32 2, !"Debug Info Version", i32 3}
!3 = !{i32 1, !"wchar_size", i32 4}
!4 = !DISubroutineType(types: !{null})
!5 = distinct !DISubprogram(name: "kernel", scope: !1, file: !1, line: 1, type: !4, scopeLine: 1, spFlags: DISPFlagDefinition, unit: !0)
!9 = !DILocation(line: 2, column: 3, scope: !5)
!10 = !DILocation(line: 3, column: 3, scope: !5)
!11 = !DILocation(line: 4, column: 3, scope: !5)
!12 = !DILocation(line: 4, column: 10, scope: !5)
!13 = !DILocation(line: 5, column: 1, scope: !5)
