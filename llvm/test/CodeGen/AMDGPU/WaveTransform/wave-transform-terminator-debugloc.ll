; RUN: llc -O0 -mtriple=amdgpu9.0a-amd-amdhsa -amdgpu-enable-wave-transform=1 < %s | FileCheck %s

; The wave transform replaces the original branches with new terminators,
; which must keep the debug location of the original branch. The branches at
; the end of "then" and "else" are the only instructions of the closing braces
; on lines 4 and 6; without their location those lines are missing from the
; line table and a debugger cannot stop on them.

; The divergent branch in the entry block (2:3) is replaced by the set-exec
; sequence, whose branches keep its location.
; CHECK-LABEL: if_else:
; CHECK:       ; divergent control-flow edge
; CHECK-NEXT:  .loc 0 2 3
; CHECK-NEXT:  s_cbranch_execz
; CHECK-NEXT:  s_branch

; The uniform branches at the end of "then" and "else" are replaced by a plain
; s_branch.
; CHECK:       ; %then
; CHECK:       .loc 0 3 10
; CHECK:       global_store_dword v{{[0-9]+}}, v{{[0-9]+}}, s[{{[0-9]+:[0-9]+}}]{{$}}
; CHECK-NEXT:  .loc 0 4 3
; CHECK-NEXT:  s_branch
; CHECK:       ; %else
; CHECK:       .loc 0 5 10
; CHECK:       global_store_dword v{{[0-9]+}}, v{{[0-9]+}}, s[{{[0-9]+:[0-9]+}}] offset:4
; CHECK-NEXT:  .loc 0 6 3
; CHECK-NEXT:  s_branch
; CHECK:       ; %end

define amdgpu_kernel void @if_else(ptr addrspace(1) %p) !dbg !5 {
entry:
  %tid = call i32 @llvm.amdgcn.workitem.id.x(), !dbg !8
  %and = and i32 %tid, 1, !dbg !8
  %c = icmp ne i32 %and, 0, !dbg !8
  br i1 %c, label %then, label %else, !dbg !14

then:
  store i32 1, ptr addrspace(1) %p, align 4, !dbg !9
  br label %end, !dbg !10

else:
  %g = getelementptr i32, ptr addrspace(1) %p, i64 1
  store i32 2, ptr addrspace(1) %g, align 4, !dbg !11
  br label %end, !dbg !12

end:
  ret void, !dbg !13
}

declare i32 @llvm.amdgcn.workitem.id.x()

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!3, !4}

!0 = distinct !DICompileUnit(language: DW_LANG_C_plus_plus_14, file: !1, producer: "clang", isOptimized: false, runtimeVersion: 0, emissionKind: LineTablesOnly)
!1 = !DIFile(filename: "test.cpp", directory: "/")
!3 = !{i32 2, !"Debug Info Version", i32 3}
!4 = !{i32 7, !"Dwarf Version", i32 5}
!5 = distinct !DISubprogram(name: "if_else", scope: !1, file: !1, line: 1, type: !6, scopeLine: 1, spFlags: DISPFlagDefinition, unit: !0)
!6 = !DISubroutineType(types: !7)
!7 = !{}
!8 = !DILocation(line: 2, column: 7, scope: !5)
!9 = !DILocation(line: 3, column: 10, scope: !5)
!10 = !DILocation(line: 4, column: 3, scope: !5)
!11 = !DILocation(line: 5, column: 10, scope: !5)
!12 = !DILocation(line: 6, column: 3, scope: !5)
!13 = !DILocation(line: 7, column: 1, scope: !5)
!14 = !DILocation(line: 2, column: 3, scope: !5)
