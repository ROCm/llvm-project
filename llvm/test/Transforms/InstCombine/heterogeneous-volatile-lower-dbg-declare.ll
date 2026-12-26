; RUN: opt -S -passes=instcombine %s | FileCheck %s

; LowerDbgDeclare looks through addrspacecasts for DIOp-based expressions. Check
; that it also does so when looking for volatile accesses, which mean that the
; alloca can't be elided and so should keep describing the variable.

target datalayout = "A5"

; A volatile load through an addrspacecast keeps the declare.
; CHECK-LABEL: define void @volatile_load(
; CHECK-NOT: #dbg_value
; CHECK: #dbg_declare(ptr addrspace(5) %x, !{{[0-9]+}}, !DIExpression(DIOpArg(0, ptr addrspace(5)), DIOpDeref(i32)),
; CHECK-NOT: #dbg_value
; CHECK: ret void
define void @volatile_load(i32 %v) !dbg !10 {
entry:
  %x = alloca i32, align 4, addrspace(5)
  %x.ascast = addrspacecast ptr addrspace(5) %x to ptr
    #dbg_declare(ptr addrspace(5) %x, !11, !DIExpression(DIOpArg(0, ptr addrspace(5)), DIOpDeref(i32)), !12)
  store i32 %v, ptr %x.ascast, align 4, !dbg !12
  %l = load volatile i32, ptr %x.ascast, align 4, !dbg !12
  ret void, !dbg !12
}

; Likewise for a volatile store.
; CHECK-LABEL: define void @volatile_store(
; CHECK-NOT: #dbg_value
; CHECK: #dbg_declare(ptr addrspace(5) %x, !{{[0-9]+}}, !DIExpression(DIOpArg(0, ptr addrspace(5)), DIOpDeref(i32)),
; CHECK-NOT: #dbg_value
; CHECK: ret void
define void @volatile_store(i32 %v) !dbg !13 {
entry:
  %x = alloca i32, align 4, addrspace(5)
  %x.ascast = addrspacecast ptr addrspace(5) %x to ptr
    #dbg_declare(ptr addrspace(5) %x, !14, !DIExpression(DIOpArg(0, ptr addrspace(5)), DIOpDeref(i32)), !15)
  store volatile i32 %v, ptr %x.ascast, align 4, !dbg !15
  ret void, !dbg !15
}

; The access is found through a chain of casts.
; CHECK-LABEL: define void @volatile_load_cast_chain(
; CHECK-NOT: #dbg_value
; CHECK: #dbg_declare(ptr addrspace(5) %x, !{{[0-9]+}}, !DIExpression(DIOpArg(0, ptr addrspace(5)), DIOpDeref(i32)),
; CHECK-NOT: #dbg_value
; CHECK: ret void
define void @volatile_load_cast_chain(i32 %v) !dbg !16 {
entry:
  %x = alloca i32, align 4, addrspace(5)
  %x.ascast = addrspacecast ptr addrspace(5) %x to ptr
  %x.bc = bitcast ptr %x.ascast to ptr
  %x.back = addrspacecast ptr %x.bc to ptr addrspace(5)
    #dbg_declare(ptr addrspace(5) %x, !17, !DIExpression(DIOpArg(0, ptr addrspace(5)), DIOpDeref(i32)), !18)
  store i32 %v, ptr %x.ascast, align 4, !dbg !18
  %l = load volatile i32, ptr addrspace(5) %x.back, align 4, !dbg !18
  ret void, !dbg !18
}

; Without volatile accesses the declare is still lowered.
; CHECK-LABEL: define void @non_volatile(
; CHECK-NOT: #dbg_declare
; CHECK: #dbg_value(i32 %v, !{{[0-9]+}}, !DIExpression(DIOpArg(0, i32)),
; CHECK-NOT: #dbg_declare
; CHECK: ret void
define void @non_volatile(i32 %v) !dbg !19 {
entry:
  %x = alloca i32, align 4, addrspace(5)
  %x.ascast = addrspacecast ptr addrspace(5) %x to ptr
    #dbg_declare(ptr addrspace(5) %x, !20, !DIExpression(DIOpArg(0, ptr addrspace(5)), DIOpDeref(i32)), !21)
  store i32 %v, ptr %x.ascast, align 4, !dbg !21
  call void @use(ptr %x.ascast), !dbg !21
  ret void, !dbg !21
}

declare void @use(ptr)

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!2, !3}

!0 = distinct !DICompileUnit(language: DW_LANG_C_plus_plus_14, file: !1, emissionKind: FullDebug)
!1 = !DIFile(filename: "t.cpp", directory: "/")
!2 = !{i32 7, !"Dwarf Version", i32 5}
!3 = !{i32 2, !"Debug Info Version", i32 3}
!4 = !DIBasicType(name: "int", size: 32, encoding: DW_ATE_signed)
!5 = !DISubroutineType(types: !6)
!6 = !{null}
!10 = distinct !DISubprogram(name: "volatile_load", scope: !1, file: !1, line: 1, type: !5, unit: !0, spFlags: DISPFlagDefinition)
!11 = !DILocalVariable(name: "x", scope: !10, file: !1, line: 2, type: !4)
!12 = !DILocation(line: 2, scope: !10)
!13 = distinct !DISubprogram(name: "volatile_store", scope: !1, file: !1, line: 1, type: !5, unit: !0, spFlags: DISPFlagDefinition)
!14 = !DILocalVariable(name: "x", scope: !13, file: !1, line: 2, type: !4)
!15 = !DILocation(line: 2, scope: !13)
!16 = distinct !DISubprogram(name: "volatile_load_cast_chain", scope: !1, file: !1, line: 1, type: !5, unit: !0, spFlags: DISPFlagDefinition)
!17 = !DILocalVariable(name: "x", scope: !16, file: !1, line: 2, type: !4)
!18 = !DILocation(line: 2, scope: !16)
!19 = distinct !DISubprogram(name: "non_volatile", scope: !1, file: !1, line: 1, type: !5, unit: !0, spFlags: DISPFlagDefinition)
!20 = !DILocalVariable(name: "x", scope: !19, file: !1, line: 2, type: !4)
!21 = !DILocation(line: 2, scope: !19)
