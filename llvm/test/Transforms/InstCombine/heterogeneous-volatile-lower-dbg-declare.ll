; RUN: opt -S -passes=instcombine %s | FileCheck %s

; LowerDbgDeclare looks through addrspacecasts for DIOp-based expressions when
; collecting uses. A volatile access alone does not keep the declare: if the
; address does not escape, the declare is still lowered to dbg.value (so the
; stack slot is not advertised before it has been initialized). Keeping the
; declare is reserved for the case where the address escapes and there is also
; a volatile access, because updates through the escaped pointer would not be
; reflected as dbg.values.

target datalayout = "A5"

; A direct volatile load (address does not escape) is lowered.
; CHECK-LABEL: define void @volatile_load(
; CHECK-NOT: #dbg_declare
; CHECK: #dbg_value(i32 %v, !{{[0-9]+}}, !DIExpression(DIOpArg(0, i32)),
; CHECK: store i32 %v, ptr %x.ascast
; CHECK: #dbg_value(i32 %l, !{{[0-9]+}}, !DIExpression(DIOpArg(0, i32)),
; CHECK-NOT: #dbg_declare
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
; CHECK-NOT: #dbg_declare
; CHECK: #dbg_value(i32 %v, !{{[0-9]+}}, !DIExpression(DIOpArg(0, i32)),
; CHECK-NOT: #dbg_declare
; CHECK: ret void
define void @volatile_store(i32 %v) !dbg !13 {
entry:
  %x = alloca i32, align 4, addrspace(5)
  %x.ascast = addrspacecast ptr addrspace(5) %x to ptr
    #dbg_declare(ptr addrspace(5) %x, !14, !DIExpression(DIOpArg(0, ptr addrspace(5)), DIOpDeref(i32)), !15)
  store volatile i32 %v, ptr %x.ascast, align 4, !dbg !15
  ret void, !dbg !15
}

; The access is found through a chain of casts, and still lowered when the
; address does not escape.
; CHECK-LABEL: define void @volatile_load_cast_chain(
; CHECK-NOT: #dbg_declare
; CHECK: #dbg_value(i32 %v, !{{[0-9]+}}, !DIExpression(DIOpArg(0, i32)),
; CHECK: #dbg_value(i32 %l, !{{[0-9]+}}, !DIExpression(DIOpArg(0, i32)),
; CHECK-NOT: #dbg_declare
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

; Escaped address + volatile access: keep the declare (updates through the
; escaped pointer are not visible as stores of the alloca).
; CHECK-LABEL: define void @volatile_escaped(
; CHECK-NOT: #dbg_value
; CHECK: #dbg_declare(ptr addrspace(5) %x, !{{[0-9]+}}, !DIExpression(DIOpArg(0, ptr addrspace(5)), DIOpDeref(i32)),
; CHECK-NOT: #dbg_value
; CHECK: ret void
define void @volatile_escaped(i32 %v, ptr %esc) !dbg !22 {
entry:
  %x = alloca i32, align 4, addrspace(5)
  %x.ascast = addrspacecast ptr addrspace(5) %x to ptr
    #dbg_declare(ptr addrspace(5) %x, !23, !DIExpression(DIOpArg(0, ptr addrspace(5)), DIOpDeref(i32)), !24)
  store ptr %x.ascast, ptr %esc, align 8, !dbg !24
  store i32 %v, ptr %x.ascast, align 4, !dbg !24
  %l = load volatile i32, ptr %x.ascast, align 4, !dbg !24
  ret void, !dbg !24
}

; Without volatile accesses the declare is still lowered (even if the address
; is passed to a call).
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
!22 = distinct !DISubprogram(name: "volatile_escaped", scope: !1, file: !1, line: 1, type: !5, unit: !0, spFlags: DISPFlagDefinition)
!23 = !DILocalVariable(name: "x", scope: !22, file: !1, line: 2, type: !4)
!24 = !DILocation(line: 2, scope: !22)
