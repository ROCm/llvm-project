; TEMPORARY WORKAROUND test for -alias-scope-legacy-domains (LCOMPILER-2986):
; domains read from textual IR or bitcode that use the `i1 disjoint` operand
; are rewritten into the legacy encoding without it, so that the IR written by
; this compiler can still be read by LLVMs that predate disjoint domains (such
; as the one bundled with Triton 3.9.x). Legacy domains are left alone.

; RUN: opt -S < %s | FileCheck %s --check-prefixes=CHECK,LEGACY
; RUN: llvm-as < %s | llvm-dis | FileCheck %s --check-prefixes=CHECK,LEGACY
; RUN: opt -S -alias-scope-legacy-domains=false < %s | FileCheck %s --check-prefixes=CHECK,NEW

define void @test(ptr %p, ptr %q, ptr %r) {
; CHECK-LABEL: define void @test(
; CHECK: call void @llvm.experimental.noalias.scope.decl(metadata [[DISJOINT_SCOPES:![0-9]+]])
; CHECK: load i8, ptr %p, align 1, !alias.scope [[DISJOINT_SCOPES]]
; CHECK: store i8 %v, ptr %q, align 1, !alias.scope [[NONDISJOINT_SCOPES:![0-9]+]]
; CHECK: store i8 %v, ptr %r, align 1, !alias.scope [[LEGACY_SCOPES:![0-9]+]]
  call void @llvm.experimental.noalias.scope.decl(metadata !0)
  %v = load i8, ptr %p, !alias.scope !0
  store i8 %v, ptr %q, !alias.scope !3
  store i8 %v, ptr %r, !alias.scope !6
  ret void
}

declare void @llvm.experimental.noalias.scope.decl(metadata)

; CHECK-DAG: [[DISJOINT_SCOPES]] = !{[[DISJOINT_SCOPE:![0-9]+]]}
; CHECK-DAG: [[DISJOINT_SCOPE]] = distinct !{[[DISJOINT_SCOPE]], [[DISJOINT_DOMAIN:![0-9]+]], !"disjoint scope"}
; LEGACY-DAG: [[DISJOINT_DOMAIN]] = distinct !{[[DISJOINT_DOMAIN]], !"disjoint domain"}
; NEW-DAG: [[DISJOINT_DOMAIN]] = distinct !{[[DISJOINT_DOMAIN]], i1 true, !"disjoint domain"}
; CHECK-DAG: [[NONDISJOINT_SCOPES]] = !{[[NONDISJOINT_SCOPE:![0-9]+]]}
; CHECK-DAG: [[NONDISJOINT_SCOPE]] = distinct !{[[NONDISJOINT_SCOPE]], [[NONDISJOINT_DOMAIN:![0-9]+]]}
; LEGACY-DAG: [[NONDISJOINT_DOMAIN]] = distinct !{[[NONDISJOINT_DOMAIN]]}
; NEW-DAG: [[NONDISJOINT_DOMAIN]] = distinct !{[[NONDISJOINT_DOMAIN]], i1 false}
; CHECK-DAG: [[LEGACY_SCOPES]] = !{[[LEGACY_SCOPE:![0-9]+]]}
; CHECK-DAG: [[LEGACY_SCOPE]] = !{!"legacy scope", [[LEGACY_DOMAIN:![0-9]+]]}
; LEGACY-DAG: [[LEGACY_DOMAIN]] = !{!"legacy domain"}
; NEW-DAG: [[LEGACY_DOMAIN]] = !{!"legacy domain", i1 false}

!0 = !{!1}
!1 = distinct !{!1, !2, !"disjoint scope"}
!2 = distinct !{!2, i1 true, !"disjoint domain"}
!3 = !{!4}
!4 = distinct !{!4, !5}
!5 = distinct !{!5, i1 false}
!6 = !{!7}
!7 = !{!"legacy scope", !8}
!8 = !{!"legacy domain"}
