; TEMPORARY WORKAROUND test for -alias-scope-legacy-domains (LCOMPILER-2986):
; the inliner creates its domain in the legacy encoding, which is not disjoint,
; so accesses in a scope must still get explicit !noalias for the other scopes.
; With disjoint domains these !noalias lists are implied and omitted.

; RUN: opt -passes=inline -S < %s | FileCheck %s --check-prefixes=CHECK,LEGACY
; RUN: opt -passes=inline -alias-scope-legacy-domains=false -S < %s | FileCheck %s --check-prefixes=CHECK,NEW

define internal void @callee(ptr noalias %a, ptr noalias %b) {
  %v = load float, ptr %b
  store float %v, ptr %a
  ret void
}

define void @caller(ptr %x, ptr %y) {
; CHECK-LABEL: define void @caller(
; LEGACY: load float, ptr %y, align 4, !alias.scope [[B:![0-9]+]], !noalias [[A:![0-9]+]]
; LEGACY: store float %v.i, ptr %x, align 4, !alias.scope [[A]], !noalias [[B]]
; NEW: load float, ptr %y, align 4, !alias.scope [[B:![0-9]+]]{{$}}
; NEW: store float %v.i, ptr %x, align 4, !alias.scope [[A:![0-9]+]]{{$}}
  call void @callee(ptr %x, ptr %y)
  ret void
}

; LEGACY: [[DOMAIN:![0-9]+]] = distinct !{[[DOMAIN]], !"callee"}
; NEW: [[DOMAIN:![0-9]+]] = distinct !{[[DOMAIN]], i1 true, !"callee"}
