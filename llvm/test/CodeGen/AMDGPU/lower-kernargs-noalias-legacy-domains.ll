; TEMPORARY WORKAROUND test for -alias-scope-legacy-domains (LCOMPILER-2986):
; the kernel argument domain is created in the legacy encoding, which is not
; disjoint, so accesses in a scope must still get explicit !noalias for the
; other scopes. With disjoint domains these !noalias lists are omitted.

; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=amdgpu-lower-kernel-arguments -S < %s | FileCheck %s --check-prefixes=CHECK,LEGACY
; RUN: opt -mtriple=amdgcn-amd-amdhsa -passes=amdgpu-lower-kernel-arguments -alias-scope-legacy-domains=false -S < %s | FileCheck %s --check-prefixes=CHECK,NEW

define amdgpu_kernel void @k(ptr addrspace(1) noalias %a, ptr addrspace(1) noalias %b) {
; CHECK-LABEL: define amdgpu_kernel void @k(
; LEGACY: load float, ptr addrspace(1) %b.load, align 4, !alias.scope [[B:![0-9]+]], !noalias [[A:![0-9]+]]
; LEGACY: store float %v, ptr addrspace(1) %a.load, align 4, !alias.scope [[A]], !noalias [[B]]
; NEW: load float, ptr addrspace(1) %b.load, align 4, !alias.scope [[B:![0-9]+]]{{$}}
; NEW: store float %v, ptr addrspace(1) %a.load, align 4, !alias.scope [[A:![0-9]+]]{{$}}
  %v = load float, ptr addrspace(1) %b
  store float %v, ptr addrspace(1) %a
  ret void
}

; LEGACY: [[DOMAIN:![0-9]+]] = distinct !{[[DOMAIN]], !"k"}
; NEW: [[DOMAIN:![0-9]+]] = distinct !{[[DOMAIN]], i1 true, !"k"}
