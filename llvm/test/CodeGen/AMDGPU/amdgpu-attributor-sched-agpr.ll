; RUN: opt -S -mtriple=amdgpu9.50-amd-amdhsa -passes=amdgpu-attributor %s | FileCheck %s

; sched.agpr keeps its value in the AGPR file, so the attributor must not
; infer amdgpu-agpr-alloc=0 for a function that uses it.

declare <4 x float> @llvm.amdgcn.sched.agpr.v4f32(<4 x float>, i32 immarg, i32 immarg)
declare <2 x float> @llvm.amdgcn.sched.agpr.v2f32(<2 x float>, i32 immarg, i32 immarg)

; CHECK-LABEL: define amdgpu_kernel void @no_pin(
; CHECK-SAME: ) #[[NONE:[0-9]+]]
define amdgpu_kernel void @no_pin(ptr addrspace(1) %p, <4 x float> %v) {
  store <4 x float> %v, ptr addrspace(1) %p
  ret void
}

; An explicit register needs everything up to its end: a[8:11] -> 12.
; CHECK-LABEL: define amdgpu_kernel void @explicit_regnum(
; CHECK-SAME: ) #[[EXPLICIT:[0-9]+]]
define amdgpu_kernel void @explicit_regnum(ptr addrspace(1) %p, <4 x float> %v) {
  %r = call <4 x float> @llvm.amdgcn.sched.agpr.v4f32(<4 x float> %v, i32 8, i32 1)
  store <4 x float> %r, ptr addrspace(1) %p
  ret void
}

; regnum -1 names no register: count the width of the value.
; CHECK-LABEL: define amdgpu_kernel void @any_register(
; CHECK-SAME: ) #[[ANY:[0-9]+]]
define amdgpu_kernel void @any_register(ptr addrspace(1) %p, <4 x float> %v) {
  %r = call <4 x float> @llvm.amdgcn.sched.agpr.v4f32(<4 x float> %v, i32 -1, i32 1)
  store <4 x float> %r, ptr addrspace(1) %p
  ret void
}

; Every regnum -1 value may need registers of its own: 2 x 4 -> 8.
; CHECK-LABEL: define amdgpu_kernel void @any_register_twice(
; CHECK-SAME: ) #[[TWICE:[0-9]+]]
define amdgpu_kernel void @any_register_twice(ptr addrspace(1) %p, <4 x float> %v, <4 x float> %w) {
  %r = call <4 x float> @llvm.amdgcn.sched.agpr.v4f32(<4 x float> %v, i32 -1, i32 1)
  %s = call <4 x float> @llvm.amdgcn.sched.agpr.v4f32(<4 x float> %w, i32 -1, i32 1)
  %t = fadd <4 x float> %r, %s
  store <4 x float> %t, ptr addrspace(1) %p
  ret void
}

; A soft pin still constrains the value to the AGPR file: 2 registers.
; CHECK-LABEL: define amdgpu_kernel void @soft_pin(
; CHECK-SAME: ) #[[SOFT:[0-9]+]]
define amdgpu_kernel void @soft_pin(ptr addrspace(1) %p, <2 x float> %v) {
  %r = call <2 x float> @llvm.amdgcn.sched.agpr.v2f32(<2 x float> %v, i32 -1, i32 0)
  store <2 x float> %r, ptr addrspace(1) %p
  ret void
}

; CHECK-DAG: attributes #[[NONE]] = {{{.*}}"amdgpu-agpr-alloc"="0"
; CHECK-DAG: attributes #[[EXPLICIT]] = {{{.*}}"amdgpu-agpr-alloc"="12"
; CHECK-DAG: attributes #[[ANY]] = {{{.*}}"amdgpu-agpr-alloc"="4"
; CHECK-DAG: attributes #[[TWICE]] = {{{.*}}"amdgpu-agpr-alloc"="8"
; CHECK-DAG: attributes #[[SOFT]] = {{{.*}}"amdgpu-agpr-alloc"="2"
