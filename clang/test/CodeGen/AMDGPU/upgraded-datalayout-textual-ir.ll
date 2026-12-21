; REQUIRES: amdgpu-registered-target

; Textual IR produced by an older LLVM (for example, by Triton, which pins its
; own LLVM) carries a DataLayout that predates address spaces 10-15. The
; textual IR parser does not auto-upgrade the layout, so clang must upgrade it
; itself, like the bitcode reader does, instead of rejecting it as a mismatch.
; RUN: %clang_cc1 -triple amdgcn-amd-amdhsa -target-cpu gfx942 -x ir %s -emit-obj -o /dev/null
; RUN: %clang_cc1 -triple amdgcn-amd-amdhsa -target-cpu gfx942 -x ir %s -emit-llvm -o - | FileCheck %s

; CHECK: target datalayout = "{{.*}}-p15:32:32{{.*}}"

target datalayout = "e-p:64:64-p1:64:64-p2:32:32-p3:32:32-p4:64:64-p5:32:32-p6:32:32-p7:160:256:256:32-p8:128:128:128:48-p9:192:256:256:32-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-v2048:2048-n32:64-S32-A5-G1-ni:7:8:9"
target triple = "amdgcn-amd-amdhsa"

define amdgpu_kernel void @kern(ptr addrspace(1) %p) {
  store i32 0, ptr addrspace(1) %p
  ret void
}
