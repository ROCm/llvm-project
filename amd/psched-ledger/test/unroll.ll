; Loop unroll override ("unroll"): rewrite !llvm.loop.unroll.* metadata before
; LoopFullUnrollPass without touching small loops or unmatched functions.

; RUN: %opt -load-pass-plugin=%psched-plugin -passes='default<O2>' -S %s -o - | %FileCheck %s --check-prefix=NONE
; RUN: env PSCHED_LEDGER=%S/Inputs/unroll.json %opt -load-pass-plugin=%psched-plugin -passes='default<O2>' -S %s -o - 2>/dev/null | %FileCheck %s --check-prefix=OVERRIDE
; RUN: env PSCHED_LEDGER=%S/Inputs/unroll.json PSCHED_VERBOSE=1 %opt -load-pass-plugin=%psched-plugin -passes='default<O2>' -S %s -o - 2>&1 >/dev/null | %FileCheck %s --check-prefix=MSG

; With no ledger, the pragma-full trip-32 loop is fully unrolled (no branch backedge).
; NONE-LABEL: @unroll_kernel(
; NONE-NOT: br i1

; With the override (count=4), the loop remains a 8-iteration loop (32 / 4) and
; the unmatched kernel is still fully unrolled.
; OVERRIDE-LABEL: @unroll_kernel(
; OVERRIDE: br i1
; OVERRIDE-LABEL: @other_kernel(
; OVERRIDE-NOT: br i1

; MSG: psched: unroll_kernel <- unroll loop (depth=1, trip=32, innermost=1): count=4

target triple = "amdgcn-amd-amdhsa"

define amdgpu_kernel void @unroll_kernel(ptr addrspace(1) %a, ptr addrspace(1) %out) {
entry:
  br label %loop

loop:
  %i = phi i32 [ 0, %entry ], [ %next, %loop ]
  %acc = phi float [ 0.0, %entry ], [ %sum, %loop ]
  %gep = getelementptr inbounds float, ptr addrspace(1) %a, i32 %i
  %v = load volatile float, ptr addrspace(1) %gep, align 4
  %sum = fadd float %acc, %v
  %next = add nuw nsw i32 %i, 1
  %cond = icmp eq i32 %next, 32
  br i1 %cond, label %exit, label %loop, !llvm.loop !0

exit:
  store float %sum, ptr addrspace(1) %out, align 4
  ret void
}

define amdgpu_kernel void @other_kernel(ptr addrspace(1) %a, ptr addrspace(1) %out) {
entry:
  br label %loop

loop:
  %i = phi i32 [ 0, %entry ], [ %next, %loop ]
  %acc = phi float [ 0.0, %entry ], [ %sum, %loop ]
  %gep = getelementptr inbounds float, ptr addrspace(1) %a, i32 %i
  %v = load volatile float, ptr addrspace(1) %gep, align 4
  %sum = fadd float %acc, %v
  %next = add nuw nsw i32 %i, 1
  %cond = icmp eq i32 %next, 32
  br i1 %cond, label %exit, label %loop, !llvm.loop !0

exit:
  store float %sum, ptr addrspace(1) %out, align 4
  ret void
}

!0 = distinct !{!0, !1}
!1 = !{!"llvm.loop.unroll.full"}
