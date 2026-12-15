; RUN: llc -mtriple=amdgpu9.50-amd-amdhsa -amdgpu-fetch-window-entry-pad-for-testing=1 -amdgpu-s-branch-bits=8 < %s | FileCheck --check-prefixes=ALL,BITS8 %s
; RUN: llc -enable-new-pm -mtriple=amdgpu9.50-amd-amdhsa -amdgpu-fetch-window-entry-pad-for-testing=1 -amdgpu-s-branch-bits=8 < %s | FileCheck --check-prefixes=ALL,BITS8 %s
; RUN: llc -mtriple=amdgpu9.50-amd-amdhsa -amdgpu-fetch-window-entry-pad-for-testing=1 < %s | FileCheck --check-prefixes=ALL,DEFAULT %s

; BranchRelaxation runs before the fetch window placement, so the s_nop padding
; the pass inserts in front of a loop must not push a branch that spans the loop
; out of its range. The branch range is shrunk to 8 bits (+-512 bytes) so that
; small kernels reach the limit. The entry pad adds one s_nop at the entry, which
; is not part of the loop's padding.
;
; The *_fit kernels are the largest ones for which the padding still fits, so the
; pass places the loop. The *_reject kernels have one more instruction inside the
; branch span, so any padding in front of the loop breaks the branch. The pass
; must keep the loop where it is. With the default branch range the same code
; has plenty of room and the pass pads the loop.

; Forward s_cbranch_scc1 over the loop, 2 s_nop fit exactly.
; ALL-LABEL: fwd_fit:
; ALL: s_cbranch_scc1
; ALL: s_nop 0
; ALL-NEXT: s_nop 0
; ALL-NEXT: .LBB{{[0-9]+_[0-9]+}}:
; ALL-NEXT: ; =>This Inner Loop Header

; Forward s_cbranch_scc1 over the loop, the padding no longer fits.
; ALL-LABEL: fwd_reject:
; ALL: s_cbranch_scc1
; BITS8-NOT: s_nop
; DEFAULT: s_nop 0
; DEFAULT-NEXT: s_nop 0
; DEFAULT-NEXT: .LBB{{[0-9]+_[0-9]+}}:
; ALL: ; =>This Inner Loop Header

; Backward s_branch over the loop, 7 s_nop fit exactly.
; ALL-LABEL: exit_fit:
; ALL: s_cbranch_execnz
; ALL-COUNT-7: s_nop 0
; ALL-NEXT: .LBB{{[0-9]+_[0-9]+}}:
; ALL-NEXT: ; =>This Inner Loop Header

; Backward s_branch over the loop, the padding no longer fits.
; ALL-LABEL: exit_reject:
; ALL: s_cbranch_execnz
; BITS8-NOT: s_nop
; DEFAULT-COUNT-7: s_nop 0
; DEFAULT-NEXT: .LBB{{[0-9]+_[0-9]+}}:
; ALL: ; =>This Inner Loop Header
target triple = "amdgcn-amd-amdhsa"

define amdgpu_kernel void @fwd_fit(ptr addrspace(1) %p, ptr addrspace(1) %out, i32 %n, i32 %m) #0 {
entry:
  %t = call i32 @llvm.amdgcn.workitem.id.x()
  %c = icmp slt i32 %n, %m
  br i1 %c, label %then, label %merge, !prof !4
then:
  %b = zext i32 %t to i64
  %pp = getelementptr <4 x i32>, ptr addrspace(1) %p, i64 %b
  br label %la
la:
  %i_la = phi i32 [0, %then], [%i1_la, %la]
  %acc_la = phi <4 x i32> [zeroinitializer, %then], [%acc2_la, %la]
  %base_la = getelementptr <4 x i32>, ptr addrspace(1) %pp, i32 %i_la
  %g0_la = getelementptr <4 x i32>, ptr addrspace(1) %base_la, i32 0
  %l0_la = load <4 x i32>, ptr addrspace(1) %g0_la, align 16
  %g1_la = getelementptr <4 x i32>, ptr addrspace(1) %base_la, i32 1
  %l1_la = load <4 x i32>, ptr addrspace(1) %g1_la, align 16
  %g2_la = getelementptr <4 x i32>, ptr addrspace(1) %base_la, i32 2
  %l2_la = load <4 x i32>, ptr addrspace(1) %g2_la, align 16
  %g3_la = getelementptr <4 x i32>, ptr addrspace(1) %base_la, i32 3
  %l3_la = load <4 x i32>, ptr addrspace(1) %g3_la, align 16
  %g4_la = getelementptr <4 x i32>, ptr addrspace(1) %base_la, i32 4
  %l4_la = load <4 x i32>, ptr addrspace(1) %g4_la, align 16
  %g5_la = getelementptr <4 x i32>, ptr addrspace(1) %base_la, i32 5
  %l5_la = load <4 x i32>, ptr addrspace(1) %g5_la, align 16
  %g6_la = getelementptr <4 x i32>, ptr addrspace(1) %base_la, i32 6
  %l6_la = load <4 x i32>, ptr addrspace(1) %g6_la, align 16
  %g7_la = getelementptr <4 x i32>, ptr addrspace(1) %base_la, i32 7
  %l7_la = load <4 x i32>, ptr addrspace(1) %g7_la, align 16
  %a0_la = add <4 x i32> %acc_la, %l0_la
  %a1_la = add <4 x i32> %a0_la, %l1_la
  %a2_la = add <4 x i32> %a1_la, %l2_la
  %a3_la = add <4 x i32> %a2_la, %l3_la
  %a4_la = add <4 x i32> %a3_la, %l4_la
  %a5_la = add <4 x i32> %a4_la, %l5_la
  %a6_la = add <4 x i32> %a5_la, %l6_la
  %a7_la = add <4 x i32> %a6_la, %l7_la
  %acc2_la = add <4 x i32> %a7_la, %acc_la
  %i1_la = add i32 %i_la, 1
  %ca = icmp ult i32 %i1_la, %n
  br i1 %ca, label %la, label %body, !prof !1
body:
  %e = extractelement <4 x i32> %acc2_la, i32 0
  store i32 %e, ptr addrspace(1) %out
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  br label %merge
merge:
  call void @llvm.amdgcn.s.barrier()
  ret void
}

define amdgpu_kernel void @fwd_reject(ptr addrspace(1) %p, ptr addrspace(1) %out, i32 %n, i32 %m) #0 {
entry:
  %t = call i32 @llvm.amdgcn.workitem.id.x()
  %c = icmp slt i32 %n, %m
  br i1 %c, label %then, label %merge, !prof !4
then:
  %b = zext i32 %t to i64
  %pp = getelementptr <4 x i32>, ptr addrspace(1) %p, i64 %b
  br label %la
la:
  %i_la = phi i32 [0, %then], [%i1_la, %la]
  %acc_la = phi <4 x i32> [zeroinitializer, %then], [%acc2_la, %la]
  %base_la = getelementptr <4 x i32>, ptr addrspace(1) %pp, i32 %i_la
  %g0_la = getelementptr <4 x i32>, ptr addrspace(1) %base_la, i32 0
  %l0_la = load <4 x i32>, ptr addrspace(1) %g0_la, align 16
  %g1_la = getelementptr <4 x i32>, ptr addrspace(1) %base_la, i32 1
  %l1_la = load <4 x i32>, ptr addrspace(1) %g1_la, align 16
  %g2_la = getelementptr <4 x i32>, ptr addrspace(1) %base_la, i32 2
  %l2_la = load <4 x i32>, ptr addrspace(1) %g2_la, align 16
  %g3_la = getelementptr <4 x i32>, ptr addrspace(1) %base_la, i32 3
  %l3_la = load <4 x i32>, ptr addrspace(1) %g3_la, align 16
  %g4_la = getelementptr <4 x i32>, ptr addrspace(1) %base_la, i32 4
  %l4_la = load <4 x i32>, ptr addrspace(1) %g4_la, align 16
  %g5_la = getelementptr <4 x i32>, ptr addrspace(1) %base_la, i32 5
  %l5_la = load <4 x i32>, ptr addrspace(1) %g5_la, align 16
  %g6_la = getelementptr <4 x i32>, ptr addrspace(1) %base_la, i32 6
  %l6_la = load <4 x i32>, ptr addrspace(1) %g6_la, align 16
  %g7_la = getelementptr <4 x i32>, ptr addrspace(1) %base_la, i32 7
  %l7_la = load <4 x i32>, ptr addrspace(1) %g7_la, align 16
  %a0_la = add <4 x i32> %acc_la, %l0_la
  %a1_la = add <4 x i32> %a0_la, %l1_la
  %a2_la = add <4 x i32> %a1_la, %l2_la
  %a3_la = add <4 x i32> %a2_la, %l3_la
  %a4_la = add <4 x i32> %a3_la, %l4_la
  %a5_la = add <4 x i32> %a4_la, %l5_la
  %a6_la = add <4 x i32> %a5_la, %l6_la
  %a7_la = add <4 x i32> %a6_la, %l7_la
  %acc2_la = add <4 x i32> %a7_la, %acc_la
  %i1_la = add i32 %i_la, 1
  %ca = icmp ult i32 %i1_la, %n
  br i1 %ca, label %la, label %body, !prof !1
body:
  %e = extractelement <4 x i32> %acc2_la, i32 0
  store i32 %e, ptr addrspace(1) %out
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  br label %merge
merge:
  call void @llvm.amdgcn.s.barrier()
  ret void
}

define amdgpu_kernel void @exit_fit(ptr addrspace(1) %p, ptr addrspace(1) %out, i32 %n, i32 %m) #0 {
entry:
  %t = call i32 @llvm.amdgcn.workitem.id.x()
  %c = icmp ult i32 %t, %m
  br i1 %c, label %pre, label %exit, !prof !3
pre:
  %b = zext i32 %t to i64
  %pp = getelementptr <4 x i32>, ptr addrspace(1) %p, i64 %b
  br label %la
la:
  %i_la = phi i32 [0, %pre], [%i1_la, %la]
  %acc_la = phi <4 x i32> [zeroinitializer, %pre], [%acc2_la, %la]
  %base_la = getelementptr <4 x i32>, ptr addrspace(1) %pp, i32 %i_la
  %g0_la = getelementptr <4 x i32>, ptr addrspace(1) %base_la, i32 0
  %l0_la = load <4 x i32>, ptr addrspace(1) %g0_la, align 16
  %g1_la = getelementptr <4 x i32>, ptr addrspace(1) %base_la, i32 1
  %l1_la = load <4 x i32>, ptr addrspace(1) %g1_la, align 16
  %g2_la = getelementptr <4 x i32>, ptr addrspace(1) %base_la, i32 2
  %l2_la = load <4 x i32>, ptr addrspace(1) %g2_la, align 16
  %g3_la = getelementptr <4 x i32>, ptr addrspace(1) %base_la, i32 3
  %l3_la = load <4 x i32>, ptr addrspace(1) %g3_la, align 16
  %g4_la = getelementptr <4 x i32>, ptr addrspace(1) %base_la, i32 4
  %l4_la = load <4 x i32>, ptr addrspace(1) %g4_la, align 16
  %g5_la = getelementptr <4 x i32>, ptr addrspace(1) %base_la, i32 5
  %l5_la = load <4 x i32>, ptr addrspace(1) %g5_la, align 16
  %g6_la = getelementptr <4 x i32>, ptr addrspace(1) %base_la, i32 6
  %l6_la = load <4 x i32>, ptr addrspace(1) %g6_la, align 16
  %g7_la = getelementptr <4 x i32>, ptr addrspace(1) %base_la, i32 7
  %l7_la = load <4 x i32>, ptr addrspace(1) %g7_la, align 16
  %a0_la = add <4 x i32> %acc_la, %l0_la
  %a1_la = add <4 x i32> %a0_la, %l1_la
  %a2_la = add <4 x i32> %a1_la, %l2_la
  %a3_la = add <4 x i32> %a2_la, %l3_la
  %a4_la = add <4 x i32> %a3_la, %l4_la
  %a5_la = add <4 x i32> %a4_la, %l5_la
  %a6_la = add <4 x i32> %a5_la, %l6_la
  %a7_la = add <4 x i32> %a6_la, %l7_la
  %acc2_la = add <4 x i32> %a7_la, %acc_la
  %i1_la = add i32 %i_la, 1
  %ca = icmp ult i32 %i1_la, %n
  br i1 %ca, label %la, label %body, !prof !1
body:
  %e = extractelement <4 x i32> %acc2_la, i32 0
  store i32 %e, ptr addrspace(1) %out
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  br label %exit
exit:
  call void @llvm.amdgcn.s.barrier()
  ret void
}

define amdgpu_kernel void @exit_reject(ptr addrspace(1) %p, ptr addrspace(1) %out, i32 %n, i32 %m) #0 {
entry:
  %t = call i32 @llvm.amdgcn.workitem.id.x()
  %c = icmp ult i32 %t, %m
  br i1 %c, label %pre, label %exit, !prof !3
pre:
  %b = zext i32 %t to i64
  %pp = getelementptr <4 x i32>, ptr addrspace(1) %p, i64 %b
  br label %la
la:
  %i_la = phi i32 [0, %pre], [%i1_la, %la]
  %acc_la = phi <4 x i32> [zeroinitializer, %pre], [%acc2_la, %la]
  %base_la = getelementptr <4 x i32>, ptr addrspace(1) %pp, i32 %i_la
  %g0_la = getelementptr <4 x i32>, ptr addrspace(1) %base_la, i32 0
  %l0_la = load <4 x i32>, ptr addrspace(1) %g0_la, align 16
  %g1_la = getelementptr <4 x i32>, ptr addrspace(1) %base_la, i32 1
  %l1_la = load <4 x i32>, ptr addrspace(1) %g1_la, align 16
  %g2_la = getelementptr <4 x i32>, ptr addrspace(1) %base_la, i32 2
  %l2_la = load <4 x i32>, ptr addrspace(1) %g2_la, align 16
  %g3_la = getelementptr <4 x i32>, ptr addrspace(1) %base_la, i32 3
  %l3_la = load <4 x i32>, ptr addrspace(1) %g3_la, align 16
  %g4_la = getelementptr <4 x i32>, ptr addrspace(1) %base_la, i32 4
  %l4_la = load <4 x i32>, ptr addrspace(1) %g4_la, align 16
  %g5_la = getelementptr <4 x i32>, ptr addrspace(1) %base_la, i32 5
  %l5_la = load <4 x i32>, ptr addrspace(1) %g5_la, align 16
  %g6_la = getelementptr <4 x i32>, ptr addrspace(1) %base_la, i32 6
  %l6_la = load <4 x i32>, ptr addrspace(1) %g6_la, align 16
  %g7_la = getelementptr <4 x i32>, ptr addrspace(1) %base_la, i32 7
  %l7_la = load <4 x i32>, ptr addrspace(1) %g7_la, align 16
  %a0_la = add <4 x i32> %acc_la, %l0_la
  %a1_la = add <4 x i32> %a0_la, %l1_la
  %a2_la = add <4 x i32> %a1_la, %l2_la
  %a3_la = add <4 x i32> %a2_la, %l3_la
  %a4_la = add <4 x i32> %a3_la, %l4_la
  %a5_la = add <4 x i32> %a4_la, %l5_la
  %a6_la = add <4 x i32> %a5_la, %l6_la
  %a7_la = add <4 x i32> %a6_la, %l7_la
  %acc2_la = add <4 x i32> %a7_la, %acc_la
  %i1_la = add i32 %i_la, 1
  %ca = icmp ult i32 %i1_la, %n
  br i1 %ca, label %la, label %body, !prof !1
body:
  %e = extractelement <4 x i32> %acc2_la, i32 0
  store i32 %e, ptr addrspace(1) %out
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  br label %exit
exit:
  call void @llvm.amdgcn.s.barrier()
  ret void
}

declare i32 @llvm.amdgcn.workitem.id.x()
declare void @llvm.amdgcn.s.sleep(i32 immarg)
declare void @llvm.amdgcn.s.barrier()

attributes #0 = { "amdgpu-flat-work-group-size"="64,64" }

!1 = !{!"branch_weights", i32 1000, i32 1}
!3 = !{!"branch_weights", i32 1, i32 1000}
!4 = !{!"branch_weights", i32 1000, i32 1}
