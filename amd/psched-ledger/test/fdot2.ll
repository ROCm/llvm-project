; Choice "fdot2": replace exact pure inline-asm v_dot2_f32_f16 with @llvm.amdgcn.fdot2,
; leaving sites with extra clobbers, modifiers, or unmatched functions untouched.

; RUN: %opt -load-pass-plugin=%psched-plugin -passes='default<O0>' -S %s -o - | %FileCheck %s --check-prefix=NONE
; RUN: env PSCHED_LEDGER=%S/Inputs/fdot2.json %opt -load-pass-plugin=%psched-plugin -passes='default<O0>' -S %s -o - 2>/dev/null | %FileCheck %s --check-prefix=CHOOSE
; RUN: env PSCHED_LEDGER=%S/Inputs/fdot2.json PSCHED_VERBOSE=1 %opt -load-pass-plugin=%psched-plugin -passes='default<O0>' -S %s -o - 2>&1 >/dev/null | %FileCheck %s --check-prefix=MSG

; NONE-NOT: llvm.amdgcn.fdot2

; CHOOSE-LABEL: @dot2_kernel(
; CHOOSE: bitcast i32 %a to <2 x half>
; CHOOSE: bitcast i32 %b to <2 x half>
; CHOOSE: call float @llvm.amdgcn.fdot2(<2 x half> %{{.*}}, <2 x half> %{{.*}}, float %acc, i1 false)
; CHOOSE: call float asm sideeffect "v_dot2_f32_f16 $0, $1, $2, $0", "=v,v,v,0,~{memory}"
; CHOOSE: call float asm sideeffect "v_dot2_f32_f16 $0, $1, $2, $0 clamp", "=v,v,v,0"
; CHOOSE-LABEL: @other_kernel(
; CHOOSE: call float asm sideeffect "v_dot2_f32_f16 $0, $1, $2, $0", "=v,v,v,0"

; MSG: psched: dot2_kernel <- choose fdot2: 1 applied, 2 not provable (left unchanged)

target triple = "amdgcn-amd-amdhsa"

define amdgpu_kernel void @dot2_kernel(i32 %a, i32 %b, float %acc, ptr addrspace(1) %out) {
  %r1 = call float asm sideeffect "v_dot2_f32_f16 $0, $1, $2, $0", "=v,v,v,0"(i32 %a, i32 %b, float %acc)
  %r2 = call float asm sideeffect "v_dot2_f32_f16 $0, $1, $2, $0", "=v,v,v,0,~{memory}"(i32 %a, i32 %b, float %r1)
  %r3 = call float asm sideeffect "v_dot2_f32_f16 $0, $1, $2, $0 clamp", "=v,v,v,0"(i32 %a, i32 %b, float %r2)
  store float %r3, ptr addrspace(1) %out, align 4
  ret void
}

define amdgpu_kernel void @other_kernel(i32 %a, i32 %b, float %acc, ptr addrspace(1) %out) {
  %r1 = call float asm sideeffect "v_dot2_f32_f16 $0, $1, $2, $0", "=v,v,v,0"(i32 %a, i32 %b, float %acc)
  store float %r1, ptr addrspace(1) %out, align 4
  ret void
}
