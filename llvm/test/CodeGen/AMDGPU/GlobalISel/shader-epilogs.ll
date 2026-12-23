; RUN: llc -amdgpu-enable-wave-transform=1 < %s -mtriple=amdgpu8.02 -show-mc-encoding -global-isel | FileCheck --check-prefix=GCN %s

; GCN-LABEL: vs_epilog
; GCN: s_endpgm

define amdgpu_vs void @vs_epilog() {
main_body:
  ret void
}
