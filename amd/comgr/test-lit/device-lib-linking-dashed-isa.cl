// COM: gfx1250-strict is the first concrete ISA whose name contains a '-'.
// RUN: source-to-bc-with-dev-libs %s --isa=amdgcn-amd-amdhsa--gfx1250-strict \
// RUN:   -o %t-dashed-isa.bc

// RUN: %llvm-dis %t-dashed-isa.bc -o - | %FileCheck %s --check-prefixes=CHECK,STRICT
// RUN: source-to-bc-with-dev-libs %s --isa=amdgcn-amd-amdhsa--gfx13-generic -o %t-generic.bc
// RUN: %llvm-dis %t-generic.bc -o - | %FileCheck %s --check-prefixes=CHECK,GENERIC

// CHECK: target triple = "{{.*}}-amd-amdhsa"
// STRICT: @__oclc_ISA_version = internal {{.*}}i32 12500
// GENERIC: @__oclc_ISA_version = internal {{.*}}i32 13100
// CHECK: define internal float @__ocml_powr_f32

extern const __constant int __oclc_ISA_version; // NOLINT(readability-identifier-naming)

void kernel dashed_isa(__global float *out, float x, float y) {
  out[0] = powr(x, y);
  out[1] = __oclc_ISA_version;
}
