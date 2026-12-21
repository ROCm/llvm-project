// RUN: rm -rf %t && mkdir -p %t/comgr %t/cl12 %t/cl20

// COM: Saving Comgr's own files should not split the compilation.
// RUN: env TMPDIR=%t/comgr TMP=%t/comgr AMD_COMGR_SAVE_TEMPS=1 \
// RUN:   AMD_COMGR_SAVE_LLVM_TEMPS=0 compile-opencl-minimal %s %t/plain.bin 1.2
// RUN: test -s %t/comgr/comgr-*/output/*.bc
// RUN: test ! -e %t/comgr/comgr-*/output/*.cli
// RUN: test ! -e %t/comgr/comgr-*/output/*.s

// COM: Check Clang's intermediates with and without the compilation cache.
// RUN: export AMD_COMGR_SAVE_LLVM_TEMPS=1
// RUN: env TMPDIR=%t/cl12 TMP=%t/cl12 compile-opencl-minimal %s %t/cl12.bin 1.2
// RUN: cat %t/cl12/comgr-*/output/*.cli | %FileCheck %s --check-prefix=PP
// RUN: cat %t/cl12/comgr-*/output/*.s | %FileCheck %s --check-prefix=ASM
// RUN: env TMPDIR=%t/cl20 TMP=%t/cl20 AMD_COMGR_CACHE=1 \
// RUN:   AMD_COMGR_CACHE_DIR=%t/cache compile-opencl-minimal %s %t/cl20.bin 2.0
// RUN: cat %t/cl20/comgr-*/output/*.cli | %FileCheck %s --check-prefix=PP
// RUN: cat %t/cl20/comgr-*/output/*.s | %FileCheck %s --check-prefix=ASM

// PP: kernel void increment(
// PP: i < 4
// ASM: increment:
// ASM: s_endpgm

// Clang expands the macro in the pragma when compiling the preprocessed file.
#define COUNT 4
kernel void increment(global int *p) {
#pragma unroll COUNT
  for (int i = 0; i < COUNT; ++i)
    ++p[i];
}
