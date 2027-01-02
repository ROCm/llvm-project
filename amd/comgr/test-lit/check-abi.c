// REQUIRES: system-linux, libabigail

// RUN: %clang -shared -fPIC -nostdlib -fuse-ld=lld -g %s -o %t.so
// RUN: cp %t.so %t.copy.so
// RUN: %python %S/../utils/check_abi.py %t.so %t.copy.so

// RUN: %clang -shared -fPIC -nostdlib -fuse-ld=lld -g -DARG=short %s -o %t.changed.so
// RUN: not %python %S/../utils/check_abi.py %t.so %t.changed.so | %FileCheck %s
// CHECK: amd_comgr_test

// RUN: %llvm-objcopy --strip-debug %t.so %t.stripped.so
// RUN: not %python %S/../utils/check_abi.py %t.so %t.stripped.so 2>&1 | \
// RUN:   %FileCheck %s --check-prefix=STRIPPED
// STRIPPED: lacks debug information for amd_comgr_test

#ifndef ARG
#define ARG int
#endif

extern int amd_comgr_test(ARG Value) { return Value; }
