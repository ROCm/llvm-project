// RUN: rm -fr %t.cache
//
// RUN: export AMD_COMGR_EMIT_VERBOSE_LOGS=1
// RUN: export AMD_COMGR_REDIRECT_LOGS=stdout
// RUN: export AMD_COMGR_CACHE_DIR=%t.cache
//
// COM: Check the default behavior of AMD_COMGR_CACHE
// RUN: env -u AMD_COMGR_CACHE compile-opencl-minimal \
// RUN:    %S/../compile-minimal.cl %t.bin 1.2 | %FileCheck --check-prefix=STORED %s
// RUN: %llvm-objdump -d %t.bin | %FileCheck %S/../compile-minimal.cl
// RUN: test -d %t.cache
//
// RUN: env -u AMD_COMGR_CACHE compile-opencl-minimal \
// RUN:    %S/../compile-minimal.cl %t.bin 1.2 | %FileCheck --check-prefix=FOUND %s
// RUN: %llvm-objdump -d %t.bin | %FileCheck %S/../compile-minimal.cl
//
// RUN: rm -fr %t.cache
//
// RUN: export AMD_COMGR_CACHE=0
// RUN: compile-opencl-minimal \
// RUN:    %S/../compile-minimal.cl %t.bin 1.2
// RUN: %llvm-objdump -d %t.bin | %FileCheck %S/../compile-minimal.cl
// RUN: test ! -d %t.cache
//
// RUN: export AMD_COMGR_CACHE=1
//
// COM: Run once and check that the cache directory exists and it has more than
// COM     1 element (one for the cache tag, one or more for the cached
// COM:    commands)
// RUN: compile-opencl-minimal \
// RUN:    %S/../compile-minimal.cl %t_a.bin 1.2 | %FileCheck --check-prefix=STORED %s
// RUN: %llvm-objdump -d %t_a.bin | %FileCheck %S/../compile-minimal.cl
//
// COM: One element for the tag, one for cli->bc, one for bc->obj another
// COM: for obj->exec. No elements for src->cli since this is not supported.
// RUN: ls -1 %t.cache | count 4
//
// RUN: compile-opencl-minimal \
// RUN:    %S/../compile-minimal.cl %t_b.bin 1.2 | %FileCheck --check-prefix=FOUND %s
// RUN: %llvm-objdump -d %t_b.bin | %FileCheck %S/../compile-minimal.cl
// RUN: ls -1 %t.cache | count 4
//

// COM: check that an entry is stored
// STORED: Comgr cache: stored entry

// COM: check that an entry is found
// FOUND: Comgr cache: found entry
