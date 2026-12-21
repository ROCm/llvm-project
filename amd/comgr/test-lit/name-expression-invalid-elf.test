// COM: An executable that is not a valid ELF file must make
// COM: amd_comgr_populate_name_expression_map fail and report the LLVM parse
// COM: error through the Comgr logger. Without a redirect the library must not
// COM: write to stderr.

// RUN: echo -n bad > %t.o
// RUN: env AMD_COMGR_REDIRECT_LOGS=stderr name-expression-map %t.o 2>&1 \
// RUN:   | %FileCheck --check-prefix=LOG %s
// LOG: comgr: amd_comgr_populate_name_expression_map: failed to parse ELF file: {{.+}}
// LOG: RESULT: ERROR

// RUN: name-expression-map %t.o 2>&1 \
// RUN:   | %FileCheck --check-prefix=QUIET --implicit-check-not=comgr: %s
// QUIET: RESULT: ERROR
