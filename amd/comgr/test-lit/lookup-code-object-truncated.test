// COM: A truncated offload bundle must make amd_comgr_lookup_code_object
// COM: return an error and log why. LLVM aborts on an unconsumed stream error,
// COM: so a crash here means Comgr dropped an llvm::Error.

// COM: Too short to hold the bundle magic.
// RUN: echo -n bad > %t.short
// RUN: env AMD_COMGR_REDIRECT_LOGS=stderr not lookup-code-object %t.short 1 \
// RUN:   2>&1 | %FileCheck --check-prefix=MAGIC %s
// MAGIC: comgr: failed to read offload bundle magic: {{.*}}too short
// MAGIC: FAILED: lookup_code_object({{.*}}) failed: ERROR

// COM: Magic present, code object count missing.
// RUN: echo -n __CLANG_OFFLOAD_BUNDLE__ > %t.nocount
// RUN: env AMD_COMGR_REDIRECT_LOGS=stderr not lookup-code-object %t.nocount 1 \
// RUN:   2>&1 | %FileCheck --check-prefix=COUNT %s
// COUNT: comgr: failed to read offload bundle code object count: {{.*}}too short
// COUNT: FAILED: lookup_code_object({{.*}}) failed: ERROR
