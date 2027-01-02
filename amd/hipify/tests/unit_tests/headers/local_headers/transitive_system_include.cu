// RUN: %run_test hipify "%s" "%t" %hipify_args 1 --local-headers-recursive
// %clang_args

// CHECK: #include <hip/hip_runtime.h>
// CHECK-NOT: #include <cuda_runtime.h>
// CHECK: #include "transitive_parent.h"
#include "transitive_parent.h"
#include <algorithm>
#include <cuda_runtime.h>

int main() { return 0; }
