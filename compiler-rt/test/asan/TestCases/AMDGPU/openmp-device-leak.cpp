// Allocations made with malloc inside OpenMP target regions that are still
// live when the program is unloaded are reported as device leaks, attributed
// to the allocating source line. Allocations freed in the same kernel or by a
// later kernel are not.
//
// REQUIRES: asan-openmp-offload
// RUN: %clang_omp_offload_asan -O1 %s -o %t
// RUN: env HSA_XNACK=1 ASAN_OPTIONS=detect_leaks=1 LSAN_OPTIONS=exitcode=0 \
// RUN:   %run %t 2>&1 | FileCheck %s
// RUN: env HSA_XNACK=1 ASAN_OPTIONS=detect_leaks=0 %run %t 2>&1 \
// RUN:   | FileCheck %s --check-prefix=NOLEAK

#include <omp.h>
#include <stdio.h>
#include <stdlib.h>

#pragma omp declare target
int *Pending;
#pragma omp end declare target

int main() {
  for (int I = 0; I < 2; ++I) {
#pragma omp target
    {
      int *Leaked = (int *)malloc(256); // LEAK
      Leaked[0] = I;
    }
  }

#pragma omp target
  {
    int *Freed = (int *)malloc(128);
    Freed[0] = 1;
    free(Freed);
  }

#pragma omp target
  {
    Pending = (int *)malloc(64);
    Pending[0] = 1;
  }
#pragma omp target
  {
    free(Pending);
  }

  printf("done\n");
  fflush(stdout);
  return 0;
}

// CHECK: done
// CHECK: Leak of 512 byte(s) in 2 allocation(s) on amdgpu device 0 from:
// CHECK-NEXT: #0 {{.*}} in {{.*}}openmp-device-leak.cpp:[[@LINE-29]]
// CHECK: SUMMARY: AddressSanitizer: 512 byte(s) leaked in 2 allocation(s) on amdgpu device 0.
// CHECK-NOT: on amdgpu device

// NOLEAK: done
// NOLEAK-NOT: on amdgpu device
