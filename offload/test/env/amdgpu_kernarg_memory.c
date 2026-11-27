// clang-format off
// RUN: %libomptarget-compile-generic
// RUN: env LIBOMPTARGET_DEBUG=1 LIBOMPTARGET_AMDGPU_KERNARG_MEMORY=fine \
// RUN:   %libomptarget-run-generic 2>&1 | %fcheck-generic --check-prefix=FINE
// RUN: env LIBOMPTARGET_DEBUG=1 LIBOMPTARGET_AMDGPU_KERNARG_MEMORY=coarse \
// RUN:   %libomptarget-run-generic 2>&1 | %fcheck-generic --check-prefix=COARSE
// RUN: env LIBOMPTARGET_DEBUG=1 LIBOMPTARGET_AMDGPU_KERNARG_MEMORY=device \
// RUN:   %libomptarget-run-generic 2>&1 | %fcheck-generic --check-prefix=DEVICE
//
// Kernel argument buffers are reused across synchronizations, so an
// agent-scope acquire fence in the wrong place would read stale arguments.
// RUN: env LIBOMPTARGET_DEBUG=1 LIBOMPTARGET_AMDGPU_KERNARG_MEMORY=coarse \
// RUN:   LIBOMPTARGET_AMDGPU_AGENT_SCOPE_FENCES=1 \
// RUN:   %libomptarget-run-generic 2>&1 | %fcheck-generic --check-prefix=COARSE
// RUN: env LIBOMPTARGET_DEBUG=1 LIBOMPTARGET_AMDGPU_KERNARG_MEMORY=device \
// RUN:   LIBOMPTARGET_AMDGPU_AGENT_SCOPE_FENCES=1 \
// RUN:   %libomptarget-run-generic 2>&1 | %fcheck-generic --check-prefix=DEVICE
// REQUIRES: amdgpu
// REQUIRES: libomptarget-debug
// clang-format on

#include <stdio.h>

#define N 4096

// Each launch writes its arguments to memory a previous launch used, so stale
// arguments would show up as wrong results.
int main(void) {
  int A[N];
  for (int I = 0; I < N; ++I)
    A[I] = 0;

  int Errors = 0;
#pragma omp target data map(tofrom : A)
  for (int Step = 1; Step <= 64; ++Step) {
#pragma omp target teams distribute parallel for firstprivate(Step)
    for (int I = 0; I < N; ++I)
      A[I] += Step;
  }

  for (int I = 0; I < N; ++I)
    Errors += A[I] != 64 * 65 / 2;

  printf("Errors = %d\n", Errors);
  return Errors != 0;
}

// FINE-NOT: kernel arguments in
// FINE: Errors = 0
// COARSE: kernel arguments in coarse-grained host memory
// COARSE: Errors = 0
// DEVICE: kernel arguments {{in device memory|go to coarse-grained host memory}}
// DEVICE: Errors = 0
