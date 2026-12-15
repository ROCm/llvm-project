// REQUIRES: amdgpu-registered-target

// RUN: %clang_cc1 -verify -fopenmp -x c++ -triple x86_64-unknown-linux-gnu \
// RUN:   -fopenmp-targets=amdgcn-amd-amdhsa -emit-llvm-bc %s -o %t-host.bc

// RUN: %clang_cc1 -verify -fopenmp -x c++ -triple amdgcn-amd-amdhsa \
// RUN:   -fopenmp-targets=amdgcn-amd-amdhsa -fopenmp-is-target-device \
// RUN:   -fopenmp-host-ir-file-path %t-host.bc \
// RUN:   -fopenmp-assume-teams-oversubscription \
// RUN:   -fopenmp-assume-threads-oversubscription \
// RUN:   -emit-llvm %s -o - | FileCheck %s --implicit-check-not='_exec_mode ='

// expected-no-diagnostics

void kernels(int *array) {
#pragma omp target teams distribute parallel for
  for (int i = 0; i < 1024; ++i)
    array[i] = i + 1;

#pragma omp target teams distribute parallel for num_teams(4)
  for (int i = 0; i < 1024; ++i)
    array[i] = i + 1;

  {
    auto set = [&array](int i) { array[i] = i + 1; };
#pragma omp target teams distribute parallel for
    for (int i = 0; i < 1024; ++i)
      set(i);
  }
}

// no-loop
// CHECK-DAG: @{{.*}}_Z7kernelsPi_l16_kernel_environment = {{.*}} { i8 0, i8 1, i8 6, i32 0, i32 0, i32 0, i32 0, i32 0 }
// big-jump-loop
// CHECK-DAG: @{{.*}}_Z7kernelsPi_l20_kernel_environment = {{.*}} { i8 1, i8 1, i8 7, i32 0, i32 0, i32 4, i32 4, i32 0 }
// call in the body, promoted by the target_init path instead
// CHECK-DAG: @{{.*}}_Z7kernelsPi_l26_kernel_environment = {{.*}} { i8 0, i8 1, i8 6,

// CHECK-LABEL: define {{.*}}@{{.*}}_Z7kernelsPi_l16(
// CHECK: call void @__kmpc_specialized_kernel_init()

// CHECK-LABEL: define {{.*}}@{{.*}}_Z7kernelsPi_l20(
// CHECK: call void @__kmpc_specialized_kernel_init()

// CHECK-LABEL: define {{.*}}@{{.*}}_Z7kernelsPi_l26(
// CHECK: call i32 @__kmpc_target_init(
