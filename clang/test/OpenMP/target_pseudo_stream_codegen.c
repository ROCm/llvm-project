// Target directives issued on pseudo-streams (-fopenmp-pseudo-streams): a
// 'nowait' target or standalone target data directive whose only dependence is
// depend(inout|out: x), for a local or function-local static x that every use
// names that way (or in 'taskwait depend'), is issued with
// __tgt_target_kernel_stream or __tgt_target_data_*_stream_mapper and no target
// task. Anything else keeps the task.
//
// RUN: %clang_cc1 -verify -fopenmp -fopenmp-version=60 -triple x86_64-unknown-linux-gnu \
// RUN:   -fopenmp-targets=amdgcn-amd-amdhsa -emit-llvm %s -o - \
// RUN:   -fopenmp-pseudo-streams | FileCheck %s --check-prefixes=CHECK,ON
// RUN: %clang_cc1 -verify -fopenmp -fopenmp-version=60 -triple x86_64-unknown-linux-gnu \
// RUN:   -fopenmp-targets=amdgcn-amd-amdhsa -emit-llvm %s -o - \
// RUN:   | FileCheck %s --check-prefixes=CHECK,OFF
// expected-no-diagnostics
int g;
// CHECK-LABEL: define {{.*}}void @ok(
// ON-NOT: __kmpc_omp_target_task_alloc
// ON: call i32 @__tgt_target_kernel_stream({{.*}}, ptr %d)
// ON: call i32 @__tgt_target_kernel_stream({{.*}}, ptr %d)
// OFF: call ptr @__kmpc_omp_target_task_alloc(
void ok(int *a, int n) {
  int d;
#pragma omp target nowait depend(inout : d) map(tofrom : a[0 : n])
  a[0]++;
#pragma omp target teams distribute parallel for nowait depend(out : d) map(tofrom : a[0 : n])
  for (int i = 0; i < n; i++) a[i]++;
#pragma omp taskwait
}
// CHECK-LABEL: define {{.*}}void @if_clause(
// ON-NOT: __kmpc_omp_target_task_alloc
// ON: call i32 @__tgt_target_kernel_stream({{.*}}, ptr %d)
// ON: call void @__tgt_target_stream_wait(ptr {{.*}}, ptr %d)
// OFF: call ptr @__kmpc_omp_target_task_alloc(
void if_clause(int *a, int n, int c) {
  int d;
#pragma omp target nowait depend(inout : d) if (c) map(tofrom : a[0 : n])
  a[0]++;
#pragma omp taskwait
}
// CHECK-LABEL: define {{.*}}void @host_task(
// CHECK-NOT: __tgt_target_kernel_stream
// CHECK: call ptr @__kmpc_omp_target_task_alloc(
void host_task(int *a, int n) {
  int d;
#pragma omp target nowait depend(inout : d) map(tofrom : a[0 : n])
  a[0]++;
#pragma omp task depend(in : d)
  a[1]++;
#pragma omp taskwait
}
// CHECK-LABEL: define {{.*}}void @global_dep(
// CHECK-NOT: __tgt_target_kernel_stream
// CHECK: call ptr @__kmpc_omp_target_task_alloc(
void global_dep(int *a, int n) {
#pragma omp target nowait depend(inout : g) map(tofrom : a[0 : n])
  a[0]++;
}
// CHECK-LABEL: define {{.*}}void @addr_taken(
// CHECK-NOT: __tgt_target_kernel_stream
// CHECK: call ptr @__kmpc_omp_target_task_alloc(
void addr_taken(int *a, int n, int **out) {
  int d;
  *out = &d;
#pragma omp target nowait depend(inout : d) map(tofrom : a[0 : n])
  a[0]++;
}
// CHECK-LABEL: define {{.*}}void @two_items(
// CHECK-NOT: __tgt_target_kernel_stream
// CHECK: call ptr @__kmpc_omp_target_task_alloc(
void two_items(int *a, int n) {
  int d, e;
#pragma omp target nowait depend(inout : d, e) map(tofrom : a[0 : n])
  a[0]++;
}
// CHECK-LABEL: define {{.*}}void @in_dep(
// CHECK-NOT: __tgt_target_kernel_stream
// CHECK: call ptr @__kmpc_omp_target_task_alloc(
void in_dep(int *a, int n) {
  int d;
#pragma omp target nowait depend(in : d) map(tofrom : a[0 : n])
  a[0]++;
}
// CHECK-LABEL: define {{.*}}void @no_nowait(
// CHECK-NOT: __tgt_target_kernel_stream
// CHECK: call ptr @__kmpc_omp_target_task_alloc(
void no_nowait(int *a, int n) {
  int d;
#pragma omp target nowait depend(inout : d) map(tofrom : a[0 : n])
  a[0]++;
#pragma omp target depend(inout : d) map(tofrom : a[0 : n])
  a[1]++;
}
// CHECK-LABEL: define {{.*}}void @body_uses(
// CHECK-NOT: __tgt_target_kernel_stream
// CHECK: call ptr @__kmpc_omp_target_task_alloc(
void body_uses(int *a, int n) {
  int d = 0;
#pragma omp target nowait depend(inout : d) map(tofrom : a[0 : n])
  a[0] += d;
}
// CHECK-LABEL: define {{.*}}void @param(
// CHECK-NOT: __tgt_target_kernel_stream
// CHECK: call ptr @__kmpc_omp_target_task_alloc(
void param(int *a, int n, int d) {
#pragma omp target nowait depend(inout : d) map(tofrom : a[0 : n])
  a[0]++;
}
// Each implicit task gets its own stream: dependences only order sibling
// tasks, so the constructs of different threads need no ordering.
// CHECK-LABEL: define {{.*}}void @nested_par(
// CHECK-LABEL: define internal void @nested_par.omp_outlined(
// ON-NOT: __kmpc_omp_target_task_alloc
// ON: call i32 @__tgt_target_kernel_stream({{.*}}, ptr %
// OFF: call ptr @__kmpc_omp_target_task_alloc(
void nested_par(int *a, int n) {
  int d;
#pragma omp parallel
  {
#pragma omp target nowait depend(inout : d) map(tofrom : a[0 : n])
    a[0]++;
  }
}
// CHECK-LABEL: define {{.*}}void @local_in_par(
// CHECK-LABEL: define internal void @local_in_par.omp_outlined(
// ON-NOT: __kmpc_omp_target_task_alloc
// ON: call i32 @__tgt_target_kernel_stream({{.*}}, ptr %d)
// OFF: call ptr @__kmpc_omp_target_task_alloc(
void local_in_par(int *a, int n) {
#pragma omp parallel
  {
    int d;
#pragma omp target nowait depend(inout : d) map(tofrom : a[0 : n])
    a[0]++;
  }
}
// CHECK-LABEL: define {{.*}}void @taskwait_nowait(
// CHECK-NOT: __tgt_target_kernel_stream
// CHECK: call ptr @__kmpc_omp_target_task_alloc(
void taskwait_nowait(int *a, int n) {
  int d;
#pragma omp target nowait depend(inout : d) map(tofrom : a[0 : n])
  a[0]++;
#pragma omp taskwait depend(inout : d) nowait
}
// CHECK-LABEL: define {{.*}}void @data_constructs(
// ON-NOT: __kmpc_omp_target_task_alloc
// ON: call void @__tgt_target_data_begin_stream_mapper({{.*}}, ptr %d)
// ON: call i32 @__tgt_target_kernel_stream({{.*}}, ptr %d)
// ON: call void @__tgt_target_data_update_stream_mapper({{.*}}, ptr %d)
// ON: call void @__tgt_target_data_end_stream_mapper({{.*}}, ptr %d)
// ON: call void @__tgt_target_stream_wait(ptr {{.*}}, ptr %d)
// OFF: call ptr @__kmpc_omp_target_task_alloc(
void data_constructs(int *a, int n) {
  int d;
#pragma omp target enter data map(to : a[0 : n]) nowait depend(out : d)
#pragma omp target teams distribute parallel for nowait depend(inout : d)
  for (int i = 0; i < n; i++) a[i]++;
#pragma omp target update from(a[0 : n]) nowait depend(inout : d)
#pragma omp target exit data map(release : a[0 : n]) nowait depend(inout : d)
#pragma omp taskwait depend(in : d)
}
// CHECK-LABEL: define {{.*}}void @data_in_dep(
// CHECK-NOT: __tgt_target_data_update_stream_mapper
// CHECK: call ptr @__kmpc_omp_target_task_alloc(
void data_in_dep(int *a, int n) {
  int d;
#pragma omp target update to(a[0 : n]) nowait depend(in : d)
}
// CHECK-LABEL: define {{.*}}void @static_local(
// ON-NOT: __kmpc_omp_target_task_alloc
// ON: call i32 @__tgt_target_kernel_stream({{.*}}, ptr @static_local.d)
// OFF: call ptr @__kmpc_omp_target_task_alloc(
void static_local(int *a, int n) {
  static int d;
#pragma omp target nowait depend(inout : d) map(tofrom : a[0 : n])
  a[0]++;
#pragma omp taskwait
}
// CHECK-LABEL: define {{.*}} @static_local_escapes(
// CHECK-NOT: __tgt_target_kernel_stream
// CHECK: call ptr @__kmpc_omp_target_task_alloc(
int *static_local_escapes(int *a, int n) {
  static int d;
#pragma omp target nowait depend(inout : d) map(tofrom : a[0 : n])
  a[0]++;
  return &d;
}
// CHECK-LABEL: define {{.*}}void @in_target_data(
// ON-NOT: __kmpc_omp_target_task_alloc
// ON: call i32 @__tgt_target_kernel_stream({{.*}}, ptr %d)
// ON: call i32 @__tgt_target_kernel_stream({{.*}}, ptr %d)
// OFF: call ptr @__kmpc_omp_target_task_alloc(
void in_target_data(int *a, int n) {
  int d;
#pragma omp target data map(tofrom : a[0 : n])
  {
#pragma omp target nowait depend(inout : d)
    a[0]++;
#pragma omp target nowait depend(inout : d)
    a[1]++;
#pragma omp taskwait
  }
}
// CHECK-LABEL: define {{.*}}void @in_task(
// CHECK-NOT: __tgt_target_kernel_stream
// CHECK: call ptr @__kmpc_omp_target_task_alloc(
void in_task(int *a, int n) {
  int d;
  // The task's implicit firstprivate(d) names 'd' as well.
#pragma omp task
  {
#pragma omp target nowait depend(inout : d) map(tofrom : a[0 : n])
    a[0]++;
  }
#pragma omp taskwait
}
