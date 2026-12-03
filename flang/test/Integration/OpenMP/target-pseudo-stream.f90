!===----------------------------------------------------------------------===!
! This directory can be used to add Integration tests involving multiple
! stages of the compiler (for eg. from Fortran to LLVM IR). It should not
! contain executable tests. We should only add tests here sparingly and only
! if there is no other way to test. Repeat this message in each test that is
! added to this directory and sub-directories.
!===----------------------------------------------------------------------===!

! Target constructs issued on pseudo-streams (-fopenmp-pseudo-streams): a
! 'nowait' target or standalone target data construct whose only dependence is
! depend(inout|out: x) is issued with __tgt_target_kernel_stream or
! __tgt_target_data_*_stream_mapper and no target task, if x is a local or
! SAVE variable (or an element of a local array) that every use names that way
! (or in 'taskwait depend'), or if its work is complete before the subprogram
! returns or could create another task depending on x. Anything else keeps the
! task.

! RUN: %flang_fc1 -emit-llvm -fopenmp -fopenmp-version=52 \
! RUN:   -fopenmp-targets=amdgcn-amd-amdhsa -fopenmp-pseudo-streams %s -o - \
! RUN:   | FileCheck %s --check-prefixes=CHECK,ON
! RUN: %flang_fc1 -emit-llvm -fopenmp -fopenmp-version=52 \
! RUN:   -fopenmp-targets=amdgcn-amd-amdhsa %s -o - \
! RUN:   | FileCheck %s --check-prefixes=CHECK,OFF
! Debug info describes the depend variable inside each target region, which
! does not make it a use.
! RUN: %flang_fc1 -emit-llvm -fopenmp -fopenmp-version=52 \
! RUN:   -fopenmp-targets=amdgcn-amd-amdhsa -fopenmp-pseudo-streams \
! RUN:   -debug-info-kind=standalone %s -o - \
! RUN:   | FileCheck %s --check-prefixes=CHECK,ON

! CHECK-LABEL: define void @stream_ok_(
! ON-NOT: __kmpc_omp_target_task_alloc
! ON: call i32 @__tgt_target_kernel_stream({{.*}}, ptr %[[D:.*]])
! ON: call i32 @__tgt_target_kernel_stream({{.*}}, ptr %[[D]])
! ON: call void @__tgt_target_stream_wait(ptr {{.*}}, ptr %[[D]])
! OFF-NOT: __tgt_target_kernel_stream
! OFF: call ptr @__kmpc_omp_target_task_alloc(
subroutine stream_ok(a, n)
  integer :: n, i
  real(8) :: a(n)
  integer :: dummy
  !$omp target teams loop nowait depend(inout: dummy) map(tofrom: a)
  do i = 1, n
    a(i) = a(i) + 1
  end do
  !$omp target teams loop nowait depend(out: dummy) map(tofrom: a)
  do i = 1, n
    a(i) = a(i) * 2
  end do
  !$omp taskwait depend(inout: dummy)
end subroutine

! CHECK-LABEL: define void @host_task_(
! CHECK-NOT: __tgt_target_kernel_stream
! CHECK: call ptr @__kmpc_omp_target_task_alloc(
subroutine host_task(a, n)
  integer :: n, i
  real(8) :: a(n)
  integer :: dummy
  !$omp target teams loop nowait depend(inout: dummy) map(tofrom: a)
  do i = 1, n
    a(i) = a(i) + 1
  end do
  !$omp task depend(in: dummy) shared(a)
  a(1) = 0
  !$omp end task
  !$omp taskwait
end subroutine

! A dummy argument can be named by the caller, and the work is still pending
! when this returns.
! CHECK-LABEL: define void @dummy_arg_(
! CHECK-NOT: __tgt_target_kernel_stream
! CHECK: call ptr @__kmpc_omp_target_task_alloc(
subroutine dummy_arg(a, n, dummy)
  integer :: n, i, dummy
  real(8) :: a(n)
  !$omp target teams loop nowait depend(inout: dummy) map(tofrom: a)
  do i = 1, n
    a(i) = a(i) + 1
  end do
end subroutine

! Elements of a local array: one stream per block.
! CHECK-LABEL: define void @element_keys_(
! ON-NOT: __kmpc_omp_target_task_alloc
! ON: %[[E:.*]] = getelementptr {{.*}}i32, ptr %{{.*}}, i64 %{{.*}}
! ON: call i32 @__tgt_target_kernel_stream({{.*}}, ptr %[[E]])
! ON: call void @__tgt_target_stream_wait(ptr {{.*}}, ptr %{{.*}})
! OFF-NOT: __tgt_target_kernel_stream
! OFF: call ptr @__kmpc_omp_target_task_alloc(
subroutine element_keys(a, n)
  integer :: n, i, jb
  real(8) :: a(n, 4)
  integer :: q(4)
  do jb = 1, 4
    !$omp target teams loop nowait depend(inout: q(jb)) map(tofrom: a(:, jb))
    do i = 1, n
      a(i, jb) = a(i, jb) + 1
    end do
  end do
  !$omp taskwait depend(inout: q(1))
  !$omp taskwait
end subroutine

! Not when the array is otherwise used.
! CHECK-LABEL: define void @element_used_(
! CHECK-NOT: __tgt_target_kernel_stream
! CHECK: call ptr @__kmpc_omp_target_task_alloc(
subroutine element_used(a, n)
  integer :: n, i
  real(8) :: a(n)
  integer :: q(4)
  q(2) = 0
  !$omp target teams loop nowait depend(inout: q(1)) map(tofrom: a)
  do i = 1, n
    a(i) = a(i) + 1
  end do
end subroutine

! A variable that other code can name, and that the regions use: the work is
! complete before the subroutine returns, and nothing before that can create a
! task depending on it. Tasks the caller created are waited for first.
! CHECK-LABEL: define void @shared_key_(
! ON-NOT: __kmpc_omp_target_task_alloc
! ON: %[[E:.*]] = getelementptr {{.*}}double, ptr %0, i64 %{{.*}}
! ON: call void @__kmpc_omp_taskwait_deps_51(
! ON: call i32 @__tgt_target_kernel_stream({{.*}}, ptr %[[E]])
! ON: call i32 @__kmpc_omp_taskwait(
! OFF-NOT: __tgt_target_kernel_stream
! OFF: call ptr @__kmpc_omp_target_task_alloc(
subroutine shared_key(a, n, nb)
  integer :: n, nb, i, jb
  real(8) :: a(n, nb)
  do jb = 1, nb
    !$omp target teams loop nowait depend(inout: a(1, jb))
    do i = 1, n
      a(i, jb) = a(i, jb) + 1
    end do
  end do
  !$omp taskwait
  call ext(a)
end subroutine

! Not with a call before the work is complete: it could create such a task.
! CHECK-LABEL: define void @shared_key_call_(
! CHECK-NOT: __tgt_target_kernel_stream
! CHECK: call ptr @__kmpc_omp_target_task_alloc(
subroutine shared_key_call(a, n)
  integer :: n, i
  real(8) :: a(n)
  !$omp target teams loop nowait depend(inout: a(1))
  do i = 1, n
    a(i) = a(i) + 1
  end do
  call ext(a)
  !$omp taskwait
end subroutine

! CHECK-LABEL: define void @body_uses_(
! CHECK-NOT: __tgt_target_kernel_stream
! CHECK: call ptr @__kmpc_omp_target_task_alloc(
subroutine body_uses(a, n)
  integer :: n, i
  real(8) :: a(n)
  integer :: dummy
  dummy = 1
  !$omp target teams loop nowait depend(inout: dummy) map(tofrom: a)
  do i = 1, n
    a(i) = a(i) + dummy
  end do
end subroutine

! CHECK-LABEL: define void @in_dep_(
! CHECK-NOT: __tgt_target_kernel_stream
! CHECK: call ptr @__kmpc_omp_target_task_alloc(
subroutine in_dep(a, n)
  integer :: n, i
  real(8) :: a(n)
  integer :: dummy
  !$omp target teams loop nowait depend(in: dummy) map(tofrom: a)
  do i = 1, n
    a(i) = a(i) + 1
  end do
end subroutine

! CHECK-LABEL: define void @two_items_(
! CHECK-NOT: __tgt_target_kernel_stream
! CHECK: call ptr @__kmpc_omp_target_task_alloc(
subroutine two_items(a, n)
  integer :: n, i
  real(8) :: a(n)
  integer :: d1, d2
  !$omp target teams loop nowait depend(inout: d1, d2) map(tofrom: a)
  do i = 1, n
    a(i) = a(i) + 1
  end do
end subroutine

! CHECK-LABEL: define void @if_clause_(
! ON-NOT: __kmpc_omp_target_task_alloc
! ON: call i32 @__tgt_target_kernel_stream({{.*}}, ptr %[[D:.*]])
! ON: call void @__tgt_target_stream_wait(ptr {{.*}}, ptr %[[D]])
subroutine if_clause(a, n, c)
  integer :: n, i
  logical :: c
  real(8) :: a(n)
  integer :: dummy
  !$omp target teams loop nowait depend(inout: dummy) if(c) map(tofrom: a)
  do i = 1, n
    a(i) = a(i) + 1
  end do
  !$omp taskwait
end subroutine

! CHECK-LABEL: define void @data_constructs_(
! ON-NOT: __kmpc_omp_target_task_alloc
! ON: call void @__tgt_target_data_begin_stream_mapper({{.*}}, ptr %[[D:.*]])
! ON: call i32 @__tgt_target_kernel_stream({{.*}}, ptr %[[D]])
! ON: call void @__tgt_target_data_update_stream_mapper({{.*}}, ptr %[[D]])
! ON: call void @__tgt_target_data_end_stream_mapper({{.*}}, ptr %[[D]])
! OFF-NOT: _stream
! OFF: call ptr @__kmpc_omp_target_task_alloc(
subroutine data_constructs(a, n)
  integer :: n, i
  real(8) :: a(n)
  integer :: dummy
  !$omp target enter data map(to: a) nowait depend(out: dummy)
  !$omp target teams loop nowait depend(inout: dummy)
  do i = 1, n
    a(i) = a(i) + 1
  end do
  !$omp target update from(a) nowait depend(inout: dummy)
  !$omp target exit data map(release: a) nowait depend(inout: dummy)
  !$omp taskwait
end subroutine

! CHECK-LABEL: define void @save_var_(
! ON-NOT: __kmpc_omp_target_task_alloc
! ON: call i32 @__tgt_target_kernel_stream({{.*}}, ptr @_QFsave_varEdummy)
! OFF: call ptr @__kmpc_omp_target_task_alloc(
subroutine save_var(a, n)
  integer :: n, i
  real(8) :: a(n)
  integer, save :: dummy
  !$omp target teams loop nowait depend(inout: dummy) map(tofrom: a)
  do i = 1, n
    a(i) = a(i) + 1
  end do
  !$omp taskwait
end subroutine

! A module variable is visible outside this file.
module m
  integer :: mdummy
end module

! CHECK-LABEL: define void @module_var_(
! CHECK-NOT: __tgt_target_kernel_stream
! CHECK: call ptr @__kmpc_omp_target_task_alloc(
subroutine module_var(a, n)
  use m
  integer :: n, i
  real(8) :: a(n)
  !$omp target teams loop nowait depend(inout: mdummy) map(tofrom: a)
  do i = 1, n
    a(i) = a(i) + 1
  end do
end subroutine
