! A variable that appears only in the depend clause of a target construct is not
! referenced in the region, so it is not implicitly mapped: the dependence is
! resolved on the host when the target task is created.

!RUN: %flang_fc1 -emit-hlfir -fopenmp -fopenmp-version=52 %s -o - | FileCheck %s

!CHECK-LABEL: func.func @_QPdepend_only(
!CHECK-NOT:     omp.map.info {{.*}}name("q")
!CHECK-NOT:     omp.map.info {{.*}}name("s")
!CHECK-NOT:     omp.map.info {{.*}}name("j")
!CHECK:         omp.target {{.*}}depend(taskdependinout
!CHECK-NOT:     omp.map.info {{.*}}name("q")
!CHECK-NOT:     omp.map.info {{.*}}name("s")
!CHECK-NOT:     omp.map.info {{.*}}name("j")
!CHECK:         omp.target {{.*}}depend(taskdependinout
subroutine depend_only(a, n, j)
  integer :: n, i, j
  real(8) :: a(n)
  integer :: q(4), s
  !$omp target teams loop nowait depend(inout: q(j)) map(tofrom: a)
  do i = 1, n
    a(i) = a(i) + 1
  end do
  !$omp target teams loop nowait depend(inout: s) map(tofrom: a)
  do i = 1, n
    a(i) = a(i) + 1
  end do
  !$omp taskwait
end subroutine

! Still mapped when the region references it.
!CHECK-LABEL: func.func @_QPused_in_region(
!CHECK:         omp.map.info {{.*}}map_clauses(implicit, tofrom) capture(ByRef) {{.*}}name("q")
!CHECK:         omp.target {{.*}}depend(taskdependinout
subroutine used_in_region(a, n)
  integer :: n, i
  real(8) :: a(n)
  integer :: q(4)
  q = 1
  !$omp target teams loop nowait depend(inout: q(2)) map(tofrom: a)
  do i = 1, n
    a(i) = a(i) + q(2)
  end do
  !$omp taskwait
end subroutine

! A depend clause of a construct nested in the region is evaluated on the device,
! so its variables are still mapped.
!CHECK-LABEL: func.func @_QPnested_task(
!CHECK:         omp.map.info {{.*}}capture(ByCopy) {{.*}}name("x")
!CHECK:         omp.target
!CHECK:           omp.task depend(taskdependinout
subroutine nested_task(a, n)
  integer :: n
  real(8) :: a(n)
  integer :: x
  !$omp target map(tofrom: a)
  !$omp task depend(inout: x)
  a(1) = a(1) + 1
  !$omp end task
  !$omp end target
end subroutine
