! Fortran target constructs issued on pseudo-streams (-fopenmp-pseudo-streams):
! 'nowait' with a single depend(inout|out: dummy) on a local or SAVE dummy used
! only that way. The updates do not commute, so a lost or reordered kernel
! changes the result. Also checks that a caller's taskwait completes work a
! subroutine issued and left behind, data constructs on a stream, one stream
! per block keyed by array elements, a stream keyed by a variable the caller
! names in a task's dependence, and the same with tasks executed immediately
! and with the ordinary target-task lowering.
! REQUIRES: flang, amdgcn-amd-amdhsa
! UNSUPPORTED: nvptx64-nvidia-cuda
! UNSUPPORTED: nvptx64-nvidia-cuda-LTO
! UNSUPPORTED: aarch64-unknown-linux-gnu
! UNSUPPORTED: x86_64-unknown-linux-gnu

! RUN: %libomptarget-compile-fortran-generic -fopenmp-pseudo-streams
! RUN: %libomptarget-run-generic 2>&1 | %fcheck-generic
! RUN: env KMP_TASKING=0 %libomptarget-run-generic 2>&1 | %fcheck-generic
! RUN: %libomptarget-compile-fortran-generic
! RUN: %libomptarget-run-generic 2>&1 | %fcheck-generic

module m
  implicit none
  integer, parameter :: n = 100000, nk = 6, nsteps = 50
contains
  ! As in the application: kernels depend on a dummy, then taskwait.
  subroutine steps(a)
    real(8) :: a(n)
    integer :: dummy, i, k, s
    !$omp target data map(tofrom: a)
    do s = 1, nsteps
      do k = 1, nk
        !$omp target teams loop nowait depend(inout: dummy)
        do i = 1, n
          a(i) = a(i) * 0.5d0 + k
        end do
      end do
      !$omp taskwait
    end do
    !$omp end target data
  end subroutine

  ! Issue and return; the caller waits.
  subroutine issue(a, k0)
    real(8) :: a(n)
    integer :: k0, dummy, i, k
    do k = k0, k0 + nk - 1
      !$omp target teams loop nowait depend(inout: dummy)
      do i = 1, n
        a(i) = a(i) * 0.5d0 + k
      end do
    end do
  end subroutine

  ! Data constructs on the stream, which a SAVE variable names.
  subroutine data_stream(c)
    real(8) :: c(n)
    integer, save :: dsave
    integer :: i, k
    !$omp target enter data map(to: c) nowait depend(out: dsave)
    do k = 1, nk
      !$omp target teams loop nowait depend(inout: dsave)
      do i = 1, n
        c(i) = c(i) * 0.5d0 + k
      end do
    end do
    !$omp target update from(c) nowait depend(inout: dsave)
    !$omp target exit data map(delete: c) nowait depend(inout: dsave)
    !$omp taskwait
  end subroutine

  ! One stream per block, each named by an element of a local array.
  subroutine blocks(e)
    real(8) :: e(n)
    integer, parameter :: nb = 4
    integer :: q(nb), i, jb, k, lo, hi
    !$omp target data map(tofrom: e)
    do k = 1, nk
      do jb = 1, nb
        lo = (jb - 1) * (n / nb) + 1
        hi = jb * (n / nb)
        !$omp target teams loop nowait depend(inout: q(jb))
        do i = lo, hi
          e(i) = e(i) * 0.5d0 + k
        end do
      end do
    end do
    !$omp taskwait
    !$omp end target data
  end subroutine

  ! A key the caller can name too: an element of the dummy the kernels use.
  subroutine shared(f)
    real(8) :: f(n)
    integer :: i, k
    do k = 1, nk
      !$omp target teams loop nowait depend(inout: f(1)) map(tofrom: f)
      do i = 1, n
        f(i) = f(i) * 0.5d0 + k
      end do
    end do
    !$omp taskwait
  end subroutine

  ! Whether a(i) is i after nreps rounds of kernels k0..k1.
  logical function check(a, nreps, k0, k1)
    real(8) :: a(n), x
    integer :: nreps, k0, k1, i, k, r
    check = .true.
    do i = 1, n
      x = i
      do r = 1, nreps
        do k = k0, k1
          x = x * 0.5d0 + k
        end do
      end do
      if (a(i) /= x) then
        check = .false.
        return
      end if
    end do
  end function
end module

program pseudo_stream
  use m
  implicit none
  real(8) :: a(n), b(n), c(n), e(n), f(n)
  integer :: i, k, r, d2
  logical :: ok

  do i = 1, n
    a(i) = i
    b(i) = i
    c(i) = i
    e(i) = i
  end do
  call steps(a)
  ok = check(a, nsteps, 1, nk)

  !$omp target enter data map(to: b)
  call issue(b, 1)
  !$omp taskwait
  !$omp target update from(b)
  ok = ok .and. check(b, 1, 1, nk)

  ! A main-program variable as the dependence: kernels nk+1..2*nk.
  do k = nk + 1, 2 * nk
    !$omp target teams loop nowait depend(inout: d2)
    do i = 1, n
      b(i) = b(i) * 0.5d0 + k
    end do
  end do
  !$omp taskwait
  !$omp target exit data map(from: b)
  ok = ok .and. check(b, 1, 1, 2 * nk)

  call data_stream(c)
  ok = ok .and. check(c, 1, 1, nk)

  call blocks(e)
  ok = ok .and. check(e, 1, 1, nk)

  ! The stream's first kernel waits for a task the caller created, which
  ! depends on the same element.
  f = 0
  !$omp parallel num_threads(2)
  !$omp single
  !$omp task depend(out: f(1)) private(i, r) shared(f)
  do r = 1, 100
    do i = 1, n
      f(i) = i + 100 - r
    end do
  end do
  !$omp end task
  call shared(f)
  !$omp end single
  !$omp end parallel
  ok = ok .and. check(f, 1, 1, nk)

  if (ok) then
    print *, "PASS"
  else
    print *, "FAIL"
  end if
end program

! CHECK-NOT: FAIL
! CHECK: PASS
