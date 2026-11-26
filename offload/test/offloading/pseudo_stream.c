// Target constructs issued on pseudo-streams (-fopenmp-pseudo-streams):
// 'nowait' with a single depend(inout|out: x) on a local or function-local
// static x used only that way. Check that every synchronization point that
// would complete a target task also completes the stream: taskwait, taskwait
// depend, a host fallback, the end of an explicit task, and the barrier at the
// end of a parallel region; that data constructs on a stream are ordered with
// its kernels; and that the same checks hold with the ordinary target-task
// lowering, with tasks executed immediately (KMP_TASKING=0), and when the
// runtime completes streams early (LIBOMPTARGET_PSEUDO_STREAM_MAX_PENDING).
//
// RUN: %libomptarget-compile-generic -O2 -fopenmp-pseudo-streams
// RUN: %libomptarget-run-generic 2>&1 | %fcheck-generic
// RUN: env KMP_TASKING=0 %libomptarget-run-generic 2>&1 | %fcheck-generic
// RUN: env LIBOMPTARGET_PSEUDO_STREAM_MAX_PENDING=2 \
// RUN:   %libomptarget-run-generic 2>&1 | %fcheck-generic
// RUN: %libomptarget-compile-generic -O2
// RUN: %libomptarget-run-generic 2>&1 | %fcheck-generic

#include <omp.h>
#include <stdio.h>
#include <stdlib.h>

#define N 4096
#define K 6

#pragma omp declare target
static inline unsigned mix(unsigned x, unsigned s) {
  x ^= s;
  x *= 0x85ebca6bu;
  x ^= x >> 13;
  x *= 0xc2b2ae35u;
  return x ^ (x >> 16);
}
#pragma omp end declare target

static unsigned expect(unsigned i, int k0, int k1) {
  unsigned x = i;
  for (int k = k0; k < k1; k++)
    x = mix(x, k);
  return x;
}

static int check(const char *what, unsigned *a, int k0, int k1) {
  for (unsigned i = 0; i < N; i++)
    if (a[i] != expect(i, k0, k1)) {
      printf("%s: FAIL at %u\n", what, i);
      return 1;
    }
  return 0;
}

static void init(unsigned *a) {
  for (unsigned i = 0; i < N; i++)
    a[i] = i;
}

// Non-commuting updates on one stream, then taskwait.
static int chain(void) {
  unsigned *a = malloc(N * sizeof *a);
  init(a);
  int d;
#pragma omp target data map(tofrom : a[0 : N])
  {
    for (int k = 0; k < K; k++) {
#pragma omp target teams distribute parallel for nowait depend(inout : d)
      for (int i = 0; i < N; i++)
        a[i] = mix(a[i], k);
    }
#pragma omp taskwait
  }
  int r = check("chain", a, 0, K);
  free(a);
  return r;
}

// Two streams, waited for one at a time with 'taskwait depend'.
static int two_streams(void) {
  unsigned *a = malloc(N * sizeof *a), *b = malloc(N * sizeof *b);
  init(a);
  init(b);
  int da, db;
  int r = 0;
#pragma omp target data map(tofrom : a[0 : N], b[0 : N])
  {
    for (int k = 0; k < K; k++) {
#pragma omp target teams distribute parallel for nowait depend(inout : da)
      for (int i = 0; i < N; i++)
        a[i] = mix(a[i], k);
#pragma omp target teams distribute parallel for nowait depend(out : db)
      for (int i = 0; i < N; i++)
        b[i] = mix(b[i], k + 100);
    }
#pragma omp taskwait depend(inout : da)
#pragma omp target update from(a[0 : N])
    r |= check("two_streams a", a, 0, K);
#pragma omp taskwait depend(inout : db)
#pragma omp target update from(b[0 : N])
    r |= check("two_streams b", b, 100, 100 + K);
  }
  free(a);
  free(b);
  return r;
}

// A construct that runs on the host (if(0)) is ordered after the stream.
static int host_fallback(void) {
  unsigned *a = malloc(N * sizeof *a);
  init(a);
  int d;
  int r = 0;
#pragma omp target enter data map(to : a[0 : N])
  for (int k = 0; k < K; k++) {
#pragma omp target teams distribute parallel for nowait depend(inout : d)
    for (int i = 0; i < N; i++)
      a[i] = mix(a[i], k);
  }
#pragma omp target update from(a[0 : N]) depend(inout : d) nowait
#pragma omp taskwait
  r |= check("host_fallback (update)", a, 0, K);
#pragma omp target exit data map(delete : a[0 : N])

  init(a);
  int e;
#pragma omp target enter data map(to : a[0 : N])
  for (int k = 0; k < K; k++) {
#pragma omp target teams distribute parallel for nowait depend(inout : e)      \
    if (k != K - 1)
    for (int i = 0; i < N; i++)
      a[i] = mix(a[i], k);
    if (k == K - 2) {
      // The host version of the last kernel reads 'a' on the host.
#pragma omp taskwait depend(inout : e)
#pragma omp target update from(a[0 : N])
    }
  }
#pragma omp taskwait
  r |= check("host_fallback", a, 0, K);
#pragma omp target exit data map(delete : a[0 : N])
  free(a);
  return r;
}

// Issue work and return: the caller's taskwait completes it.
static void issue(unsigned *a, int k0) {
  int d;
  for (int k = k0; k < k0 + K; k++) {
#pragma omp target teams distribute parallel for nowait depend(inout : d)
    for (int i = 0; i < N; i++)
      a[i] = mix(a[i], k);
  }
}

static int returns_pending(void) {
  unsigned *a = malloc(N * sizeof *a);
  init(a);
#pragma omp target enter data map(to : a[0 : N])
  issue(a, 0);
#pragma omp taskwait
  issue(a, K);
#pragma omp taskwait
#pragma omp target exit data map(from : a[0 : N])
  int r = check("returns_pending", a, 0, 2 * K);
  free(a);
  return r;
}

// Like issue(), with kernels that each take about a millisecond, so that they
// are still running when the issuing task ends.
static void issue_slow(unsigned *a, int k0) {
  int d;
  for (int k = k0; k < k0 + K; k++) {
#pragma omp target teams distribute parallel for nowait depend(inout : d)
    for (int i = 0; i < N; i++) {
      double Start = omp_get_wtime();
      while (omp_get_wtime() - Start < 1e-3)
        ;
      a[i] = mix(a[i], k);
    }
  }
}

// An explicit task issues a stream and ends without waiting. The taskgroup
// waits for the task's descendants; on the pseudo-stream path the stream is
// owned by the explicit task, not by the task ending the taskgroup, so only
// the task-finish hook completes it.
static int explicit_task(void) {
  unsigned *a = malloc(N * sizeof *a);
  init(a);
  int r = 0;
#pragma omp target enter data map(to : a[0 : N])
#pragma omp parallel num_threads(2)
#pragma omp single
  {
#pragma omp taskgroup
    {
#pragma omp task
      issue_slow(a, 0);
    }
#pragma omp target update from(a[0 : N])
    r |= check("explicit_task", a, 0, K);
  }
#pragma omp target exit data map(delete : a[0 : N])
  free(a);
  return r;
}

// Every thread has its own stream; the barrier completes them all.
static int parallel_streams(void) {
  enum { T = 4 };
  unsigned *a = malloc(T * N * sizeof *a);
  for (int t = 0; t < T; t++)
    init(a + t * N);
#pragma omp target enter data map(to : a[0 : T * N])
#pragma omp parallel num_threads(T)
  {
    unsigned *p = a + omp_get_thread_num() * N;
    issue(p, 0);
  }
#pragma omp target exit data map(from : a[0 : T * N])
  int r = 0;
  for (int t = 0; t < T; t++)
    r |= check("parallel_streams", a + t * N, 0, K);
  free(a);
  return r;
}

// Data constructs on the stream, ordered with its kernels. The mapping is
// released and created again before the stream completes, so the release must
// not free the memory the second mapping uses.
static int data_constructs(void) {
  unsigned *a = malloc(N * sizeof *a);
  init(a);
  int d;
  for (int round = 0; round < 2; round++) {
#pragma omp target enter data map(to : a[0 : N]) nowait depend(out : d)
    for (int k = round * K; k < (round + 1) * K; k++) {
#pragma omp target teams distribute parallel for nowait depend(inout : d)
      for (int i = 0; i < N; i++)
        a[i] = mix(a[i], k);
    }
#pragma omp target exit data map(from : a[0 : N]) nowait depend(inout : d)
  }
#pragma omp taskwait depend(in : d)
  int r = check("data_constructs", a, 0, 2 * K);

  // 'target update' in both directions in the middle of the stream.
  init(a);
#pragma omp target enter data map(alloc : a[0 : N]) nowait depend(out : d)
#pragma omp target update to(a[0 : N]) nowait depend(inout : d)
  for (int k = 0; k < K; k++) {
#pragma omp target teams distribute parallel for nowait depend(inout : d)
    for (int i = 0; i < N; i++)
      a[i] = mix(a[i], k);
  }
#pragma omp target update from(a[0 : N]) nowait depend(inout : d)
#pragma omp target exit data map(delete : a[0 : N]) nowait depend(inout : d)
#pragma omp taskwait
  r |= check("data_constructs update", a, 0, K);
  free(a);
  return r;
}

// A function-local static names a stream as well.
static int static_local(void) {
  static int d;
  unsigned *a = malloc(N * sizeof *a);
  init(a);
#pragma omp target data map(tofrom : a[0 : N])
  {
    for (int k = 0; k < K; k++) {
#pragma omp target teams distribute parallel for nowait depend(inout : d)
      for (int i = 0; i < N; i++)
        a[i] = mix(a[i], k);
    }
#pragma omp taskwait
  }
  int r = check("static_local", a, 0, K);
  free(a);
  return r;
}

int main(void) {
  int r = chain() | two_streams() | host_fallback() | returns_pending() |
          explicit_task() | parallel_streams() | data_constructs() |
          static_local();
  // CHECK-NOT: FAIL
  // CHECK: DONE 0
  printf("DONE %d\n", r);
  return r;
}
