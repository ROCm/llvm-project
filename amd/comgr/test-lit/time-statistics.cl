// COM: Without redirection, each process writes its own timing summary.
// RUN: rm -rf %t.dir
// RUN: mkdir %t.dir
// RUN: cd %t.dir
// RUN: env AMD_COMGR_TIME_STATISTICS=1 compile-opencl-minimal %s %t.dflt.bin 1.2
// RUN: grep 'ms$' PerfStatsLog.txt
// RUN: env AMD_COMGR_TIME_STATISTICS=1 AMD_COMGR_TIME_STATISTICS_GRANULARITY=ms compile-opencl-minimal %s %t.ms.bin 1.2
// RUN: grep 'ms$' PerfStatsLog.txt
// RUN: env AMD_COMGR_TIME_STATISTICS=1 AMD_COMGR_TIME_STATISTICS_GRANULARITY=us compile-opencl-minimal %s %t.us.bin 1.2
// RUN: grep 'us$' PerfStatsLog.txt
// RUN: env AMD_COMGR_TIME_STATISTICS=1 AMD_COMGR_TIME_STATISTICS_GRANULARITY=ns compile-opencl-minimal %s %t.ns.bin 1.2
// RUN: grep 'ns$' PerfStatsLog.txt
// RUN: env AMD_COMGR_TIME_STATISTICS=1 AMD_COMGR_TIME_STATISTICS_GRANULARITY=foo compile-opencl-minimal %s %t.ns.bin 1.2
// RUN: grep 'ms$' PerfStatsLog.txt

// COM: Preserve both existing file content and diagnostics before the summary.
// RUN: rm PerfStatsLog.txt
// RUN: echo existing-content > %t.log
// RUN: env AMD_COMGR_TIME_STATISTICS=1 AMD_COMGR_REDIRECT_LOGS=%t.log \
// RUN:   AMD_COMGR_LOG_LEVEL=4 logger-redirect %s 1.2 %t.returned
// RUN: %FileCheck %s --check-prefix=FILE < %t.log
// FILE: existing-content
// FILE: amd_comgr_do_action:
// FILE: ReturnStatus: AMD_COMGR_STATUS_SUCCESS
// FILE: AMD_COMGR_ACTION_COMPILE_SOURCE_TO_BC 1 calls

// COM: A failed redirect must not silently fall back to the default log.
// RUN: env AMD_COMGR_TIME_STATISTICS=1 AMD_COMGR_REDIRECT_LOGS=missing/log \
// RUN:   logger-redirect %s 1.2 %t.failed 2> %t.error
// RUN: grep "unable to redirect log to file" %t.error

// COM: Metadata-only clients also initialize the profiler. Stream redirects
// COM: must not create files named after the streams or use the default log.
// RUN: env AMD_COMGR_TIME_STATISTICS=1 AMD_COMGR_REDIRECT_LOGS=stdout \
// RUN:   isa-enumeration | %FileCheck %s --check-prefix=META
// RUN: env AMD_COMGR_TIME_STATISTICS=1 AMD_COMGR_REDIRECT_LOGS=- \
// RUN:   isa-enumeration | %FileCheck %s --check-prefix=META
// RUN: env AMD_COMGR_TIME_STATISTICS=1 AMD_COMGR_REDIRECT_LOGS=stderr \
// RUN:   isa-enumeration 2> %t.stderr > %t.stdout
// RUN: %FileCheck %s --check-prefix=META < %t.stderr
// RUN: %python -c "import os; assert not os.listdir('.'), os.listdir('.')"
// META-DAG: amd_comgr_get_isa_metadata {{[1-9][0-9]*}} calls
// META-DAG: amd_comgr_metadata_lookup {{[1-9][0-9]*}} calls
// META-DAG: amd_comgr_destroy_metadata {{[1-9][0-9]*}} calls

void kernel add(__global float *A, __global float *B, __global float *C) {
    *C = *A + *B;
}
