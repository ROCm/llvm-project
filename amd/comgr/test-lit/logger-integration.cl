// COM: Exercise AMD_COMGR_REDIRECT_LOGS and AMD_COMGR_LOG_LEVEL end-to-end.
// COM: Redirection must COPY logs to the named file without moving them away
// COM: from the caller's returned comgr.log, and AMD_COMGR_LOG_LEVEL controls
// COM: verbosity in both. The debug header ("amd_comgr_do_action:") appears
// COM: at levels 4 and 5. The #warning below is a compiler diagnostic returned
// COM: to the caller and copied to the redirect sink at any level.

// COM: Debug level (4): the debug header must appear in BOTH the redirect file
// COM: and the caller's returned log (copy, not move).
// RUN: rm -f %t.debug.log
// RUN: env AMD_COMGR_LOG_LEVEL=4 AMD_COMGR_REDIRECT_LOGS=%t.debug.log \
// RUN:   logger-redirect %s 1.2 %t.debug.returned.log
// RUN: FileCheck %s --check-prefix=DEBUG < %t.debug.log
// RUN: FileCheck %s --check-prefix=DEBUG < %t.debug.returned.log
// DEBUG: comgr: amd_comgr_do_action:
// DEBUG: comgr: ReturnStatus: AMD_COMGR_STATUS_SUCCESS

// COM: Verbose logging alone keeps the level 4 format and filename.
// RUN: rm -f %t.verbose.log
// RUN: env AMD_COMGR_EMIT_VERBOSE_LOGS=1 AMD_COMGR_REDIRECT_LOGS=%t.verbose.log \
// RUN:   logger-redirect %s 1.2 %t.verbose.returned.log
// RUN: FileCheck %s --check-prefix=DEBUG < %t.verbose.log

// COM: Level 5 splits file output by process and thread and adds matching IDs
// COM: to the action header and return status. Stdout remains a stream.
// COM: Process-wide timing statistics stay in the original file.
// RUN: rm -rf %t.split && mkdir %t.split
// RUN: env AMD_COMGR_LOG_LEVEL=5 AMD_COMGR_REDIRECT_LOGS=%t.split/log \
// RUN:   AMD_COMGR_TIME_STATISTICS=1 logger-redirect %s 1.2 %t.split.returned.log
// RUN: cat %t.split/log.* | FileCheck %s --check-prefix=TRACE
// RUN: FileCheck %s --check-prefix=TRACE < %t.split.returned.log
// RUN: env AMD_COMGR_LOG_LEVEL=5 AMD_COMGR_REDIRECT_LOGS=stdout \
// RUN:   logger-redirect %s 1.2 %t.stdout.returned.log | FileCheck %s --check-prefix=TRACE
// TRACE: comgr: [pid=[[PID:[0-9]+]] tid=[[TID:[0-9]+]]] amd_comgr_do_action:
// TRACE: comgr-logger-integration-marker
// TRACE: comgr: [pid=[[PID]] tid=[[TID]]] ReturnStatus: AMD_COMGR_STATUS_SUCCESS
// RUN: FileCheck --check-prefix=STATS %s < %t.split/log
// STATS: AMD_COMGR_ACTION_COMPILE_SOURCE_TO_BC {{[0-9]+}} calls

// COM: Non-debug levels info (3), warning (2), and error (1): the debug header
// COM: is suppressed from both destinations, but the compiler diagnostic still
// COM: reaches both (proving the sink is live below level 4, not merely empty).
// RUN: env AMD_COMGR_LOG_LEVEL=3 AMD_COMGR_REDIRECT_LOGS=%t.info.log \
// RUN:   logger-redirect %s 1.2 %t.info.returned.log
// RUN: FileCheck --check-prefix=SUPPRESSED --implicit-check-not='amd_comgr_do_action:' \
// RUN:   %s < %t.info.log
// RUN: FileCheck --check-prefix=SUPPRESSED --implicit-check-not='amd_comgr_do_action:' \
// RUN:   %s < %t.info.returned.log
// RUN: env AMD_COMGR_LOG_LEVEL=2 AMD_COMGR_REDIRECT_LOGS=%t.warning.log \
// RUN:   logger-redirect %s 1.2 %t.warning.returned.log
// RUN: FileCheck --check-prefix=SUPPRESSED --implicit-check-not='amd_comgr_do_action:' \
// RUN:   %s < %t.warning.log
// RUN: FileCheck --check-prefix=SUPPRESSED --implicit-check-not='amd_comgr_do_action:' \
// RUN:   %s < %t.warning.returned.log
// RUN: env AMD_COMGR_LOG_LEVEL=1 AMD_COMGR_REDIRECT_LOGS=%t.error.log \
// RUN:   logger-redirect %s 1.2 %t.error.returned.log
// RUN: FileCheck --check-prefix=SUPPRESSED --implicit-check-not='amd_comgr_do_action:' \
// RUN:   %s < %t.error.log
// RUN: FileCheck --check-prefix=SUPPRESSED --implicit-check-not='amd_comgr_do_action:' \
// RUN:   %s < %t.error.returned.log
// SUPPRESSED: comgr-logger-integration-marker

// COM: Redirect open failure: when AMD_COMGR_REDIRECT_LOGS names an unopenable
// COM: destination, the diagnostic must reach the caller's returned comgr.log
// COM: unconditionally, even at level 0 where ordinary logs are suppressed.
// RUN: rm -rf %t.nodir
// RUN: env AMD_COMGR_LOG_LEVEL=0 AMD_COMGR_REDIRECT_LOGS=%t.nodir/redirect.log \
// RUN:   logger-redirect %s 1.2 %t.openfail.returned.log
// RUN: FileCheck --check-prefix=OPENFAIL %s < %t.openfail.returned.log
// OPENFAIL: unable to redirect log to file

#warning comgr-logger-integration-marker
void kernel add(__global float *A, __global float *B, __global float *C) {
    *C = *A + *B;
}
