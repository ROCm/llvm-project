//===- time-stat.h - Timing statistics ------------------------------------===//
//
// Part of Comgr, under the Apache License v2.0 with LLVM Exceptions. See
// amd/comgr/LICENSE.TXT in this repository for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef AMD_COMGR_TIME_STAT_H
#define AMD_COMGR_TIME_STAT_H

#include "comgr-env.h"
#include "comgr-logger.h"
#include "perf-timer.h"
#include "ts-interface.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/Format.h"
#include "llvm/Support/raw_ostream.h"

#include "amd_comgr.h"
#include <algorithm>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <string>

#ifndef _WIN32
#include <cerrno>
#include <fcntl.h>
#include <unistd.h>
#endif

namespace COMGR {
namespace TimeStatistics {

struct ProfileData {
  double TimeTaken = 0.0;
  int Counter = 0;
  // Extra columns produced by batch-merged callers (mergeStats). Defaulted so
  // ProfilePoint-based callers, which only record wall time, are unaffected.
  uint64_t Patches = 0;
  double MinTime = std::numeric_limits<double>::max();
  double MaxTime = 0.0;
};

class PerfStats {
  std::unique_ptr<llvm::raw_fd_ostream> File;
  PerfTimer PT;

  // Guards ProfileDataMap so addToStats / mergeStats / dumpPerfStats are safe
  // under concurrent Comgr calls.
  std::mutex Mtx;
  llvm::StringMap<ProfileData> ProfileDataMap;

public:
  bool init() {
    if (!PT.init())
      return false;

    std::string LogFile = "PerfStatsLog.txt";
    bool Append = false;
    if (env::getRedirectLogs()) {
      Logger &Log = getLogger();
      if (!Log.hasSink()) {
        llvm::errs() << "comgr: " << Log.getSinkError() << '\n';
        return false;
      }
      // Stream redirects use the logger directly. For a named file, keep
      // O_NOFOLLOW and append after any diagnostics written by the logger.
      if (Log.getRedirectFilename().empty())
        return true;
      LogFile = Log.getRedirectFilename().str();
      Append = true;
    }

    std::error_code EC;
#ifndef _WIN32
    // Open with O_NOFOLLOW so a symlink pre-planted at the log path is not
    // followed. The path may be caller-influenced (AMD_COMGR_REDIRECT_LOGS) or
    // default to a CWD-relative file, so refuse to write through a symlink.
    // The mode matches raw_fd_ostream's default (all_read | all_write); the
    // process umask applies as usual.
    int Flags = O_WRONLY | O_CREAT | O_NOFOLLOW | (Append ? O_APPEND : O_TRUNC);
    int FD = ::open(LogFile.c_str(), Flags,
                    llvm::sys::fs::all_read | llvm::sys::fs::all_write);
    if (FD < 0) {
      EC = std::error_code(errno, std::generic_category());
    } else {
      File.reset(new (std::nothrow)
                     llvm::raw_fd_ostream(FD, /*shouldClose=*/true));
      if (!File) {
        ::close(FD);
        EC = std::make_error_code(std::errc::not_enough_memory);
      }
    }
#else
    llvm::sys::fs::OpenFlags Flags = llvm::sys::fs::OF_Text;
    if (Append)
      Flags |= llvm::sys::fs::OF_Append;
    File.reset(new (std::nothrow) llvm::raw_fd_ostream(LogFile, EC, Flags));
    if (!EC && !File)
      EC = std::make_error_code(std::errc::not_enough_memory);
#endif
    if (EC) {
      std::cerr << "Failed to open log file " << LogFile << " for perf stats "
                << EC.message() << "\n ";
      return false;
    }
    return true;
  }

  double getCurrentTime() { return PT.getCurrentTime(); }

  void addToStats(llvm::StringRef Name, double TimeTaken) {
    std::lock_guard<std::mutex> Lock(Mtx);
    ProfileData &D = ProfileDataMap[Name];
    D.TimeTaken += TimeTaken;
    D.Counter++;
    D.MinTime = std::min(D.MinTime, TimeTaken);
    D.MaxTime = std::max(D.MaxTime, TimeTaken);
  }

  // Fold many pre-aggregated rows in under a single lock so hot-path producers
  // can accumulate lock-free and merge once.
  void mergeStats(llvm::ArrayRef<PerfStatRecord> Records) {
    std::lock_guard<std::mutex> Lock(Mtx);
    for (const PerfStatRecord &R : Records) {
      ProfileData &D = ProfileDataMap[R.Name];
      D.TimeTaken += R.TimeTaken;
      D.Counter += static_cast<int>(R.Calls);
      D.Patches += R.Patches;
      if (R.Calls) {
        D.MinTime = std::min(D.MinTime, R.MinTime);
        D.MaxTime = std::max(D.MaxTime, R.MaxTime);
      }
    }
  }

  void dumpPerfStats() {
    std::lock_guard<std::mutex> Lock(Mtx);
    llvm::StringRef Unit = env::getTimeStatisticsGranularity();
    llvm::SmallString<1024> Buffer;
    llvm::raw_svector_ostream OS(Buffer);
    for (const auto &Item : ProfileDataMap) {
      const ProfileData &D = Item.getValue();
      const double MinT =
          D.MinTime == std::numeric_limits<double>::max() ? 0.0 : D.MinTime;
      // Keep the granularity unit last so existing consumers that anchor on it
      // (e.g. the time-statistics.cl "grep 'ms$'" check) still match; the extra
      // columns are inserted before it.
      OS << llvm::format("%-50s", Item.getKey().str().c_str())
         << llvm::format("%6d", D.Counter) << " calls "
         << llvm::format("%10.4f", D.TimeTaken)
         << llvm::format("  min %10.4f  max %10.4f  patches %6llu", MinT,
                         D.MaxTime, static_cast<unsigned long long>(D.Patches))
         << " " << Unit << "\n";
    }
    if (File) {
      *File << Buffer;
    } else {
      getLogger().writeToSink(Buffer);
      getLogger().sinkFlush();
    }
  }

  // Snapshot an aggregated row by name for unit tests; returns a zeroed
  // ProfileData when the row is absent. Locks like the other accessors.
  ProfileData lookupForTest(llvm::StringRef Name) {
    std::lock_guard<std::mutex> Lock(Mtx);
    return ProfileDataMap.lookup(Name);
  }
};

} // namespace TimeStatistics
} // namespace COMGR

#endif // AMD_COMGR_TIME_STAT_H
