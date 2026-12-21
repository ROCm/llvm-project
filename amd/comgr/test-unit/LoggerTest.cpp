//===- LoggerTest.cpp - Unit tests for the global Comgr Logger ------------===//
//
// Part of Comgr, under the Apache License v2.0 with LLVM Exceptions. See
// amd/comgr/LICENSE.TXT in this repository for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "comgr-logger.h"
#include "gtest/gtest.h"

#include "llvm/Support/FileSystem.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Process.h"
#include "llvm/Support/Threading.h"
#include "llvm/Support/raw_ostream.h"

#include <atomic>
#include <cstdlib>
#include <string>
#include <thread>
#include <vector>

using namespace COMGR;
using llvm::raw_string_ostream;
using llvm::StringRef;

namespace {

// -- isEnabled / level filtering ---------------------------------------------
//
// LogLevel ranges None..Trace (higher is more verbose). A message is emitted
// when its severity is not None and does not exceed the configured level.

TEST(Logger, ZeroLevelDisablesEverything) {
  Logger Log(LogLevel::None, nullptr);
  EXPECT_FALSE(Log.isEnabled(LogLevel::Error));
  EXPECT_FALSE(Log.isEnabled(LogLevel::Warning));
  EXPECT_FALSE(Log.isEnabled(LogLevel::Debug));
}

TEST(Logger, LevelEnablesSeveritiesUpToItself) {
  Logger Log(LogLevel::Warning, nullptr);
  EXPECT_TRUE(Log.isEnabled(LogLevel::Error));
  EXPECT_TRUE(Log.isEnabled(LogLevel::Warning));
  EXPECT_FALSE(Log.isEnabled(LogLevel::Info));
  EXPECT_FALSE(Log.isEnabled(LogLevel::Debug));
}

TEST(Logger, MaxLevelEnablesEverything) {
  Logger Log(LogLevel::Trace, nullptr);
  EXPECT_TRUE(Log.isEnabled(LogLevel::Error));
  EXPECT_TRUE(Log.isEnabled(LogLevel::Warning));
  EXPECT_TRUE(Log.isEnabled(LogLevel::Debug));
  EXPECT_TRUE(Log.isEnabled(LogLevel::Trace));
}

TEST(Logger, NeverEmitsZeroSeverity) {
  Logger Log(LogLevel::Debug, nullptr);
  // A severity of None must never pass the filter.
  EXPECT_FALSE(Log.isEnabled(LogLevel::None));
}

// -- parseLogLevel (AMD_COMGR_LOG_LEVEL mapping) -----------------------------

TEST(Logger, ParseLogLevelNumericValues) {
  EXPECT_EQ(env::parseLogLevel("0", false), LogLevel::None);
  EXPECT_EQ(env::parseLogLevel("2", false), LogLevel::Warning);
  EXPECT_EQ(env::parseLogLevel("4", false), LogLevel::Debug);
  EXPECT_EQ(env::parseLogLevel("5", false), LogLevel::Trace);
}

TEST(Logger, ParseLogLevelClampsAboveMax) {
  EXPECT_EQ(env::parseLogLevel("6", false), LogLevel::Trace);
  EXPECT_EQ(env::parseLogLevel("1000", false), LogLevel::Trace);
}

TEST(Logger, ParseLogLevelEmptyUsesVerboseFallback) {
  // Verbose logging alone selects Debug, without process and thread IDs.
  EXPECT_EQ(env::parseLogLevel("", false), LogLevel::Error);
  EXPECT_EQ(env::parseLogLevel("", true), LogLevel::Debug);
}

TEST(Logger, ParseLogLevelNonNumericUsesVerboseFallback) {
  // Non-integer falls back to the same default as an unset variable.
  EXPECT_EQ(env::parseLogLevel("foo", false), LogLevel::Error);
  EXPECT_EQ(env::parseLogLevel("bar", true), LogLevel::Debug);
}

TEST(Logger, ParseLogLevelNegativeAndInvalidFailSafely) {
  // Negative and malformed values fall back to the safe default rather than
  // wrapping around or yielding an out-of-range level.
  for (StringRef Bad : {"-1", "-1000", "12abc", "3.5", "0x4", " 4"}) {
    EXPECT_EQ(env::parseLogLevel(Bad, false), LogLevel::Error)
        << "input: " << Bad.str();
    EXPECT_EQ(env::parseLogLevel(Bad, true), LogLevel::Debug)
        << "input: " << Bad.str();
  }
}

TEST(Logger, ParseLogLevelExplicitWinsOverVerbose) {
  EXPECT_EQ(env::parseLogLevel("0", true), LogLevel::None);
  EXPECT_EQ(env::parseLogLevel("2", true), LogLevel::Warning);
  EXPECT_EQ(env::parseLogLevel("4", true), LogLevel::Debug);
  EXPECT_EQ(env::parseLogLevel("5", true), LogLevel::Trace);
}

// -- Sink output and prefixes ------------------------------------------------

TEST(Logger, EmitsPrefixedAndNewlineTerminated) {
  std::string Out;
  raw_string_ostream OS(Out);
  Logger Log(LogLevel::Debug, &OS);

  Log.emit(LogLevel::Error, "boom");
  Log.emit(LogLevel::Warning, "careful");
  Log.emit(LogLevel::Info, "fyi");
  Log.emit(LogLevel::Debug, "trace");
  OS.flush();

  EXPECT_EQ(Out, "comgr: boom\n"
                 "comgr: careful\n"
                 "comgr: fyi\n"
                 "comgr: trace\n");
}

TEST(Logger, TraceIncludesCallingProcessAndThread) {
  std::string Out;
  raw_string_ostream OS(Out);
  Logger Log(LogLevel::Trace, &OS);

  uint64_t ThreadId;
  std::thread Worker([&]() {
    ThreadId = llvm::get_threadid();
    Log.emit(LogLevel::Debug, "trace");
  });
  Worker.join();
  OS.flush();

  EXPECT_EQ(
      Out, "comgr: [pid=" + std::to_string(llvm::sys::Process::getProcessId()) +
               " tid=" + std::to_string(ThreadId) + "] trace\n");
}

TEST(Logger, SuppressedSeverityWritesNothing) {
  std::string Out;
  raw_string_ostream OS(Out);
  Logger Log(LogLevel::Error, &OS);

  Log.emit(LogLevel::Warning, "dropped");
  Log.emit(LogLevel::Info, "dropped");
  Log.emit(LogLevel::Debug, "dropped");
  OS.flush();

  EXPECT_TRUE(Out.empty());
}

TEST(Logger, NullSinkDoesNotCrash) {
  Logger Log(LogLevel::Debug, nullptr);
  Log.emit(LogLevel::Error, "no sink");
  SUCCEED();
}

// -- Capture scope -----------------------------------------------------------

TEST(Logger, CaptureScopeTeesEmittedMessages) {
  std::string SinkOut;
  raw_string_ostream SinkOS(SinkOut);
  Logger Log(LogLevel::Debug, &SinkOS);

  std::string CaptureOut;
  raw_string_ostream CaptureOS(CaptureOut);
  {
    LogCaptureScope Capture(CaptureOS);
    Log.emit(LogLevel::Error, "captured");
  }
  // Outside the scope, the capture stream is detached.
  Log.emit(LogLevel::Error, "not captured");

  SinkOS.flush();
  CaptureOS.flush();

  EXPECT_EQ(SinkOut, "comgr: captured\ncomgr: not captured\n");
  EXPECT_EQ(CaptureOut, "comgr: captured\n");
}

TEST(Logger, CaptureScopeRestoresPreviousOnExit) {
  Logger Log(LogLevel::Debug, nullptr);

  std::string OuterOut;
  raw_string_ostream OuterOS(OuterOut);
  std::string InnerOut;
  raw_string_ostream InnerOS(InnerOut);

  {
    LogCaptureScope Outer(OuterOS);
    {
      LogCaptureScope Inner(InnerOS);
      Log.emit(LogLevel::Info, "inner");
    }
    Log.emit(LogLevel::Info, "outer");
  }
  Log.emit(LogLevel::Info, "none");

  OuterOS.flush();
  InnerOS.flush();

  EXPECT_EQ(InnerOut, "comgr: inner\n");
  EXPECT_EQ(OuterOut, "comgr: outer\n");
  EXPECT_EQ(getThreadCaptureStream(), nullptr);
}

TEST(Logger, CaptureRespectsLevelFilter) {
  Logger Log(LogLevel::Error, nullptr);
  std::string CaptureOut;
  raw_string_ostream CaptureOS(CaptureOut);
  {
    LogCaptureScope Capture(CaptureOS);
    Log.emit(LogLevel::Debug, "filtered");
    Log.emit(LogLevel::Error, "kept");
  }
  CaptureOS.flush();
  EXPECT_EQ(CaptureOut, "comgr: kept\n");
}

// -- Thread safety -----------------------------------------------------------

TEST(Logger, ConcurrentEmitsAreNotInterleaved) {
  std::string Out;
  raw_string_ostream OS(Out);
  Logger Log(LogLevel::Debug, &OS);

  static constexpr int NumThreads = 8;
  static constexpr int PerThread = 200;
  std::vector<std::thread> Threads;
  for (int T = 0; T < NumThreads; ++T) {
    Threads.emplace_back([&Log]() {
      for (int I = 0; I < PerThread; ++I)
        Log.emit(LogLevel::Error, "line");
    });
  }
  for (std::thread &Th : Threads)
    Th.join();
  OS.flush();

  // Each write is atomic under the mutex, so every line is intact and the
  // total count must match.
  int Lines = 0;
  StringRef Remaining(Out);
  while (!Remaining.empty()) {
    std::pair<StringRef, StringRef> Split = Remaining.split('\n');
    if (Split.first.empty() && Split.second.empty())
      break;
    if (!Split.first.empty()) {
      EXPECT_EQ(Split.first, "comgr: line");
      ++Lines;
    }
    Remaining = Split.second;
  }
  EXPECT_EQ(Lines, NumThreads * PerThread);
}

TEST(Logger, ConcurrentEmitAndSinkWritesAreSerialized) {
  // emit() and writeToSink() share the mutex, so a TeeStream teeing compiler
  // diagnostics into the sink cannot interleave with a concurrent emit().
  // Drive both against one sink and require every chunk to land intact.
  std::string Out;
  raw_string_ostream OS(Out);
  Logger Log(LogLevel::Debug, &OS);

  static constexpr int NumThreads = 8;
  static constexpr int PerThread = 200;
  std::vector<std::thread> Threads;
  for (int T = 0; T < NumThreads; ++T) {
    Threads.emplace_back([&Log]() {
      for (int I = 0; I < PerThread; ++I)
        Log.emit(LogLevel::Error, "line");
    });
    // writeToSink writes verbatim, so the payload carries its own newline.
    Threads.emplace_back([&Log]() {
      for (int I = 0; I < PerThread; ++I)
        Log.writeToSink("tee\n");
    });
  }
  for (std::thread &Th : Threads)
    Th.join();
  OS.flush();

  // Each emit() and writeToSink() is atomic, so every line is one intact
  // chunk and both counts must match.
  int EmitLines = 0;
  int TeeLines = 0;
  StringRef Remaining(Out);
  while (!Remaining.empty()) {
    std::pair<StringRef, StringRef> Split = Remaining.split('\n');
    if (Split.first.empty() && Split.second.empty())
      break;
    if (!Split.first.empty()) {
      EXPECT_TRUE(Split.first == "comgr: line" || Split.first == "tee")
          << "torn chunk: " << Split.first.str();
      if (Split.first == "comgr: line")
        ++EmitLines;
      else if (Split.first == "tee")
        ++TeeLines;
    }
    Remaining = Split.second;
  }
  EXPECT_EQ(EmitLines, NumThreads * PerThread);
  EXPECT_EQ(TeeLines, NumThreads * PerThread);
}

// -- Capture streams are per-thread ------------------------------------------

TEST(Logger, CaptureStreamIsThreadLocal) {
  Logger Log(LogLevel::Debug, nullptr);

  std::string MainOut;
  raw_string_ostream MainOS(MainOut);
  LogCaptureScope MainCapture(MainOS);

  std::atomic<llvm::raw_ostream *> SeenOnOtherThread{&MainOS};
  std::thread Other([&]() {
    // No capture installed on this thread; it must not see the main thread's.
    SeenOnOtherThread = getThreadCaptureStream();
    Log.emit(LogLevel::Error, "other-thread");
  });
  Other.join();

  Log.emit(LogLevel::Error, "main-thread");
  MainOS.flush();

  EXPECT_EQ(SeenOnOtherThread.load(), nullptr);
  EXPECT_EQ(MainOut, "comgr: main-thread\n");
}

// -- File redirection --------------------------------------------------------

TEST(Logger, RedirectToFileWritesEmittedMessages) {
  llvm::SmallString<128> Path;
  ASSERT_FALSE(llvm::sys::fs::createTemporaryFile("comgr-logger", "log", Path));

  {
    Logger Log(LogLevel::Error, StringRef(Path));

    EXPECT_TRUE(Log.hasSink());
    EXPECT_TRUE(Log.getSinkError().empty());
    EXPECT_EQ(Log.getRedirectFilename(), StringRef(Path));

    Log.emit(LogLevel::Error, "redirected message");
    // Suppressed severities (above the resolved level) write nothing.
    Log.emit(LogLevel::None, "should not appear");
  }

  llvm::ErrorOr<std::unique_ptr<llvm::MemoryBuffer>> Buf =
      llvm::MemoryBuffer::getFile(Path);
  ASSERT_TRUE(static_cast<bool>(Buf));
  EXPECT_EQ((*Buf)->getBuffer(), "comgr: redirected message\n");

  llvm::sys::fs::remove(Path);
}

TEST(Logger, RedirectOpenFailureIsRecorded) {
  Logger Log(LogLevel::None,
             "comgr_logger_nonexistent_dir_a1b2c3/redirect.log");

  EXPECT_FALSE(Log.hasSink());
  EXPECT_FALSE(Log.getSinkError().empty());
  EXPECT_NE(Log.getSinkError().find("unable to redirect log to file"),
            StringRef::npos);
}

TEST(Logger, RedirectToPerThreadFiles) {
  // The environment is cached, so only this test uses getLogger().
  llvm::SmallString<128> Dir;
  ASSERT_FALSE(llvm::sys::fs::createUniqueDirectory("comgr-logs", Dir));
  std::string Base = (Dir + "/log").str();
#ifdef _WIN32
  ASSERT_EQ(_putenv_s("AMD_COMGR_REDIRECT_LOGS", Base.c_str()), 0);
  ASSERT_EQ(_putenv_s("AMD_COMGR_REDIRECT_LOGS_PER_THREAD", "1"), 0);
#else
  ASSERT_EQ(setenv("AMD_COMGR_REDIRECT_LOGS", Base.c_str(), 1), 0);
  ASSERT_EQ(setenv("AMD_COMGR_REDIRECT_LOGS_PER_THREAD", "1", 1), 0);
#endif

  std::string Paths[2];
  auto Write = [&](unsigned Index) {
    Paths[Index] = Base + "." +
                   std::to_string(llvm::sys::Process::getProcessId()) + "." +
                   std::to_string(llvm::get_threadid());
    getLogger().writeToSink(std::to_string(Index));
    getLogger().sinkFlush();
  };
  std::thread First(Write, 0);
  std::thread Second(Write, 1);
  First.join();
  Second.join();

  EXPECT_FALSE(llvm::sys::fs::exists(Base));
  for (unsigned I = 0; I < 2; ++I) {
    llvm::ErrorOr<std::unique_ptr<llvm::MemoryBuffer>> Buf =
        llvm::MemoryBuffer::getFile(Paths[I]);
    ASSERT_TRUE(static_cast<bool>(Buf)) << Paths[I];
    EXPECT_EQ((*Buf)->getBuffer(), std::to_string(I));
  }
  EXPECT_FALSE(llvm::sys::fs::remove_directories(Dir));
}

} // namespace
