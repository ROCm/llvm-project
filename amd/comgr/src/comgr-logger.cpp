//===- comgr-logger.cpp - Global Comgr logging facility -------------------===//
//
// Part of Comgr, under the Apache License v2.0 with LLVM Exceptions. See
// amd/comgr/LICENSE.TXT in this repository for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// This file implements COMGR::Logger. See comgr-logger.h for the design.
///
//===----------------------------------------------------------------------===//

#include "comgr-logger.h"
#include "comgr-env.h"

#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/Process.h"
#include "llvm/Support/Threading.h"

using namespace llvm;

namespace COMGR {

namespace {

// Per-thread so a captured Action on one thread does not collect log output
// emitted by an unrelated API on another thread.
thread_local raw_ostream *ThreadCaptureStream = nullptr;

} // namespace

Logger::Logger() : Level(env::resolveLogLevel()), Sink(nullptr) {
  std::optional<StringRef> RedirectLogs = env::getRedirectLogs();
  if (RedirectLogs)
    openSink(*RedirectLogs);
}

Logger::Logger(LogLevel Level, raw_ostream *Sink) : Level(Level), Sink(Sink) {}

Logger::Logger(LogLevel Level, StringRef RedirectTarget)
    : Level(Level), Sink(nullptr) {
  openSink(RedirectTarget);
}

static raw_ostream *getRedirectStream(StringRef Target) {
  if (Target == "stdout" || Target == "-")
    return &outs();
  if (Target == "stderr")
    return &errs();
  return nullptr;
}

void Logger::openSink(StringRef RedirectLog) {
  Sink = getRedirectStream(RedirectLog);
  if (!Sink) {
    std::error_code EC;
    SinkFile = std::make_unique<raw_fd_ostream>(
        RedirectLog, EC, sys::fs::OF_Text | sys::fs::OF_Append);
    if (EC) {
      SinkFile.reset();
      // Record rather than print: the action layer surfaces this into the
      // returned comgr.log via getSinkError().
      SinkError = (Twine("unable to redirect log to file '") + RedirectLog +
                   "': " + EC.message())
                      .str();
    } else {
      Sink = SinkFile.get();
      SinkFilename = RedirectLog.str();
    }
  }
}

void Logger::writeToSink(StringRef Data) {
  if (!Sink)
    return;

  std::scoped_lock<std::mutex> Lock(Mutex);
  *Sink << Data;
}

void Logger::sinkFlush() {
  if (!Sink)
    return;
  std::scoped_lock<std::mutex> Lock(Mutex);
  Sink->flush();
}

void Logger::emit(LogLevel Severity, const Twine &Message) {
  if (!isEnabled(Severity))
    return;

  SmallString<256> Buffer;
  raw_svector_ostream OS(Buffer);
  OS << "comgr: ";
  if (isEnabled(LogLevel::Trace)) {
    OS << "[pid=" << sys::Process::getProcessId() << " tid=" << get_threadid()
       << "] ";
  }
  OS << Message << '\n';

  std::scoped_lock<std::mutex> Lock(Mutex);

  raw_ostream *Capture = ThreadCaptureStream;
  if (Sink) {
    *Sink << Buffer;
    Sink->flush();
  }
  // Avoid double-emission if the capture stream aliases the sink.
  if (Capture && Capture != Sink) {
    *Capture << Buffer;
    Capture->flush();
  }
}

Logger &getLogger() {
  static const LogLevel Level = env::resolveLogLevel();
  static const std::optional<StringRef> Target = env::getRedirectLogs();
  if (Level == LogLevel::Trace && Target && !getRedirectStream(*Target)) {
    // A fork inherits the calling thread's logger, including its open file.
    thread_local std::optional<Logger> ThreadLogger;
    thread_local sys::Process::Pid Owner;
    sys::Process::Pid Pid = sys::Process::getProcessId();
    if (!ThreadLogger || Owner != Pid) {
      Owner = Pid;
      std::string Filename =
          (*Target + "." + Twine(Pid) + "." + Twine(get_threadid())).str();
      ThreadLogger.emplace(Level, Filename);
    }
    return *ThreadLogger;
  }

  static Logger TheLogger;
  return TheLogger;
}

raw_ostream *getThreadCaptureStream() { return ThreadCaptureStream; }

LogCaptureScope::LogCaptureScope(raw_ostream &OS)
    : Previous(ThreadCaptureStream) {
  ThreadCaptureStream = &OS;
}

LogCaptureScope::~LogCaptureScope() { ThreadCaptureStream = Previous; }

} // namespace COMGR
