#include "InstrProfilingPort.h"

#undef COMPILER_RT_ALLOCA
#define COMPILER_RT_ALLOCA(Bytes)                                              \
  __builtin_memset(__builtin_alloca(Bytes), '/', (Bytes))

#undef _DEFAULT_SOURCE
#include "InstrProfilingFile.c"
