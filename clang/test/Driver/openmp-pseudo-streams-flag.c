// REQUIRES: x86-registered-target, amdgpu-registered-target

// Not passed by default.
// RUN:   %clang -### -fopenmp=libomp -fopenmp-targets=amdgcn-amd-amdhsa -Xopenmp-target=amdgcn-amd-amdhsa -march=gfx90a -nogpulib %s 2>&1 \
// RUN:   | FileCheck -check-prefix=DEFAULT %s

// Passed through to -cc1 when requested.
// RUN:   %clang -### -fopenmp=libomp -fopenmp-targets=amdgcn-amd-amdhsa -Xopenmp-target=amdgcn-amd-amdhsa -march=gfx90a -nogpulib -fopenmp-pseudo-streams %s 2>&1 \
// RUN:   | FileCheck -check-prefix=ENABLE %s

// The last of the two wins.
// RUN:   %clang -### -fopenmp=libomp -fopenmp-targets=amdgcn-amd-amdhsa -Xopenmp-target=amdgcn-amd-amdhsa -march=gfx90a -nogpulib -fopenmp-pseudo-streams -fno-openmp-pseudo-streams %s 2>&1 \
// RUN:   | FileCheck -check-prefix=DEFAULT %s

// DEFAULT-NOT: {{"-f(no-)?openmp-pseudo-streams"}}

// ENABLE: "-cc1" "-triple" "x86_64{{.*}}" {{.*}}"-fopenmp-pseudo-streams"
