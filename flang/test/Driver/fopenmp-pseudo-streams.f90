! Check that -fopenmp-pseudo-streams is passed to the frontend, and that
! -fno-openmp-pseudo-streams cancels it.

! RUN: %flang -### %s -o %t 2>&1 -fopenmp --offload-arch=gfx90a \
! RUN:   --target=x86_64-unknown-linux-gnu -nogpulib -fopenmp-pseudo-streams \
! RUN:   | FileCheck %s --check-prefix=ON
! ON: "{{[^"]*}}flang{{[^"]*}}" "-fc1" "-triple" "x86_64{{.*}}" {{.*}} "-fopenmp-pseudo-streams"

! RUN: %flang -### %s -o %t 2>&1 -fopenmp --offload-arch=gfx90a \
! RUN:   --target=x86_64-unknown-linux-gnu -nogpulib -fopenmp-pseudo-streams \
! RUN:   -fno-openmp-pseudo-streams | FileCheck %s --check-prefix=OFF
! RUN: %flang -### %s -o %t 2>&1 -fopenmp --offload-arch=gfx90a \
! RUN:   --target=x86_64-unknown-linux-gnu -nogpulib \
! RUN:   | FileCheck %s --check-prefix=OFF
! OFF-NOT: "-fopenmp-pseudo-streams"

program p
end program
