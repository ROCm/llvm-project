# AMD Fork of The LLVM Compiler Infrastructure
#

The AMD fork aims to contain all of [upstream LLVM](https://github.com/llvm/llvm-project), and also includes several AMD-specific additions in the `llvm-project/amd` directory:

[![OpenSSF Scorecard](https://api.securityscorecards.dev/projects/github.com/llvm/llvm-project/badge)](https://securityscorecards.dev/viewer/?uri=github.com/llvm/llvm-project)
[![OpenSSF Best Practices](https://www.bestpractices.dev/projects/8273/badge)](https://www.bestpractices.dev/projects/8273)
[![libc++](https://github.com/llvm/llvm-project/actions/workflows/libcxx-pr-conformance-tests.yaml/badge.svg?branch=main&event=schedule)](https://github.com/llvm/llvm-project/actions/workflows/libcxx-pr-conformance-tests.yaml?query=event%3Aschedule)

- **amd/comgr** - The Code Object Manager API, designed to simplify linking, compiling, and inspecting code objects (code owner: [@lamb-j](https://www.github.com/lamb-j))
- **amd/device-libs** -The sources and CMake build system for a set of AMD-specific device-side language runtime libraries (code owner: [@b-sumner](https://www.github.com/b-sumner))
- **amd/hipcc** - A compiler driver utility that wraps clang and passes the appropriate include and library options for the target compiler and HIP infrastructure (code owner: [@david-salinas](https://www.github.com/david-salinas))
- **amd/sqtt-marker** - An LLVM pass plugin and C device header for inserting SQTT shaderdata markers

## Compatibility shims for the amd-staging upstream experiment

The compiler and runtimes use LLVM `0b5d7b5dae4f`, the last upstream revision
merged into `amd-staging` at `66c6a14cdddf`. This isolates the effect of
removing the staging patches. The ROCm projects under `amd/` and the ROCm CI
configuration come from that staging commit.
[LLVM baseline](https://github.com/llvm/llvm-project/commit/0b5d7b5dae4f2663fa716b5178f11a4e921a76c9) · [ROCm staging base](https://github.com/ROCm/llvm-project/commit/66c6a14cdddf67eea2b2ca92c3df78f6f41c696b)

### Shims carried on the branch

| Compatibility requirement | Implementation | Verification |
| --- | --- | --- |
| AMD driver names | `CLANG_ENABLE_AMDCLANG` builds the staging `amdllvm` driver. It dispatches `amdclang`, `amdclang++`, `amdclang-cl`, `amdclang-cpp`, `amdclang-<major>`, `amdlld`, and `amdflang` to the corresponding tool in the same directory. | Build `amdllvm` and `clang`, then run `bin/amdclang++ --version`. The `amdllvm` install component supplies all seven aliases. |
| External SPIR-V translator | Upstream Clang looks for `llvm-spirv`. When the ROCm fork builds `amd-llvm-spirv`, LLVM also exposes it as `llvm-spirv`. TheRock's tools distribution includes both names, and the ROCm SPIR-V workflows build the alias. | Build `llvm-spirv`. Compile an OpenCL kernel with `clang --target=spirv64-amd-amdhsa -no-use-spirv-backend kernel.cl -o kernel.spv`, then translate it back with `llvm-spirv -r kernel.spv -o kernel.bc`. |
| Device libraries for `gfx13-generic` | The OCLC build supplies the missing `oclc_isa_version_13-generic.bc` with ISA version `13100`. The device-library map covers all 62 canonical AMDGCN processors enumerated by upstream LLVM and Comgr at this baseline. | Comgr's `device-lib-linking-dashed-isa.cl` links OpenCL against the device libraries and checks the ISA constant in the output. |
| Comgr embedded headers | The `.incbin` path includes the resource group in each symbol name. Clang's builtin `stddef.h` and the libc++ wrapper previously resolved to the same bytes, which broke HIP compilation with system C++ headers. | With `COMGR_USE_INCBIN=ON`, run the Comgr lit tests `clang-resource-dir.hip`, `compile-hip-system-libcxx.hip`, and `compile-hip-system-libstdcxx.hip`. |

The Comgr cache tests identify each unbundled GPU module by its target triple.
Upstream can omit the per-function `target-cpu` attribute. The resource-directory
test accepts a detected install prefix and checks that Clang searches the same
directory that Comgr populated.

### Observed downstream breaks

- **hipBLASLt on gfx1201.** With Tensile's `+real-true16` setting, 17 of 35
  hand-written gfx1201 kernels failed to assemble, all under `CustomKernels/vllm`.
  All 204 gfx1150 and all 204 gfx1151 kernels tested assembled. For example,
  `v_cvt_f32_f16_e32 v1, v43` fails and `v_cvt_f32_f16_e32 v1, v43.l`
  assembles. This branch keeps the upstream assembler behavior. The source
  under test is the rocm-libraries revision pinned by TheRock `24be1800052d`.
  [Failing instruction](https://github.com/ROCm/rocm-libraries/blob/0e3ed5a9a18a7afa2183ab9ca0e1618cb64b1b9a/projects/hipblaslt/tensilelite/tensilelite/CustomKernels/vllm/wvSplitKQ_vllm_f8_f16_tn_n1_y1u4_gfx1201.s#L243) · [Tensile assembler flags](https://github.com/ROCm/rocm-libraries/blob/0e3ed5a9a18a7afa2183ab9ca0e1618cb64b1b9a/projects/hipblaslt/tensilelite/tensilelite/Toolchain/Component.py#L334-L336) · [Staging revert](https://github.com/ROCm/llvm-project/commit/b7a2f1892263)
- **AMDGPU object linking.** The assembler rejects the staging
  `.amdgpu_occupancy` directive in the wave-size mismatch test. For HIP
  relocatable device code with LTO disabled, the driver also omits staging's
  `-amdgpu-enable-object-linking` option. A two-file HIP program with a
  cross-file device call still linked and returned the expected value on
  gfx1030 with full LTO, ThinLTO, and LTO disabled.
  [Staging object-linking test](https://github.com/ROCm/llvm-project/blob/66c6a14cdddf67eea2b2ca92c3df78f6f41c696b/lld/test/ELF/amdgpu-object-linking-err.s)
- **GPU sanitizers.** Upstream Clang rejects the staging driver option
  `-fsanitize=readdress`. GPU sanitizer runtime and reporting coverage
  requires a separate build.

### Validation scope

- On Linux, the branch built Clang, LLD, the ROCm translator, device libraries,
  and Comgr. An OpenCL kernel round-tripped through the external translator
  with its kernel entry point and store intact. TheRock's LLVM distribution
  targets were configured. The translator used for these checks was
  [ROCm/SPIRV-LLVM-Translator at 48059b084adf](https://github.com/ROCm/SPIRV-LLVM-Translator/commit/48059b084adfae6bc04c45ce8196968d16f77cd7).
- Comgr passed 60 unit tests, 32 CTest cases, and 45 lit tests. Six lit tests
  were unsupported in this configuration.
- A HIP kernel compiled with the branch compiler and device libraries ran on
  gfx1030 with the ROCm 7.2 runtime and copied `42` back to the host. A
  separate local ROCm 7.14 installation segfaulted with both the branch
  compiler and its own compiler. The pinned rocWMMA `simple_sgemm.cpp`
  sample passed a gfx942 syntax check.
- Full ROCm builds, Windows, heterogeneous debugging, OpenMP tooling, and
  Flang offload remain untested. Staging's previous reverts identify additional
  consumers to exercise, including rocprofiler-sdk, Composable Kernel, and
  libhipcxx.
  [Staging revert list](https://github.com/ROCm/llvm-project/blob/66c6a14cdddf67eea2b2ca92c3df78f6f41c696b/revert_patches.txt) · [libhipcxx revert](https://github.com/ROCm/llvm-project/commit/164abfc7fe8a7ec099e57e307c3c51914a72e129)

To inspect the compiler-side shims against the LLVM baseline, run
`git diff 0b5d7b5dae4f HEAD -- clang llvm lld compiler-rt flang flang-rt openmp offload`.
