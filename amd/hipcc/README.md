# HIP compiler driver (hipcc)

> [!WARNING]
> **`hipcc` and `hipconfig` are legacy tools. New and existing projects should
> migrate away from them.**
>
> - Compile HIP code with `amdclang++` directly.
> - In CMake projects, use native HIP language support
>   (`enable_language(HIP)` and `find_package(hip CONFIG)`) instead of
>   `hipcc`, `hipconfig`, or the legacy `FindHIP` module.
>
> See the [hipcc and hipconfig migration guide](docs/migration.rst) for
> step-by-step instructions and flag equivalents.

## Table of Contents

<!-- toc -->

- [hipcc](#hipcc)
  - [Building](#building)
  - [Documentation](#documentation)
  - [Environment variables](#environment-variables)
  - [Usage](#usage)
  - [Testing](#testing)

<!-- tocstop -->

## hipcc

`hipcc` is a compiler driver that calls `clang++` (AMD) or `nvcc` (NVIDIA),
depending on the platform, and adds HIP-specific options before invoking it.
On AMD, these include `-x hip` for HIP source files, `--offload-arch` for the
GPUs detected on the build machine when no target is given, a default `-O3`
optimization level, and the flags needed to link the HIP runtime. `clang++`
locates the HIP headers and device libraries on its own.

`hipcc` passes all other options through to the underlying compiler. Tools
calling `hipcc` must ensure the options are appropriate for that compiler.

### Building

Building on Linux:

```bash
mkdir build
cd build

cmake ..

make -j4
```

The `hipcc` and `hipconfig` executables are created in the current build
folder. You may also create installable packages with:

```bash
make package
```

### Documentation

The published documentation is available at
[HIPCC](https://rocm.docs.amd.com/projects/HIPCC/en/latest/index.html) in an
organized, easy-to-read format, with search and a table of contents. The
documentation source files reside in the `amd/hipcc/docs` folder of this
repository. As with all ROCm projects, the documentation is open source. For
more information on contributing to the documentation, see
[Contribute to ROCm documentation](https://rocm.docs.amd.com/en/latest/contribute/contributing.html).

Run the steps below to build documentation locally.

```shell
cd docs

pip3 install -r sphinx/requirements.txt

python3 -m sphinx -T -E -b html -d _build/doctrees -D language=en . _build/html
```

### Environment variables

The environment variable `HIP_PLATFORM` may be used to select the platform:

- `HIP_PLATFORM=amd` or `HIP_PLATFORM=nvidia`.
- If `HIP_PLATFORM` is not set, `hipcc` first checks whether the AMD
  `clang++` can be run, then whether `nvcc` can be run. If neither is found,
  it defaults to AMD.

See [docs/env.rst](docs/env.rst) for the full list of environment variables
that control `hipcc` and `hipconfig`.

### Usage

To use the newly built executables from the build folder, use `./` in front
of the executable name. For example:

```shell
./hipconfig --help
./hipcc --help
./hipcc --version
./hipconfig --full
```

### Testing

`hipcc` and `hipconfig` are tested by building and running the HIP tests in
[rocm-systems/projects/hip-tests](https://github.com/ROCm/rocm-systems/tree/develop/projects/hip-tests).
