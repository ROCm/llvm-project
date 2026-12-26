// Check that the debug info of a managed variable describes the managed memory
// allocated by the runtime, not the global holding the initial value.

// RUN: %clang_cc1 -triple amdgcn-amd-amdhsa -x hip -fcuda-is-device -emit-llvm \
// RUN:   -debug-info-kind=limited -gheterogeneous-dwarf -o - %s \
// RUN:   | FileCheck --check-prefixes=CHECK,DEV,HET-DEV %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -x hip -emit-llvm \
// RUN:   -debug-info-kind=limited -gheterogeneous-dwarf -o - %s \
// RUN:   | FileCheck --check-prefixes=CHECK,HOST,HET-HOST %s
// RUN: %clang_cc1 -triple amdgcn-amd-amdhsa -x hip -fcuda-is-device -emit-llvm \
// RUN:   -debug-info-kind=limited -o - %s \
// RUN:   | FileCheck --check-prefixes=CHECK,DEV,STD-DEV %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -x hip -emit-llvm \
// RUN:   -debug-info-kind=limited -o - %s \
// RUN:   | FileCheck --check-prefixes=CHECK,HOST,STD-HOST %s

#define __device__ __attribute__((device))
#define __managed__ __attribute__((managed))

// DEV-DAG: @m.managed = addrspace(1) externally_initialized global i64 1111, align 8{{$}}
// DEV-DAG: @m = addrspace(1) externally_initialized global ptr addrspace(1) null, !dbg [[GVE:![0-9]+]]
// HOST-DAG: @m.managed = internal global i64 1111, align 8{{$}}
// HOST-DAG: @m = internal externally_initialized global ptr null, !dbg [[GVE:![0-9]+]]
__managed__ long m = 1111;

__device__ __attribute__((host)) void f() { m = 231; }

// CHECK-DAG: !DICompileUnit({{.*}}globals: [[GLOBALS:![0-9]+]]
// CHECK-DAG: [[GLOBALS]] = !{[[GVE]]}
// HET-DEV-DAG: [[GVE]] = !DIGlobalVariableExpression(var: [[VAR:![0-9]+]], expr: !DIExpression(DIOpArg(0, ptr addrspace(1)), DIOpDeref(ptr addrspace(1)), DIOpDeref(i64)))
// HET-HOST-DAG: [[GVE]] = !DIGlobalVariableExpression(var: [[VAR:![0-9]+]], expr: !DIExpression(DIOpArg(0, ptr), DIOpDeref(ptr), DIOpDeref(i64)))
// STD-DEV-DAG: [[GVE]] = !DIGlobalVariableExpression(var: [[VAR:![0-9]+]], expr: !DIExpression(DW_OP_deref, DW_OP_constu, 1, DW_OP_swap, DW_OP_xderef))
// STD-HOST-DAG: [[GVE]] = !DIGlobalVariableExpression(var: [[VAR:![0-9]+]], expr: !DIExpression(DW_OP_deref))
// CHECK-DAG: [[VAR]] = distinct !DIGlobalVariable(name: "m"
