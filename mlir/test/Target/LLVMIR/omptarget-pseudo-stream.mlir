// RUN: mlir-translate -mlir-to-llvmir -split-input-file %s | FileCheck %s

// With omp.flags<pseudo_streams = true>, a 'nowait' standalone target data
// construct whose only dependence is depend(inout|out: x), for a local x or an
// internal global x that only such constructs and 'taskwait depend' name, is
// issued on the encountering task's pseudo-stream keyed by x, without a target
// task.

module attributes {omp.flags = #omp.flags<pseudo_streams = true>, omp.is_target_device = false, omp.target_triples = ["amdgcn-amd-amdhsa"]} {
  llvm.func @local_key(%x: !llvm.ptr) {
    %c1 = llvm.mlir.constant(1 : i64) : i64
    %d = llvm.alloca %c1 x i32 : (i64) -> !llvm.ptr
    %m0 = omp.map.info var_ptr(%x : !llvm.ptr, i32) map_clauses(to) capture(ByRef) name("x") -> !llvm.ptr
    omp.target_enter_data depend(taskdependout -> %d : !llvm.ptr) map_entries(%m0 : !llvm.ptr) nowait
    %m1 = omp.map.info var_ptr(%x : !llvm.ptr, i32) map_clauses(from) capture(ByRef) name("x") -> !llvm.ptr
    omp.target_update depend(taskdependinout -> %d : !llvm.ptr) map_entries(%m1 : !llvm.ptr) nowait
    %m2 = omp.map.info var_ptr(%x : !llvm.ptr, i32) map_clauses(release) capture(ByRef) name("x") -> !llvm.ptr
    omp.target_exit_data depend(taskdependinout -> %d : !llvm.ptr) map_entries(%m2 : !llvm.ptr) nowait
    omp.taskwait depend(taskdependin -> %d : !llvm.ptr)
    llvm.return
  }

  llvm.mlir.global internal @saved() : i32 {
    %0 = llvm.mlir.constant(0 : i32) : i32
    llvm.return %0 : i32
  }
  llvm.func @save_key(%x: !llvm.ptr) {
    %d = llvm.mlir.addressof @saved : !llvm.ptr
    %m0 = omp.map.info var_ptr(%x : !llvm.ptr, i32) map_clauses(to) capture(ByRef) name("x") -> !llvm.ptr
    omp.target_update depend(taskdependinout -> %d : !llvm.ptr) map_entries(%m0 : !llvm.ptr) nowait
    llvm.return
  }

  llvm.mlir.global internal @escapes() : i32 {
    %0 = llvm.mlir.constant(0 : i32) : i32
    llvm.return %0 : i32
  }
  llvm.func @escapes_key(%x: !llvm.ptr) {
    %d = llvm.mlir.addressof @escapes : !llvm.ptr
    %m0 = omp.map.info var_ptr(%x : !llvm.ptr, i32) map_clauses(to) capture(ByRef) name("x") -> !llvm.ptr
    omp.target_update depend(taskdependinout -> %d : !llvm.ptr) map_entries(%m0 : !llvm.ptr) nowait
    llvm.return
  }
  llvm.func @escapes_elsewhere(%p: !llvm.ptr) {
    %d = llvm.mlir.addressof @escapes : !llvm.ptr
    llvm.store %d, %p : !llvm.ptr, !llvm.ptr
    llvm.return
  }

  // Each element of a local array names its own stream.
  llvm.func @element_keys(%x: !llvm.ptr, %j: i64) {
    %c4 = llvm.mlir.constant(4 : i64) : i64
    %q = llvm.alloca %c4 x i32 : (i64) -> !llvm.ptr
    %e = llvm.getelementptr %q[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    %m0 = omp.map.info var_ptr(%x : !llvm.ptr, i32) map_clauses(from) capture(ByRef) name("x") -> !llvm.ptr
    omp.target_update depend(taskdependinout -> %e : !llvm.ptr) map_entries(%m0 : !llvm.ptr) nowait
    omp.taskwait depend(taskdependin -> %e : !llvm.ptr)
    llvm.return
  }

  // Not if another element is read.
  llvm.func @element_read(%x: !llvm.ptr, %j: i64) -> i32 {
    %c4 = llvm.mlir.constant(4 : i64) : i64
    %c0 = llvm.mlir.constant(0 : i64) : i64
    %q = llvm.alloca %c4 x i32 : (i64) -> !llvm.ptr
    %e = llvm.getelementptr %q[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    %f = llvm.getelementptr %q[%c0] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    %m0 = omp.map.info var_ptr(%x : !llvm.ptr, i32) map_clauses(from) capture(ByRef) name("x") -> !llvm.ptr
    omp.target_update depend(taskdependinout -> %e : !llvm.ptr) map_entries(%m0 : !llvm.ptr) nowait
    %v = llvm.load %f : !llvm.ptr -> i32
    llvm.return %v : i32
  }

  llvm.func @in_dep(%x: !llvm.ptr) {
    %c1 = llvm.mlir.constant(1 : i64) : i64
    %d = llvm.alloca %c1 x i32 : (i64) -> !llvm.ptr
    %m0 = omp.map.info var_ptr(%x : !llvm.ptr, i32) map_clauses(to) capture(ByRef) name("x") -> !llvm.ptr
    omp.target_update depend(taskdependin -> %d : !llvm.ptr) map_entries(%m0 : !llvm.ptr) nowait
    llvm.return
  }
}

// CHECK-LABEL: define void @local_key(
// CHECK-NOT:     __kmpc_omp_target_task_alloc
// CHECK:         %[[D:.*]] = alloca i32
// CHECK:         call void @__tgt_target_data_begin_stream_mapper({{.*}}, ptr %[[D]])
// CHECK:         call void @__tgt_target_data_update_stream_mapper({{.*}}, ptr %[[D]])
// CHECK:         call void @__tgt_target_data_end_stream_mapper({{.*}}, ptr %[[D]])
// CHECK:         call void @__tgt_target_stream_wait(ptr {{.*}}, ptr %[[D]])
// CHECK:         call void @__kmpc_omp_taskwait_deps_51(

// CHECK-LABEL: define void @save_key(
// CHECK-NOT:     __kmpc_omp_target_task_alloc
// CHECK:         call void @__tgt_target_data_update_stream_mapper({{.*}}, ptr @saved)

// CHECK-LABEL: define void @escapes_key(
// CHECK-NOT:     __tgt_target_data_update_stream_mapper
// CHECK:         call ptr @__kmpc_omp_target_task_alloc(

// CHECK-LABEL: define void @element_keys(
// CHECK-NOT:     __kmpc_omp_target_task_alloc
// CHECK:         %[[Q:.*]] = alloca i32, i64 4
// CHECK:         %[[E:.*]] = getelementptr i32, ptr %[[Q]], i64 %1
// CHECK:         call void @__tgt_target_data_update_stream_mapper({{.*}}, ptr %[[E]])
// CHECK:         call void @__tgt_target_stream_wait(ptr {{.*}}, ptr %[[E]])

// CHECK-LABEL: define i32 @element_read(
// CHECK-NOT:     __tgt_target_data_update_stream_mapper
// CHECK:         call ptr @__kmpc_omp_target_task_alloc(

// CHECK-LABEL: define void @in_dep(
// CHECK-NOT:     __tgt_target_data_update_stream_mapper
// CHECK:         call ptr @__kmpc_omp_target_task_alloc(

// -----

// Without the flag, the constructs keep their target tasks.
module attributes {omp.is_target_device = false, omp.target_triples = ["amdgcn-amd-amdhsa"]} {
  llvm.func @flag_off(%x: !llvm.ptr) {
    %c1 = llvm.mlir.constant(1 : i64) : i64
    %d = llvm.alloca %c1 x i32 : (i64) -> !llvm.ptr
    %m0 = omp.map.info var_ptr(%x : !llvm.ptr, i32) map_clauses(to) capture(ByRef) name("x") -> !llvm.ptr
    omp.target_update depend(taskdependinout -> %d : !llvm.ptr) map_entries(%m0 : !llvm.ptr) nowait
    omp.taskwait depend(taskdependin -> %d : !llvm.ptr)
    llvm.return
  }
}

// CHECK-LABEL: define void @flag_off(
// CHECK-NOT:     _stream
// CHECK:         call ptr @__kmpc_omp_target_task_alloc(
// CHECK-NOT:     _stream
// CHECK:         call void @__kmpc_omp_taskwait_deps_51(
