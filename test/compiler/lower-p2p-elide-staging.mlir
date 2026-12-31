// P2P staging elision:
// - `@halo_loop_dynamic_i8`: an exclusive scf.for packing loop feeding a P2P
//   put with a dynamic byte-typed remote destination hoists the remote address
//   load ahead of the loop, selects remote vs local on 8-byte alignment, and
//   eliminates the 2048-element cooperative copy loop and 8-byte scalar loop.
// - `@single_block_aligned_f64`: a single-block vector store with a statically
//   aligned !tt.ptr<f64> remote destination writes directly to remote memory
//   with zero copy loops and zero fallback branches.
// - `@bailout_local_read`: when the local staging buffer is also read later,
//   the pass bails out and preserves the staged copy.
// - `@bailout_predicated`: when the put predicate is dynamic, the pass bails
//   out so a disabled put never writes remote memory.

module {
  // CHECK-LABEL: tt.func public @halo_loop_dynamic_i8
  // Remote address load is hoisted ahead of the packing loop, with alignment select:
  // CHECK: tt.load %{{.*}} : !tt.ptr<i64>
  // CHECK: arith.andi %{{.*}}, %c7_i64
  // CHECK: arith.select
  // CHECK: scf.for
  // CHECK: tt.store %{{.*}}, %{{.*}}, %{{.*}} : tensor<1024x!tt.ptr<f64>>
  // CHECK: ttg.barrier all
  // No cooperative i64 tensor copy loop and no 8-byte scalar loop:
  // CHECK-NOT: tensor<{{[0-9]+}}x!tt.ptr<i64>>
  // CHECK-NOT: step %c8_i32
  // CHECK: st.release.sys.global.L1::no_allocate.b64
  tt.func public @halo_loop_dynamic_i8(
      %endpoints: !tt.ptr<i64>, %arena_table: !tt.ptr<i64>,
      %arena: !tt.ptr<f64>, %lkey: i32, %w: !tt.ptr<f64>,
      %send_index: !tt.ptr<i64>, %peer: i64, %start: i64, %count: i64,
      %offset: i64, %epoch: i64) {
    %c0 = arith.constant 0 : i64
    %c1024 = arith.constant 1024 : i64
    %c2 = arith.constant 2 : i64
    %c1_i32 = arith.constant 1 : i32
    %c8 = arith.constant 8 : i64
    %c240 = arith.constant 240 : i32
    %c370 = arith.constant 370 : i32
    %cst0 = arith.constant dense<0> : tensor<1024xi64>
    %true = arith.constant true

    %s0 = tt.addptr %arena, %c240 : !tt.ptr<f64>, i32
    %out = tt.addptr %s0, %start : !tt.ptr<f64>, i64
    scf.for %j = %c0 to %count step %c1024 : i64 {
      %r = tt.make_range {end = 1024 : i32, start = 0 : i32} : tensor<1024xi32>
      %r64 = arith.extsi %r : tensor<1024xi32> to tensor<1024xi64>
      %js = tt.splat %j : i64 -> tensor<1024xi64>
      %k = arith.addi %js, %r64 : tensor<1024xi64>
      %cs = tt.splat %count : i64 -> tensor<1024xi64>
      %live = arith.cmpi slt, %k, %cs : tensor<1024xi64>
      %idx_base = tt.addptr %send_index, %start : !tt.ptr<i64>, i64
      %idx_s = tt.splat %idx_base : !tt.ptr<i64> -> tensor<1024x!tt.ptr<i64>>
      %idx_ptrs = tt.addptr %idx_s, %k : tensor<1024x!tt.ptr<i64>>, tensor<1024xi64>
      %rows = tt.load %idx_ptrs, %live, %cst0 : tensor<1024x!tt.ptr<i64>>
      %w_s = tt.splat %w : !tt.ptr<f64> -> tensor<1024x!tt.ptr<f64>>
      %w_ptrs = tt.addptr %w_s, %rows : tensor<1024x!tt.ptr<f64>>, tensor<1024xi64>
      %vals = tt.load %w_ptrs, %live : tensor<1024x!tt.ptr<f64>>
      %out_s = tt.splat %out : !tt.ptr<f64> -> tensor<1024x!tt.ptr<f64>>
      %out_ptrs = tt.addptr %out_s, %k : tensor<1024x!tt.ptr<f64>>, tensor<1024xi64>
      tt.store %out_ptrs, %vals, %live : tensor<1024x!tt.ptr<f64>>
    }

    %peer32 = arith.trunci %peer : i64 to i32
    %ep = aboleth.endpoint %endpoints[%peer32] : !tt.ptr<i64> -> !aboleth.endpoint
    %src_i8 = tt.bitcast %out : !tt.ptr<f64> -> !tt.ptr<i8>
    %row_off = arith.muli %peer, %c2 : i64
    %row_ptr = tt.addptr %arena_table, %row_off : !tt.ptr<i64>, i64
    %raddr = tt.load %row_ptr : !tt.ptr<i64>
    %rkey_ptr = tt.addptr %row_ptr, %c1_i32 : !tt.ptr<i64>, i32
    %rkey64 = tt.load %rkey_ptr : !tt.ptr<i64>
    %rkey = arith.trunci %rkey64 : i64 to i32
    %rbase_i8 = tt.int_to_ptr %raddr : i64 -> !tt.ptr<i8>
    %rbase_i64 = tt.int_to_ptr %raddr : i64 -> !tt.ptr<i64>
    %rdst = tt.addptr %rbase_i8, %offset : !tt.ptr<i8>, i64
    %bytes64 = arith.muli %count, %c8 : i64
    %bytes = arith.trunci %bytes64 : i64 to i32
    %rreg = aboleth.bind_remote_region %rdst, %rkey : (!tt.ptr<i8>, i32) -> !aboleth.remote_region
    %lreg = aboleth.bind_local_region %src_i8, %lkey : (!tt.ptr<i8>, i32) -> !aboleth.local_region
    %t = aboleth.put %ep, %rreg, %lreg, %bytes, %true : (!aboleth.endpoint, !aboleth.remote_region, !aboleth.local_region, i32, i1) -> !aboleth.token
    %flag_ptr = tt.addptr %rbase_i64, %c370 : !tt.ptr<i64>, i32
    %freg = aboleth.bind_remote_region %flag_ptr, %rkey : (!tt.ptr<i64>, i32) -> !aboleth.remote_region
    %s = aboleth.signal %ep, %freg, %epoch, %t : (!aboleth.endpoint, !aboleth.remote_region, i64, !aboleth.token) -> !aboleth.token
    aboleth.wait %s : !aboleth.token
    tt.return
  }

  // CHECK-LABEL: tt.func public @single_block_aligned_f64
  // Statically aligned !tt.ptr<f64> remote target: direct store, zero scf.if, zero copy loops!
  // CHECK: tt.splat %arg3 : !tt.ptr<f64>
  // CHECK: tt.store %{{.*}}, %{{.*}} : tensor<256x!tt.ptr<f64>>
  // CHECK: ttg.barrier all
  // CHECK-NOT: scf.if
  // CHECK-NOT: scf.for
  // CHECK: st.release.sys.global.L1::no_allocate.b64
  tt.func public @single_block_aligned_f64(
      %endpoints: !tt.ptr<i64>, %src: !tt.ptr<f64>, %lkey: i32,
      %remote_dst: !tt.ptr<f64>, %remote_flag: !tt.ptr<i64>, %rkey: i32,
      %epoch: i64) {
    %c0 = arith.constant 0 : i32
    %c2048 = arith.constant 2048 : i32
    %true = arith.constant true
    %cst = arith.constant dense<1.0> : tensor<256xf64>

    %r = tt.make_range {end = 256 : i32, start = 0 : i32} : tensor<256xi32>
    %sp = tt.splat %src : !tt.ptr<f64> -> tensor<256x!tt.ptr<f64>>
    %ptrs = tt.addptr %sp, %r : tensor<256x!tt.ptr<f64>>, tensor<256xi32>
    tt.store %ptrs, %cst : tensor<256x!tt.ptr<f64>>

    %ep = aboleth.endpoint %endpoints[%c0] : !tt.ptr<i64> -> !aboleth.endpoint
    %src_i8 = tt.bitcast %src : !tt.ptr<f64> -> !tt.ptr<i8>
    %lreg = aboleth.bind_local_region %src_i8, %lkey : (!tt.ptr<i8>, i32) -> !aboleth.local_region
    %rreg = aboleth.bind_remote_region %remote_dst, %rkey : (!tt.ptr<f64>, i32) -> !aboleth.remote_region
    %freg = aboleth.bind_remote_region %remote_flag, %rkey : (!tt.ptr<i64>, i32) -> !aboleth.remote_region
    %t = aboleth.put %ep, %rreg, %lreg, %c2048, %true : (!aboleth.endpoint, !aboleth.remote_region, !aboleth.local_region, i32, i1) -> !aboleth.token
    %s = aboleth.signal %ep, %freg, %epoch, %t : (!aboleth.endpoint, !aboleth.remote_region, i64, !aboleth.token) -> !aboleth.token
    aboleth.wait %s : !aboleth.token
    tt.return
  }

  // CHECK-LABEL: tt.func public @bailout_local_read
  // Local staging buffer is read by another load -> must keep staged copy!
  // CHECK: tt.splat %arg1 : !tt.ptr<f64>
  // CHECK: tensor<{{[0-9]+}}x!tt.ptr<i64>>
  tt.func public @bailout_local_read(
      %endpoints: !tt.ptr<i64>, %src: !tt.ptr<f64>, %lkey: i32,
      %remote_dst: !tt.ptr<f64>, %remote_flag: !tt.ptr<i64>, %rkey: i32,
      %epoch: i64, %sink: !tt.ptr<f64>) {
    %c0 = arith.constant 0 : i32
    %c2048 = arith.constant 2048 : i32
    %true = arith.constant true
    %cst = arith.constant dense<1.0> : tensor<256xf64>

    %r = tt.make_range {end = 256 : i32, start = 0 : i32} : tensor<256xi32>
    %sp = tt.splat %src : !tt.ptr<f64> -> tensor<256x!tt.ptr<f64>>
    %ptrs = tt.addptr %sp, %r : tensor<256x!tt.ptr<f64>>, tensor<256xi32>
    tt.store %ptrs, %cst : tensor<256x!tt.ptr<f64>>

    %ep = aboleth.endpoint %endpoints[%c0] : !tt.ptr<i64> -> !aboleth.endpoint
    %src_i8 = tt.bitcast %src : !tt.ptr<f64> -> !tt.ptr<i8>
    %lreg = aboleth.bind_local_region %src_i8, %lkey : (!tt.ptr<i8>, i32) -> !aboleth.local_region
    %rreg = aboleth.bind_remote_region %remote_dst, %rkey : (!tt.ptr<f64>, i32) -> !aboleth.remote_region
    %freg = aboleth.bind_remote_region %remote_flag, %rkey : (!tt.ptr<i64>, i32) -> !aboleth.remote_region
    %t = aboleth.put %ep, %rreg, %lreg, %c2048, %true : (!aboleth.endpoint, !aboleth.remote_region, !aboleth.local_region, i32, i1) -> !aboleth.token
    %s = aboleth.signal %ep, %freg, %epoch, %t : (!aboleth.endpoint, !aboleth.remote_region, i64, !aboleth.token) -> !aboleth.token
    aboleth.wait %s : !aboleth.token
    %read_back = tt.load %src : !tt.ptr<f64>
    tt.store %sink, %read_back : !tt.ptr<f64>
    tt.return
  }

  // CHECK-LABEL: tt.func public @bailout_predicated
  // Dynamic predicate on put -> must not write remote memory unconditionally!
  // CHECK: tt.splat %arg1 : !tt.ptr<f64>
  // CHECK: tensor<{{[0-9]+}}x!tt.ptr<i64>>
  tt.func public @bailout_predicated(
      %endpoints: !tt.ptr<i64>, %src: !tt.ptr<f64>, %lkey: i32,
      %remote_dst: !tt.ptr<f64>, %remote_flag: !tt.ptr<i64>, %rkey: i32,
      %epoch: i64, %cond: i1) {
    %c0 = arith.constant 0 : i32
    %c2048 = arith.constant 2048 : i32
    %cst = arith.constant dense<1.0> : tensor<256xf64>

    %r = tt.make_range {end = 256 : i32, start = 0 : i32} : tensor<256xi32>
    %sp = tt.splat %src : !tt.ptr<f64> -> tensor<256x!tt.ptr<f64>>
    %ptrs = tt.addptr %sp, %r : tensor<256x!tt.ptr<f64>>, tensor<256xi32>
    tt.store %ptrs, %cst : tensor<256x!tt.ptr<f64>>

    %ep = aboleth.endpoint %endpoints[%c0] : !tt.ptr<i64> -> !aboleth.endpoint
    %src_i8 = tt.bitcast %src : !tt.ptr<f64> -> !tt.ptr<i8>
    %lreg = aboleth.bind_local_region %src_i8, %lkey : (!tt.ptr<i8>, i32) -> !aboleth.local_region
    %rreg = aboleth.bind_remote_region %remote_dst, %rkey : (!tt.ptr<f64>, i32) -> !aboleth.remote_region
    %freg = aboleth.bind_remote_region %remote_flag, %rkey : (!tt.ptr<i64>, i32) -> !aboleth.remote_region
    %t = aboleth.put %ep, %rreg, %lreg, %c2048, %cond : (!aboleth.endpoint, !aboleth.remote_region, !aboleth.local_region, i32, i1) -> !aboleth.token
    %s = aboleth.signal %ep, %freg, %epoch, %t : (!aboleth.endpoint, !aboleth.remote_region, i64, !aboleth.token) -> !aboleth.token
    aboleth.wait %s : !aboleth.token
    tt.return
  }
}
