// RUN: aboleth-opt %s --pass form-batches --pass lower-p2p=,,,release-store-signal,wide-inline-stores | FileCheck %s
//
// With release-store-signal and wide-inline-stores:
// - Signals lower to lane-0 st.release.sys.global.L1::no_allocate.b64 (no
//   tt.atomic_rmw exch and no scalar-atomic bar.sync broadcast).
// - Inline payloads on 8-byte-aligned destinations (!tt.ptr<i64>) emit direct
//   64-bit stores instead of splitting into 32-bit words; byte-typed
//   destinations (!tt.ptr<i8>) safely stay on 32-bit stores.

module {
  tt.func public @pair_i64(
      %destination: !tt.ptr<i64>, %flag: !tt.ptr<i64>, %v0: i64, %v1: i64,
      %epoch: i64, %key: i32, %live: i1) {
    %endpoint = tt.int_to_ptr %epoch : i64 -> !tt.ptr<i64>
    %ep = aboleth.bind_endpoint %endpoint : !tt.ptr<i64> -> !aboleth.endpoint
    %dst = aboleth.bind_remote_region %destination, %key
      : (!tt.ptr<i64>, i32) -> !aboleth.remote_region
    %flag_dst = aboleth.bind_remote_region %flag, %key
      : (!tt.ptr<i64>, i32) -> !aboleth.remote_region
    %0 = aboleth.put_inline %ep, %dst, [%v0, %v1], %live
      : (!aboleth.endpoint, !aboleth.remote_region, i64, i64, i1) -> !aboleth.token
    %1 = aboleth.signal %ep, %flag_dst, %epoch, %0
      : (!aboleth.endpoint, !aboleth.remote_region, i64, !aboleth.token) -> !aboleth.token
    aboleth.wait %1 : !aboleth.token
    tt.return
  }

  tt.func public @unaligned_i8(
      %destination: !tt.ptr<i8>, %flag: !tt.ptr<i64>, %v0: i64,
      %epoch: i64, %key: i32, %live: i1) {
    %endpoint = tt.int_to_ptr %epoch : i64 -> !tt.ptr<i64>
    %ep = aboleth.bind_endpoint %endpoint : !tt.ptr<i64> -> !aboleth.endpoint
    %dst = aboleth.bind_remote_region %destination, %key
      : (!tt.ptr<i8>, i32) -> !aboleth.remote_region
    %flag_dst = aboleth.bind_remote_region %flag, %key
      : (!tt.ptr<i64>, i32) -> !aboleth.remote_region
    %0 = aboleth.put_inline %ep, %dst, [%v0], %live
      : (!aboleth.endpoint, !aboleth.remote_region, i64, i1) -> !aboleth.token
    %1 = aboleth.signal %ep, %flag_dst, %epoch, %0
      : (!aboleth.endpoint, !aboleth.remote_region, i64, !aboleth.token) -> !aboleth.token
    aboleth.wait %1 : !aboleth.token
    tt.return
  }
}

// CHECK-LABEL: tt.func public @pair_i64
// CHECK: scf.if %arg6
// CHECK: tt.store %{{.*}}, %arg2 : !tt.ptr<i64>
// CHECK: tt.store %{{.*}}, %arg3 : !tt.ptr<i64>
// CHECK-NOT: !tt.ptr<i32>
// CHECK: tt.elementwise_inline_asm "{{.*}}@first st.release.sys.global.L1::no_allocate.b64 [$1], $2; }"
// CHECK-NOT: tt.atomic_rmw
// CHECK-NOT: aboleth.

// CHECK-LABEL: tt.func public @unaligned_i8
// CHECK: scf.if %arg5
// CHECK: tt.store %{{.*}}, %{{.*}} : !tt.ptr<i32>
// CHECK: tt.store %{{.*}}, %{{.*}} : !tt.ptr<i32>
// CHECK: tt.elementwise_inline_asm "{{.*}}@first st.release.sys.global.L1::no_allocate.b64 [$1], $2; }"
// CHECK-NOT: tt.atomic_rmw
// CHECK-NOT: aboleth.
