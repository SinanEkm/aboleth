// Shared system fence across consecutive P2P fan-out submissions:
// - `@fanout_three_peers`: 3 consecutive put_inline + signal submits emit all
//   6x 64-bit payload stores first, then ONE `@first fence.acq_rel.sys`, then
//   3x `@first st.relaxed.sys.global.L1::no_allocate.b64` (zero st.release.sys).
// - `@single_peer_keeps_release`: a lone submission keeps a single
//   `st.release.sys` with zero `fence.acq_rel.sys`.
// - `@bailout_intervening_wait_signal`: an intervening `aboleth.wait_signal`
//   breaks the fan-out group so peer 1's signal is not delayed past the wait.

module {
  // CHECK-LABEL: tt.func public @fanout_three_peers
  // Phase 1: all 6 payload stores (2 per peer) precede the shared fence.
  // CHECK: tt.store %{{.*}}, %arg8 : !tt.ptr<i64>
  // CHECK: tt.store %{{.*}}, %arg9 : !tt.ptr<i64>
  // CHECK: tt.store %{{.*}}, %arg8 : !tt.ptr<i64>
  // CHECK: tt.store %{{.*}}, %arg9 : !tt.ptr<i64>
  // CHECK: tt.store %{{.*}}, %arg8 : !tt.ptr<i64>
  // CHECK: tt.store %{{.*}}, %arg9 : !tt.ptr<i64>
  // Phase 2: one shared system-scope release fence.
  // CHECK: @first fence.acq_rel.sys;
  // Phase 3: three relaxed system-scope flag stores.
  // CHECK: @first st.relaxed.sys.global.L1::no_allocate.b64
  // CHECK: @first st.relaxed.sys.global.L1::no_allocate.b64
  // CHECK: @first st.relaxed.sys.global.L1::no_allocate.b64
  // CHECK-NOT: st.release.sys
  tt.func public @fanout_three_peers(
      %endpoints: !tt.ptr<i64>,
      %v1: !tt.ptr<i64>, %f1: !tt.ptr<i64>,
      %v2: !tt.ptr<i64>, %f2: !tt.ptr<i64>,
      %v3: !tt.ptr<i64>, %f3: !tt.ptr<i64>,
      %rkey: i32, %lo: i64, %hi: i64, %epoch: i64) {
    %c1 = arith.constant 1 : i32
    %c2 = arith.constant 2 : i32
    %c3 = arith.constant 3 : i32
    %true = arith.constant true

    %ep1 = aboleth.endpoint %endpoints[%c1] : !tt.ptr<i64> -> !aboleth.endpoint
    %rv1 = aboleth.bind_remote_region %v1, %rkey : (!tt.ptr<i64>, i32) -> !aboleth.remote_region
    %t1 = aboleth.put_inline %ep1, %rv1, [%lo, %hi], %true : (!aboleth.endpoint, !aboleth.remote_region, i64, i64, i1) -> !aboleth.token
    %rf1 = aboleth.bind_remote_region %f1, %rkey : (!tt.ptr<i64>, i32) -> !aboleth.remote_region
    %s1 = aboleth.signal %ep1, %rf1, %epoch, %t1 : (!aboleth.endpoint, !aboleth.remote_region, i64, !aboleth.token) -> !aboleth.token

    %ep2 = aboleth.endpoint %endpoints[%c2] : !tt.ptr<i64> -> !aboleth.endpoint
    %rv2 = aboleth.bind_remote_region %v2, %rkey : (!tt.ptr<i64>, i32) -> !aboleth.remote_region
    %t2 = aboleth.put_inline %ep2, %rv2, [%lo, %hi], %true : (!aboleth.endpoint, !aboleth.remote_region, i64, i64, i1) -> !aboleth.token
    %rf2 = aboleth.bind_remote_region %f2, %rkey : (!tt.ptr<i64>, i32) -> !aboleth.remote_region
    %s2 = aboleth.signal %ep2, %rf2, %epoch, %t2 : (!aboleth.endpoint, !aboleth.remote_region, i64, !aboleth.token) -> !aboleth.token

    %ep3 = aboleth.endpoint %endpoints[%c3] : !tt.ptr<i64> -> !aboleth.endpoint
    %rv3 = aboleth.bind_remote_region %v3, %rkey : (!tt.ptr<i64>, i32) -> !aboleth.remote_region
    %t3 = aboleth.put_inline %ep3, %rv3, [%lo, %hi], %true : (!aboleth.endpoint, !aboleth.remote_region, i64, i64, i1) -> !aboleth.token
    %rf3 = aboleth.bind_remote_region %f3, %rkey : (!tt.ptr<i64>, i32) -> !aboleth.remote_region
    %s3 = aboleth.signal %ep3, %rf3, %epoch, %t3 : (!aboleth.endpoint, !aboleth.remote_region, i64, !aboleth.token) -> !aboleth.token

    aboleth.wait %s1 : !aboleth.token
    aboleth.wait %s2 : !aboleth.token
    aboleth.wait %s3 : !aboleth.token
    tt.return
  }

  // CHECK-LABEL: tt.func public @single_peer_keeps_release
  // CHECK-NOT: fence.acq_rel.sys
  // CHECK: @first st.release.sys.global.L1::no_allocate.b64
  tt.func public @single_peer_keeps_release(
      %endpoints: !tt.ptr<i64>, %v1: !tt.ptr<i64>, %f1: !tt.ptr<i64>,
      %rkey: i32, %lo: i64, %epoch: i64) {
    %c1 = arith.constant 1 : i32
    %true = arith.constant true
    %ep1 = aboleth.endpoint %endpoints[%c1] : !tt.ptr<i64> -> !aboleth.endpoint
    %rv1 = aboleth.bind_remote_region %v1, %rkey : (!tt.ptr<i64>, i32) -> !aboleth.remote_region
    %t1 = aboleth.put_inline %ep1, %rv1, [%lo], %true : (!aboleth.endpoint, !aboleth.remote_region, i64, i1) -> !aboleth.token
    %rf1 = aboleth.bind_remote_region %f1, %rkey : (!tt.ptr<i64>, i32) -> !aboleth.remote_region
    %s1 = aboleth.signal %ep1, %rf1, %epoch, %t1 : (!aboleth.endpoint, !aboleth.remote_region, i64, !aboleth.token) -> !aboleth.token
    aboleth.wait %s1 : !aboleth.token
    tt.return
  }

  // CHECK-LABEL: tt.func public @bailout_intervening_wait_signal
  // CHECK: @first st.release.sys.global.L1::no_allocate.b64
  // CHECK: ld.acquire.sys.global.L1::no_allocate.u64
  // CHECK: @first st.release.sys.global.L1::no_allocate.b64
  // CHECK-NOT: fence.acq_rel.sys
  tt.func public @bailout_intervening_wait_signal(
      %endpoints: !tt.ptr<i64>,
      %v1: !tt.ptr<i64>, %f1: !tt.ptr<i64>,
      %v2: !tt.ptr<i64>, %f2: !tt.ptr<i64>,
      %local_flag: !tt.ptr<i64>, %lkey: i32,
      %rkey: i32, %lo: i64, %epoch: i64) {
    %c1 = arith.constant 1 : i32
    %c2 = arith.constant 2 : i32
    %true = arith.constant true

    %ep1 = aboleth.endpoint %endpoints[%c1] : !tt.ptr<i64> -> !aboleth.endpoint
    %rv1 = aboleth.bind_remote_region %v1, %rkey : (!tt.ptr<i64>, i32) -> !aboleth.remote_region
    %t1 = aboleth.put_inline %ep1, %rv1, [%lo], %true : (!aboleth.endpoint, !aboleth.remote_region, i64, i1) -> !aboleth.token
    %rf1 = aboleth.bind_remote_region %f1, %rkey : (!tt.ptr<i64>, i32) -> !aboleth.remote_region
    %s1 = aboleth.signal %ep1, %rf1, %epoch, %t1 : (!aboleth.endpoint, !aboleth.remote_region, i64, !aboleth.token) -> !aboleth.token
    aboleth.wait %s1 : !aboleth.token

    %lf = aboleth.bind_local_region %local_flag, %lkey : (!tt.ptr<i64>, i32) -> !aboleth.local_region
    aboleth.wait_signal %lf, %epoch : (!aboleth.local_region, i64) -> ()

    %ep2 = aboleth.endpoint %endpoints[%c2] : !tt.ptr<i64> -> !aboleth.endpoint
    %rv2 = aboleth.bind_remote_region %v2, %rkey : (!tt.ptr<i64>, i32) -> !aboleth.remote_region
    %t2 = aboleth.put_inline %ep2, %rv2, [%lo], %true : (!aboleth.endpoint, !aboleth.remote_region, i64, i1) -> !aboleth.token
    %rf2 = aboleth.bind_remote_region %f2, %rkey : (!tt.ptr<i64>, i32) -> !aboleth.remote_region
    %s2 = aboleth.signal %ep2, %rf2, %epoch, %t2 : (!aboleth.endpoint, !aboleth.remote_region, i64, !aboleth.token) -> !aboleth.token
    aboleth.wait %s2 : !aboleth.token
    tt.return
  }
}
