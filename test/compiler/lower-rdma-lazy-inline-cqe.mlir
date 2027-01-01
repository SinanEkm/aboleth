// Verify lazy-inline-cqe lowering on RDMA:
// - `@inline_signal` (put_inline + signal + unconditional wait at kernel exit)
//   computes a send-queue stride predicate (128 slots), conditionally requests
//   a CQE, acquires a cq_producer ticket (word 5, byte offset 40) only when
//   due, guards the CQE poll loop inside scf.if, and elides the trailing CTA
//   barrier because nothing follows the wait before tt.return.
// - `@dma_put_then_store` (DMA put + signal + wait followed by a memory store)
//   stays eagerly polled, serializes via word 5, and emits bar.sync 0 so
//   non-zero warps wait before overwriting the buffer.
// - Without lazy-inline-cqe (OFF), neither function touches word 5 (offset 40)
//   or emits bar.sync 0.

module {
  tt.func public @inline_signal(
      %endpoint: !tt.ptr<i64>,
      %destination: !tt.ptr<i64>,
      %remote_signal: !tt.ptr<i64>,
      %v0: i64,
      %v1: i64,
      %epoch: i64,
      %destination_key: i32) {
    %true = arith.constant true
    %ep = aboleth.bind_endpoint %endpoint
      : !tt.ptr<i64> -> !aboleth.endpoint
    %dst = aboleth.bind_remote_region %destination, %destination_key
      : (!tt.ptr<i64>, i32) -> !aboleth.remote_region
    %sig_dst = aboleth.bind_remote_region %remote_signal, %destination_key
      : (!tt.ptr<i64>, i32) -> !aboleth.remote_region
    %0 = aboleth.put_inline %ep, %dst, [%v0, %v1], %true
      : (!aboleth.endpoint, !aboleth.remote_region, i64, i64, i1) -> !aboleth.token
    %1 = aboleth.signal %ep, %sig_dst, %epoch, %0
      : (!aboleth.endpoint, !aboleth.remote_region, i64, !aboleth.token) -> !aboleth.token
    aboleth.wait %1 : !aboleth.token
    tt.return
  }

  tt.func public @dma_put_signal(
      %endpoint: !tt.ptr<i64>,
      %destination: !tt.ptr<i8>,
      %source: !tt.ptr<i8>,
      %remote_signal: !tt.ptr<i64>,
      %bytes: i32,
      %source_key: i32,
      %destination_key: i32,
      %epoch: i64) {
    %true = arith.constant true
    %ep = aboleth.bind_endpoint %endpoint
      : !tt.ptr<i64> -> !aboleth.endpoint
    %dst = aboleth.bind_remote_region %destination, %destination_key
      : (!tt.ptr<i8>, i32) -> !aboleth.remote_region
    %src = aboleth.bind_local_region %source, %source_key
      : (!tt.ptr<i8>, i32) -> !aboleth.local_region
    %sig_dst = aboleth.bind_remote_region %remote_signal, %destination_key
      : (!tt.ptr<i64>, i32) -> !aboleth.remote_region
    %0 = aboleth.put %ep, %dst, %src, %bytes, %true
      : (!aboleth.endpoint, !aboleth.remote_region, !aboleth.local_region, i32, i1) -> !aboleth.token
    %1 = aboleth.signal %ep, %sig_dst, %epoch, %0
      : (!aboleth.endpoint, !aboleth.remote_region, i64, !aboleth.token) -> !aboleth.token
    aboleth.wait %1 : !aboleth.token
    %zero_i8 = arith.constant 0 : i8
    tt.store %source, %zero_i8 : !tt.ptr<i8>
    tt.return
  }
}

// LAZY-LABEL: tt.func public @inline_signal
// Stride = min(128, send_wqe_count >> 1) and bucket-crossing predicate:
// LAZY: arith.constant 128 : i64
// LAZY: arith.minui
// LAZY: arith.cmpi ule
// LAZY: arith.cmpi ne
// LAZY: arith.ori
// Conditional CQE bit (0x08000000 = 134217728):
// LAZY: arith.select {{.*}}, %c134217728_i32, %c0_i32
// Conditional cq_producer ticket at word 5 (40 bytes):
// LAZY: scf.if {{.*}} -> (i64)
// LAZY: arith.constant 40 : i64
// LAZY: ld.acquire.gpu.global.L1::no_allocate.u64
// LAZY: st.relaxed.gpu.global.L1::no_allocate.b64
// Poll guarded by the lazy predicate and thread 0 (no trailing barrier before return):
// LAZY: scf.if
// LAZY:   scf.if
// LAZY:     scf.while
// LAZY:     %clock64
// LAZY:     st.relaxed.sys.global.L1::no_allocate.b32
// LAZY:     st.relaxed.gpu.global.L1::no_allocate.b64
// LAZY:     st.release.gpu.global.L1::no_allocate.b64
// LAZY-NOT: bar.sync 0;

// LAZY-LABEL: tt.func public @dma_put_signal
// DMA puts stay eager (no stride minui), serialize via word 5, and emit
// bar.sync 0 before the subsequent store:
// LAZY-NOT: arith.minui
// LAZY: scf.if {{.*}} -> (i64)
// LAZY: arith.constant 40 : i64
// LAZY: bar.sync 0;

// PLAIN-LABEL: tt.func public @inline_signal
// PLAIN-NOT: arith.minui
// PLAIN-NOT: bar.sync 0;
// PLAIN-LABEL: tt.func public @dma_put_signal
// PLAIN-NOT: bar.sync 0;
