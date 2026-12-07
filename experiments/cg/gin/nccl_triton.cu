// NCCL device API calls for Triton kernels, compiled to LLVM bitcode
// (build.sh) and linked through Triton's extern_libs (nccl_triton.py).
//
// Triton runs an extern call on every thread of the program, with scalar
// arguments, so each function below is called by the whole block: thread 0
// issues the NCCL operation and the block synchronizes where the caller's
// other threads depend on it. Handles cross as 64-bit integers: the device
// communicator (ncclDevComm, copied to device memory by the host helper) and
// windows (ncclWindow_t).

#include <cuda/atomic>
#include <cstdint>
#include <cstring>

#if defined(__clang__) && __clang_major__ < 21
// Older clang CUDA headers lack nvcc's write-through store; NCCL's GIN proxy
// path uses it to post descriptors. Clang 21+ provides __stwt directly.
__device__ inline void __stwt(uint4* p, uint4 v) {
  asm volatile("st.global.wt.v4.u32 [%0], {%1, %2, %3, %4};"
               :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
#endif

#include <nccl.h>
#include <nccl_device.h>

#define NT_EXPORT extern "C" __device__ __attribute__((used))

namespace {
__device__ ncclDevComm const& dev(uint64_t comm) {
  return *reinterpret_cast<ncclDevComm const*>(comm);
}
__device__ ncclWindow_t window(uint64_t w) {
  return reinterpret_cast<ncclWindow_t>(w);
}
}  // namespace

// Address of `offset` bytes into `peer`'s copy of window `w`, for loads and
// stores over NVLink; `peer` is a rank of the LSA team (the GPUs this one
// reaches by load/store).
NT_EXPORT uint64_t nt_lsa_pointer(uint64_t w, uint64_t offset, int32_t peer) {
  return reinterpret_cast<uint64_t>(ncclGetLsaPointer(window(w), offset, peer));
}

// Address of `offset` bytes into this rank's copy of window `w`.
NT_EXPORT uint64_t nt_local_pointer(uint64_t w, uint64_t offset) {
  return reinterpret_cast<uint64_t>(ncclGetLocalPointer(window(w), offset));
}

// After the block's stores through LSA pointers: make them visible, then
// set the 64-bit flag at `flag` (an LSA address) to `value` with release
// semantics. Returns 0.
NT_EXPORT int32_t nt_lsa_signal(uint64_t flag, uint64_t value) {
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence_system();  // the block's stores, seen by thread 0, first
    cuda::atomic_ref<uint64_t, cuda::thread_scope_system> f(
        *reinterpret_cast<uint64_t*>(flag));
    f.store(value, cuda::memory_order_release);
  }
  __syncthreads();
  return 0;
}

// Wait until the local 64-bit flag at `flag` is at least `value` (acquire),
// then release the whole block. Returns 0.
NT_EXPORT int32_t nt_lsa_wait(uint64_t flag, uint64_t value) {
  if (threadIdx.x == 0) {
    cuda::atomic_ref<uint64_t, cuda::thread_scope_system> f(
        *reinterpret_cast<uint64_t*>(flag));
    while (f.load(cuda::memory_order_acquire) < value) {
    }
  }
  __syncthreads();
  return 0;
}

// After the block's stores into the source window: put `bytes` from
// (src_window, src_offset) to (dst_window, dst_offset) on world rank `peer`
// over GIN, then increment signal `signal` there. Returns 0.
NT_EXPORT int32_t nt_gin_put_signal(uint64_t comm, int32_t peer,
                                    uint64_t dst_window, uint64_t dst_offset,
                                    uint64_t src_window, uint64_t src_offset,
                                    uint64_t bytes, int32_t signal) {
  __syncthreads();
  if (threadIdx.x == 0) {
    // Ensure all prior stores into the source window are visible to the NIC
    // before ringing the doorbell (NCCL's GDAKI default skips the sys fence).
    __threadfence_system();
    ncclGin gin(dev(comm), 0);
    gin.put(ncclTeamWorld(dev(comm)), peer, window(dst_window), dst_offset,
            window(src_window), src_offset, bytes,
            ncclGin_SignalInc{static_cast<ncclGinSignal_t>(signal)});
  }
  __syncthreads();
  return 0;
}

// Put an inline 64-bit float (`value`) directly into (dst_window, dst_offset)
// on world rank `peer` over GIN without a source DMA read, then increment
// signal `signal` there. Returns 0.
NT_EXPORT int32_t nt_gin_put_value_signal(uint64_t comm, int32_t peer,
                                          uint64_t dst_window,
                                          uint64_t dst_offset, double value,
                                          int32_t signal) {
  __syncthreads();
  if (threadIdx.x == 0) {
    // Pass raw IEEE-754 bits as uint64_t: NCCL's proxy inline path shifts/casts
    // the value as an integer, which would corrupt a floating-point type.
    uint64_t bits;
    memcpy(&bits, &value, sizeof(bits));
    ncclGin gin(dev(comm), 0);
    gin.putValue(ncclTeamWorld(dev(comm)), peer, window(dst_window), dst_offset,
                 bits,
                 ncclGin_SignalInc{static_cast<ncclGinSignal_t>(signal)});
  }
  __syncthreads();
  return 0;
}

// Wait until this rank's GIN signal `signal` reaches `least`, then release
// the whole block. Returns 0.
NT_EXPORT int32_t nt_gin_wait(uint64_t comm, int32_t signal, uint64_t least) {
  if (threadIdx.x == 0) {
    ncclGin gin(dev(comm), 0);
    gin.waitSignal(ncclCoopThread(), static_cast<ncclGinSignal_t>(signal),
                   least);
  }
  __syncthreads();
  return 0;
}

// Wait until this block's earlier GIN puts have read their sources, so the
// source window may be written again. Returns 0.
NT_EXPORT int32_t nt_gin_flush(uint64_t comm) {
  if (threadIdx.x == 0) {
    ncclGin gin(dev(comm), 0);
    gin.flush(ncclCoopThread());
  }
  __syncthreads();
  return 0;
}
