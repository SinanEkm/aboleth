// Host side of nccl_triton: an NCCL communicator of its own, symmetric
// windows and a device communicator for the kernels, behind a few C
// functions for ctypes (nccl_triton.py). Built by nvcc (the device API
// headers are C++). Every function returns an ncclResult_t (or a
// cudaError_t + 1000), 0 on success; collective ones must be called by
// every rank in the same order.

#include <cuda_runtime.h>
#include <nccl.h>
#include <nccl_device.h>
#include <stdint.h>
#include <string.h>

#define NCCL_TRY(call)                         \
  do {                                         \
    ncclResult_t r_ = (call);                  \
    if (r_ != ncclSuccess) return (int)r_;     \
  } while (0)
#define CUDA_TRY(call)                         \
  do {                                         \
    cudaError_t e_ = (call);                   \
    if (e_ != cudaSuccess) return 1000 + (int)e_; \
  } while (0)

extern "C" {

const char* nt_error(int code) {
  return code >= 1000 ? cudaGetErrorString((cudaError_t)(code - 1000))
                      : ncclGetErrorString((ncclResult_t)code);
}

int nt_unique_id(char* out /* NCCL_UNIQUE_ID_BYTES */) {
  ncclUniqueId id;
  NCCL_TRY(ncclGetUniqueId(&id));
  memcpy(out, id.internal, NCCL_UNIQUE_ID_BYTES);
  return 0;
}

int nt_init(const char* id_bytes, int nranks, int rank, uint64_t* comm) {
  ncclUniqueId id;
  memcpy(id.internal, id_bytes, NCCL_UNIQUE_ID_BYTES);
  ncclComm_t c;
  NCCL_TRY(ncclCommInitRank(&c, nranks, id, rank));
  *comm = (uint64_t)c;
  return 0;
}

// Device API support, multimem support, GIN type (0 none, 2 proxy, 3 GDAKI).
int nt_properties(uint64_t comm, int* device_api, int* multimem, int* gin) {
  ncclCommProperties_t p = NCCL_COMM_PROPERTIES_INITIALIZER;
  NCCL_TRY(ncclCommQueryProperties((ncclComm_t)comm, &p));
  *device_api = p.deviceApiSupport;
  *multimem = p.multimemSupport;
  *gin = (int)p.ginType;
  return 0;
}

// The LSA team: its size, this rank's place in it, and for each world rank
// its LSA rank, or -1 when it is not in this rank's LSA team.
int nt_lsa_team(uint64_t comm, int* size, int* rank, int* lsa_of /* nranks */) {
  ncclComm_t c = (ncclComm_t)comm;
  int nranks;
  NCCL_TRY(ncclCommCount(c, &nranks));
  ncclTeam_t world = ncclTeamWorld(c), lsa = ncclTeamLsa(c);
  *size = lsa.nRanks;
  *rank = lsa.rank;
  for (int p = 0; p < nranks; p++)
    lsa_of[p] = ncclTeamRankIsMember(lsa, world, p)
                    ? ncclTeamRankToTeam(lsa, world, p) : -1;
  return 0;
}

// `bytes` (a multiple of 4096) of zeroed device memory, registered on every
// rank as one symmetric window.
int nt_window(uint64_t comm, size_t bytes, uint64_t* ptr, uint64_t* window) {
  void* p;
  NCCL_TRY(ncclMemAlloc(&p, bytes));
  CUDA_TRY(cudaMemset(p, 0, bytes));
  CUDA_TRY(cudaDeviceSynchronize());
  ncclWindow_t w;
  NCCL_TRY(ncclCommWindowRegister((ncclComm_t)comm, p, bytes, &w,
                                  NCCL_WIN_COLL_SYMMETRIC));
  *ptr = (uint64_t)p;
  *window = (uint64_t)w;
  return 0;
}

// A device communicator with `gin_signals` GIN signals (0: no GIN), copied
// to device memory; *device is its address there, for the kernels.
int nt_dev_comm(uint64_t comm, int gin_signals, uint64_t* device) {
  ncclDevCommRequirements_t req = NCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;
  req.ginContextCount = gin_signals > 0 ? 1 : 0;
  req.ginSignalCount = gin_signals;
  ncclDevComm dev;
  NCCL_TRY(ncclDevCommCreate((ncclComm_t)comm, &req, &dev));
  void* d;
  CUDA_TRY(cudaMalloc(&d, sizeof(dev)));
  CUDA_TRY(cudaMemcpy(d, &dev, sizeof(dev), cudaMemcpyHostToDevice));
  *device = (uint64_t)d;
  return 0;
}

int nt_window_destroy(uint64_t comm, uint64_t ptr, uint64_t window) {
  NCCL_TRY(ncclCommWindowDeregister((ncclComm_t)comm, (ncclWindow_t)window));
  NCCL_TRY(ncclMemFree((void*)ptr));
  return 0;
}

int nt_dev_comm_destroy(uint64_t comm, uint64_t device) {
  ncclDevComm dev;
  CUDA_TRY(cudaMemcpy(&dev, (void*)device, sizeof(dev), cudaMemcpyDeviceToHost));
  CUDA_TRY(cudaFree((void*)device));
  NCCL_TRY(ncclDevCommDestroy((ncclComm_t)comm, &dev));
  return 0;
}

int nt_destroy(uint64_t comm) {
  NCCL_TRY(ncclCommDestroy((ncclComm_t)comm));
  return 0;
}

// Spin on a host-pinned 64-bit flag until it reaches at least `target`
// (acquire). Used by the graph loop to read r.r as soon as copystream writes
// it, while trailing vector updates still run on the GPU.
void nt_wait_host_flag(uint64_t flag_addr, uint64_t target) {
  auto* p = reinterpret_cast<volatile uint64_t*>(flag_addr);
  while (__atomic_load_n(p, __ATOMIC_ACQUIRE) < target) {
  }
}

}  // extern "C"
