// Does NCCL's device API (GPU-initiated communication) work on this machine?
//
//   mpirun -np 4 ./devapi_test            (see build.sh and NOTES.md)
//
// One MPI process per GPU. For each rank, prints what
// ncclCommQueryProperties reports (device API support, multimem, GIN type),
// then runs, on a symmetric window of 8 KB slots, one slot per rank:
//
//   LSA: a kernel writes its slot into every peer of its LSA team (the
//        GPUs it reaches by load/store, i.e. over NVLink in one node) and
//        meets them at an LSA barrier, ITERS times.
//   GIN: a kernel puts its slot to every peer outside its LSA team (other
//        nodes) with a signal, waits for the peers' signals and flushes,
//        ITERS times. Skipped when NCCL reports no GIN.
//
// Each is checked (every slot holds its sender's last values) and timed per
// exchange, next to the same exchange issued from the host as one NCCL
// group of ncclSend/ncclRecv per iteration.

#include <cuda_runtime.h>
#include <mpi.h>
#include <nccl.h>
#include <nccl_device.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <vector>

#define CUDA_CHECK(call)                                                    \
  do {                                                                      \
    cudaError_t e = (call);                                                 \
    if (e != cudaSuccess) {                                                 \
      fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #call,          \
              cudaGetErrorString(e));                                       \
      MPI_Abort(MPI_COMM_WORLD, 1);                                         \
    }                                                                       \
  } while (0)
#define NCCL_CHECK(call)                                                    \
  do {                                                                      \
    ncclResult_t r = (call);                                                \
    if (r != ncclSuccess) {                                                 \
      fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #call,          \
              ncclGetErrorString(r));                                       \
      MPI_Abort(MPI_COMM_WORLD, 1);                                         \
    }                                                                       \
  } while (0)

constexpr int N = 1024;  // doubles per slot: 8 KB, a halo-sized message
constexpr int ITERS = 1000;
constexpr int THREADS = 256;

// Window layout: [send: N doubles][slot of rank 0] ... [slot of rank n-1].
__host__ __device__ size_t slot(int r) { return size_t(1 + r) * N * sizeof(double); }
__host__ __device__ double value(int sender, int it, int i) {
  return sender * 1e6 + it * 1e3 + i;
}

// Every LSA peer gets my values in my slot, then we all meet; ITERS times.
__global__ void lsa_exchange(ncclDevComm comm, ncclWindow_t win, int first,
                             int last, int* errors) {
  ncclTeam lsa = ncclTeamLsa(comm);
  ncclLsaBarrierSession<ncclCoopCta> barrier(ncclCoopCta(), comm,
                                             ncclTeamTagLsa(), 0);
  for (int it = first; it < last; it++) {
    for (int p = 0; p < lsa.nRanks; p++) {
      if (p == lsa.rank) continue;
      double* dst = (double*)ncclGetLsaPointer(win, slot(lsa.rank), p);
      for (int i = threadIdx.x; i < N; i += blockDim.x)
        dst[i] = value(lsa.rank, it, i);
    }
    barrier.sync(ncclCoopCta(), cuda::memory_order_acq_rel);
  }
  double* local = (double*)ncclGetLocalPointer(win, 0);
  for (int p = 0; p < lsa.nRanks; p++) {
    if (p == lsa.rank) continue;
    for (int i = threadIdx.x; i < N; i += blockDim.x)
      if (local[slot(p) / sizeof(double) + i] != value(p, last - 1, i))
        atomicAdd(errors, 1);
  }
}

// Every peer outside my LSA team gets my values in my slot, with a signal;
// I wait until all of theirs have arrived; ITERS times.
__global__ void gin_exchange(ncclDevComm comm, ncclWindow_t win, int first,
                             int last, int* errors) {
  ncclTeam world = ncclTeamWorld(comm);
  ncclTeam lsa = ncclTeamLsa(comm);
  int remote = world.nRanks - lsa.nRanks;
  double* local = (double*)ncclGetLocalPointer(win, 0);
  ncclGin gin(comm, 0);
  for (int it = first; it < last; it++) {
    for (int i = threadIdx.x; i < N; i += blockDim.x)
      local[i] = value(world.rank, it, i);
    __syncthreads();
    if (threadIdx.x == 0) {
      __threadfence_system();
      for (int p = 0; p < world.nRanks; p++)
        if (!ncclTeamRankIsMember(lsa, world, p))
          gin.put(world, p, win, slot(world.rank), win, 0, N * sizeof(double),
                  ncclGin_SignalInc{0});
      gin.waitSignal(ncclCoopThread(), 0, uint64_t(it + 1) * remote);
      gin.flush(ncclCoopThread());  // the send slot is free again
    }
    __syncthreads();
  }
  for (int p = 0; p < world.nRanks; p++) {
    if (ncclTeamRankIsMember(lsa, world, p)) continue;
    for (int i = threadIdx.x; i < N; i += blockDim.x)
      if (local[slot(p) / sizeof(double) + i] != value(p, last - 1, i))
        atomicAdd(errors, 1);
  }
}

// The same exchange from the host: one group of sends and receives per
// iteration with the peers `peer(p)` selects.
template <typename Peer>
double host_exchange(ncclComm_t comm, double* base, int rank, int size,
                     cudaStream_t stream, Peer peer) {
  auto round = [&] {
    NCCL_CHECK(ncclGroupStart());
    for (int p = 0; p < size; p++) {
      if (!peer(p)) continue;
      NCCL_CHECK(ncclSend(base, N, ncclDouble, p, comm, stream));
      NCCL_CHECK(ncclRecv(base + slot(p) / sizeof(double), N, ncclDouble, p,
                          comm, stream));
    }
    NCCL_CHECK(ncclGroupEnd());
  };
  for (int i = 0; i < 100; i++) round();
  CUDA_CHECK(cudaStreamSynchronize(stream));
  MPI_Barrier(MPI_COMM_WORLD);
  double start = MPI_Wtime();
  for (int i = 0; i < ITERS; i++) round();
  CUDA_CHECK(cudaStreamSynchronize(stream));
  return (MPI_Wtime() - start) / ITERS * 1e6;
}

// Runs `kernel` for 100 warm-up and ITERS timed iterations; returns us per
// iteration and the number of wrong values over all ranks.
template <typename Kernel>
double device_exchange(Kernel kernel, ncclDevComm const& dev, ncclWindow_t win,
                       cudaStream_t stream, int* d_errors, int* errors) {
  CUDA_CHECK(cudaMemset(d_errors, 0, sizeof(int)));
  kernel<<<1, THREADS, 0, stream>>>(dev, win, 0, 100, d_errors);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  MPI_Barrier(MPI_COMM_WORLD);
  CUDA_CHECK(cudaMemset(d_errors, 0, sizeof(int)));
  double start = MPI_Wtime();
  kernel<<<1, THREADS, 0, stream>>>(dev, win, 100, 100 + ITERS, d_errors);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaStreamSynchronize(stream));
  double us = (MPI_Wtime() - start) / ITERS * 1e6;
  int mine;
  CUDA_CHECK(cudaMemcpy(&mine, d_errors, sizeof(int), cudaMemcpyDeviceToHost));
  MPI_Allreduce(&mine, errors, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
  return us;
}

int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  int rank, size, local;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  MPI_Comm node;
  MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank,
                      MPI_INFO_NULL, &node);
  MPI_Comm_rank(node, &local);
  CUDA_CHECK(cudaSetDevice(local));

  int version;
  NCCL_CHECK(ncclGetVersion(&version));
  ncclUniqueId id;
  if (rank == 0) NCCL_CHECK(ncclGetUniqueId(&id));
  MPI_Bcast(&id, sizeof(id), MPI_BYTE, 0, MPI_COMM_WORLD);
  ncclComm_t comm;
  NCCL_CHECK(ncclCommInitRank(&comm, size, id, rank));

  ncclCommProperties_t props = NCCL_COMM_PROPERTIES_INITIALIZER;
  NCCL_CHECK(ncclCommQueryProperties(comm, &props));
  char host[64];
  gethostname(host, sizeof(host));
  char line[256];
  snprintf(line, sizeof(line),
           "rank %d on %s GPU %d: deviceApiSupport=%d multimemSupport=%d "
           "ginType=%s",
           rank, host, local, props.deviceApiSupport, props.multimemSupport,
           props.ginType == NCCL_GIN_TYPE_GDAKI   ? "GDAKI"
           : props.ginType == NCCL_GIN_TYPE_PROXY ? "PROXY"
                                                  : "NONE");
  std::vector<char> lines(rank == 0 ? 256 * size : 0);
  MPI_Gather(line, 256, MPI_CHAR, lines.data(), 256, MPI_CHAR, 0,
             MPI_COMM_WORLD);
  if (rank == 0) {
    printf("NCCL %d, %d ranks\n", version, size);
    for (int r = 0; r < size; r++) printf("%s\n", &lines[256 * r]);
  }

  // A symmetric window: every rank registers the same size.
  size_t bytes = slot(size);
  bytes = (bytes + NCCL_WIN_REQUIRED_ALIGNMENT - 1) /
          NCCL_WIN_REQUIRED_ALIGNMENT * NCCL_WIN_REQUIRED_ALIGNMENT;
  void* buffer;
  NCCL_CHECK(ncclMemAlloc(&buffer, bytes));
  CUDA_CHECK(cudaMemset(buffer, 0, bytes));
  ncclWindow_t win;
  NCCL_CHECK(ncclCommWindowRegister(comm, buffer, bytes, &win,
                                    NCCL_WIN_COLL_SYMMETRIC));
  cudaStream_t stream;
  CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  int* d_errors;
  CUDA_CHECK(cudaMalloc(&d_errors, sizeof(int)));

  ncclTeam_t world_team = ncclTeamWorld(comm);
  ncclTeam_t lsa_team = ncclTeamLsa(comm);
  int node_size = lsa_team.nRanks;
  auto same_node = [&](int p) {
    return p != rank && ncclTeamRankIsMember(lsa_team, world_team, p);
  };
  auto other_node = [&](int p) {
    return !ncclTeamRankIsMember(lsa_team, world_team, p);
  };

  if (props.deviceApiSupport && node_size > 1) {
    ncclDevCommRequirements_t req = NCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;
    req.lsaBarrierCount = 1;
    req.ginContextCount = 0;
    ncclDevComm dev;
    NCCL_CHECK(ncclDevCommCreate(comm, &req, &dev));
    int errors;
    double us = device_exchange(lsa_exchange, dev, win, stream, d_errors,
                                &errors);
    double host_us = host_exchange(comm, (double*)buffer, rank, size, stream,
                                   same_node);
    if (rank == 0)
      printf("LSA (%d peers in the node, 8 KB each): %s, %.2f us per "
             "exchange from the GPU, %.2f us from the host (NCCL group)\n",
             node_size - 1, errors ? "WRONG VALUES" : "correct", us, host_us);
    NCCL_CHECK(ncclDevCommDestroy(comm, &dev));
  } else if (rank == 0) {
    printf("LSA: skipped (deviceApiSupport=%d, %d GPU(s) per node)\n",
           props.deviceApiSupport, node_size);
  }

  int any_gin = props.ginType != NCCL_GIN_TYPE_NONE;
  int all_gin;
  MPI_Allreduce(&any_gin, &all_gin, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
  if (all_gin && size > node_size) {
    ncclDevCommRequirements_t req = NCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;
    req.ginContextCount = 1;
    req.ginSignalCount = 1;
    ncclDevComm dev;
    NCCL_CHECK(ncclDevCommCreate(comm, &req, &dev));
    int errors;
    double us = device_exchange(gin_exchange, dev, win, stream, d_errors,
                                &errors);
    double host_us = host_exchange(comm, (double*)buffer, rank, size, stream,
                                   other_node);
    if (rank == 0)
      printf("GIN (%d peers on other nodes, 8 KB each): %s, %.2f us per "
             "exchange from the GPU, %.2f us from the host (NCCL group)\n",
             size - node_size, errors ? "WRONG VALUES" : "correct", us,
             host_us);
    NCCL_CHECK(ncclDevCommDestroy(comm, &dev));
  } else if (rank == 0) {
    printf("GIN: skipped (%s)\n", size > node_size
                                      ? "a rank has no GIN"
                                      : "one node: no peers on other nodes");
  }

  NCCL_CHECK(ncclCommWindowDeregister(comm, win));
  NCCL_CHECK(ncclMemFree(buffer));
  NCCL_CHECK(ncclCommDestroy(comm));
  MPI_Finalize();
  return 0;
}
