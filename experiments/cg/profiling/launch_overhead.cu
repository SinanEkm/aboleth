// Kernel launch overhead from C/CUDA, as aCG launches its kernels.
//
// Host: the time cudaLaunchKernel takes to return, in batches of 200
// launches (well under the launch queue's depth, so no launch waits for the
// GPU). GPU: the time per kernel when kernels run back to back, from a CUDA
// graph of 1000 kernels (so the host is not the limit). Graph: the time
// cudaGraphLaunch takes to return for graphs of 1, 14, 34 and 100 kernels.
// Kernels are empty, with 1 or 17 pointer arguments (aCG's update kernels
// take 10-20).
//
//   nvcc -O2 -arch=sm_80 -o launch_overhead launch_overhead.cu
//   ./launch_overhead
#include <chrono>
#include <cstdio>
#include <cuda_runtime.h>

#define CHECK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
  printf("%s: %s\n", #x, cudaGetErrorString(e)); return 1; } } while (0)

__global__ void k1(double *a) {}
__global__ void k17(double *a, double *b, double *c, double *d, double *e,
                    double *f, double *g, double *h, double *i, double *j,
                    double *k, double *l, double *m, double *n, double *o,
                    double *p, double *q) {}

static double now() {
  return std::chrono::duration<double, std::micro>(
      std::chrono::steady_clock::now().time_since_epoch()).count();
}

template <typename F> static double host_per_launch(F launch, cudaStream_t s) {
  const int batch = 200, reps = 200;
  double best = 1e30, total = 0;
  for (int r = 0; r < reps + 10; r++) {
    cudaStreamSynchronize(s);
    double t0 = now();
    for (int i = 0; i < batch; i++) launch();
    double t = (now() - t0) / batch;
    if (r >= 10) { total += t; if (t < best) best = t; }
  }
  cudaStreamSynchronize(s);
  printf(" %6.2f us mean, %6.2f us best\n", total / reps, best);
  return total / reps;
}

int main() {
  cudaStream_t s;
  CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
  double *a;
  CHECK(cudaMalloc(&a, 1024));
  k1<<<1, 1, 0, s>>>(a);
  CHECK(cudaStreamSynchronize(s));

  printf("host, cudaLaunchKernel, 1 argument:  ");
  host_per_launch([&] { k1<<<1, 128, 0, s>>>(a); }, s);
  printf("host, cudaLaunchKernel, 17 arguments:");
  host_per_launch([&] { k17<<<1, 128, 0, s>>>(a, a, a, a, a, a, a, a, a, a, a,
                                               a, a, a, a, a, a); }, s);

  // GPU time per kernel, back to back, from a graph of 1000 kernels.
  {
    cudaGraph_t g;
    cudaGraphExec_t ge;
    CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed));
    for (int i = 0; i < 1000; i++) k1<<<1, 128, 0, s>>>(a);
    CHECK(cudaStreamEndCapture(s, &g));
    CHECK(cudaGraphInstantiate(&ge, g, 0));
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    for (int i = 0; i < 3; i++) cudaGraphLaunch(ge, s);
    cudaEventRecord(e0, s);
    for (int i = 0; i < 10; i++) cudaGraphLaunch(ge, s);
    cudaEventRecord(e1, s);
    CHECK(cudaEventSynchronize(e1));
    float ms;
    cudaEventElapsedTime(&ms, e0, e1);
    printf("GPU, per empty kernel back to back (in a graph): %6.2f us\n",
           ms * 1e3 / 10000);
    // The same kernels launched one by one from the host, back to back.
    cudaEventRecord(e0, s);
    for (int i = 0; i < 10000; i++) k1<<<1, 128, 0, s>>>(a);
    cudaEventRecord(e1, s);
    CHECK(cudaEventSynchronize(e1));
    cudaEventElapsedTime(&ms, e0, e1);
    printf("GPU, per empty kernel back to back (launched one by one): %6.2f us\n",
           ms * 1e3 / 10000);
  }

  // cudaGraphLaunch for graphs of n kernels.
  for (int n : {1, 14, 34, 100}) {
    cudaGraph_t g;
    cudaGraphExec_t ge;
    CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed));
    for (int i = 0; i < n; i++)
      k17<<<1, 128, 0, s>>>(a, a, a, a, a, a, a, a, a, a, a, a, a, a, a, a, a);
    CHECK(cudaStreamEndCapture(s, &g));
    CHECK(cudaGraphInstantiate(&ge, g, 0));
    // One launch at a time, waiting in between, as the solvers do.
    const int reps = 2000;
    double total = 0;
    for (int r = 0; r < reps + 50; r++) {
      CHECK(cudaStreamSynchronize(s));
      double t0 = now();
      cudaGraphLaunch(ge, s);
      if (r >= 50) total += now() - t0;
    }
    CHECK(cudaStreamSynchronize(s));
    printf("host, cudaGraphLaunch, %3d kernels: %6.2f us\n", n, total / reps);
  }
  return 0;
}
