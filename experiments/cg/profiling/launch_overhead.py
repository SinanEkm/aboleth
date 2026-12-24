"""Kernel launch overhead from Python with Triton, as the Triton solvers
launch their kernels; the counterpart of launch_overhead.cu.

Host: the time a launch takes to return, in batches of 200 launches. Kernels
are empty, with 1 or 17 tensor arguments and a constexpr (the BiCGStab
update kernels take 17-19). Also: a PyTorch op (`zero_`) for comparison,
an NVTX range (the solvers' --nvtx), and replaying a CUDA graph of 1, 14,
34 and 100 Triton kernels.

    python launch_overhead.py
"""
import time

import torch
import triton
import triton.language as tl


@triton.jit
def k1(a):
    pass


@triton.jit
def k17(a, b, c, d, e, f, g, h, i, j, k, l, m, n, o, p, q,
        BLOCK: tl.constexpr):
    pass


def host_per_launch(launch, stream, batch=200, reps=200):
    total, best = 0.0, float("inf")
    for r in range(reps + 10):
        stream.synchronize()
        t0 = time.perf_counter()
        for _ in range(batch):
            launch()
        t = (time.perf_counter() - t0) / batch * 1e6
        if r >= 10:
            total += t
            best = min(best, t)
    stream.synchronize()
    return total / reps, best


def main():
    stream = torch.cuda.Stream()
    a = torch.empty(128, dtype=torch.float64, device="cuda")
    args = [a] * 17
    with torch.cuda.stream(stream):
        k1[(1,)](a)
        k17[(1,)](*args, BLOCK=128)
        torch.cuda.synchronize()

        def show(name, launch):
            mean, best = host_per_launch(launch, stream)
            print(f"host, {name}: {mean:6.2f} us mean, {best:6.2f} us best")

        show("Triton launch, 1 argument", lambda: k1[(1,)](a))
        show("Triton launch, 17 arguments",
             lambda: k17[(1,)](*args, BLOCK=128))
        show("PyTorch a.zero_()", lambda: a.zero_())

        def nvtx_range():
            torch.cuda.nvtx.range_push("x")
            torch.cuda.nvtx.range_pop()
        show("NVTX range push + pop (no kernel)", nvtx_range)

        # GPU time per Triton kernel launched one by one, back to back.
        e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
        e0.record()
        for _ in range(10000):
            k1[(1,)](a)
        e1.record()
        e1.synchronize()
        print(f"GPU, per empty Triton kernel back to back (launched one by "
              f"one): {e0.elapsed_time(e1) * 1e3 / 10000:6.2f} us")

    for n in (1, 14, 34, 100):
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=stream):
            for _ in range(n):
                k17[(1,)](*args, BLOCK=128)
        # Replayed on `stream` and waited for, as the solvers do. (Replayed
        # on another stream, a replay can start while the previous replay
        # of the same graph still runs, and waits for it.)
        reps, total = 2000, 0.0
        with torch.cuda.stream(stream):
            for r in range(reps + 50):
                stream.synchronize()
                t0 = time.perf_counter()
                g.replay()
                if r >= 50:
                    total += time.perf_counter() - t0
            stream.synchronize()
        print(f"host, CUDA graph replay, {n:3d} Triton kernels: "
              f"{total / reps * 1e6:6.2f} us")


if __name__ == "__main__":
    main()
