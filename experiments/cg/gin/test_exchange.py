"""A Triton kernel exchanging data with every other rank through NCCL's
device API: stores over NVLink (LSA) to ranks in its node, GIN puts to ranks
on other nodes, each announced by a signal.

    torchrun --standalone --nproc-per-node 4 gin/test_exchange.py
    srun ... mn5/rank.sh python gin/test_exchange.py      (several nodes)

Window layout (float64): [send: N][slot of rank 0] ... [slot of rank
size-1][one 8-byte flag per rank]. In round e every rank writes its values
for round e into its slot on every peer and raises its flag there to e (LSA)
or increments the peer's GIN signal 0 (GIN), then waits for all of its own
peers. After the rounds each slot must hold its sender's last values.
"""

import os
import sys
import time

import torch
import torch.distributed as dist
import triton
import triton.language as tl

import nccl_triton as nt

N = 1024  # doubles per slot: 8 KB


@triton.jit
def exchange(comm, win, rank, size, lsa_of, remote, epoch, N: tl.constexpr):
    offs = tl.arange(0, N)
    vals = rank * 1e6 + epoch * 1e3 + offs.to(tl.float64)
    slot_bytes = N * 8
    flags = (1 + size) * slot_bytes
    send = nt.local_pointer(win, 0).to(tl.pointer_type(tl.float64))
    tl.store(send + offs, vals)
    for p in range(size):
        if p != rank:
            lp = tl.load(lsa_of + p)
            if lp >= 0:
                dst = nt.lsa_pointer(win, (1 + rank) * slot_bytes, lp)
                tl.store(dst.to(tl.pointer_type(tl.float64)) + offs, vals)
                nt.lsa_signal(nt.lsa_pointer(win, flags + rank * 8, lp), epoch)
            else:
                nt.gin_put_signal(comm, p, win, (1 + rank) * slot_bytes, win,
                                  0, slot_bytes, 0)
    for p in range(size):
        if p != rank:
            if tl.load(lsa_of + p) >= 0:
                nt.lsa_wait(nt.local_pointer(win, flags + p * 8), epoch)
    if remote > 0:
        nt.gin_wait(comm, 0, epoch * remote)
        nt.gin_flush(comm)


def main():
    local = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local)
    device = torch.device("cuda", local)
    dist.init_process_group("nccl", device_id=device)
    rank, size = dist.get_rank(), dist.get_world_size()

    with nt.Comm(device) as comm:
        remote = int((comm.lsa_of < 0).sum())
        lines = [None] * size
        dist.all_gather_object(lines, (
            f"rank {rank} ({os.uname().nodename} GPU {local}): device API "
            f"{comm.device_api}, GIN type {comm.gin_type}, LSA rank "
            f"{comm.lsa_rank} of {comm.lsa_size}, remote peers {remote}"))
        if rank == 0:
            print("\n".join(lines), flush=True)

        win = comm.window((1 + size) * N + size)
        comm.create_dev_comm(gin_signals=1 if remote else 0)
        lsa_of = torch.tensor(comm.lsa_of, dtype=torch.int32, device=device)
        libs = nt.extern_libs(device)

        def run(first, last):
            for e in range(first, last):
                exchange[(1,)](comm.dev_comm, win.handle, rank, size, lsa_of,
                               remote, e, N=N, num_warps=4, extern_libs=libs)

        run(1, 11)  # compile and warm up
        torch.cuda.synchronize()
        dist.barrier()
        rounds = 1000
        start = time.perf_counter()
        run(11, 11 + rounds)
        torch.cuda.synchronize()
        us = (time.perf_counter() - start) / rounds * 1e6

        # The same rounds on the GPU alone: 100 captured in a CUDA graph.
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, capture_error_mode="thread_local"):
            run(11 + rounds, 111 + rounds)
        dist.barrier()
        torch.cuda.synchronize()
        start = time.perf_counter()
        graph.replay()
        torch.cuda.synchronize()
        graph_us = (time.perf_counter() - start) / 100 * 1e6
        last = 110 + rounds

        slots = win.tensor[N:(1 + size) * N].view(size, N).cpu()
        expected = (torch.arange(size, dtype=torch.float64)[:, None] * 1e6
                    + last * 1e3 + torch.arange(N, dtype=torch.float64)[None, :])
        peers = torch.arange(size) != rank
        wrong = int((slots[peers] != expected[peers]).sum())
        total = torch.tensor([wrong], device=device)
        dist.all_reduce(total)
        if rank == 0:
            print(f"{rounds} rounds with {size - 1} peers ({remote} remote on "
                  f"rank 0): {'correct' if total.item() == 0 else 'WRONG'}, "
                  f"{us:.1f} us per round launched one by one, {graph_us:.1f} "
                  f"us replayed from a CUDA graph", flush=True)
    dist.destroy_process_group()
    return 0 if total.item() == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
