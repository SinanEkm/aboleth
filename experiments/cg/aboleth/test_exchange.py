"""A Triton kernel exchanging data with every other rank through Aboleth
(Tier 2): the counterpart of gin/test_exchange.py.

    torchrun --standalone --nproc-per-node 4 aboleth/test_exchange.py
    torchrun ... aboleth/test_exchange.py --transport rdma   (over the NIC)
    srun ... mn5/rank.sh python aboleth/test_exchange.py      (several nodes)

Each rank registers one arena (float64): [send: N][slot of rank 0] ...
[slot of rank size-1], and a flag per rank (uint64). In round e every rank
writes its values for round e into its send area, puts them into its slot
on every peer and signals epoch e into its flag there, then waits until
every peer's flag here reaches e. After the rounds each slot must hold its
sender's last values.

Aboleth compiles a kernel for one transport at a time, so the peers are
split by World.transport_geography into backend-homogeneous partitions (on
MN5: P2P within a node, RDMA between nodes), and the put kernel is launched
once per partition, each compiled under `world.compilation(peers=...)`.
"""

import argparse
import os
import sys
import time

import aboleth as _aboleth  # noqa: F401  (configures the plugin before Triton)
import torch
import torch.distributed as dist
import triton
import triton.language as tl

import aboleth.language as aboleth
from aboleth.bootstrap import TorchDistributedBootstrap
from aboleth.world import World

N = 1024  # doubles per slot: 8 KB


@triton.jit(do_not_specialize=["epoch"])
def put_values(endpoints, send_ptr, send_key, slot_table, flag_table, peers,
               epoch, RANK: tl.constexpr, N: tl.constexpr):
    """Program i sends to peers[i]: fill its own send slice (disjoint across
    programs, no cross-CTA race), put it into this rank's slot there, signal
    epoch."""
    pid = tl.program_id(0)
    peer = tl.load(peers + pid)
    offs = tl.arange(0, N)
    vals = RANK * 1e6 + epoch * 1e3 + offs.to(tl.float64)
    local_send = send_ptr + pid * N
    tl.store(local_send + offs, vals)
    ep = aboleth.endpoint(endpoints, peer)
    send = aboleth.region(local_send.to(tl.pointer_type(tl.uint8)), send_key)
    slots = aboleth.remote(slot_table, peer)
    flags = aboleth.remote(flag_table, peer, tl.uint64)
    t = aboleth.put(ep, slots.at(RANK * N * 8), send, N * 8)
    s = aboleth.signal(ep, flags.at(RANK), epoch, after=t)
    aboleth.wait(s)


@triton.jit(do_not_specialize=["epoch"])
def wait_peers(flags, peers, epoch):
    aboleth.wait_signal(flags + tl.load(peers + tl.program_id(0)), epoch)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--transport", default="auto",
                        help="auto (P2P within a node, RDMA between), p2p, "
                             "rdma or proxy")
    parser.add_argument("--rounds", type=int, default=1000)
    args = parser.parse_args()
    if args.rounds < 1:
        raise SystemExit("--rounds must be >= 1")

    local = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local)
    device = torch.device("cuda", local)
    dist.init_process_group("gloo")
    rank, size = dist.get_rank(), dist.get_world_size()

    world = World(rank, size, device=local,
                  bootstrap=TorchDistributedBootstrap(dist.group.WORLD))
    world.connect_all(transport=args.transport)
    # Disjoint send slice per peer (max size - 1 programs) plus receive slots.
    send_slots = max(1, size - 1)
    arena = torch.zeros((send_slots + size) * N, dtype=torch.float64,
                        device=device)
    flags = torch.zeros(size, dtype=torch.uint64, device=device)
    reg_arena, reg_flags = world.register(arena), world.register(flags)
    regions = {
        "send": world.region("send", reg_arena, arena[:send_slots * N]),
        "slots": world.region("slots", reg_arena, arena[send_slots * N:]),
        "flags": world.region("flags", reg_flags, flags),
    }
    table = world.exchange_regions(regions, tag="cg-test-exchange")
    send_key = table.local("send").lkey

    partitions = {}  # transport -> peers, from (peer, transport) pairs
    for peer, transport in world.transport_geography:
        if peer != rank:
            partitions.setdefault(transport, []).append(peer)
    peer_lists = {name: torch.tensor(peers, dtype=torch.int32, device=device)
                  for name, peers in partitions.items()}
    every_peer = torch.tensor([p for p in range(size) if p != rank],
                              dtype=torch.int32, device=device)

    lines = [None] * size
    dist.all_gather_object(lines, (
        f"rank {rank} ({os.uname().nodename} GPU {local}): "
        + ", ".join(f"{len(p)} peer(s) over {name}"
                    for name, p in partitions.items())))
    if rank == 0:
        print("\n".join(lines), flush=True)

    def run(first, last):
        for e in range(first, last):
            for name, peers in partitions.items():
                with world.compilation(peers=peers):
                    put_values[(len(peers),)](
                        table.endpoint_handles, arena[:send_slots * N],
                        send_key, table.regions("slots"),
                        table.regions("flags"), peer_lists[name], e,
                        RANK=rank, N=N, num_warps=4)
            if size > 1:
                # Every Aboleth op compiles inside a compilation scope;
                # wait_signal uses no endpoint, so any partition does.
                with world.compilation(peers=next(iter(partitions.values()))):
                    wait_peers[(size - 1,)](flags, every_peer, e, num_warps=1)

    run(1, 11)  # compile and warm up
    torch.cuda.synchronize()
    dist.barrier()
    start = time.perf_counter()
    run(11, 11 + args.rounds)
    torch.cuda.synchronize()
    us = (time.perf_counter() - start) / args.rounds * 1e6
    last = 10 + args.rounds

    slots = arena[send_slots * N:].view(size, N).cpu()
    expected = (torch.arange(size, dtype=torch.float64)[:, None] * 1e6
                + last * 1e3 + torch.arange(N, dtype=torch.float64)[None, :])
    peers = torch.arange(size) != rank
    wrong = torch.tensor([int((slots[peers] != expected[peers]).sum())])
    dist.all_reduce(wrong)
    if rank == 0:
        print(f"{args.rounds} rounds with {size - 1} peers: "
              f"{'correct' if wrong.item() == 0 else 'WRONG'}, {us:.1f} us "
              f"per round launched one by one", flush=True)
    dist.barrier()
    table.close()
    world.close()
    dist.destroy_process_group()
    return 0 if wrong.item() == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
