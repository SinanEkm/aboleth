"""NCCL's device API from Triton: GPU-initiated communication over NVLink
(LSA) and the network (GIN).

Host side (`Comm`): an NCCL communicator of the program's own, created from a
unique id shared through torch.distributed, symmetric windows viewed as torch
tensors, and a device communicator for the kernels. Device side: Triton
functions calling the wrappers in nccl_triton.cu, compiled to bitcode by
build.sh. Kernels that use them pass `extern_libs=extern_libs()` at launch.

Every device function is called by the whole program: thread 0 issues the
operation and the block synchronizes where its threads depend on it (see
nccl_triton.cu). Handles, addresses and offsets are int64.
"""

from __future__ import annotations

import ctypes
import pathlib
from dataclasses import dataclass

import numpy as np
import torch
import torch.distributed as dist
import triton.language as tl

HERE = pathlib.Path(__file__).resolve().parent
LIB_NAME = "nccl_triton"
GIN_NONE, GIN_PROXY, GIN_GDAKI = 0, 2, 3
_host = None


def host():
    global _host
    if _host is None:
        _host = ctypes.CDLL(str(HERE / "libnccl_triton_host.so"))
        u64 = ctypes.c_uint64
        u64p = ctypes.POINTER(ctypes.c_uint64)
        i32 = ctypes.c_int
        i32p = ctypes.POINTER(ctypes.c_int)
        _host.nt_error.argtypes = [i32]
        _host.nt_error.restype = ctypes.c_char_p
        _host.nt_unique_id.argtypes = [ctypes.c_char_p]
        _host.nt_unique_id.restype = i32
        _host.nt_init.argtypes = [ctypes.c_char_p, i32, i32, u64p]
        _host.nt_init.restype = i32
        _host.nt_properties.argtypes = [u64, i32p, i32p, i32p]
        _host.nt_properties.restype = i32
        _host.nt_lsa_team.argtypes = [u64, i32p, i32p, i32p]
        _host.nt_lsa_team.restype = i32
        _host.nt_window.argtypes = [u64, ctypes.c_size_t, u64p, u64p]
        _host.nt_window.restype = i32
        _host.nt_window_destroy.argtypes = [u64, u64, u64]
        _host.nt_window_destroy.restype = i32
        _host.nt_dev_comm.argtypes = [u64, i32, u64p]
        _host.nt_dev_comm.restype = i32
        _host.nt_dev_comm_destroy.argtypes = [u64, u64]
        _host.nt_dev_comm_destroy.restype = i32
        _host.nt_destroy.argtypes = [u64]
        _host.nt_destroy.restype = i32
        _host.nt_wait_host_flag.argtypes = [u64, u64]
        _host.nt_wait_host_flag.restype = None
    return _host


def wait_host_flag(flag_tensor: torch.Tensor, target: int) -> None:
    """Spin on a host-pinned int64/uint64 scalar tensor until >= `target`."""
    host().nt_wait_host_flag(flag_tensor.data_ptr(), target)


def check(code):
    if code:
        raise RuntimeError(f"nccl_triton: {host().nt_error(code).decode()} "
                           f"({code})")


def bitcode(device=None) -> str:
    major, minor = torch.cuda.get_device_capability(device)
    path = HERE / f"nccl_triton_sm{major}{minor}.bc"
    if not path.exists():
        raise FileNotFoundError(f"{path}: run gin/build.sh bitcode")
    return str(path)


def extern_libs(device=None) -> dict:
    return {LIB_NAME: bitcode(device)}


@dataclass
class Window:
    """A symmetric window: `tensor` views this rank's copy (float64 or the
    dtype asked for); `handle` is the ncclWindow_t for the kernels."""
    tensor: torch.Tensor
    handle: int
    address: int


class _CudaArray:
    def __init__(self, address, count, typestr):
        self.__cuda_array_interface__ = {
            "shape": (count,), "typestr": typestr, "data": (address, False),
            "version": 3}


class Comm:
    """This program's NCCL communicator over the default process group."""

    def __init__(self, device):
        self.rank, self.size = dist.get_rank(), dist.get_world_size()
        self.device = torch.device(device)
        id_bytes = ctypes.create_string_buffer(128)
        if self.rank == 0:
            check(host().nt_unique_id(id_bytes))
        shared = [bytes(id_bytes.raw)]
        dist.broadcast_object_list(shared, src=0)
        handle = ctypes.c_uint64()
        check(host().nt_init(shared[0], self.size, self.rank,
                             ctypes.byref(handle)))
        self.handle = handle.value
        api, multimem, gin = ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
        check(host().nt_properties(ctypes.c_uint64(self.handle),
                                   ctypes.byref(api), ctypes.byref(multimem),
                                   ctypes.byref(gin)))
        self.device_api = bool(api.value)
        self.multimem = bool(multimem.value)
        self.gin_type = gin.value
        lsa_size, lsa_rank = ctypes.c_int(), ctypes.c_int()
        lsa_of = (ctypes.c_int * self.size)()
        check(host().nt_lsa_team(ctypes.c_uint64(self.handle),
                                 ctypes.byref(lsa_size), ctypes.byref(lsa_rank),
                                 lsa_of))
        self.lsa_size, self.lsa_rank = lsa_size.value, lsa_rank.value
        # For each world rank: its rank in this rank's LSA team, or -1.
        self.lsa_of = np.array(lsa_of, dtype=np.int32)
        self.dev_comm = None
        self._windows: list[Window] = []
        self._closed = False
        if not self.device_api:
            self.close()
            raise RuntimeError(
                f"rank {self.rank}: NCCL communicator does not support the "
                "device API")

    def window(self, count, dtype=torch.float64) -> Window:
        """A zeroed symmetric window of `count` elements (collective)."""
        itemsize = torch.empty(0, dtype=dtype).element_size()
        nbytes = max(4096, -(-count * itemsize // 4096) * 4096)
        address, handle = ctypes.c_uint64(), ctypes.c_uint64()
        check(host().nt_window(self.handle, nbytes, ctypes.byref(address),
                               ctypes.byref(handle)))
        typestr = {torch.float64: "<f8", torch.int64: "<i8",
                   torch.uint64: "<u8", torch.int32: "<i4"}[dtype]
        tensor = torch.as_tensor(_CudaArray(address.value, count, typestr),
                                 device=self.device)
        win = Window(tensor, handle.value, address.value)
        self._windows.append(win)
        return win

    def create_dev_comm(self, gin_signals):
        """The device communicator, with `gin_signals` GIN signals (0 for
        none); collective. Its device address is `self.dev_comm`."""
        if gin_signals > 0 and self.gin_type == GIN_NONE:
            raise RuntimeError(
                f"rank {self.rank}: requested {gin_signals} GIN signal(s) "
                "but NCCL reports GIN_NONE")
        if self.dev_comm is not None:
            check(host().nt_dev_comm_destroy(self.handle, self.dev_comm))
            self.dev_comm = None
        device = ctypes.c_uint64()
        check(host().nt_dev_comm(self.handle, gin_signals,
                                 ctypes.byref(device)))
        self.dev_comm = device.value
        return self.dev_comm

    def close(self):
        """Destroy the device communicator, windows and NCCL communicator
        (collective; safe to call more than once)."""
        if self._closed:
            return
        self._closed = True
        if self.dev_comm is not None:
            check(host().nt_dev_comm_destroy(self.handle, self.dev_comm))
            self.dev_comm = None
        while self._windows:
            win = self._windows.pop()
            check(host().nt_window_destroy(self.handle, win.address,
                                           win.handle))
        if self.handle:
            check(host().nt_destroy(self.handle))
            self.handle = 0

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


# Device functions (see nccl_triton.cu).

def _call(symbol, args, types, ret, _semantic):
    # Handles, addresses and offsets are int64 on the Triton side (the bits
    # of the C functions' uint64_t): cast int arguments to the declared type.
    args = [_semantic.cast(_semantic.to_tensor(a), t)
            for a, t in zip(args, types)]
    return tl.core.extern_elementwise(
        LIB_NAME, bitcode(), args, {types: (symbol, ret)}, is_pure=False,
        _semantic=_semantic)


@tl.core.extern
def lsa_pointer(window, offset, peer, _semantic=None):
    """Address of `offset` bytes into LSA rank `peer`'s copy of `window`."""
    return _call("nt_lsa_pointer", [window, offset, peer],
                 (tl.int64, tl.int64, tl.int32), tl.int64, _semantic)


@tl.core.extern
def local_pointer(window, offset, _semantic=None):
    """Address of `offset` bytes into this rank's copy of `window`."""
    return _call("nt_local_pointer", [window, offset],
                 (tl.int64, tl.int64), tl.int64, _semantic)


@tl.core.extern
def lsa_signal(flag, value, _semantic=None):
    """After the block's LSA stores: set the flag at LSA address `flag` to
    `value` (release)."""
    return _call("nt_lsa_signal", [flag, value], (tl.int64, tl.int64),
                 tl.int32, _semantic)


@tl.core.extern
def lsa_wait(flag, value, _semantic=None):
    """Wait until the local flag at address `flag` is at least `value`."""
    return _call("nt_lsa_wait", [flag, value], (tl.int64, tl.int64),
                 tl.int32, _semantic)


@tl.core.extern
def gin_put_signal(comm, peer, dst_window, dst_offset, src_window, src_offset,
                   nbytes, signal, _semantic=None):
    """After the block's stores: put `nbytes` to world rank `peer` over GIN
    and increment its signal `signal`."""
    return _call("nt_gin_put_signal",
                 [comm, peer, dst_window, dst_offset, src_window, src_offset,
                  nbytes, signal],
                 (tl.int64, tl.int32, tl.int64, tl.int64, tl.int64,
                  tl.int64, tl.int64, tl.int32), tl.int32, _semantic)


@tl.core.extern
def gin_put_value_signal(comm, peer, dst_window, dst_offset, value, signal,
                         _semantic=None):
    """Put an inline float64 `value` to world rank `peer` over GIN (no source
    HBM DMA read) and increment its signal `signal`."""
    return _call("nt_gin_put_value_signal",
                 [comm, peer, dst_window, dst_offset, value, signal],
                 (tl.int64, tl.int32, tl.int64, tl.int64, tl.float64,
                  tl.int32), tl.int32, _semantic)


@tl.core.extern
def gin_wait(comm, signal, least, _semantic=None):
    """Wait until this rank's GIN signal `signal` is at least `least`."""
    return _call("nt_gin_wait", [comm, signal, least],
                 (tl.int64, tl.int32, tl.int64), tl.int32, _semantic)


@tl.core.extern
def gin_flush(comm, _semantic=None):
    """Wait until this block's GIN puts have read their sources."""
    return _call("nt_gin_flush", [comm], (tl.int64,), tl.int32, _semantic)
