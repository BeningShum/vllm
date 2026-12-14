# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""One host allocation with per-process CUDA registrations."""

import ctypes
import math
import mmap
import os

import torch
import torch.distributed as dist

from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor


def anonymous_fd():
    if hasattr(os, "memfd_create"):
        return os.memfd_create("moe-cold-bf16", flags=os.MFD_CLOEXEC)
    # Python builds targeting older glibc may omit the wrapper even on a modern host.
    libc = ctypes.CDLL(None, use_errno=True)
    libc.memfd_create.argtypes = [ctypes.c_char_p, ctypes.c_uint]
    libc.memfd_create.restype = ctypes.c_int
    fd = libc.memfd_create(b"moe-cold-bf16", 1)
    if fd < 0:
        errno = ctypes.get_errno()
        raise OSError(errno, os.strerror(errno))
    return fd


class PinnedShared:
    def __init__(self, shape):
        self.nbytes = 2 * math.prod(shape)
        rank = dist.get_rank()
        if rank == 0:
            self.fd = anonymous_fd()
            os.ftruncate(self.fd, self.nbytes)
        info = [(os.getpid(), self.fd) if rank == 0 else None]
        dist.broadcast_object_list(info, src=0)
        if rank != 0:
            pid, fd = info[0]
            self.fd = os.open(f"/proc/{pid}/fd/{fd}", os.O_RDWR)
        self.mapping = mmap.mmap(
            self.fd,
            self.nbytes,
            flags=mmap.MAP_SHARED,
            prot=mmap.PROT_READ | mmap.PROT_WRITE,
        )
        self.cpu = torch.frombuffer(self.mapping, dtype=torch.bfloat16).view(*shape)
        self.ptr = self.cpu.data_ptr()
        status = torch.cuda.cudart().cudaHostRegister(self.ptr, self.nbytes, 3)
        code = int(status[0] if isinstance(status, tuple) else status)
        if code:
            self.cpu = None
            self.mapping.close()
            os.close(self.fd)
            raise RuntimeError(f"cudaHostRegister returned {code}")
        self.gpu = get_accelerator_view_from_cpu_tensor(self.cpu)

    def close(self):
        if self.cpu is None:
            return
        self.gpu = None
        torch.cuda.cudart().cudaHostUnregister(self.ptr)
        self.cpu = None
        self.mapping.close()
        os.close(self.fd)
