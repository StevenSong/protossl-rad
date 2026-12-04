# All-reduce probe from NVIDIA/nccl#2345, run by slurm/nccl_probe.sh under torchrun. Additionally reports the NCCL
# library each rank actually loaded (torch.cuda.nccl.version() is the compile-time version, not the runtime one).
import ctypes
import os

import torch
import torch.distributed as dist

dist.init_process_group("nccl")
torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
x = torch.ones(64 * 1024 * 1024, device="cuda")
for _ in range(3):
    dist.all_reduce(x)
torch.cuda.synchronize()

libs = sorted({line.split()[-1] for line in open("/proc/self/maps") if "libnccl.so" in line})
version = ctypes.c_int()
ctypes.CDLL(libs[0]).ncclGetVersion(ctypes.byref(version))
correct = bool((x == dist.get_world_size() ** 3).all())
line = f"rank {dist.get_rank()}: NCCL {version.value} from {libs}, all_reduce correct: {correct}"
# Gathered to rank 0, which prints them in rank order: concurrent prints from the ranks interleave and can get lost.
lines = [None] * dist.get_world_size()
dist.all_gather_object(lines, line)
if dist.get_rank() == 0:
    print("\n".join(lines), flush=True)
dist.destroy_process_group()
