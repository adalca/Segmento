"""Chunk sizes that fit in free GPU memory."""
from typing import Callable

import torch

# fraction of the free GPU memory a chunk's tensors may take: PyTorch's caching allocator reserves more than the
# tensors it holds when freed blocks cannot be reused (1.4x for a chunk of the attention readout)
HEADROOM = 0.6


def peak_memory(fn: Callable[[], object], device: torch.device) -> int:
    """GPU memory (bytes) that the tensors of `fn()` take at its peak, beyond what was allocated before."""
    base = torch.cuda.memory_allocated(device)
    torch.cuda.reset_peak_memory_stats(device)
    fn()
    return torch.cuda.max_memory_allocated(device) - base


def slope(fn: Callable[[int], object], n1: int, n2: int, device: torch.device) -> float:
    """Peak memory (bytes) that `fn(n)` adds per item, from n1 to n2 items."""
    return (peak_memory(lambda: fn(n2), device) - peak_memory(lambda: fn(n1), device)) / (n2 - n1)


def usable_memory(device: torch.device) -> float:
    """HEADROOM of the free GPU memory (bytes). PyTorch's cached blocks are released first: they are fragmented, so
    they cannot be counted as free for the large allocations of a chunk."""
    torch.cuda.empty_cache()
    free, _ = torch.cuda.mem_get_info(device)
    return HEADROOM * free


def fit_chunk(budget: float, fixed: int, per_item: float, total: int) -> int:
    """The largest number of items, at most `total`, with `fixed + items * per_item` bytes within `budget`."""
    if per_item <= 0:
        return total
    n = int((budget - fixed) // per_item)
    if n < 1:
        raise RuntimeError(f"not enough free GPU memory: {budget / 2**30:.2f} GiB usable, one step needs "
                           f"{(fixed + per_item) / 2**30:.2f} GiB")
    return min(total, n)
