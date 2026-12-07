"""Device-to-host copies that do not crawl on unified memory (attar._d2h.numpy).

On a GB10 (CPU and GPU share memory) a CUDA copy into host memory whose pages were never touched runs at about
100 MB/s (each fresh page is faulted in during the copy). A large `t.cpu()` gets such pages (glibc maps every
allocation above 32 MB afresh, and a heap that grows is fresh too), so 250 MB takes 2-3 s. Touching the pages on
the CPU first (a parallel zero fill, ~10 ms for 250 MB) makes the same copy run at full speed. Unlike a pinned
staging buffer (as fast once allocated; 0.05-0.12 s of cudaHostAlloc per new size, and torch keeps the block,
rounded up to a power of two, cached) this holds no pinned memory and costs the same on first use."""
import torch

MIN_BYTES = 1 << 20     # below: a plain copy (small blocks come from a warm heap)


def tensor(t):
    """t on the CPU (a copy when t is on a GPU), a large one through pre-touched host pages."""
    if t.device.type != 'cuda' or t.numel() * t.element_size() < MIN_BYTES:
        return t.cpu()
    t = t.detach()
    out = torch.empty(t.shape, dtype=t.dtype)
    out.zero_()                          # fault the pages in on the CPU, before the copy
    out.copy_(t)
    return out


def numpy(t):
    """t's values as a numpy array (t.cpu().numpy(), a large one from a GPU through pre-touched host pages)."""
    return tensor(t).numpy()
