"""Tensor kernels shared by the Evaluator and the engines (attar.algo). Pure PyTorch, exact, no Python loops over objects.

Rectangles on a bin grid: the exact overlap of a rectangle [x0, x1] x [y0, y1] with bin (i, j) factorises as
ox_i * oy_j, and ox = g(x0) - g(x1) where g(c)_i = clamp(X_{i+1} - c, 0, bw) is a cumulative sum of a sequence
with two non-zeros. So a whole map of overlaps is: scatter 4 corners x 4 entries per rectangle into an
(nx+1, ny+1) array, then one 2D cumulative sum. Integrating a field over rectangles is the transpose: suffix-sum
the field once, gather the same 16 entries per rectangle. Both are O(#rects + #bins).
"""
import contextlib
import warnings

import torch


@contextlib.contextmanager
def deterministic_off():
    """Run the block with torch.use_deterministic_algorithms off. For code that is reproducible by construction (no
    float atomics: the timer) and captures CUDA graphs: under the flag, PyTorch swaps scatter / index_put for sorting
    versions that cannot be captured ("operation not permitted when stream is capturing"), e.g. when a timing
    callback runs inside a deterministic global placement. The graph captured here is the one the flag-off run uses."""
    prev, prev_w = torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled()
    if not prev:
        yield
        return
    torch.use_deterministic_algorithms(False)
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(prev, warn_only=prev_w)


@contextlib.contextmanager
def deterministic_algorithms():
    """Run the block with torch.use_deterministic_algorithms on, so that GPU results do not change from run to run
    (scatter adds sorted; kernels.cumsum a fixed-order scan). cuBLAS products are let through: on one stream they are
    bitwise reproducible on GPUs of the same model (NVIDIA's cuBLAS documentation, "Results reproducibility"; the
    CUBLAS_WORKSPACE_CONFIG that PyTorch asks for concerns several streams sharing a workspace). Any other operation
    without a deterministic implementation is reported in one warning after the block."""
    prev, prev_w = torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(True, warn_only=True)
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            yield
    finally:
        torch.use_deterministic_algorithms(prev, warn_only=prev_w)
    other = set()
    for w in caught:
        m = str(w.message)
        if 'does not have a deterministic implementation' in m or 'this operation is not deterministic' in m:
            if 'CuBLAS' not in m:
                other.add(m.split(',')[0])
        else:
            warnings.warn_explicit(w.message, w.category, w.filename, w.lineno)
    if other:
        warnings.warn('attar: not deterministic in this run: %s' % '; '.join(sorted(other)), stacklevel=3)


def cumsum(x, dim):
    """x.cumsum(dim), reproducible on the GPU when torch.use_deterministic_algorithms is on (CUDA's cumsum adds in no
    fixed order): then a Hillis-Steele scan, log2(n) steps of elementwise adds in a fixed order."""
    if not (x.is_cuda and torch.are_deterministic_algorithms_enabled()):
        return x.cumsum(dim)
    x = x.movedim(dim, -1)
    n, k = x.shape[-1], 1
    while k < n:
        x = torch.cat([x[..., :k], x[..., k:] + x[..., :-k]], -1)
        k *= 2
    return x.movedim(-1, dim)


class Grid:
    """A uniform bin grid: origin (x0, y0), bin size (bw, bh), nx x ny bins."""

    def __init__(self, x0, y0, x1, y1, nx, ny, device):
        self.x0, self.y0 = float(x0), float(y0)
        self.nx, self.ny = int(nx), int(ny)
        self.bw, self.bh = (float(x1) - self.x0) / self.nx, (float(y1) - self.y0) / self.ny
        self.bin_area = self.bw * self.bh
        self.device = device

    @staticmethod
    def over_box(box, nx, ny, device):
        b = [float(v) for v in box]
        return Grid(b[0], b[1], b[2], b[3], nx, ny, device)

    def _deltas(self, c, origin, b, n):
        """For coordinates c: bin index k, and the two non-zeros of the step sequence g(c) at k and k + 1."""
        t = ((c - origin) / b).clamp(0, n)
        k = t.floor().clamp(max=n - 1)
        frac = (t - k) * b                       # part of bin k left of c
        first = b - frac                         # g(c) in bin k
        k = k.long()
        beyond = t >= n                          # c at/after the grid end: g = 0 everywhere
        first = torch.where(beyond, torch.zeros_like(first), first)
        second = torch.where(beyond, torch.zeros_like(frac), frac)
        return k, first, second

    def _corners(self, x0, y0, x1, y1):
        kx0, ax0, bx0 = self._deltas(x0, self.x0, self.bw, self.nx)
        kx1, ax1, bx1 = self._deltas(x1, self.x0, self.bw, self.nx)
        ky0, ay0, by0 = self._deltas(y0, self.y0, self.bh, self.ny)
        ky1, ay1, by1 = self._deltas(y1, self.y0, self.bh, self.ny)
        X = [(kx0, ax0, bx0, 1.0), (kx1, ax1, bx1, -1.0)]
        Y = [(ky0, ay0, by0, 1.0), (ky1, ay1, by1, -1.0)]
        return X, Y

    def corners(self, x0, y0, x1, y1):
        """The 16 (bin index, weight) entries of each rectangle, vectorized: idx (N, 16) into the (nx+1)(ny+1)
        array, w (N, 16) including the corner signs. Shared by accumulate_c and integrate_c."""
        kx0, ax0, bx0 = self._deltas(x0, self.x0, self.bw, self.nx)
        kx1, ax1, bx1 = self._deltas(x1, self.x0, self.bw, self.nx)
        ky0, ay0, by0 = self._deltas(y0, self.y0, self.bh, self.ny)
        ky1, ay1, by1 = self._deltas(y1, self.y0, self.bh, self.ny)
        # x: (N, 4) entries = corner x0 at k, k+1 (+), corner x1 at k, k+1 (-)
        kx = torch.stack([kx0, kx0 + 1, kx1, kx1 + 1], 1)
        wx = torch.stack([ax0, bx0, -ax1, -bx1], 1)
        ky = torch.stack([ky0, ky0 + 1, ky1, ky1 + 1], 1)
        wy = torch.stack([ay0, by0, -ay1, -by1], 1)
        idx = (kx[:, :, None] * (self.ny + 1) + ky[:, None, :]).reshape(-1, 16)
        w = (wx[:, :, None] * wy[:, None, :]).reshape(-1, 16)
        return idx, w

    def accumulate_c(self, c, value):
        idx, w = c
        D = torch.zeros((self.nx + 1) * (self.ny + 1), device=self.device, dtype=w.dtype)
        D.index_add_(0, idx.reshape(-1), (w * value[:, None]).reshape(-1))
        return cumsum(cumsum(D.view(self.nx + 1, self.ny + 1), 0), 1)[:self.nx, :self.ny]

    def integrate_c(self, fields, c):
        """fields (K, nx, ny) -> (N, K) integrals of each field over each rectangle."""
        idx, w = c
        K = fields.shape[0]
        R = torch.zeros(K, self.nx + 1, self.ny + 1, device=self.device, dtype=fields.dtype)
        R[:, :self.nx, :self.ny] = cumsum(cumsum(fields.flip(1).flip(2), 1), 2).flip(1).flip(2)
        g = R.view(K, -1)[:, idx]                       # (K, N, 16)
        return (g * w[None]).sum(2).T

    def accumulate(self, x0, y0, x1, y1, value, deterministic=False):
        """map[i, j] = sum_r value_r * overlap_area(rect_r, bin_ij). value: per unit area (e.g. 1 for cell area).
        deterministic: sum on the host in float64, in a fixed order (the same map every call; float atomics on the GPU
        add in any order); the map comes back in float64."""
        W = self.ny + 1
        D = torch.zeros((self.nx + 1) * W, device=self.device, dtype=value.dtype)
        X, Y = self._corners(x0, y0, x1, y1)
        idx, val = [], []
        for kx, ax, bx, sx in X:
            for ky, ay, by, sy in Y:
                s = sx * sy * value
                for dx, wx in ((0, ax), (1, bx)):
                    for dy, wy in ((0, ay), (1, by)):
                        idx.append((kx + dx) * W + (ky + dy)); val.append(s * wx * wy)
        if deterministic:
            D = torch.bincount(torch.cat(idx).cpu(), weights=torch.cat(val).double().cpu(), minlength=len(D))
            m = D.view(self.nx + 1, W).cumsum(0).cumsum(1)[:self.nx, :self.ny].to(self.device)
        else:
            D.index_add_(0, torch.cat(idx), torch.cat(val))
            m = cumsum(cumsum(D.view(self.nx + 1, W), 0), 1)[:self.nx, :self.ny]
        return m



def expand(cnt):
    """CSR expansion of counts (N,) int: (owner (sum,), rank (sum,)): the index of each entry's owner and the entry's
    rank within it, owners in order."""
    dev = cnt.device
    owner = torch.repeat_interleave(torch.arange(len(cnt), device=dev), cnt)
    rank = torch.arange(len(owner), device=dev) - torch.repeat_interleave(torch.cumsum(cnt, 0) - cnt, cnt)
    return owner, rank


def default_bins(n_objects, lo=16, hi=1024):
    """Power-of-two bin count per side, ~ sqrt(n) (as in ePlace / DREAMPlace)."""
    import math
    n = 2 ** int(round(math.log2(max(1.0, math.sqrt(max(1, n_objects))))))
    return max(lo, min(hi, n))


# -- boxes against boxes (macros) -------------------------------------------------------------------------------------
def overlapping_pairs(p, size, halo=0.0, chunk=2048, tol=1e-6):
    """The number of overlapping pairs (boxes grown by halo / 2 on each side; an overlap must exceed tol in both
    directions), in blocks of rows: memory O(chunk n)."""
    c = p + size / 2
    n = len(p)
    total = 0
    for i in range(0, n, chunk):
        ci, si = c[i:i + chunk], size[i:i + chunk]
        ov = ((si[:, None] + size[None]) / 2 + halo - (ci[:, None] - c[None]).abs() > tol).all(2)
        j = torch.arange(n, device=p.device)
        ov &= j[None] > torch.arange(i, i + len(ci), device=p.device)[:, None]       # each pair once
        total += int(ov.sum())
    return total


def overlapping(p, size, halo=0.0):
    """Macros overlapping another one (boxes grown by halo / 2 on each side)."""
    c = p + size / 2
    dc = (c[:, None] - c[None]).abs()
    ov = ((size[:, None] + size[None]) / 2 + halo - dc > 1e-6).all(2)
    ov.fill_diagonal_(False)
    return ov
