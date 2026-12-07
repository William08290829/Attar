"""attar.route.instantgr: the tree DP against brute force, the trees, the batches, and a full route of a zoo design."""
import itertools
import json
import os
import unittest

import numpy as np
import torch

from common import MEDIUM, need
from attar.route import instantgr as IG


class _Stub:
    """The part of router._Layers that _Costs reads: per layer its capacities and usage."""

    def __init__(self, caps, use):
        self.caps, self.use = caps, use


def _grid(rng, nx, ny, horiz):
    caps, use = {}, {}
    for l, h in enumerate(horiz):
        shape = (ny, nx - 1) if h else (nx, ny - 1)
        caps[l] = torch.as_tensor(rng.integers(0, 3, shape), dtype=torch.float32)
        use[l] = torch.as_tensor(rng.integers(0, 3, shape), dtype=torch.float32)
    return caps, use


def _edge_costs(caps, use, pres):
    return {l: 1 + pres * (use[l] + 1 - caps[l]).clamp(min=0) for l in caps}


def _run_dp(T, horiz, caps, use, pres, via):
    L = len(horiz)
    DP = IG._DP(T, np.asarray(horiz), via, 'cpu')
    C = IG._Costs(_Stub(caps, use), list(range(L)), {l: 0.0 for l in range(L)}, pres, 'cpu')
    depth = T['depth']
    groups = [torch.as_tensor(np.nonzero(depth == k)[0]) for k in range(int(depth.max()), 0, -1)]
    for idx in groups:
        DP.up(idx, C)
    root = torch.as_tensor(np.nonzero(T['parent'] < 0)[0])
    DP.root(root)
    for idx in reversed(groups):
        DP.down(idx)
    return DP, root


def _cost(T, horiz, ec, via, choice):
    """Total cost of one choice per edge: (child-end layer, parent-end layer); the bend from the child-end layer's
    direction. Wires, bend vias, and at every node a via stack over its pins and the legs that end there."""
    x, y, par = T['x'], T['y'], T['parent']
    N = len(x)
    lo_ = T['rmin'].astype(float).copy(); hi_ = T['rmax'].astype(float).copy()
    lo_[T['rmin'] >= len(horiz)] = np.inf; hi_[T['rmax'] < 0] = -np.inf
    tot = 0.0

    def run(l, line, a, b):
        a, b = min(a, b), max(a, b)
        return float(ec[l][line, a:b].sum())
    for i in range(N):
        p = par[i]
        if p < 0:
            continue
        lc, lp = choice[i]
        cx, cy, px, py = x[i], y[i], x[p], y[p]
        if cy == py:
            assert lc == lp and horiz[lc]
            tot += run(lc, cy, cx, px)
        elif cx == px:
            assert lc == lp and not horiz[lc]
            tot += run(lc, cx, cy, py)
        else:
            assert horiz[lc] != horiz[lp]
            if horiz[lc]:
                tot += run(lc, cy, cx, px) + run(lp, px, cy, py)
            else:
                tot += run(lc, cx, cy, py) + run(lp, py, cx, px)
            tot += via * abs(lc - lp)
        lo_[i] = min(lo_[i], lc); hi_[i] = max(hi_[i], lc)
        lo_[p] = min(lo_[p], lp); hi_[p] = max(hi_[p], lp)
    return tot + via * float(np.sum(hi_ - lo_))


def _options(T, horiz, i):
    """Every (child-end, parent-end) layer pair of the edge of node i."""
    L = len(horiz)
    p = T['parent'][i]
    if T['y'][i] == T['y'][p]:
        return [(l, l) for l in range(L) if horiz[l]]
    if T['x'][i] == T['x'][p]:
        return [(l, l) for l in range(L) if not horiz[l]]
    return [(c, q) for c in range(L) for q in range(L) if horiz[c] != horiz[q]]


def _random_tree(rng, n, nx, ny, L):
    cells = rng.choice(nx * ny, n, replace=False)
    x, y = cells // ny, cells % ny
    if n > 2:                                          # one straight edge at least, often more
        x[1] = x[0]
    parent = np.array([-1] + [int(rng.integers(0, i)) for i in range(1, n)])
    depth = np.zeros(n, np.int64)
    for i in range(1, n):
        depth[i] = depth[parent[i]] + 1
    rmin = np.full(n, L); rmax = np.full(n, -1)
    for i in range(n):
        if rng.random() < 0.6:
            a, b = sorted(rng.integers(0, L, 2))
            rmin[i], rmax[i] = a, b
    return dict(x=x.astype(np.int64), y=y.astype(np.int64), parent=parent, depth=depth, rmin=rmin, rmax=rmax)


class TreeDPTest(unittest.TestCase):
    def test_dp_is_the_brute_force_optimum(self):
        """On random trees and edge costs: the DP's cost is the minimum over every layer choice of every edge, and
        the choice it keeps on the way down costs exactly that."""
        rng = np.random.default_rng(0)
        for horiz in ((True, False, True, False), (False, True, False, True, False)):
            L = len(horiz)
            for trial in range(25):
                n = int(rng.integers(2, 5))
                nx, ny = int(rng.integers(3, 7)), int(rng.integers(3, 7))
                caps, use = _grid(rng, nx, ny, horiz)
                pres, via = float(rng.uniform(0.5, 3)), float(rng.uniform(0.5, 3))
                T = _random_tree(rng, n, nx, ny, L)
                DP, root = _run_dp(T, horiz, caps, use, pres, via)
                ec = _edge_costs(caps, use, pres)
                best = DP.D[root].min().item()
                edges = [i for i in range(n) if T['parent'][i] >= 0]
                brute = min(_cost(T, horiz, ec, via, dict(zip(edges, combo)))
                            for combo in itertools.product(*[_options(T, horiz, i) for i in edges]))
                self.assertAlmostEqual(best, brute, places=3, msg='trial %d' % trial)
                kept = {i: (int(DP.lc[i]), int(DP.lp[i])) for i in edges}
                self.assertAlmostEqual(_cost(T, horiz, ec, via, kept), brute, places=3, msg='trial %d' % trial)

    def test_trees(self):
        """Points of a net in one gcell are one node (its pins' layers in its stack); a cycle through it is cut; every
        net is one tree rooted at its center."""
        # net 0: a path (0,0)-(3,0)-(3,3)-(0,3) and back to (0,0) through a second point in gcell (0,0): a cycle
        # net 1: a star around (5,5)
        e = np.array([[0, 0, 3, 0], [3, 0, 3, 3], [0, 3, 3, 3], [0, 0, 0, 3],
                      [5, 5, 7, 5], [5, 5, 5, 7], [3, 5, 5, 5]])
        enet = np.array([0, 0, 0, 0, 1, 1, 1])
        gp = np.array([[0, 0], [0, 0], [3, 3], [7, 5], [3, 5]])
        play = np.array([1, 3, 2, 9, 2])                # lo = 2 (range indices: level - 2), L = 4
        p_net = np.array([0, 0, 0, 1, 1])
        ok = np.ones(5, bool)
        T = IG._trees(e, enet, gp, play, p_net, ok, 2, 4, 10, 10)
        self.assertEqual(len(T['x']), 4 + 4)
        par = T['parent']
        for net in (0, 1):
            m = T['net'] == net
            self.assertEqual(int((par[m] < 0).sum()), 1)                 # one root
            self.assertEqual(int((par[m] >= 0).sum()), int(m.sum()) - 1) # a tree: the cycle cut
        hub = np.nonzero((T['net'] == 1) & (T['x'] == 5) & (T['y'] == 5))[0][0]
        self.assertLess(par[hub], 0)                                      # the star's center is its root
        n00 = np.nonzero((T['net'] == 0) & (T['x'] == 0) & (T['y'] == 0))[0][0]
        self.assertEqual((T['rmin'][n00], T['rmax'][n00]), (0, 1))       # levels 1 and 3: range 0 (clipped) to 1
        n75 = np.nonzero((T['net'] == 1) & (T['x'] == 7) & (T['y'] == 5))[0][0]
        self.assertEqual((T['rmin'][n75], T['rmax'][n75]), (3, 3))       # level 9: clipped to the top layer
        for i in np.nonzero(par >= 0)[0]:                                # depth = parent's + 1
            self.assertEqual(T['depth'][i], T['depth'][par[i]] + 1)

    def test_batches_share_no_gcell(self):
        rng = np.random.default_rng(1)
        n, nx, ny = 300, 30, 30
        cx = torch.as_tensor(rng.integers(0, nx, n)); cy = torch.as_tensor(rng.integers(0, ny, n))
        px = torch.as_tensor(rng.integers(0, nx, n)); py = torch.as_tensor(rng.integers(0, ny, n))
        net = torch.as_tensor(rng.integers(0, 120, n))
        fn, fx, fy = IG._footprint(cx, cy, px, py, net, 'cpu')
        fc = fx * ny + fy
        rank = torch.randperm(120, generator=torch.Generator().manual_seed(0))
        alive = torch.ones(120, dtype=torch.bool); alive[::7] = False
        for mb in (1000, 5):
            batch, nb = IG._batches(fn, fc, rank, alive, nx * ny, mb)
            self.assertTrue(((batch >= 0) == alive).all())
            self.assertLessEqual(nb, mb)
            for b in range(nb if mb == 1000 else nb - 1):                  # the last of a capped run takes the rest
                m = batch[fn] == b
                cells = torch.stack([fn[m], fc[m]], 1).unique(dim=0)
                self.assertEqual(len(cells[:, 1].unique()), len(cells), 'batch %d shares a gcell' % b)


class InstantGRDesignTest(unittest.TestCase):
    def test_route_a_design(self):
        """Every net with pins in two or more gcells routed, every pin reached, no overflow left, the wirelength of
        the L-shapes over the trees (no detours), and the same nets routed as attar.route.global_route."""
        from attar import route
        from attar.timing import grpar
        d = need(MEDIUM)
        d.load_reference()
        rt, st = route.instantgr_route(d, verbose=False)              # (the phase 1 router, called directly)
        ref, st_ref = route.global_route(d, verbose=False)
        self.assertEqual(st['router'], 'instantgr')
        self.assertEqual(st['overflow_3d'], 0)
        self.assertTrue(np.array_equal(rt.routed(), ref.routed()))
        with open(os.path.join(d.path, 'timing.json')) as f:
            net = grpar.build(d, rt, json.load(f)['rc'])
        self.assertEqual(net['pins_missing'], 0)
        self.assertLessEqual(st['wirelength_um'], st_ref['wirelength_um'] * 1.02)
        res = d.timing(routes=rt)                                          # the routes time
        self.assertTrue(torch.isfinite(res.setup).any())
        with self.assertRaises(ValueError):
            d.global_route(engine='maze')


if __name__ == '__main__':
    unittest.main()
