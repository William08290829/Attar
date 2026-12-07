"""attar.naive.instantgr: the DAG layer DP against brute force (every tree its DAG holds, each by cugr's tree DP), and a
full route of a zoo design."""
import json
import os
import unittest

import numpy as np
import torch

from common import need
from attar.naive import cugr as C
from attar.naive.instantgr_dag import Dag

GCD = 'after_fp/orfs_asap7/gcd'
DEV = torch.device('cpu')


def _grid(rng, nx, ny, L):
    """A _Grid3D on the CPU (cugr's torch costs) with random capacities and demands; routing layers 1..L-1,
    alternating directions."""
    horiz = [l % 2 == 1 for l in range(L)]
    g = {'layers': (1, L - 1), 'nx': nx, 'ny': ny, 'horizontal': horiz}
    h3 = rng.integers(0, 4, (L, ny, nx - 1)).astype(np.float32)
    v3 = rng.integers(0, 4, (L, ny - 1, nx)).astype(np.float32)
    G = C._Grid3D(g, h3, v3, DEV, 1.0, 1.5, np.full(L, 5.0), 1.0, 0.1)
    G.dh = torch.as_tensor(rng.integers(0, 4, (L, ny, nx - 1)), dtype=torch.float32)
    G.dv = torch.as_tensor(rng.integers(0, 4, (L, ny - 1, nx)), dtype=torch.float32)
    G.pres = 0.0
    G.costs()
    return G


def _objective(G, x, y, parent, slo, shi, typ, mid, l1, l2, l3):
    """The DP's objective of a routed tree: per node its via stack, per link its legs and the via stacks at its
    bends (all tensors over the nodes; parent -1 at the root)."""
    Vn = G.vias(x, y)
    ar = torch.arange(len(x))
    tot = float((Vn[ar, shi] - Vn[ar, slo]).sum())
    c = torch.nonzero(parent >= 0).flatten()
    p = parent[c]
    legs, bends = C._geometry(x[p], y[p], x[c], y[c], typ[c], mid[c])
    lays = (l1[c], l2[c], l3[c])
    for lg, ly in zip(legs, lays):
        W = G.leg(*lg)
        tot += float(W[torch.arange(len(c)), ly].sum())
    for (bx, by), la, lb in zip(bends, (l1[c], l2[c]), (l2[c], l3[c])):
        V = G.vias(bx, by)
        tot += float((V[torch.arange(len(c)), la] - V[torch.arange(len(c)), lb]).abs().sum())
    return tot


def _tree_dp(G, x, y, fl, fh, parent):
    """cugr's tree DP (its torch path, L-shapes) on one tree: the objective of its solution."""
    n = len(x)
    depth = np.zeros(n, np.int64)
    for v in range(n):                                  # (parents come first)
        if parent[v] >= 0:
            depth[v] = depth[parent[v]] + 1
    T = {'x': x.numpy(), 'y': y.numpy(), 'fl': fl.numpy(), 'fh': fh.numpy(), 'parent': parent.numpy(),
         'depth': depth, 'net': np.zeros(n, np.int64)}
    B = C._Batch(G, T, np.arange(n), 0, 0, 1 << 20)
    B.run()
    inv = torch.empty(n, dtype=torch.long)
    inv[B.gidx] = torch.arange(n)
    pick = lambda v: v[inv]  # noqa: E731
    return _objective(G, x, y, parent, pick(B.slo), pick(B.shi), pick(B.ctyp), pick(B.cmid), pick(B.l1),
                      pick(B.l2), pick(B.lay))


def _trees(D):
    """Every tree the DAG holds (per slot of a picked node one alternative): (node list, parent per node)."""
    slots = {}
    for s, p in enumerate(D.slot_par.tolist()):
        slots.setdefault(p, []).append(s)
    alts = {}
    for s, c in zip(D.e_slot.tolist(), D.e_child.tolist()):
        alts.setdefault(s, []).append(c)
    out = []

    def grow(frontier, nodes, par):
        if not frontier:
            out.append((list(nodes), dict(par)))
            return
        v, rest = frontier[0], frontier[1:]
        ss = slots.get(v, [])

        def choose(i, chosen):
            if i == len(ss):
                for c in chosen:
                    par[c] = v
                nodes.extend(chosen)
                grow(rest + chosen, nodes, par)
                del nodes[len(nodes) - len(chosen):]
                for c in chosen:
                    del par[c]
                return
            for c in alts[ss[i]]:
                choose(i + 1, chosen + [c])
        choose(0, [])
    r = int(D.roots[0])
    grow([r], [r], {r: -1})
    return out


class DagDPTest(unittest.TestCase):
    def test_brute_force(self):
        """The DAG DP's cost: the least over the DAG's trees of cugr's tree DP optimum; its traceback a tree of the
        DAG whose objective is that cost."""
        rng = np.random.default_rng(7)
        checked = shifted = 0
        for it in range(60):
            nx, ny, L = 9, 9, 4
            G = _grid(rng, nx, ny, L)
            n = int(rng.integers(3, 7))
            cells = rng.choice(nx * ny, n, replace=False)
            x = torch.as_tensor(cells % nx); y = torch.as_tensor(cells // nx)
            parent = torch.as_tensor([-1] + [int(rng.integers(0, v)) for v in range(1, n)])
            fl = torch.full((n,), L - 1, dtype=torch.long); fh = torch.zeros(n, dtype=torch.long)
            pins = [0] + [v for v in range(1, n) if rng.random() < 0.6 or not (parent == v).any()]
            for v in pins:
                lyr = int(rng.integers(0, 2))
                fl[v] = lyr; fh[v] = lyr
            ch = torch.as_tensor(rng.random((ny, nx - 1)) < 0.5); cv = torch.as_tensor(rng.random((ny - 1, nx)) < 0.5)
            CPH = torch.cat([torch.zeros(ny, 1), ch.float().cumsum(1)], 1)
            CPV = torch.cat([torch.zeros(nx, 1), cv.T.float().cumsum(1)], 1)
            D = Dag(x, y, fl, fh, parent, CPH, CPV, nx, ny, L, ratio=0.5, tracks=2)
            trees = _trees(D)
            if len(trees) > 400:
                continue
            r = D.run(G)
            best = float('inf')
            for nodes, par in trees:
                idx = {v: i for i, v in enumerate(nodes)}
                o = torch.as_tensor(nodes)
                pp = torch.as_tensor([idx[par[v]] if par[v] >= 0 else -1 for v in nodes])
                best = min(best, _tree_dp(G, D.X[o], D.Y[o], D.FL[o], D.FH[o], pp))
            root = int(D.roots[0])
            self.assertAlmostEqual(float(r['cost'][root]), best, places=6)
            pk = torch.nonzero(r['picked']).flatten()
            idx = torch.full((D.N,), -1, dtype=torch.long); idx[pk] = torch.arange(len(pk))
            pp = torch.where(r['parent'][pk] >= 0, idx[r['parent'][pk].clamp(min=0)], -1)
            got = _objective(G, D.X[pk], D.Y[pk], pp, r['slo'][pk], r['shi'][pk], r['typ'][pk], r['mid'][pk],
                             r['l1'][pk], r['l2'][pk], r['lay'][pk])
            self.assertAlmostEqual(got, best, places=6)
            self.assertEqual(int((r['parent'][pk] < 0).sum()), 1)           # one tree
            checked += 1
            shifted += len(trees) > 1
        self.assertGreater(checked, 30)
        self.assertGreater(shifted, 10)                                    # DAGs with detours among them


def _random_forest(rng, G, trees=1, n_lo=3, n_hi=25):
    """Random trees on G's grid (per tree x, y, fl, fh, parent (local)) and a random congestion view (CPH, CPV)."""
    nx, ny, L = G.nx, G.ny, G.L
    out = []
    for _ in range(trees):
        n = int(rng.integers(n_lo, n_hi))
        cells = rng.choice(nx * ny, n, replace=False)
        parent = np.asarray([-1] + [int(rng.integers(0, v)) for v in range(1, n)])
        fl = np.full(n, L - 1); fh = np.zeros(n, np.int64)
        for v in [0] + [v for v in range(1, n) if rng.random() < 0.6 or not (parent == v).any()]:
            lyr = int(rng.integers(0, 2)); fl[v] = lyr; fh[v] = lyr
        out.append((cells % nx, cells // nx, fl, fh, parent))
    ch = torch.as_tensor(rng.random((ny, nx - 1)) < 0.5); cv = torch.as_tensor(rng.random((ny - 1, nx)) < 0.5)
    CPH = torch.cat([torch.zeros(ny, 1), ch.float().cumsum(1)], 1)
    CPV = torch.cat([torch.zeros(nx, 1), cv.T.float().cumsum(1)], 1)
    return out, CPH, CPV


def _dag(G, forest, CPH, CPV, dev=DEV, ratio=0.5, tracks=3):
    """The Dag of the trees of forest together, and per tree node its tree."""
    off = np.r_[0, np.cumsum([len(t[0]) for t in forest])]
    t = lambda k: torch.as_tensor(np.concatenate([f[k] for f in forest]), dtype=torch.long, device=dev)  # noqa: E731
    par = torch.as_tensor(np.concatenate([np.where(f[4] >= 0, f[4] + o, -1) for f, o in zip(forest, off)]),
                          dtype=torch.long, device=dev)
    tree = torch.as_tensor(np.repeat(np.arange(len(forest)), np.diff(off)), dtype=torch.long, device=dev)
    D = Dag(t(0), t(1), t(2), t(3), par, CPH.to(dev), CPV.to(dev), G.nx, G.ny, G.L, ratio=ratio, tracks=tracks)
    return D, tree


def _on(G, dev):
    """A copy of the grid G on dev."""
    import copy
    H = copy.copy(G)
    for k, v in vars(G).items():
        if torch.is_tensor(v):
            setattr(H, k, v.clone().to(dev))
    H.dev = dev
    return H


def _commit_picked(G, D, r):
    from attar.naive.cugr_triton import commit
    from attar.naive.instantgr_triton import _Paths
    pk = torch.nonzero(r['picked']).flatten()
    commit(G, {'parent_t': r['parent'], 'x_t': D.X, 'y_t': D.Y},
           _Paths(r['typ'], r['mid'], r['l1'], r['l2'], r['lay']), pk, 1)


@unittest.skipUnless(torch.cuda.is_available() and C._TRITON_DP, 'needs CUDA and Triton')
class DagTritonTest(unittest.TestCase):
    def test_against_torch(self):
        """The Triton DP (double): the torch path's least cost; its traceback a tree of that objective. Single
        precision: within rounding."""
        cuda = torch.device('cuda')
        rng = np.random.default_rng(11)
        for it in range(60):
            G = _grid(rng, 12, 11, (4, 6, 9)[it % 3])
            forest, CPH, CPV = _random_forest(rng, G)
            D, _ = _dag(G, forest, CPH, CPV)
            Dc, _ = _dag(G, forest, CPH, CPV, dev=cuda)
            best = float(D.run(G, triton=False)['cost'][D.roots].sum())
            Gc = _on(G, cuda)
            for fp32 in (False, True):
                r = {k: v.cpu() for k, v in Dc.run(Gc, triton=True, fp32=fp32).items()}
                pk = torch.nonzero(r['picked']).flatten()
                idx = torch.full((D.N,), -1, dtype=torch.long); idx[pk] = torch.arange(len(pk))
                pp = torch.where(r['parent'][pk] >= 0, idx[r['parent'][pk].clamp(min=0)], -1)
                got = _objective(G, D.X[pk], D.Y[pk], pp, r['slo'][pk], r['shi'][pk], r['typ'][pk], r['mid'][pk],
                                 r['l1'][pk], r['l2'][pk], r['lay'][pk])
                places = 3 if fp32 else 6
                self.assertAlmostEqual(float(r['cost'][D.roots].sum()) / best, 1.0, places=places)
                self.assertAlmostEqual(got / best, 1.0, places=places)
                self.assertEqual(int((r['parent'][pk] < 0).sum()), 1)

    def test_batches(self):
        """DagRun over a forest in batches (a tree each, its demand committed after it): per batch the cost of its
        tree's own DAG routed after the trees before it, and the same demand in the end."""
        from attar.naive.instantgr_triton import DagRun
        cuda = torch.device('cuda')
        rng = np.random.default_rng(5)
        for it in range(10):
            G = _on(_grid(rng, 12, 11, 6), cuda)
            G2 = _on(G, cuda)
            forest, CPH, CPV = _random_forest(rng, G, trees=4)
            D, tree = _dag(G, forest, CPH, CPV, dev=cuda)
            R = DagRun(D, tree[D.orig], len(forest), fp32=False)
            for b in range(len(forest)):
                G.costs()
                R.route(b, G, commit=True)
                Db, _ = _dag(G2, forest[b:b + 1], CPH, CPV, dev=cuda)
                G2.costs()
                rb = Db.run(G2, triton=True, fp32=False)
                _commit_picked(G2, Db, rb)
                rts = D.roots[tree[D.roots] == b]
                self.assertAlmostEqual(float(R.cost[rts].min(1).values.sum()), float(rb['cost'][Db.roots].sum()),
                                       places=6)
            self.assertTrue(torch.equal(G.dh, G2.dh) and torch.equal(G.dv, G2.dv))


class BatchesTest(unittest.TestCase):
    def test_against_rounds(self):
        """instantgr._batches (by events): the batches of the plain rounds (per round the nets that have the lowest
        rank in every gcell of their footprint among the nets left), with and without a cap on their number."""
        from attar.naive.instantgr import _batches

        def rounds(fn, fc, rank, ncell, mb):
            n = len(rank)
            batch = torch.full((n,), -1, dtype=torch.long)
            left = torch.ones(n, dtype=torch.bool)
            nb = 0
            while bool(left.any()):
                if nb == mb - 1:
                    batch[left] = nb
                    return batch, nb + 1
                live = left[fn]
                cm = torch.full((ncell,), n, dtype=torch.long).scatter_reduce(0, fc[live], rank[fn[live]], 'amin')
                bad = torch.zeros(n, dtype=torch.bool)
                bad[fn[live & (cm[fc] != rank[fn])]] = True
                take = left & ~bad
                batch[take] = nb
                left &= ~take
                nb += 1
            return batch, nb
        g = torch.Generator().manual_seed(0)
        for it in range(300):
            n = int(torch.randint(1, 60, (1,), generator=g)); nc = int(torch.randint(1, 40, (1,), generator=g))
            k = int(torch.randint(0, 300, (1,), generator=g))
            fn = torch.randint(0, n, (k,), generator=g); fc = torch.randint(0, nc, (k,), generator=g)
            rank = torch.randperm(n, generator=g)
            mb = int(torch.randint(1, 10, (1,), generator=g)) if it % 3 == 0 else 1 << 20
            a, b = rounds(fn, fc, rank, nc, mb), _batches(fn, fc, rank, nc, mb)
            self.assertTrue(torch.equal(a[0], b[0]))
            self.assertEqual(a[1], b[1])


@unittest.skipUnless(torch.cuda.is_available() and C._TRITON_DP, 'needs CUDA and Triton')
class MazeSearchTest(unittest.TestCase):
    def test_graphs(self):
        """instantgr_maze._search (its sweeps as a CUDA graph): cugr_maze._search's segments and failures."""
        from attar.naive import cugr_maze, instantgr_maze
        cuda = torch.device('cuda')
        rng = np.random.default_rng(2)
        for it in range(5):
            nb = int(rng.integers(1, 12))
            Ws, Hs = rng.integers(3, 30, nb), rng.integers(3, 30, nb)
            Wm, R = int(Ws.max()), int(Hs.sum())
            eh = torch.as_tensor(rng.random((R, Wm - 1)) * 3 + 1, device=cuda)
            ev = torch.as_tensor(rng.random((R - 1, Wm)) * 3 + 1, device=cuda)
            roff = np.r_[0, np.cumsum(Hs)]
            jobs = []
            for j in range(nb):
                k = int(rng.integers(2, min(12, Ws[j] * Hs[j])))
                jobs.append((j, 0, int(roff[j]), int(Ws[j]), int(Hs[j]), rng.choice(Ws[j] * Hs[j], k, replace=False)))
            outs = []
            for f in (cugr_maze._search, instantgr_maze._search):
                seg, fail = f(jobs, eh, ev, Wm, 1.5, cuda)
                outs.append((seg[np.lexsort(seg[:, ::-1].T)], fail))
            self.assertTrue(np.array_equal(outs[0][0], outs[1][0]))
            self.assertTrue(np.array_equal(outs[0][1], outs[1][1]))


class ISPD24CostTest(unittest.TestCase):
    def test_costs(self):
        """InstantGR's costs: a wire's per edge (wl + the overflow cost one more wire adds) and a via's (via_cost +
        half a wire's on the lower layer's two edges), against the formulas."""
        import math
        from attar.naive import instantgr_cost as IC
        rng = np.random.default_rng(3)
        nx, ny, L = 7, 6, 4
        horiz = [l % 2 == 1 for l in range(L)]
        g = {'layers': (1, L - 1), 'nx': nx, 'ny': ny, 'horizontal': horiz}
        h3 = rng.integers(0, 3, (L, ny, nx - 1)).astype(np.float32)
        v3 = rng.integers(0, 3, (L, ny - 1, nx)).astype(np.float32)
        short = np.array([0.0, 1.0, 2.0, 1.5])
        G = IC.Grid(g, h3, v3, DEV, 1.0, 0.8, short, 1.0, 0.1)
        G.dh = torch.as_tensor(rng.integers(0, 4, (L, ny, nx - 1)), dtype=torch.float32)
        G.dv = torch.as_tensor(rng.integers(0, 4, (L, ny - 1, nx)), dtype=torch.float32)
        G.costs()

        def f(c, d):
            return math.exp(0.5 * (d - c)) if c > 0.001 else (math.exp(1.5 * d) if d > 0 else 0.0)

        def inc(l, c, d, a):
            return min(1e12, short[l] * (f(c, d + a) - f(c, d)))
        # a horizontal wire on layer 1, row 2, from x 1 to 5
        want = sum(1.0 + inc(1, float(G.ch[1, 2, x]), float(G.dh[1, 2, x]), 1.0) for x in range(1, 5))
        got = float(G.leg(torch.tensor([True]), torch.tensor([2]), torch.tensor([1]), torch.tensor([5]))[0, 1])
        self.assertAlmostEqual(got, want, places=6)
        # a vertical one on layer 2, column 3, from y 0 to 4
        want = sum(1.0 + inc(2, float(G.cv[2, y, 3]), float(G.dv[2, y, 3]), 1.0) for y in range(0, 4))
        got = float(G.leg(torch.tensor([False]), torch.tensor([3]), torch.tensor([0]), torch.tensor([4]))[0, 2])
        self.assertAlmostEqual(got, want, places=6)
        # the vias from layer 1 to 3 at (3, 2): layer 1's (horizontal) edges, then layer 2's (vertical)
        v1 = 0.8 + inc(1, float(G.ch[1, 2, 2]), float(G.dh[1, 2, 2]), 0.5) + inc(1, float(G.ch[1, 2, 3]),
                                                                              float(G.dh[1, 2, 3]), 0.5)
        v2 = 0.8 + inc(2, float(G.cv[2, 1, 3]), float(G.dv[2, 1, 3]), 0.5) + inc(2, float(G.cv[2, 2, 3]),
                                                                              float(G.dv[2, 2, 3]), 0.5)
        V = G.vias(torch.tensor([3]), torch.tensor([2]))[0]
        self.assertAlmostEqual(float(V[3] - V[1]), v1 + v2, places=6)
        # at the border (x = 0): the one edge, a whole wire
        v0 = 0.8 + inc(1, float(G.ch[1, 2, 0]), float(G.dh[1, 2, 0]), 1.0)
        V = G.vias(torch.tensor([0]), torch.tensor([2]))[0]
        self.assertAlmostEqual(float(V[2] - V[1]), v0, places=6)


class InstantGRRouteTest(unittest.TestCase):
    def test_route_a_design(self):
        """Every multi-gcell net routed in one connected piece, every pin reached, stats as cugr's."""
        from attar.timing import grpar
        from test_cugr import components
        d = need(GCD)
        d.load_reference()
        rt, st = d.global_route(engine='instantgr', verbose=False)
        self.assertEqual(st['engine'], 'instantgr')
        n = d.raw['n_ptr']
        self.assertTrue(rt.routed()[np.diff(n) >= 2].mean() > 0.99)
        net = grpar.build(d, rt, json.load(open(os.path.join(d.path, 'timing.json')))['rc'])
        self.assertEqual(net['pins_missing'], 0)
        rt._n_ptr = n
        c = components(rt)
        self.assertTrue((c[rt.routed()] == 1).all())
        self.assertLessEqual(st['overflow_3d'], st['overflow_initial'])


if __name__ == '__main__':
    unittest.main()
