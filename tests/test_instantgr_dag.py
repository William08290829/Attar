"""attar.algo.instantgr: the DAG layer DP against brute force (every tree its DAG holds, each by cugr's tree DP), its
flexible layer transition (InstantGR 2.0) against brute force on single links, the batches against first fit, the
split of large nets, and full routes of a zoo design."""
import itertools
import json
import os
import unittest

import numpy as np
import torch

from common import need
from attar.algo import cugr as C
from attar.algo.instantgr import flt as FLT
from attar.algo.instantgr.dag import Dag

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


def _expanded_objective(G, D, r):
    """The objective of the tree picked by a DAG DP (r: Dag.run's result) with its layer changes as nodes
    (flt.pieces)."""
    pk = torch.nonzero(r['picked']).flatten()
    n = len(pk)
    idx = torch.full((D.N,), -1, dtype=torch.long); idx[pk] = torch.arange(n)
    X, Y = D.X[pk].clone(), D.Y[pk].clone()
    par = torch.where(r['parent'][pk] >= 0, idx[r['parent'][pk].clamp(min=0)], -1)
    f = {k: r[k][pk].clone() for k in ('slo', 'shi', 'typ', 'mid', 'l1', 'l2', 'lay')}
    c = torch.nonzero(par >= 0).flatten()
    p = par[c]
    c1, c2, q1, q2, a, b, cc = FLT.pieces(X[p], Y[p], f['typ'][c], f['mid'][c], f['l1'][c], r['f1'][pk][c],
                                          f['l2'][c], r['f2'][pk][c], f['lay'][c], r['p1'][pk][c], r['p2'][pk][c])
    i1, i2 = torch.nonzero(c1).flatten(), torch.nonzero(c2).flatten()
    id1 = torch.full((len(c),), -1, dtype=torch.long); id1[i1] = n + torch.arange(len(i1))
    id2 = torch.full((len(c),), -1, dtype=torch.long); id2[i2] = n + len(i1) + torch.arange(len(i2))
    up2 = torch.where(c1, id1, p)
    newpar = par.clone(); newpar[c] = torch.where(c2, id2, up2)
    X = torch.cat([X, q1[0][i1], q2[0][i2]]); Y = torch.cat([Y, q1[1][i1], q2[1][i2]])
    par = torch.cat([newpar, p[i1], up2[i2]])
    out = {}
    for k, ka in (('slo', 'lo'), ('shi', 'hi'), ('typ', 'typ'), ('mid', 'mid'), ('l1', 'l1'), ('l2', 'l2'),
                  ('lay', 'l3')):
        v = f[k].clone()
        if k not in ('slo', 'shi'):
            v[c] = cc['l3' if k == 'lay' else k]
        out[k] = torch.cat([v, a[ka][i1], b[ka][i2]])
    return _objective(G, X, Y, par, out['slo'], out['shi'], out['typ'], out['mid'], out['l1'], out['l2'], out['lay'])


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


def _leg_options(G, hz, line, a, b):
    """Every way to lay one leg: (layer at a, layer at b, cost), one change at most at a candidate point."""
    t = lambda v: torch.tensor([v])  # noqa: E731
    hz = bool(hz)
    W = G.leg(t(hz), t(line), t(a), t(b))[0]
    out = [(l_, l_, float(W[l_])) for l_ in range(G.L)]
    k = abs(b - a); d = max(k // 20, 1); sg = 1 if b >= a else -1
    for j in range(1, max((k - 1) // d, 0) + 1):
        p = a + sg * j * d
        wa = G.leg(t(hz), t(line), t(a), t(p))[0]; wb = G.leg(t(hz), t(line), t(p), t(b))[0]
        V = G.vias(*((t(p), t(line)) if hz else (t(line), t(p))))[0]
        out += [(ls, la, float(wa[ls] + wb[la] + abs(V[la] - V[ls]))) for ls in range(G.L) for la in range(G.L)
                if ls != la]
    return out


def _link_brute_force(G, x, y, fl, fh):
    """The least cost of a two-node tree (root 0, child 1) with layer changes: every candidate, every layer and
    change point of each leg, every bend and node via stack."""
    best = float('inf')
    t = lambda v: torch.tensor([int(v)])  # noqa: E731
    px, py, cx, cy = t(x[0]), t(y[0]), t(x[1]), t(y[1])
    typ, mid, val = C._candidates(px, py, cx, cy, G.nx, G.ny, 0, 0)
    Vr, Vc = G.vias(x[:1], y[:1])[0], G.vias(x[1:], y[1:])[0]
    for k in range(2):
        if not bool(val[0, k]):
            continue
        legs, bends = C._geometry(px, py, cx, cy, typ[:, k], mid[:, k])
        V1, V2 = G.vias(*bends[0])[0], G.vias(*bends[1])[0]
        for (l1, f1, w1), (l2, f2, w2) in itertools.product(_leg_options(G, *(int(v) for v in legs[0])),
                                                            _leg_options(G, *(int(v) for v in legs[1]))):
            if not (np.isfinite(w1) and np.isfinite(w2)):
                continue
            for l3 in range(G.L):
                c = w1 + w2 + abs(float(V1[f1] - V1[l2])) + abs(float(V2[f2] - V2[l3]))
                rlo, rhi = min(int(fh[0]), l1), max(int(fl[0]), l1)
                clo, chi = min(int(fh[1]), l3), max(int(fl[1]), l3)
                best = min(best, c + float(Vr[rhi] - Vr[rlo]) + float(Vc[chi] - Vc[clo]))
    return best


class FLTTest(unittest.TestCase):
    def test_link_brute_force(self):
        """The DP with flexible layer transitions on a two-node tree: the least cost over every way to lay its link
        (each leg changing its layer once at most, at InstantGR 2.0's candidate points); the picked tree with its
        changes as nodes has that objective; never more than without them."""
        rng = np.random.default_rng(1)
        changed = 0
        for it in range(80):
            nx, ny, L = (30, 9, 4) if it % 2 else (9, 30, 5)
            G = _grid(rng, nx, ny, L)
            cells = rng.choice(nx * ny, 2, replace=False)
            x = torch.as_tensor(cells % nx); y = torch.as_tensor(cells // nx)
            fl = torch.as_tensor(rng.integers(0, 2, 2)); fh = fl.clone()
            D = Dag(x, y, fl, fh, torch.tensor([-1, 0]), torch.zeros(ny, nx), torch.zeros(nx, ny), nx, ny, L)
            r = D.run(G, triton=False, flt=True)
            got = float(r['cost'][0])
            self.assertAlmostEqual(got, _link_brute_force(G, x, y, fl, fh), places=6)
            self.assertLessEqual(got, float(D.run(G, triton=False)['cost'][0]) + 1e-9)
            self.assertAlmostEqual(_expanded_objective(G, D, r), got, places=6)
            changed += bool(r['f1'][1] != r['l1'][1] or r['f2'][1] != r['l2'][1])
        self.assertGreater(changed, 10)

    def test_dag(self):
        """On DAGs of random trees: the picked trees with their changes as nodes have the DP's cost, never more than
        without the changes."""
        rng = np.random.default_rng(4)
        for it in range(20):
            G = _grid(rng, 30 if it % 2 else 10, 10 if it % 2 else 30, (4, 6)[it % 2])
            forest, CPH, CPV = _random_forest(rng, G)
            D, _ = _dag(G, forest, CPH, CPV)
            r = D.run(G, triton=False, flt=True)
            cost = float(r['cost'][D.roots].sum())
            self.assertLessEqual(cost, float(D.run(G, triton=False)['cost'][D.roots].sum()) + 1e-9)
            self.assertAlmostEqual(_expanded_objective(G, D, r) / cost, 1.0, places=9)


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
    """The picked links' demand, the links with layer changes by their pieces."""
    from attar.algo.cugr_triton import commit
    from attar.algo.instantgr.kernels import _Paths
    pk = torch.nonzero(r['picked']).flatten()
    chg = (r['parent'][pk] >= 0) & ((r['f1'][pk] != r['l1'][pk]) | (r['f2'][pk] != r['l2'][pk]))
    commit(G, {'parent_t': r['parent'], 'x_t': D.X, 'y_t': D.Y},
           _Paths(r['typ'], r['mid'], r['l1'], r['l2'], r['lay']), pk[~chg], 1)
    c = pk[chg]
    if len(c):
        p = r['parent'][c]
        FLT.commit(G, D.X[p], D.Y[p], D.X[c], D.Y[c], r['typ'][c], r['mid'][c], r['l1'][c], r['f1'][c], r['l2'][c],
                   r['f2'][c], r['lay'][c], r['p1'][c], r['p2'][c])


@unittest.skipUnless(torch.cuda.is_available() and C._TRITON_DP, 'needs CUDA and Triton')
class DagTritonTest(unittest.TestCase):
    def test_against_torch(self):
        """The Triton DP (double): the torch path's least cost; its traceback a tree of that objective (with flt, its
        layer changes as nodes). Single precision: within rounding."""
        cuda = torch.device('cuda')
        rng = np.random.default_rng(11)
        for it in range(80):
            flt = it % 2 == 1
            G = _grid(rng, 12 if it % 4 < 2 else 40, 11 if it % 4 < 2 else 37, (4, 6, 9)[it % 3])
            forest, CPH, CPV = _random_forest(rng, G)
            D, _ = _dag(G, forest, CPH, CPV)
            Dc, _ = _dag(G, forest, CPH, CPV, dev=cuda)
            best = float(D.run(G, triton=False, flt=flt)['cost'][D.roots].sum())
            Gc = _on(G, cuda)
            for fp32 in (False, True):
                r = {k: v.cpu() for k, v in Dc.run(Gc, triton=True, fp32=fp32, flt=flt).items()}
                places = 3 if fp32 else 6
                if flt:
                    self.assertAlmostEqual(float(r['cost'][D.roots].sum()) / best, 1.0, places=places)
                    self.assertAlmostEqual(_expanded_objective(G, D, r) / best, 1.0, places=places)
                    continue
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
        from attar.algo.instantgr.kernels import DagRun
        cuda = torch.device('cuda')
        rng = np.random.default_rng(5)
        for it in range(16):
            flt = it % 2 == 1
            G = _on(_grid(rng, 30, 11, 6), cuda)
            G2 = _on(G, cuda)
            forest, CPH, CPV = _random_forest(rng, G, trees=4)
            D, tree = _dag(G, forest, CPH, CPV, dev=cuda)
            R = DagRun(D, tree[D.orig], len(forest), fp32=False, flt=flt)
            for b in range(len(forest)):
                G.costs()
                R.route(b, G, commit=True)
                Db, _ = _dag(G2, forest[b:b + 1], CPH, CPV, dev=cuda)
                G2.costs()
                rb = Db.run(G2, triton=True, fp32=False, flt=flt)
                _commit_picked(G2, Db, rb)
                rts = D.roots[tree[D.roots] == b]
                self.assertAlmostEqual(float(R.cost[rts].min(1).values.sum()), float(rb['cost'][Db.roots].sum()),
                                       places=6)
            self.assertTrue(torch.equal(G.dh, G2.dh) and torch.equal(G.dv, G2.dv))


class BatchesTest(unittest.TestCase):
    def test_first_fit(self):
        """instantgr._batches (commit-check rounds): first fit in rank order (each net into the first batch with no
        net of a common key), with and without a cap on the number of batches."""
        from attar.algo.instantgr.flow import _batches

        def first_fit(fn, fk, rank, mb):
            n = len(rank)
            keys = [set() for _ in range(n)]
            for v, k in zip(fn.tolist(), fk.tolist()):
                keys[v].add(k)
            batch, used = [-1] * n, []
            for v in sorted(range(n), key=lambda v: int(rank[v])):
                for i, u in enumerate(used):
                    if i == mb - 1 or not (keys[v] & u):
                        break
                else:
                    used.append(set()); i = len(used) - 1
                batch[v] = i
                used[i] |= keys[v]
            return torch.as_tensor(batch), len(used)
        g = torch.Generator().manual_seed(0)
        for it in range(300):
            n = int(torch.randint(1, 60, (1,), generator=g)); nc = int(torch.randint(1, 40, (1,), generator=g))
            k = int(torch.randint(0, 300, (1,), generator=g))
            fn = torch.randint(0, n, (k,), generator=g); fk = torch.randint(0, nc, (k,), generator=g)
            rank = torch.randperm(n, generator=g)
            mb = int(torch.randint(1, 10, (1,), generator=g)) if it % 3 == 0 else 1 << 20
            a, b = first_fit(fn, fk, rank, mb), _batches(fn, fk, rank, mb)
            self.assertTrue(torch.equal(a[0], b[0]))
            self.assertEqual(a[1], b[1])

    def test_footprint(self):
        """instantgr._footprint: the segments of an edge's L-shapes by direction (a straight edge: its own; a bent
        one: its box's four sides), a horizontal and a vertical segment never sharing a key."""
        from attar.algo.instantgr.flow import _footprint
        nx, ny = 10, 8
        t = lambda *v: torch.tensor(v)  # noqa: E731
        # (child x, y, parent x, y): horizontal 2..5 on row 3; vertical 4, 1..2; bent (1, 1)-(3, 2)
        fn, fk = _footprint(t(2, 4, 1), t(3, 1, 1), t(5, 4, 3), t(3, 2, 2), t(0, 1, 2), nx, ny)
        got = {(int(n), int(k)) for n, k in zip(fn, fk)}
        H = lambda x, y: y * nx + x  # noqa: E731
        V = lambda x, y: nx * ny + x * ny + y  # noqa: E731
        want = {(0, H(x, 3)) for x in range(2, 6)} | {(1, V(4, y)) for y in (1, 2)}
        want |= {(2, H(x, y)) for x in (1, 2, 3) for y in (1, 2)} | {(2, V(x, y)) for x in (1, 3) for y in (1, 2)}
        self.assertEqual(got, want)


class SplitTest(unittest.TestCase):
    def test_pieces(self):
        """instantgr._split: nets of at most k pins as they are; the others' trees cut at pin gcells (each cut pin
        the root of one piece and a leaf of another), every edge in one piece, every piece a tree, a piece of more
        than k pins only below a pin (k pins or more under it, none cut)."""
        from attar.algo.instantgr.flow import _split
        rng = np.random.default_rng(8)
        for it in range(40):
            E, k = int(rng.integers(1, 6)), int(rng.integers(2, 6))
            T = {q: [] for q in ('net', 'x', 'y', 'fl', 'fh', 'parent', 'depth')}
            for e in range(E):
                n = int(rng.integers(1, 40))
                off = len(T['net'])
                par = [-1] + [int(rng.integers(0, v)) for v in range(1, n)]
                dep = [0] * n
                for v in range(1, n):
                    dep[v] = dep[par[v]] + 1
                pin = rng.random(n) < 0.6
                pin[0] = True
                T['net'] += [e] * n; T['x'] += list(range(n)); T['y'] += [e] * n
                T['fl'] += [0 if p else 3 for p in pin]; T['fh'] += [0] * n
                T['parent'] += [p + off if p >= 0 else -1 for p in par]; T['depth'] += dep
            T = {q: np.asarray(v, np.int64) for q, v in T.items()}
            out, owner, n_p = _split(T, E, k)
            pins = np.bincount(T['net'][T['fl'] <= T['fh']], minlength=E)
            self.assertEqual(len(owner), n_p)
            # edges by (net, child gcell, parent gcell): the same set, each once
            ed = lambda S, own: sorted((int(own[S['net'][v]]), int(S['x'][v]), int(S['x'][S['parent'][v]]))  # noqa
                                       for v in np.flatnonzero(S['parent'] >= 0))
            self.assertEqual(ed(out, owner), ed(T, np.arange(E)))
            for p in range(n_p):
                v = np.flatnonzero(out['net'] == p)
                self.assertTrue(np.all(np.diff(v) == 1))                        # (grouped)
                roots = v[out['parent'][v] < 0]
                self.assertEqual(len(roots), 1)
                self.assertTrue(np.all(out['depth'][roots] == 0))
                c = v[out['parent'][v] >= 0]
                self.assertTrue(np.all(out['net'][out['parent'][c]] == p))
                self.assertTrue(np.all(out['depth'][c] == out['depth'][out['parent'][c]] + 1))
                if pins[owner[p]] <= k:
                    self.assertEqual(len(v), int((T['net'] == owner[p]).sum()))   # (not cut)
                r = roots[0]
                self.assertTrue(out['fl'][r] <= out['fh'][r])                   # (a pin, or the net's root)


class ISPD24CostTest(unittest.TestCase):
    def test_costs(self):
        """InstantGR's costs: a wire's per edge (wl + the overflow cost one more wire adds) and a via's (via_cost +
        half a wire's on the lower layer's two edges), against the formulas."""
        import math
        from attar.algo.instantgr import cost as IC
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
        from attar.eval.timing import grpar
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
        self.assertEqual(st['overflow_3d'], 0)

    def test_route_congested(self):
        """With less capacity (overflow, so the DAG routing, its layer changes and the subnets all run): every net
        in one connected piece, every pin reached."""
        from attar.eval.timing import grpar
        from test_cugr import components
        d = need(GCD)
        d.load_reference()
        rt, st = d.global_route(engine='instantgr', verbose=False, adjustment=0.7)
        self.assertGreater(st['overflow_initial'], 0)
        self.assertGreater(st['nets_ripped'][0], 0)
        self.assertGreater(st['flt_changes'], 0)
        self.assertGreater(st['subnets'], st['nets_routed'] - 50)
        n = d.raw['n_ptr']
        net = grpar.build(d, rt, json.load(open(os.path.join(d.path, 'timing.json')))['rc'])
        self.assertEqual(net['pins_missing'], 0)
        rt._n_ptr = n
        c = components(rt)
        self.assertTrue((c[rt.routed()] == 1).all())


if __name__ == '__main__':
    unittest.main()
