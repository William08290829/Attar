"""The CUGR-style 3D global routing engine (attar.algo.cugr; d.global_route(engine='cugr'))."""
import json
import os
import unittest

import numpy as np

from common import need

from attar import algo
from attar.eval import route
from attar.eval.timing import grpar

GCD = 'after_fp/orfs_asap7/gcd'
# gcd made congested (layer adjustment 0.7, one first-pass batch): overflow after the first pass, so rip-up and
# reroute with Z / shifted candidates (the multi-block edge DP), the maze, keep_best and a restore all run
CONG = dict(verbose=False, adjustment=0.7, batches=1, iterations=2, maze_rounds=3, maze_iterations=1, maze_patience=0,
            maze_stall=0)


def components(rt):
    """Per net with segments, the number of connected pieces of its route (segment ends meet at equal (x, y, level))
    with its pins (pin_grid, pin_layer) as points."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    s, sn = rt.seg, rt.seg_net
    n = rt.E
    p_net = np.repeat(np.arange(n), np.diff(rt._n_ptr))
    has = rt.routed()
    pm = has[p_net]
    k = np.concatenate([np.stack([sn, s[:, 0], s[:, 1], s[:, 2]], 1), np.stack([sn, s[:, 3], s[:, 4], s[:, 5]], 1),
                        np.stack([p_net[pm], rt.pin_grid[pm, 0], rt.pin_grid[pm, 1], rt.pin_layer[pm]], 1)])
    _, inv = np.unique(k, axis=0, return_inverse=True)
    inv = inv.ravel()
    S = len(s)
    a, b = inv[:S], inv[S:2 * S]
    m = int(inv.max()) + 1
    A = coo_matrix((np.ones(S), (a, b)), shape=(m, m))
    _, lab = connected_components(A, directed=False)
    node_net = np.zeros(m, np.int64); node_net[inv] = k[:, 0]
    pairs = np.unique(np.stack([node_net, lab], 1), axis=0)
    return np.bincount(pairs[:, 0], minlength=n)


class NeedsPlacementTest(unittest.TestCase):
    def test_unplaced_design_raises_as_the_method_does(self):
        from attar.facts import MissingFacts
        d = need('before_fp/orfs_asap7/aes')             # not placed yet
        self.assertFalse(d.has('placement'))
        for f in (lambda: algo.global_route(d, verbose=False), lambda: d.global_route(engine='cugr', verbose=False)):
            with self.assertRaises(MissingFacts):
                f()


class CugrTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = need(GCD)
        cls.d.load_reference()
        cls.rt, cls.st = algo.global_route(cls.d, verbose=False)

    def test_routes(self):
        d, rt, st = self.d, self.rt, self.st
        n = d.raw['n_ptr']
        multi = np.diff(n) >= 2
        self.assertTrue(rt.routed()[multi].mean() > 0.99)
        self.assertEqual(st['overflow_3d'], 0)
        self.assertEqual(st['engine'], 'cugr')
        net = grpar.build(d, rt, json.load(open(os.path.join(d.path, 'timing.json')))['rc'])
        self.assertEqual(net['pins_missing'], 0)                  # every pin of a routed net reaches its route
        rt._n_ptr = n
        c = components(rt)
        self.assertTrue((c[rt.routed()] == 1).all())              # each net's route and pins: one connected piece
        s = rt.seg
        planar = s[:, 2] == s[:, 5]
        self.assertTrue(((s[planar, 0] == s[planar, 3]) | (s[planar, 1] == s[planar, 4])).all())
        self.assertTrue(((s[~planar, 0] == s[~planar, 3]) & (s[~planar, 1] == s[~planar, 4])).all())
        self.assertTrue((np.abs(s[~planar, 5] - s[~planar, 2]) == 1).all())
        self.assertTrue((np.diff(rt.seg_net) >= 0).all())          # grouped by net

    def test_maze_stage(self):
        """One first-pass batch and no negotiation before it: the maze stage gives the overflowing nets new trees;
        their routes still reach every pin, in one piece."""
        d = self.d
        rt, st = algo.global_route(d, verbose=False, batches=1, iterations=0)
        self.assertGreater(sum(st['nets_mazed']), 0)
        self.assertEqual(st['overflow_3d'], 0)
        net = grpar.build(d, rt, json.load(open(os.path.join(d.path, 'timing.json')))['rc'])
        self.assertEqual(net['pins_missing'], 0)
        rt._n_ptr = d.raw['n_ptr']
        self.assertTrue((components(rt)[rt.routed()] == 1).all())

    def test_reselect(self):
        """reselect (attar.algo.cugr_reselect) on a capacity-reduced gcd that one maze round leaves overflowing: less
        overflow, routes in one piece reaching every pin; with no candidates (no maze window) it changes nothing:
        the routes without it; max_nets caps a round's nets; its WL / via guard (the default) keeps both at most about those without it. On a design that routes clean it does not run (the same routes)."""
        d = self.d
        kw = dict(verbose=False, adjustment=0.8, batches=1, iterations=0, maze_rounds=1)
        r0, s0 = algo.global_route(d, **kw)
        self.assertGreater(s0['overflow_3d'], 0)
        rt, st = algo.global_route(d, reselect=4, reselect_kw={'tol': None}, **kw)    # (no WL / via guard)
        self.assertLess(st['overflow_3d'], s0['overflow_3d'])
        self.assertGreater(st['reselect'][0]['changed'], 0)
        rtb, stb = algo.global_route(d, reselect=4, reselect_kw={'tol': None}, **kw)    # bitwise reproducible
        self.assertTrue(np.array_equal(rtb.seg, rt.seg) and np.array_equal(rtb.seg_net, rt.seg_net))
        with open(os.path.join(d.path, 'timing.json')) as f:
            self.assertEqual(grpar.build(d, rt, json.load(f)['rc'])['pins_missing'], 0)
        rt._n_ptr = d.raw['n_ptr']
        self.assertTrue((components(rt)[rt.routed()] == 1).all())
        rg, sg = algo.global_route(d, reselect=4, **kw)         # the guard: no more wirelength or vias than before
        self.assertLessEqual(sg['overflow_3d'], s0['overflow_3d'])
        for k in ('wirelength_um', 'vias'):
            self.assertLessEqual(sg[k], s0[k] * 1.002)
        n0 = st['reselect'][0]['nets']                              # the cap: the round takes that many nets
        rc, sc = algo.global_route(d, reselect=1, reselect_kw={'tol': None, 'max_nets': n0 // 2}, **kw)
        self.assertEqual(sc['reselect'][0]['nets_capped'], n0 // 2)
        self.assertLessEqual(sc['overflow_3d'], s0['overflow_3d'])
        r1, s1 = algo.global_route(d, reselect=4, reselect_kw={'margins': ()}, **kw)
        self.assertEqual(s1['overflow_3d'], s0['overflow_3d'])
        self.assertTrue(np.array_equal(r1.seg, r0.seg) and np.array_equal(r1.seg_net, r0.seg_net))
        r2, s2 = algo.global_route(d, verbose=False, reselect=4)
        self.assertEqual(s2['reselect'], [])
        self.assertTrue(np.array_equal(r2.seg, self.rt.seg))

    def test_reselect_equal_best(self):
        """reselect that finds nothing lower (no candidates) returns cugr's own routes also when the overflow before
        it equals an earlier saved best (gcd at its loaded placement, one maze round, two settings: a different state of that overflow
        was saved first; reselect starts from the state now, as cugr without it ends there)."""
        d = need(GCD)                                   # (its own placement, not the reference one)
        pos = d.pos.clone()                             # (given: gcd as loaded counts as not placed)
        for adj, it, mi in ((0.7, 0, 1), (0.6, 2, 3)):
            kw = dict(verbose=False, adjustment=adj, batches=1, iterations=it, maze_rounds=1, maze_iterations=mi,
                      maze_patience=0, maze_stall=0)
            r0, s0 = algo.global_route(d, pos=pos, **kw)
            r1, s1 = algo.global_route(d, pos=pos, reselect=2, reselect_kw={'margins': ()}, **kw)
            self.assertEqual(s1['overflow_3d'], s0['overflow_3d'])
            self.assertTrue(np.array_equal(r1.seg, r0.seg) and np.array_equal(r1.seg_net, r0.seg_net))

    def test_reselect_cuda_deterministic(self):
        """On CUDA, a reselect round gives the same routes run to run (the joint choice under torch's deterministic
        algorithms; index_add on CUDA otherwise accumulates in any order). CI has no GPU: skipped there."""
        import torch
        if not torch.cuda.is_available():
            self.skipTest('no CUDA')
        d = self.d                                      # (on CUDA: tests/common.DEV)
        kw = dict(verbose=False, adjustment=0.8, batches=1, iterations=0, maze_rounds=1, reselect=1,
                  reselect_kw={'tol': None})
        runs = [algo.global_route(d, **kw) for _ in range(3)]
        self.assertGreater(runs[0][1]['reselect'][0]['changed'], 0)
        for rt, st in runs[1:]:
            self.assertTrue(np.array_equal(rt.seg, runs[0][0].seg) and np.array_equal(rt.seg_net, runs[0][0].seg_net))
            self.assertEqual(st['overflow_3d'], runs[0][1]['overflow_3d'])

    def test_gpu_maze(self):
        """On a GPU, the maze's sweeps: the CPU maze's result up to ties between equal-cost paths."""
        from attar.algo import cugr
        if self.d.device.type != 'cuda':
            self.skipTest('no GPU')
        kw = dict(verbose=False, batches=1, iterations=0)
        rt, st = algo.global_route(self.d, **kw)
        cugr._TRITON_MAZE = False
        try:
            rt2, st2 = algo.global_route(self.d, **kw)
        finally:
            cugr._TRITON_MAZE = True
        self.assertEqual(st['nets_mazed'], st2['nets_mazed'])
        self.assertEqual(st['overflow_3d'], st2['overflow_3d'])
        self.assertLess(abs(st['wirelength_um'] - st2['wirelength_um']) / st2['wirelength_um'], 0.01)

    def test_deterministic(self):
        rt2, st2 = algo.global_route(self.d, verbose=False)
        self.assertTrue(np.array_equal(rt2.seg, self.rt.seg) and np.array_equal(rt2.seg_net, self.rt.seg_net))

    def test_triton_dp(self):
        """On a GPU, the layer DP's Triton kernels in double precision give the torch DP's routes."""
        from attar.algo import cugr
        if self.d.device.type != 'cuda':
            self.skipTest('no GPU')
        keep = cugr._TRITON_DP, cugr._DP_FP32
        try:
            cugr._DP_FP32 = False
            rt1, _ = algo.global_route(self.d, verbose=False)
            cugr._TRITON_DP = False
            rt2, _ = algo.global_route(self.d, verbose=False)
        finally:
            cugr._TRITON_DP, cugr._DP_FP32 = keep
        self.assertTrue(np.array_equal(rt2.seg, rt1.seg) and np.array_equal(rt2.seg_net, rt1.seg_net))

    def test_wirelength_near_pattern(self):
        _, sp = route.global_route(self.d, verbose=False)
        self.assertLess(abs(self.st['wirelength_um'] - sp['wirelength_um']) / sp['wirelength_um'], 0.05)

    def test_engine(self):
        """d.global_route(engine='cugr') is attar.algo.global_route; its routes time as the evaluation router's. The
        default engine is the evaluation router ('pattern'); previous= is its own (incremental)."""
        rt, st = self.d.global_route(engine='cugr', verbose=False)
        self.assertTrue(np.array_equal(rt.seg, self.rt.seg) and np.array_equal(rt.seg_net, self.rt.seg_net))
        self.assertEqual(st['engine'], 'cugr')
        self.assertTrue(np.isfinite(float(self.d.timing(routes=rt).wns)))
        rp, sp = self.d.global_route(verbose=False)
        self.assertEqual(sp['engine'], 'pattern')
        r2, _ = route.global_route(self.d, verbose=False, engine='pattern')
        self.assertTrue(np.array_equal(rp.seg, r2.seg))
        _, si = route.global_route(self.d, verbose=False, previous=rp)
        self.assertTrue(si['incremental'])

    def test_cpu(self):
        """On the CPU (torch DP, the CPU maze): every net routed, no overflow."""
        if self.d.device.type != 'cuda':
            rt, st = self.rt, self.st
        else:
            rt, st = algo.global_route(self.d, verbose=False, device='cpu')
        self.assertEqual(st['overflow_3d'], 0)
        self.assertTrue(rt.routed()[np.diff(self.d.raw['n_ptr']) >= 2].mean() > 0.99)
        self.assertLess(abs(st['wirelength_um'] - self.st['wirelength_um']) / self.st['wirelength_um'], 0.02)

    def test_without_triton(self):
        """Triton not installed: cugr runs its torch / CPU paths (on a GPU too); the routes of the GPU's torch DP."""
        import subprocess
        import sys
        code = (
            "import sys\n"
            "sys.modules['triton'] = None\n"                 # import triton: ImportError
            "import attar, numpy as np\n"
            "from attar import algo\n"
            "from attar.algo import cugr\n"
            "assert not cugr._TRITON_DP and not cugr._TRITON_MAZE\n"
            "d = attar.load(%r, download=False)\n"
            "d.load_reference()\n"
            "rt, st = algo.global_route(d, verbose=False)\n"
            "assert sys.modules['triton'] is None\n"
            "print(st['engine'], st['overflow_3d'], st['wirelength_um'])\n" % GCD)
        root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(algo.__file__))))
        env = dict(os.environ, PYTHONPATH=os.pathsep.join([root, os.environ.get('PYTHONPATH', '')]))
        r = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, env=env, timeout=600)
        self.assertEqual(r.returncode, 0, r.stderr[-2000:])
        eng, ov, wl = r.stdout.split()[-3:]
        self.assertEqual((eng, int(float(ov))), ('cugr', 0))
        self.assertLess(abs(float(wl) - self.st['wirelength_um']) / self.st['wirelength_um'], 0.02)

    def test_congested(self):
        """The congested case exercises what gcd's own first pass skips: rip-up, Z candidates, maze, restore."""
        rt, st = algo.global_route(self.d, **CONG)
        self.assertTrue(st['overflow_initial'] > 0 and sum(st['nets_ripped']) > 0 and sum(st['nets_mazed']) > 0)
        self.assertGreater(st['restores'], 0)
        rt2, st2 = algo.global_route(self.d, **CONG)               # deterministic
        self.assertTrue(np.array_equal(rt2.seg, rt.seg) and np.array_equal(rt2.seg_net, rt.seg_net))
        self.assertEqual(st2['overflow_3d'], st['overflow_3d'])
        rt._n_ptr = self.d.raw['n_ptr']
        self.assertTrue((components(rt)[rt.routed()] == 1).all())

    def test_congested_triton_dp(self):
        """Congested: the Triton DP in double precision gives the torch DP's routes (rip-up with zk=21: K=44, the
        multi-block edge DP and its reduction), also with zk past 127 (K > 255 candidates)."""
        from attar.algo import cugr
        if self.d.device.type != 'cuda':
            self.skipTest('no GPU')
        for kw in (CONG, dict(CONG, zk=130, maze_rounds=0)):
            keep = cugr._TRITON_DP, cugr._DP_FP32
            try:
                cugr._DP_FP32 = False
                rt1, s1 = algo.global_route(self.d, **kw)
                cugr._TRITON_DP = False
                rt2, s2 = algo.global_route(self.d, **kw)
            finally:
                cugr._TRITON_DP, cugr._DP_FP32 = keep
            self.assertGreater(sum(s1['nets_ripped']), 0)
            self.assertTrue(np.array_equal(rt2.seg, rt1.seg) and np.array_equal(rt2.seg_net, rt1.seg_net))

    def test_congested_maze_cpu(self):
        """Congested, on the CPU and (on a GPU) with the GPU or the CPU maze: rip-up and maze run; every route in
        one piece; both mazes start from the same nets."""
        from attar.algo import cugr
        runs = [algo.global_route(self.d, device='cpu', **CONG)]
        if self.d.device.type == 'cuda':
            runs.append(algo.global_route(self.d, **CONG))
            cugr._TRITON_MAZE = False
            try:
                runs.append(algo.global_route(self.d, **CONG))
            finally:
                cugr._TRITON_MAZE = True
        if len(runs) == 3:                  # (the same state before the first maze round: the GPU's DP in both)
            self.assertEqual(runs[1][1]['nets_mazed'][0], runs[2][1]['nets_mazed'][0])
        for rt, st in runs:
            self.assertGreater(sum(st['nets_ripped']), 0)
            rt._n_ptr = self.d.raw['n_ptr']
            self.assertTrue((components(rt)[rt.routed()] == 1).all())

    def test_no_tree_nodes(self):
        """No net spans two gcells: no tree nodes, no pin nodes (not an IndexError)."""
        from attar.algo import cugr
        T, pnode = cugr._trees(np.zeros((0, 4), np.int64), np.zeros(0, np.int64), np.array([[1, 1], [1, 1]]),
                               np.array([1, 1]), np.array([0, 0]), np.array([True, True]), np.array([1, 0]), 1, 4, 4, 3)
        self.assertEqual(len(T['x']), 0)
        self.assertTrue((pnode == -1).all())

    def test_options(self):
        with self.assertRaises(ValueError):                        # no incremental mode (the evaluation router's)
            route.global_route(self.d, engine='cugr', previous=self.rt, verbose=False)
        with self.assertRaises(ValueError):
            route.global_route(self.d, engine='maze', verbose=False)
        with self.assertRaises(TypeError):
            algo.global_route(self.d, previous=self.rt, verbose=False)
        with self.assertRaises(ValueError):
            algo.global_route(self.d, rrr_batching='box', verbose=False)

    def test_maze_margin_max(self):
        """maze_margin_max caps the maze window's margin (10 x 4^round: 160 from the 3rd round on); a design whose maze
        ends before it binds routes the same with it off (None); a cap of the first margin routes the same as a
        single growth-free stage would."""
        kw = dict(verbose=False, adjustment=0.8, batches=1, iterations=0)
        r0, s0 = algo.global_route(self.d, **kw)
        r1, s1 = algo.global_route(self.d, maze_margin_max=None, **kw)
        self.assertTrue(np.array_equal(r0.seg, r1.seg) and s0['overflow_3d'] == s1['overflow_3d'])
        r2, s2 = algo.global_route(self.d, maze_margin_max=10, **kw)
        r3, s3 = algo.global_route(self.d, maze_grow=1, **kw)
        self.assertTrue(np.array_equal(r2.seg, r3.seg) and s2['overflow_3d'] == s3['overflow_3d'])


if __name__ == '__main__':
    unittest.main()
