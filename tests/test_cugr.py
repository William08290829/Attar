"""The CUGR-style 3D global routing engine (attar.naive.cugr; d.global_route(engine='cugr'))."""
import json
import os
import unittest

import numpy as np

from common import need

from attar import naive, route
from attar.timing import grpar

GCD = 'after_fp/orfs_asap7/gcd'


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


class CugrTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = need(GCD)
        cls.d.load_reference()
        cls.rt, cls.st = naive.global_route(cls.d, verbose=False)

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
        rt, st = naive.global_route(d, verbose=False, batches=1, iterations=0)
        self.assertGreater(sum(st['nets_mazed']), 0)
        self.assertEqual(st['overflow_3d'], 0)
        net = grpar.build(d, rt, json.load(open(os.path.join(d.path, 'timing.json')))['rc'])
        self.assertEqual(net['pins_missing'], 0)
        rt._n_ptr = d.raw['n_ptr']
        self.assertTrue((components(rt)[rt.routed()] == 1).all())

    def test_gpu_maze(self):
        """On a GPU, the maze's sweeps: the CPU maze's result up to ties between equal-cost paths."""
        from attar.naive import cugr
        if self.d.device.type != 'cuda':
            self.skipTest('no GPU')
        kw = dict(verbose=False, batches=1, iterations=0)
        rt, st = naive.global_route(self.d, **kw)
        cugr._TRITON_MAZE = False
        try:
            rt2, st2 = naive.global_route(self.d, **kw)
        finally:
            cugr._TRITON_MAZE = True
        self.assertEqual(st['nets_mazed'], st2['nets_mazed'])
        self.assertEqual(st['overflow_3d'], st2['overflow_3d'])
        self.assertLess(abs(st['wirelength_um'] - st2['wirelength_um']) / st2['wirelength_um'], 0.01)

    def test_deterministic(self):
        rt2, st2 = naive.global_route(self.d, verbose=False)
        self.assertTrue(np.array_equal(rt2.seg, self.rt.seg) and np.array_equal(rt2.seg_net, self.rt.seg_net))

    def test_triton_dp(self):
        """On a GPU, the layer DP's Triton kernels in double precision give the torch DP's routes."""
        from attar.naive import cugr
        if self.d.device.type != 'cuda':
            self.skipTest('no GPU')
        keep = cugr._TRITON_DP, cugr._DP_FP32
        try:
            cugr._DP_FP32 = False
            rt1, _ = naive.global_route(self.d, verbose=False)
            cugr._TRITON_DP = False
            rt2, _ = naive.global_route(self.d, verbose=False)
        finally:
            cugr._TRITON_DP, cugr._DP_FP32 = keep
        self.assertTrue(np.array_equal(rt2.seg, rt1.seg) and np.array_equal(rt2.seg_net, rt1.seg_net))

    def test_wirelength_near_pattern(self):
        _, sp = route.global_route(self.d, verbose=False)
        self.assertLess(abs(self.st['wirelength_um'] - sp['wirelength_um']) / sp['wirelength_um'], 0.05)

    def test_engine(self):
        """d.global_route(engine='cugr') is attar.naive.global_route; its routes time as the evaluation router's. The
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
            rt, st = naive.global_route(self.d, verbose=False, device='cpu')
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
            "from attar import naive\n"
            "from attar.naive import cugr\n"
            "assert not cugr._TRITON_DP and not cugr._TRITON_MAZE\n"
            "d = attar.load(%r, download=False)\n"
            "d.load_reference()\n"
            "rt, st = naive.global_route(d, verbose=False)\n"
            "assert sys.modules['triton'] is None\n"
            "print(st['engine'], st['overflow_3d'], st['wirelength_um'])\n" % GCD)
        root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(naive.__file__))))
        env = dict(os.environ, PYTHONPATH=os.pathsep.join([root, os.environ.get('PYTHONPATH', '')]))
        r = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, env=env, timeout=600)
        self.assertEqual(r.returncode, 0, r.stderr[-2000:])
        eng, ov, wl = r.stdout.split()[-3:]
        self.assertEqual((eng, int(float(ov))), ('cugr', 0))
        self.assertLess(abs(float(wl) - self.st['wirelength_um']) / self.st['wirelength_um'], 0.02)

    def test_options(self):
        with self.assertRaises(ValueError):                        # no incremental mode (the evaluation router's)
            route.global_route(self.d, engine='cugr', previous=self.rt, verbose=False)
        with self.assertRaises(ValueError):
            route.global_route(self.d, engine='maze', verbose=False)
        with self.assertRaises(TypeError):
            naive.global_route(self.d, previous=self.rt, verbose=False)

if __name__ == '__main__':
    unittest.main()
