"""Timer.resized after a resize that drops one master's last user while another master comes into use with as many
Liberty arcs: the timer's arrays hold the used masters' arcs only, so their count stays and the Liberty arc ids shift.
Before 1.1.7 the timer was updated in place with the old ids (wrong tables, silently). Since 1.1.7 the arrays hold
every master of the design's master list (ir._used_masters), which only grows: the ids never shift, a resize that frees a master updates the timer in place, and
the timing equals a timer built fresh on the resized design (on the same design, and on the design loaded again)."""
import os
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))


class ResizeArcIdsTest(unittest.TestCase):

    def test_master_swap_with_equal_arc_count(self):
        """A resize frees master m1 (cell c1 to a used equivalent); then c2, alone on m2, goes to m1: m2 is freed, m1
        used again, and the used masters' arc count stays (what the arrays held before 1.1.7: the ids of the masters
        between m1 and m2 shifted while the timer was updated in place). Incremental timing equals a fresh timer."""
        from common import SMALL, need
        from attar.eval.timing import ir as timing_mod
        d = need(SMALL)
        d.timing()
        names = d.names['masters']
        # per Liberty arc its master, read once (the arrays hold every master of the list); the arcs of the masters
        # used under c_master cm: what the arrays held before 1.1.7
        a_master = timing_mod.arrays(d)[0]['a_master'].astype(np.int64)
        used_arcs = lambda cm: a_master[np.isin(a_master, np.unique(cm))]  # noqa: E731
        eqv = {}
        cm = np.asarray(d.raw['c_master']).astype(np.int64)
        found = None
        for c1, m1, n1 in self._sole_users(d):
            i1 = names.index(m1)
            cmA = cm.copy(); cmA[c1] = names.index(n1)
            old = used_arcs(cmA)
            for c2 in torch.nonzero(d.movable).flatten().tolist():
                i2 = int(cmA[c2])
                if c2 == c1 or i2 == i1 or (cmA == i2).sum() != 1 or m1 not in eqv.setdefault(c2, d.equivalents(c2)):
                    continue
                cmB = cmA.copy(); cmB[c2] = i1
                lo, hi = sorted((i1, i2))
                if len(used_arcs(cmB)) == len(old) and ((old > lo) & (old < hi)).any():
                    found = (c1, n1, c2, m1)
                    break
            if found:
                break
        if found is None:
            self.skipTest('no such pair of swaps in this design')
        c1, n1, c2, m1 = found
        T = d._timer
        d.resize([c1], [n1])
        d.timing()
        d.resize([c2], [m1])
        self.assertIs(d._timer, T)                     # in place: no master new to the design
        self._exact(d, [c1, c2], [n1, m1])

    def _exact(self, d, cells, masters):
        """d's timing (incremental) equals a fresh timer on d and on the design loaded again and resized alike."""
        from common import SMALL, need
        r = d.timing()
        inc = (r.wns, r.tns, r.timer.amax.clone())
        d._release_timers('test', main=True)
        f = d.timing()
        d2 = need(SMALL)
        d2.resize(cells, masters)
        g = d2.timing()
        for o in (f, g):
            self.assertEqual(inc[0], o.wns)
            self.assertEqual(inc[1], o.tns)
            self.assertTrue(torch.equal(inc[2], o.timer.amax))

    def _sole_users(self, d):
        """(cell, its master, a used equivalent): cells alone on their master with an equivalent other cells use."""
        names = d.names['masters']
        cm = np.asarray(d.raw['c_master']).astype(np.int64)
        used = {names[int(k)] for k in set(cm.tolist()) if k >= 0}
        out = []
        for c in torch.nonzero(d.movable).flatten().tolist():
            m = int(cm[c])
            if (cm == m).sum() != 1:
                continue
            for n in d.equivalents(c):
                if n in used and n != names[m]:
                    out.append((c, names[m], n))
                    break
        return out

    def test_freeing_a_master_updates_in_place(self):
        from common import SMALL, need
        d = need(SMALL)
        d.timing()
        sole = self._sole_users(d)
        if not sole:
            self.skipTest('no cell alone on its master with a used equivalent')
        c, _, n = sole[0]
        T = d._timer
        n_lib = T.n_lib
        d.resize([c], [n])                      # c's master has no user left: the timer stays, the arc ids too
        self.assertIs(d._timer, T)
        self.assertEqual(T.n_lib, n_lib)
        cm = np.asarray(d.raw['c_master']).astype(np.int64)
        self._exact(d, [c], [n])
        self.assertTrue(np.isin(np.arange(len(d.names['masters'])), cm).sum() < len(d.names['masters']))   # freed

    def test_drv_follows_an_in_place_resize(self):
        """DRV after resizes the timer follows in place (to masters the design uses) equals a new timer's: the
        per-pin limits (max capacitance, slew, fanout load) are the new master pins' (they were the timer's from
        before the resize)."""
        from common import MEDIUM, need
        from attar.eval.timing.drv import check
        from attar.eval.timing.sta import Timer
        d = need(MEDIUM).restore('reference')
        d.drv()
        T = d._timer
        names, cm = d.names['masters'], np.asarray(d.raw['c_master']).astype(np.int64)
        used = {names[m] for m in np.unique(cm[cm >= 0])}
        cells, to = [], []
        for c in torch.nonzero(d.movable).flatten().tolist():
            alt = [m for m in d.equivalents(c) if m != names[cm[c]] and m in used]
            if alt:
                cells.append(c); to.append(alt[-1])
            if len(cells) == 200:
                break
        d.resize(cells, to)
        self.assertIs(d._timer, T)
        a = d.drv()
        F = Timer(d)
        b = check(F.run())
        for x, y in zip([a.cap_limit, a.slew_limit, a.fanout_limit, a.cap_slack, a.slew_slack, a.fanout_slack],
                        [b.cap_limit, b.slew_limit, b.fanout_limit, b.cap_slack, b.slew_slack, b.fanout_slack]):
            self.assertTrue(bool(((x == y) | (torch.isnan(x) & torch.isnan(y))).all()))
        F.release('compared')

    def test_arc_ids_follow_the_design_only(self):
        """Arc ids depend on the master list, not on what was timed: timed and then resized (freeing masters, in
        place), the arrays and the timer's Liberty arc ids equal those of the design loaded again, resized alike and
        timed only then."""
        from common import SMALL, need
        from attar.eval.timing import ir as timing_mod
        d = need(SMALL)
        d.timing()
        sole = self._sole_users(d)[:3]
        if not sole:
            self.skipTest('no cell alone on its master with a used equivalent')
        T = d._timer
        cells, to = [c for c, _, _ in sole], [n for _, _, n in sole]
        d.resize(cells, to)
        self.assertIs(d._timer, T)
        d2 = need(SMALL)
        d2.resize(cells, to)
        r2 = d2.timing()
        self.assertTrue(np.array_equal(timing_mod.arrays(d)[0]['a_master'], timing_mod.arrays(d2)[0]['a_master']))
        arcs = lambda T: sorted(zip(*[np.asarray(x).tolist() for x in T._arcs_all[:3]]))   # noqa: E731 (lib id, from, to)
        self.assertEqual(arcs(d.timing().timer), arcs(r2.timer))

    def test_resizes_back_and_forth_stay_exact(self):
        from common import SMALL, need
        d = need(SMALL)
        d.timing()
        sole = self._sole_users(d)[:4]
        if not sole:
            self.skipTest('no cell alone on its master with a used equivalent')
        T = d._timer
        cur = {}
        for step in range(3):                   # away, back, away: no master new to the design, no rebuild
            for c, m, n in sole:
                cur[c] = n if step % 2 == 0 else m
                d.resize([c], [cur[c]])
                self.assertIs(d._timer, T)
                d.timing()
        cells = sorted(cur)
        self._exact(d, cells, [cur[c] for c in cells])

    def _new_master(self, d):
        """(cell, its master, an equivalent the design does not have yet)."""
        names = d.names['masters']
        for c in torch.nonzero(d.movable).flatten().tolist():
            for n in d.equivalents(c):
                if n not in names:
                    return c, names[int(d.raw['c_master'][c])], n
        return None

    def test_new_master_rebuilds_then_back_in_place(self):
        """A resize to a master new to the design rebuilds the timer (its tables are not on the device), exact; the
        resize back updates in place and stays exact, while the new master stays in the list: the arc ids then
        depend on that history (they differ from the design loaded again), the timing does not."""
        from common import SMALL, need
        from attar.eval.timing import ir as timing_mod
        d = need(SMALL)
        d.timing()
        found = self._new_master(d)
        if found is None:
            self.skipTest('no equivalent outside the design')
        c, m, n = found
        T, M = d._timer, len(d.names['masters'])
        d.resize([c], [n])
        T2 = d.timing().timer
        self.assertIsNot(T2, T)                                   # rebuilt
        self.assertEqual(len(d.names['masters']), M + 1)
        self._exact(d, [c], [n])
        T3 = d.timing().timer
        d.resize([c], [m])
        self.assertIs(d._timer, T3)                               # back: in place
        self.assertEqual(len(d.names['masters']), M + 1)          # (the list only grows)
        self._exact(d, [c], [m])
        d2 = need(SMALL)
        self.assertGreater(len(timing_mod.arrays(d)[0]['a_master']), len(timing_mod.arrays(d2)[0]['a_master']))

    def test_master_list_rewritten_rebuilds(self):
        """Timer.resized and the arrays' cache compare the whole master list: one rewritten at the same length (not
        a path Attar takes; the list only grows) is not taken for the old one."""
        from common import SMALL, need
        from attar.eval.timing import ir as timing_mod
        d = need(SMALL)
        d.timing()
        a0 = timing_mod.arrays(d)
        names = d.names['masters']
        names[0], names[1] = names[1], names[0]
        try:
            self.assertIsNot(timing_mod.arrays(d), a0)
            self.assertFalse(d._timer.resized([]))
        finally:
            names[0], names[1] = names[1], names[0]


if __name__ == '__main__':
    unittest.main()
