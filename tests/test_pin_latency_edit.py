"""Pin clock latencies (set_clock_latency on pins: timing.json 'pin_latency', by pin index) follow netlist edits
(Edit.pin_map): after buffers are inserted on the clock net and on a data net, the timer the design rebuilds equals one
built with the latencies given again by pin name on the edited design. (Before 1.1.6 they stayed on the old indices.)"""
import os
import sys
import unittest
import warnings

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))


def _clock_buffer(e, k, loads):
    """A buffer on clock net k in front of loads (insert_buffer leaves clock nets alone; as a changelist's would)."""
    from attar.netlist import _single_input
    m = e.default_buffer()
    s = _single_input(e.d, m)
    xy = e.d.pin_pos()[loads].mean(0).tolist()
    c = e.add_cell(m, xy)
    n2 = e.add_net()
    e.connect(c, s[0], k)
    e.connect(c, s[1], n2)
    e.move(loads, n2)


def _net_of(d, p):
    return int(d.p_net[p])


class PinLatencyEditTest(unittest.TestCase):

    def _check(self, in_file):
        from common import SMALL, need
        d = need(SMALL)
        r0 = d.timing()
        T = r0.timer
        regs = sorted(set(T.k_fr.cpu().numpy().tolist()))
        self.assertGreater(len(regs), 4)
        ck = T.clock_names[int(T.clk_of[regs[0]])]
        names = d.pin_names(regs)
        vals = {n: 5.0 + 7.0 * i for i, n in enumerate(names)}      # a distinct latency per register clock pin
        pl = [{'pin': p, 'clock': ck, 'value': vals[n], 'rf': [0, 1], 'mm': ['max', 'min']}
              for p, n in zip(regs, names)]
        if in_file:                                                   # as read from the SDC (timing.json)
            d._timing_info(('pin_latency', ))
            d._timing_json['pin_latency'] = pl
            d._netlist_changed('test')
        else:
            d.set_timing(pin_latency=pl)
        d.timing()
        clk_net = _net_of(d, regs[0])
        ep = r0.endpoints.cpu().numpy()
        data_net = next(k for k in (_net_of(d, int(p)) for p in ep) if k != clk_net and
                        d.raw['n_ptr'][k + 1] - d.raw['n_ptr'][k] >= 2)
        with d.edit() as e:
            ld = [p for p in range(int(d.raw['n_ptr'][clk_net]), int(d.raw['n_ptr'][clk_net + 1]))
                  if p in set(regs)]
            _clock_buffer(e, clk_net, ld[:len(ld) // 2])
            _clock_buffer(e, clk_net, ld[len(ld) // 2:])
            e.insert_buffer(data_net)
        self.assertFalse(np.array_equal(e.pin_map[np.asarray(regs)], regs))   # the clock pins moved
        got = d.timing_settings()['pin_latency']
        want = d.pin_index(names)
        self.assertEqual(sorted((x['pin'], x['value']) for x in got),
                         sorted((int(p), vals[n]) for p, n in zip(want, names)))
        r1 = d.timing()
        s1, h1 = r1.setup.cpu().numpy().copy(), r1.hold.cpu().numpy().copy()
        tns1 = r1.summary()['tns']
        # from scratch: the latencies given again by name on the edited design
        d.set_timing(pin_latency=[dict(x, pin=int(p)) for x, p in zip(pl, want)])
        r2 = d.timing()
        np.testing.assert_allclose(s1, r2.setup.cpu().numpy(), atol=1e-3)
        np.testing.assert_allclose(h1, r2.hold.cpu().numpy(), atol=1e-3)
        self.assertAlmostEqual(tns1, r2.summary()['tns'], places=2)

    def test_set_timing(self):
        self._check(False)

    def test_from_timing_json(self):
        self._check(True)

    def test_removed_pin_dropped(self):
        from common import SMALL, need
        d = need(SMALL)
        T = d.timing().timer
        regs = sorted(set(T.k_fr.cpu().numpy().tolist()))
        ck = T.clock_names[int(T.clk_of[regs[0]])]
        c = int(d.raw['p_cell'][regs[0]])
        pl = [{'pin': p, 'clock': ck, 'value': 9.0, 'rf': [0, 1], 'mm': ['max', 'min']} for p in regs]
        d.set_timing(pin_latency=pl)
        d._timing_info(('pin_latency', ))
        d._timing_json['pin_latency'] = [dict(x) for x in pl]       # the same latencies in both copies
        self.assertEqual(d.pin_latency_dropped, 0)
        gone = int((d.raw['p_cell'][regs] == c).sum())
        n0 = len(regs) - gone
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always')
            with d.edit() as e:
                e.remove_cell(c)
        ws = [x for x in w if 'pin clock latenc' in str(x.message)]
        msg = [str(x.message) for x in ws]
        self.assertEqual(len(msg), 1)                                   # (the same pins in both copies: once)
        self.assertIn('%d pin clock latenc' % gone, msg[0])
        self.assertEqual(ws[0].filename, __file__)                      # (stacklevel: the caller's d.edit() line)
        self.assertEqual(len(d.timing_settings()['pin_latency']), n0)
        self.assertEqual(d.pin_latency_dropped, gone)                    # counted once over the two copies

    def test_shadowed_copy_not_counted(self):
        """Latencies on removed pins only in timing.json's copy, which set_timing's pin_latency overrides (the timer
        never reads it): a warning of its own (pointing at the caller's d.edit()), nothing counted; the file's copy is
        still renumbered."""
        from common import SMALL, need
        d = need(SMALL)
        T = d.timing().timer
        regs = sorted(set(T.k_fr.cpu().numpy().tolist()))
        ck = T.clock_names[int(T.clk_of[regs[0]])]
        c = int(d.raw['p_cell'][regs[0]])
        on_c = [p for p in regs if d.raw['p_cell'][p] == c]
        rest = [p for p in regs if d.raw['p_cell'][p] != c]
        lat = lambda ps: [{'pin': p, 'clock': ck, 'value': 9.0, 'rf': [0, 1], 'mm': ['max', 'min']} for p in ps]  # noqa: E731
        d.set_timing(pin_latency=lat(rest))
        d._timing_info(('pin_latency', ))
        d._timing_json['pin_latency'] = lat(regs)                    # the file's copy: also the removed cell's pins
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always')
            with d.edit() as e:
                e.remove_cell(c)
        msg = [x for x in w if 'pin clock latenc' in str(x.message)]
        self.assertEqual(len(msg), 1)
        self.assertIn('%d pin clock latenc' % len(on_c), str(msg[0].message))
        self.assertIn('from the timing.json copy', str(msg[0].message))
        self.assertEqual(msg[0].filename, __file__)                     # (stacklevel: the caller's line)
        self.assertEqual(d.pin_latency_dropped, 0)
        pm = e.pin_map
        self.assertEqual(sorted(x['pin'] for x in d._timing_json['pin_latency']), sorted(int(pm[p]) for p in rest))
        self.assertEqual(len(on_c), len(regs) - len(rest))

    def test_dropped_warning_as_error(self):
        """Under warnings-as-errors the warning escapes d.edit() only after the timer is released."""
        from common import SMALL, need
        d = need(SMALL)
        T = d.timing().timer
        regs = sorted(set(T.k_fr.cpu().numpy().tolist()))
        ck = T.clock_names[int(T.clk_of[regs[0]])]
        d.set_timing(pin_latency=[{'pin': p, 'clock': ck, 'value': 9.0, 'rf': [0, 1], 'mm': ['max', 'min']}
                                  for p in regs])
        d.timing()
        c = int(d.raw['p_cell'][regs[0]])
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            with self.assertRaises(UserWarning):
                with d.edit() as e:
                    e.remove_cell(c)
        s1 = d.timing().setup.cpu().numpy().copy()                     # the timer d keeps after the edit
        d._netlist_changed('test')
        np.testing.assert_allclose(s1, d.timing().setup.cpu().numpy(), atol=1e-3)     # = one built afresh

    def test_iccad2025_aes(self):
        """ICCAD 2025 aes (18 latencies in its SDC): 5 buffers on the clock net, each in front of latency pins."""
        from common import need
        d = need('after_fp/iccad2025/aes')
        pl = d.timing_settings()['pin_latency']
        self.assertEqual(len(pl), 18)
        names = d.pin_names([x['pin'] for x in pl])
        tns0 = d.timing().summary()['tns']
        k = _net_of(d, pl[0]['pin'])
        lat = sorted({x['pin'] for x in pl if _net_of(d, x['pin']) == k})
        self.assertGreaterEqual(len(lat), 5)
        with d.edit() as e:
            for g in np.array_split(np.asarray(lat), 5):
                _clock_buffer(e, k, g.tolist())
        want = d.pin_index(names)
        self.assertEqual([x['pin'] for x in d.timing_settings()['pin_latency']], [int(p) for p in want])
        r1 = d.timing()
        tns1, s1 = r1.summary()['tns'], r1.setup.cpu().numpy().copy()
        d.set_timing(pin_latency=[dict(x, pin=int(p)) for x, p in zip(pl, want)])
        r2 = d.timing()
        np.testing.assert_allclose(s1, r2.setup.cpu().numpy(), atol=1e-3)
        self.assertAlmostEqual(tns1, r2.summary()['tns'], places=1)
        self.assertNotEqual(tns0, tns1)


if __name__ == '__main__':
    unittest.main()
