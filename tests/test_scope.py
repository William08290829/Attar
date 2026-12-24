"""Legality reports 'unknown' when a design states placement rules Attar does not check (attar.eval.rules.scope)."""
import os
import tempfile
import unittest
import warnings

from common import DEV, need

import attar
from attar.io.distill import distill
from attar.eval.rules.scope import unchecked


def _lef(rules):
    """A small library: an inverter on site core; with rules, also one bound to site core_UP (same size), taller than
    its SIZE box (OBS on an OVERLAP layer), with an edge type, and a cell edge spacing table."""
    props = '''PROPERTYDEFINITIONS
  MACRO LEF58_EDGETYPE STRING ;
  LIBRARY LEF58_CELLEDGESPACINGTABLE STRING "CELLEDGESPACINGTABLE
      EDGETYPE INVUP_L INVUP_R 0.2 ;" ;
END PROPERTYDEFINITIONS
''' if rules else ''
    up = '''MACRO INVUP
  CLASS CORE ;
  SIZE 0.4 BY 1.0 ;
  OBS
    LAYER OVERLAP ;
    RECT 0 0 0.4 1.5 ;
  END
  SYMMETRY X Y ;
  SITE core_UP ;
  PROPERTY LEF58_EDGETYPE "
      EDGETYPE LEFT INVUP_L ;
      EDGETYPE RIGHT INVUP_R ;
  " ;
  PIN A
    DIRECTION INPUT ;
    PORT
      LAYER M1 ;
        RECT 0.05 0.4 0.15 0.6 ;
    END
  END A
  PIN Y
    DIRECTION OUTPUT ;
    PORT
      LAYER M1 ;
        RECT 0.25 0.4 0.35 0.6 ;
    END
  END Y
END INVUP
''' if rules else ''
    return '''VERSION 5.8 ;
UNITS
  DATABASE MICRONS 1000 ;
END UNITS
%sLAYER M1
  TYPE ROUTING ;
  DIRECTION HORIZONTAL ;
  PITCH 0.2 ;
  WIDTH 0.1 ;
END M1
LAYER M2
  TYPE ROUTING ;
  DIRECTION VERTICAL ;
  PITCH 0.2 ;
  WIDTH 0.1 ;
END M2
LAYER OVERLAP
  TYPE OVERLAP ;
END OVERLAP
SITE core
  CLASS CORE ;
  SIZE 0.2 BY 1.0 ;
END core
SITE core_UP
  CLASS CORE ;
  SIZE 0.2 BY 1.0 ;
END core_UP
MACRO INV
  CLASS CORE ;
  SIZE 0.4 BY 1.0 ;
  SYMMETRY X Y ;
  SITE core ;
  PIN A
    DIRECTION INPUT ;
    PORT
      LAYER M1 ;
        RECT 0.05 0.4 0.15 0.6 ;
    END
  END A
  PIN Y
    DIRECTION OUTPUT ;
    PORT
      LAYER M1 ;
        RECT 0.25 0.4 0.35 0.6 ;
    END
  END Y
END INV
%sEND LIBRARY
''' % (props, up)


def _def(rules, n=40):
    rows = ''.join('ROW r%d core 0 %d %s DO 50 BY 1 STEP 200 0 ;\n' % (i, 1000 * i, 'N' if i % 2 == 0 else 'FS')
                   for i in range(10))
    up = 'INVUP' if rules else 'INV'
    if rules:
        rows += ''.join('ROW u%d core_UP 0 %d N DO 50 BY 1 STEP 200 0 ;\n' % (i, 1000 * i) for i in (0, 4, 8))
    comps = ''.join('- c%d %s ;\n' % (i, up if i % 4 == 0 else 'INV') for i in range(n))
    nets = '- n0 ( PIN in ) ( c0 A ) ;\n' + ''.join('- n%d ( c%d Y ) ( c%d A ) ;\n' % (i + 1, i, i + 1) for i in range(n - 1))
    nets += '- n%d ( c%d Y ) ( PIN out ) ;\n' % (n, n - 1)
    extra = '''BLOCKAGES 2 ;
- PLACEMENT RECT ( 9000 9000 ) ( 10000 10000 ) ;
- PLACEMENT + SOFT RECT ( 2000 2000 ) ( 3000 3000 ) ;
END BLOCKAGES
REGIONS 2 ;
- f1 ( 0 0 ) ( 4000 4000 ) + TYPE FENCE ;
- g1 ( 6000 6000 ) ( 8000 8000 ) + TYPE GUIDE ;
END REGIONS
''' if rules else ''
    return '''VERSION 5.8 ;
DESIGN t ;
UNITS DISTANCE MICRONS 1000 ;
DIEAREA ( 0 0 ) ( 10000 10000 ) ;
%sCOMPONENTS %d ;
%sEND COMPONENTS
PINS 2 ;
- in + NET n0 + DIRECTION INPUT + USE SIGNAL
  + LAYER M1 ( 0 0 ) ( 100 100 ) + PLACED ( 0 5000 ) N ;
- out + NET n%d + DIRECTION OUTPUT + USE SIGNAL
  + LAYER M1 ( 0 0 ) ( 100 100 ) + PLACED ( 9900 5000 ) N ;
END PINS
%sNETS %d ;
%sEND NETS
END DESIGN
''' % (rows, n, comps, n, extra, n + 1, nets)


def _make(t, rules):
    lef, dd = os.path.join(t, 'lib.lef'), os.path.join(t, 'd.def')
    open(lef, 'w').write(_lef(rules))
    open(dd, 'w').write(_def(rules))
    out = os.path.join(t, 'ir_%d' % rules)
    distill(dd, [lef], out)
    return attar.load(out, device=DEV)


class Scope(unittest.TestCase):
    def test_stated_rules_make_legality_unknown(self):
        with tempfile.TemporaryDirectory() as t:
            d = _make(t, True)
            got = {r['rule']: r['count'] for r in d.manifest['rules_not_checked']}
            # the soft blockage and the guide region bind nothing; the masters bound to core (every row) neither
            self.assertEqual(got, {'cell_edge_spacing': 1, 'footprint': 1, 'row_types': 1, 'placement_blockages': 1,
                                   'fence_regions': 1})
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter('always')
                d.place(verbose=False)
            self.assertTrue(any('does not check' in str(x.message) for x in w))
            L = attar.Evaluator(d).legality()
            self.assertTrue(L['legal_checked'])
            self.assertIsNone(L['legal'])
            self.assertEqual(len(L['unchecked']), 5)
            self.assertIn('❓ legality', d.status())

    def test_without_them_legal_stays_true(self):
        with tempfile.TemporaryDirectory() as t:
            d = _make(t, False)
            self.assertEqual(d.manifest['rules_not_checked'], [])
            d.place(verbose=False)
            L = attar.Evaluator(d).legality()
            self.assertIs(L['legal'], True)
            self.assertEqual(L['unchecked'], [])
            self.assertIn('✅ legality', d.status())

    def test_a_checked_rule_failing_is_still_not_legal(self):
        with tempfile.TemporaryDirectory() as t:
            d = _make(t, True)
            d.place(verbose=False)
            p = d.pos.clone()
            mv = d.movable.nonzero().flatten()
            p[mv[1]] = p[mv[0]]                              # two cells on top of each other
            d.pos = p
            L = attar.Evaluator(d).legality()
            self.assertIs(L['legal'], False)
            self.assertFalse(L['legal_checked'])

    def test_older_ir_fences_from_not_stored(self):
        d = need('after_fp/ispd2015/mgc_des_perf_a')        # distilled before 'rules_not_checked'; 4 fence regions
        self.assertNotIn('rules_not_checked', d.manifest)
        self.assertIn({'rule': 'fence_regions', 'detail': '4 fence regions', 'count': 4}, unchecked(d))

    def test_soft_blockages_only_bind_nothing(self):
        d = need('after_fp/orfs_asap7/cva6')                 # 8 soft placement blockages around its SRAMs
        self.assertEqual(unchecked(d), [])


if __name__ == '__main__':
    unittest.main()
