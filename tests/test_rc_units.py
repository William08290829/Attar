"""RC script units: set_layer_rc / set_wire_rc values are in OpenSTA's user units (the first Liberty file's), so a
platform whose Liberty capacitance unit is pF (SKY130) must have its wire capacitance scaled to the timer's fF, and a
Liberty resistance unit other than kohm its resistances to kohm."""
import json
import os
import shutil
import tempfile
import unittest

from common import attar  # noqa: F401
from attar.io import liberty
from attar.eval.timing.ir import rc_units, read_rc_tcl

SKY130_LIKE = """\
set_layer_rc -layer met1 -resistance 8.929e-04 -capacitance 1.72e-04
set_layer_rc -layer met2 -resistance 8.929e-04 -capacitance 1.30e-04
set_layer_rc -via via -resistance 4.5e-03
set_wire_rc -signal -layer met2
set_wire_rc -clock -layer met1
"""
SHARED = """\
set_layer_rc -layer met1 -resistance 1e-03 -capacitance 2e-04
set_wire_rc -layer met1
"""                                                      # no -signal / -clock: one list for both

LEF = """\
VERSION 5.8 ;
UNITS
  DATABASE MICRONS 1000 ;
END UNITS
SITE core
  CLASS CORE ;
  SIZE 0.46 BY 2.72 ;
END core
LAYER met1
  TYPE ROUTING ;
  DIRECTION HORIZONTAL ;
  PITCH 0.34 ;
  WIDTH 0.14 ;
END met1
LAYER via
  TYPE CUT ;
END via
LAYER met2
  TYPE ROUTING ;
  DIRECTION VERTICAL ;
  PITCH 0.46 ;
  WIDTH 0.14 ;
END met2
MACRO INV
  CLASS CORE ;
  ORIGIN 0 0 ;
  SIZE 0.46 BY 2.72 ;
  SITE core ;
  PIN A
    DIRECTION INPUT ;
    PORT
      LAYER met1 ;
        RECT 0.05 1.0 0.15 1.2 ;
    END
  END A
  PIN Y
    DIRECTION OUTPUT ;
    PORT
      LAYER met1 ;
        RECT 0.30 1.0 0.40 1.2 ;
    END
  END Y
END INV
END LIBRARY
"""
DEF = """\
VERSION 5.8 ;
DESIGN t ;
UNITS DISTANCE MICRONS 1000 ;
DIEAREA ( 0 0 ) ( 4600 5440 ) ;
ROW r0 core 0 0 N DO 10 BY 1 STEP 460 0 ;
ROW r1 core 0 2720 FS DO 10 BY 1 STEP 460 0 ;
COMPONENTS 2 ;
  - u1 INV + PLACED ( 460 0 ) N ;
  - u2 INV + PLACED ( 2760 2720 ) FS ;
END COMPONENTS
PINS 2 ;
  - in + NET in + DIRECTION INPUT + LAYER met2 ( 0 0 ) ( 70 70 ) + PLACED ( 0 1000 ) N ;
  - out + NET out + DIRECTION OUTPUT + LAYER met2 ( 0 0 ) ( 70 70 ) + PLACED ( 4600 4000 ) N ;
END PINS
NETS 3 ;
  - in ( PIN in ) ( u1 A ) ;
  - n1 ( u1 Y ) ( u2 A ) ;
  - out ( u2 Y ) ( PIN out ) ;
END NETS
END DESIGN
"""


def liberty_text(cap_unit, res_unit=None):
    res = 'pulling_resistance_unit : "%s" ;' % res_unit if res_unit else ''
    return '''library (t) { time_unit : "1ns" ; capacitive_load_unit (1, %s) ; %s
      lu_table_template (d2) { variable_1 : input_net_transition ; variable_2 : total_output_net_capacitance ;
        index_1 ("0.01, 0.1") ; index_2 ("0.001, 0.01") ; }
      cell (INV) { area : 1 ;
        pin (A) { direction : input ; capacitance : 0.002 ; }
        pin (Y) { direction : output ; function : "!A" ;
          timing () { related_pin : "A" ; timing_sense : negative_unate ;
            cell_rise (d2) { values ("0.02, 0.05", "0.03, 0.06") ; }
            cell_fall (d2) { values ("0.02, 0.05", "0.03, 0.06") ; }
            rise_transition (d2) { values ("0.01, 0.04", "0.02, 0.05") ; }
            fall_transition (d2) { values ("0.01, 0.04", "0.02, 0.05") ; } } } } }''' % (cap_unit, res)


def _write(d, name, text):
    p = os.path.join(d, name)
    with open(p, 'w') as f:
        f.write(text)
    return p


class RcUnitsTest(unittest.TestCase):
    def _read(self, text):
        with tempfile.NamedTemporaryFile('w', suffix='.tcl', delete=False) as f:
            f.write(text)
        try:
            return read_rc_tcl(f.name)
        finally:
            os.remove(f.name)

    def test_pf_caps_become_ff(self):
        rc = rc_units(self._read(SKY130_LIKE), 1000.0)                  # capacitive_load_unit (1, pf)
        self.assertAlmostEqual(rc['layer']['met1'][1], 0.172)
        self.assertAlmostEqual(rc['signal'][1], 0.130)
        self.assertAlmostEqual(rc['clock'][1], 0.172)
        self.assertAlmostEqual(rc['signal'][0], 8.929e-04)              # resistances untouched (kohm)
        self.assertAlmostEqual(rc['via']['via'], 4.5e-03)

    def test_ohm_resistances_become_kohm(self):
        rc = rc_units(self._read(SKY130_LIKE), 1.0, 1e-3)               # pulling_resistance_unit : "1ohm"
        self.assertAlmostEqual(rc['layer']['met1'][0], 8.929e-07)
        self.assertAlmostEqual(rc['signal'][0], 8.929e-07)
        self.assertAlmostEqual(rc['via']['via'], 4.5e-06)
        self.assertAlmostEqual(rc['layer']['met1'][1], 1.72e-04)        # capacitances untouched

    def test_shared_signal_clock_scaled_once(self):
        rc = self._read(SHARED)
        self.assertIs(rc['signal'], rc['clock'])
        rc_units(rc, 1000.0, 1e-3)
        self.assertAlmostEqual(rc['signal'][1], 0.2)
        self.assertAlmostEqual(rc['clock'][1], 0.2)
        self.assertAlmostEqual(rc['signal'][0], 1e-06)
        self.assertAlmostEqual(rc['layer']['met1'][1], 0.2)

    def test_ff_libraries_unchanged(self):
        a = self._read(SKY130_LIKE)
        b = rc_units(self._read(SKY130_LIKE), 1.0)                      # ASAP7 / Nangate45: fF already
        self.assertEqual(a, b)

    def test_no_script(self):
        self.assertIsNone(rc_units(None, 1000.0))

    def test_liberty_resistance_unit(self):
        d = tempfile.mkdtemp()
        try:
            for unit, kohm in ((None, 1.0), ('1kohm', 1.0), ('1ohm', 1e-3), ('100ohm', 0.1)):
                L = liberty.read(_write(d, 't.lib', liberty_text('pf', unit)))
                self.assertEqual(L['res_unit_kohm'], kohm)
                self.assertEqual(L['cap_unit_ff'], 1000.0)
        finally:
            shutil.rmtree(d)


class AttachRcUnitsTest(unittest.TestCase):
    """attach() writes the RC script's values in fF and kohm to timing.json, whatever the first Liberty's units."""

    def _attach(self, cap_unit, res_unit=None):
        from attar.io.distill import distill
        from attar.eval.timing.ir import attach
        d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d)
        lef, deff = _write(d, 't.lef', LEF), _write(d, 't.def', DEF)
        lib = _write(d, 't.lib', liberty_text(cap_unit, res_unit))
        rc = _write(d, 'setRC.tcl', SKY130_LIKE)
        ir = os.path.join(d, 'ir')
        distill(deff, [lef], ir, lib_paths=[lib])
        attach(ir, [lib], rc_tcl=rc)
        with open(os.path.join(ir, 'timing.json')) as f:
            return json.load(f)['rc']

    def test_pf_library(self):
        rc = self._attach('pf')
        self.assertAlmostEqual(rc['layer']['met1'][1], 0.172)
        self.assertAlmostEqual(rc['signal'][1], 0.130)
        self.assertAlmostEqual(rc['clock'][1], 0.172)
        self.assertAlmostEqual(rc['signal'][0], 8.929e-04)

    def test_ff_library(self):
        rc = self._attach('ff')
        self.assertAlmostEqual(rc['layer']['met1'][1], 1.72e-04)
        self.assertAlmostEqual(rc['signal'][1], 1.30e-04)

    def test_ohm_library(self):
        rc = self._attach('ff', '1ohm')
        self.assertAlmostEqual(rc['layer']['met1'][0], 8.929e-07)
        self.assertAlmostEqual(rc['via']['via'], 4.5e-06)
        self.assertAlmostEqual(rc['layer']['met1'][1], 1.72e-04)


if __name__ == '__main__':
    unittest.main()
