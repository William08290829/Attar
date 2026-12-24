"""Algo: the basic set of engines that makes a Design move (what a design can do follows from its facts).

Each engine requires facts, works on the tensors, and writes its answer back into the Design.
  floorplan      die for a utilization (make_die), then IO pins and macros (attar/algo/flow.py)
  place          global_place + legalize (attar/algo/flow.py)
  make_die       a die and rows for a utilization (attar/algo/floorplan.py)
  place_io       IO pins on the die boundary (attar/algo/floorplan.py)
  place_macros   mixed-size GP, then macro legalization on the pin-track grid (constraint graphs + LP by default;
                 sweep line or parallel push), or B*-tree packing for block designs (attar/algo/floorplan.py)
  global_place   ePlace / DREAMPlace-style electrostatic placement (attar/algo/gp.py)
  legalize       multi-row-height and rail aware: Abacus on the host (default) or batched columns; incremental on a
                 placement to repair; PDN-aware (attar/algo/lg.py)
  detailed_place wirelength improvement of a legal placement: batched ports of OpenROAD dpo's global swap, vertical
                 swap, reordering and flips, on any device (attar/algo/dp.py)
  cts            buffered clock trees, balanced on the propagated-clock timer (attar/algo/cts.py)
  global_route   cugr: CUGR-style 3D global routing on OpenROAD's gcell grid, capacities, pins and trees (a layer DP
                 over L / Z paths, negotiated rip-up and reroute, a maze stage); much less overflow and fewer vias
                 than the OpenROAD-aligned evaluation router; returns (routes, stats); d.global_route(engine='cugr')
                 (attar/algo/cugr.py); timing-driven with d.global_route(timing=True) (attar/algo/tdgr.py)
"""
from .floorplan import make_die, place_io, place_macros
from .flow import floorplan, place
from .gp import global_place
from .lg import legalize
from .dp import detailed_place
from .cts import cts
from .cugr import global_route

__all__ = ['floorplan', 'make_die', 'place', 'place_io', 'place_macros', 'global_place', 'legalize', 'detailed_place', 'cts',
           'global_route']


def __getattr__(name):                      # the engines' modules named in docs/api.md, loaded on first use
    if name in ('tdgr', 'hotspot', 'cugr_reselect', 'instantgr'):
        import importlib
        return importlib.import_module('attar.algo.' + name)
    raise AttributeError('module %r has no attribute %r' % (__name__, name))
