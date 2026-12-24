"""Clock edge relationships, OpenSTA style: setup / hold between any two (clock, edge) pairs, and the latch
enables' (attar.eval.timing.sta)."""
import math

import numpy as np

from .tables import INF


def _relationships(clocks):
    """Setup and hold relationships between every (launch clock, edge) and (capture clock, edge), OpenSTA style:
    setup = the smallest positive capture - launch over the common period; hold = setup capture - capture period
    - launch, the largest over the launches. Times relative to the launch edge (ps). Shape (2C, 2C) each."""
    C = len(clocks)
    su = np.full((2 * C, 2 * C), np.nan); ho = np.full((2 * C, 2 * C), np.nan)
    for a, ca in enumerate(clocks):
        for b, cb in enumerate(clocks):
            Ta, Tb = ca['period'], cb['period']
            # common period (rounded to 1e-3 ps; at most 1000 launches)
            ia, ib = int(round(Ta * 1000)), int(round(Tb * 1000))
            L = ia * ib // math.gcd(ia, ib) if ia > 0 and ib > 0 else ia
            n_launch = max(1, min(1000, L // max(ia, 1)))
            for ea in (0, 1):
                for eb in (0, 1):
                    best_s, best_h = INF, -INF
                    for m in range(n_launch):
                        tl = ca['waveform'][ea] + m * Ta
                        tc0 = cb['waveform'][eb]
                        k = math.floor((tl - tc0) / Tb) + 1          # first capture edge strictly after tl
                        tc = tc0 + k * Tb
                        if tc - tl < 1e-6:
                            tc += Tb
                        s = tc - tl
                        if s < best_s - 1e-9:
                            best_s = s
                        h = tc - Tb - tl
                        if h > best_h:
                            best_h = h
                    su[2 * a + ea, 2 * b + eb] = best_s
                    ho[2 * a + ea, 2 * b + eb] = best_h
    return su, ho


def _latch_relationships(clocks):
    """Latch setup cycle accounting (OpenSTA's CycleAccting, TimingRole::latchSetup) between every data (launch
    clock, edge) and latch enable (clock, open edge): the enable's opening is the one before the first closing
    (opposite) edge strictly after the launch. Returns (required, shift), (2C, 2C) each: the opening time relative to
    the launch cycle's start, and the launch cycle's offset less the enable cycle's (sourceTimeOffset -
    targetTimeOffset: moves an arrival into the enable clock's cycle 0)."""
    C = len(clocks)
    req = np.full((2 * C, 2 * C), np.nan); sh = np.full((2 * C, 2 * C), np.nan)
    for a, ca in enumerate(clocks):
        for b, cb in enumerate(clocks):
            Ta, Tb = ca['period'], cb['period']
            ia, ib = int(round(Ta * 1000)), int(round(Tb * 1000))
            L = ia * ib // math.gcd(ia, ib) if ia > 0 and ib > 0 else ia
            n_launch = max(1, min(1000, L // max(ia, 1)))
            for ea in (0, 1):
                for eb in (0, 1):
                    best = INF
                    for m in range(n_launch):
                        ts = ca['waveform'][ea] + m * Ta
                        opp0, en0 = cb['waveform'][1 - eb], cb['waveform'][eb]
                        k = math.floor((ts - opp0) / Tb) + 1                 # first closing edge strictly after
                        if opp0 + k * Tb - ts < 1e-6:
                            k += 1
                        t_opp = opp0 + k * Tb
                        t_en, cyc = en0 + k * Tb, k
                        if t_en > t_opp:
                            t_en -= Tb; cyc -= 1
                        if t_opp - ts < best - 1e-9:
                            best = t_opp - ts
                            req[2 * a + ea, 2 * b + eb] = t_en - m * Ta
                            sh[2 * a + ea, 2 * b + eb] = m * Ta - cyc * Tb
    return req, sh
