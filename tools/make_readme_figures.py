#!/usr/bin/env python3
"""Figures for README.md (docs/images):
  attar_vs_tools.png                README 'Why Attar': global routing, timing on routes, timing in the placement loop
                                    and pin access against the tools they stand in for (docs/validation)
  proxy_agreement.png               how often routed WL moves the same way as HPWL, by HPWL gap (pa_pdn, spec 7.1)
  speed_vs_openroad.png             timing in the placement loop, Attar GPU vs OpenROAD kept warm
                                    (docs/validation/speed_vs_openroad.md)
  gallery/*.png                     what the Evaluator sees, on designs placed by attar.algo (run with
                                    --gallery [name ...]: all, or those figures, e.g. --gallery eval_grov; needs the
                                    zoo and a GPU)"""
import io
import contextlib
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
IMG = os.path.join(ROOT, 'docs', 'images')

# pa_pdn: 951 routed Innovus runs (NS3K), all placement pairs within a design group, binned by their HPWL gap
GAPS = ['<0.1%', '0.1-0.25%', '0.25-0.5%', '0.5-1%', '1-2%', '2-5%', '>5%']
AGREE = [55, 69, 74, 84, 86, 97.5, 99.8]
THEME = {'light': dict(surface='#fbf8f3', text='#2b211c', text2='#6b5d52', grid='#ece3d6', series='#d9622b',
                       base='#b9a993', muted='#a39486')}

# Timing in the placement loop, Attar (GPU) vs OpenROAD kept warm in one session, same machine (RTX 4090, 32 cores,
# 8 threads each), median of 3 rounds (docs/validation/speed_vs_openroad.md):
# design, cells, GP update (every cell moved) OpenROAD s / Attar s, DP round (1% moved + legalized) OpenROAD s / Attar s
LOOP = [('netcard_fast', 298384, 7.249, 0.3431, 5.190, 0.2421),
        ('superblue18', 744947, 13.011, 0.5609, 11.519, 0.3131),
        ('superblue1', 1159346, 19.568, 0.8311, 16.223, 0.4692),
        ('superblue7', 1865884, 33.606, 1.2228, 30.582, 0.5662)]


def speed_vs_openroad(mode):
    """Seconds per timing update inside global placement, OpenROAD vs Attar, one row per design (largest at the
    bottom), and the speedups of a GP update and of a DP round in two columns on the right."""
    t = THEME[mode]
    W, H = 9.2, 4.9
    fig = plt.figure(figsize=(W, H), dpi=200)
    fig.patch.set_facecolor(t['surface'])
    L, B, Wm, Hm = 0.175, 0.19, 0.53, 0.58                  # the bar axes, in figure fractions
    ax = fig.add_axes([L, B, Wm, Hm])
    sp = fig.add_axes([L + Wm + 0.03, B, 1 - (L + Wm + 0.03) - 0.02, Hm], sharey=ax)
    n, h, gap, xmax = len(LOOP), 0.30, 0.05, 40.0
    ax.set_xlim(0, xmax); ax.set_ylim(-0.55, n - 0.45)
    sp.set_xlim(0, 2)
    asp = (n / (Hm * H)) / (xmax / (Wm * W))               # y data units per x data unit, on paper
    rad = (h / 2) / asp                                    # a radius of half the bar height, in x units
    for a in (ax, sp):
        a.set_facecolor(t['surface'])
        for s_ in a.spines.values():
            s_.set_visible(False)
        a.tick_params(length=0)
    for i, (_name, _cells, or_gp, at_gp, or_dp, at_dp) in enumerate(LOOP):
        y = n - 1 - i
        for yy, v, col, who in ((y + (h + gap) / 2, or_gp, t['base'], 'OpenROAD'),
                                (y - (h + gap) / 2, at_gp, t['series'], 'Attar (GPU)')):
            # one rounded patch from x = -rad: the axes clip its left end square at the baseline
            ax.add_patch(FancyBboxPatch((-rad, yy - h / 2), v + rad, h, boxstyle='round,pad=0,rounding_size=%g' % rad,
                                        mutation_aspect=asp, fc=col, ec='none', clip_on=True))
            lab = ('%.1f s' % v) if v >= 1 else ('%.2f s' % v)
            att = who.startswith('Attar')
            ax.text(v + 0.5, yy, lab, va='center', ha='left', fontsize=9.5, color=t['text'] if att else t['text2'],
                    fontweight='bold' if att else 'normal')
            if i == 0:                                      # direct series labels on the first row
                ax.text(v + 4.6, yy, who, va='center', ha='left', fontsize=9, color=t['series'] if att else t['text2'])
        for x_, s_ in ((0.5, or_gp / at_gp), (1.5, or_dp / at_dp)):
            sp.text(x_, y, '%.0f×' % s_, ha='center', va='center', fontsize=18, color=t['series'], fontweight='bold')
    ax.set_yticks(range(n))
    ax.set_yticklabels(['%s\n%.2fM cells' % (r[0], r[1] / 1e6) for r in LOOP][::-1], fontsize=10, color=t['text'],
                       linespacing=1.5)
    ax.set_xticks([0, 10, 20, 30, 40])
    ax.set_xticklabels(['0', '10 s', '20 s', '30 s', '40 s'], fontsize=9, color=t['text2'])
    ax.xaxis.grid(True, color=t['grid'], lw=0.6)
    ax.set_axisbelow(True)
    ax.set_xlabel('seconds per timing update in global placement (every cell moved)', fontsize=9.5,
                  color=t['text2'], labelpad=7)
    sp.set_xticks([0.5, 1.5])
    sp.set_xticklabels(['GP update', 'DP round'], fontsize=9.5, color=t['text2'])
    sp.xaxis.set_ticks_position('top')
    sp.tick_params(labelleft=False, pad=8)
    sp.text(1.0, n - 0.45 + 0.62, 'Attar is faster by', ha='center', va='bottom', fontsize=9.5, color=t['text'])
    fig.text(0.025, 0.94, 'Timing inside the placement loop: 21-54× faster than OpenROAD', ha='left', va='center',
             fontsize=14, color=t['text'])
    fig.text(0.025, 0.885, 'placement parasitics + setup WNS / TNS after every move; OpenROAD kept warm in its session', ha='left', va='center', fontsize=9.5, color=t['text2'])
    fig.text(0.025, 0.045, 'One machine, 8 CPU threads each; Attar 1.0.6, OpenROAD (ORFS 26Q4); median of 3 '
             'rounds.\nDP round: 1% of the cells moved and legalized.  TNS agrees within 0.13%.', ha='left',
             va='center', fontsize=8, color=t['muted'], linespacing=1.5)
    out = os.path.join(IMG, 'speed_vs_openroad.png')
    fig.savefig(out, facecolor=t['surface']); plt.close(fig)
    print('wrote', out)


# Global routing against OpenROAD's global_route on the same placement (docs/validation/global_routing.md, section 2):
# design, OpenROAD s (4 threads), Attar s (RTX 3080 Ti, warm), WNS on Attar's routes, OpenSTA's WNS on OpenROAD's
# routes (ps). On OpenROAD's own routes Attar's WNS equals OpenSTA's on all 14 (section 1).
GR = [('asap7 swerv', 31.91, 1.47, -110.2, -110.5), ('asap7 cva6', 18.56, 1.67, -64.2, -62.8),
      ('asap7 ethmac', 13.41, 0.85, -83.3, -84.9), ('nangate45 jpeg', 6.33, 0.95, -84.4, -82.9),
      ('asap7 jpeg', 5.32, 0.78, -97.3, -95.5), ('nangate45 tinyRocket', 4.95, 1.04, -118.6, -117.3),
      ('asap7 picorv32', 1.93, 0.53, -136.1, -136.2), ('nangate45 ibex', 1.92, 0.88, 29.8, 29.6),
      ('nangate45 picorv32', 1.84, 0.84, -309.8, -311.2), ('asap7 dynamic_node', 1.28, 0.56, -34.8, -35.2),
      ('asap7 riscv32i-mock-sram', 1.15, 0.87, -74.1, -64.5), ('asap7 aes', 1.01, 0.59, -8.6, -9.4),
      ('nangate45 gcd', 0.14, 0.19, -154.3, -153.9), ('asap7 gcd', 0.05, 0.16, -34.9, -34.9)]


def _dumbbell(ax, t, labels, ref, ours, xlim, ticks):
    """One row per design: the reference tool's seconds and Attar's on a log axis, joined; the speedup at the right."""
    n = len(labels)
    ax.set_xscale('log'); ax.set_xlim(*xlim); ax.set_ylim(-0.7, n - 0.3)
    for i, (r, a) in enumerate(zip(ref, ours)):
        y = n - 1 - i
        ax.plot([a, r], [y, y], color=t['grid'], lw=2.2, solid_capstyle='round', zorder=1)
        ax.plot(r, y, 'o', ms=7, color=t['base'], mec=t['surface'], mew=1.5, zorder=2)
        ax.plot(a, y, 'o', ms=8, color=t['series'], mec=t['surface'], mew=1.5, zorder=3)
        s = r / a
        ax.text(1.02, y, ('%.0f×' % s) if s >= 1.95 else ('%.1f×' % s), transform=ax.get_yaxis_transform(),
                ha='left', va='center', fontsize=10, fontweight='bold' if s > 1 else 'normal',
                color=t['series'] if s > 1 else t['text2'])
    y0 = n - 1                                             # direct labels on the top row
    ax.text(ref[0] * 1.15, y0 + 0.42, 'OpenROAD', ha='center', va='bottom', fontsize=9, color=t['text2'])
    ax.text(ours[0] / 1.15, y0 + 0.42, 'Attar', ha='center', va='bottom', fontsize=9, color=t['series'],
            fontweight='bold')
    ax.set_yticks(range(n)); ax.set_yticklabels(labels[::-1], fontsize=9.5, color=t['text'])
    ax.set_xticks(ticks); ax.set_xticklabels([('%g s' % v) for v in ticks], fontsize=9, color=t['text2'])
    ax.minorticks_off()
    ax.xaxis.grid(True, color=t['grid'], lw=0.6); ax.set_axisbelow(True)


def attar_vs_tools(mode):
    """README 'Why Attar': one card per measure, its accuracy against the tool it stands in for and its speed."""
    t = THEME[mode]
    # speeds: docs/validation (global_routing.md section 2; speed_vs_openroad.md, also its loop tables made by
    # tools/bench_loop_vs_openroad.py); the larger designs (57k-121k cells and up), as the README says
    cards = [('Global routing', ('0.9%', 'wirelength error'), ('7–22×', 'faster than OpenROAD')),
             ('Timing, placement', ('0.33%', 'max WNS error'), ('21–54×', 'faster in a placement loop')),
             ('Timing, global routes', ('exact', "on OpenROAD's routes"), ('6.5–16×', 'faster in a routing loop')),
             ('Power', ('0.06%', 'max power error'), ('1.4–2.8×', 'faster in a placement loop'))]
    fig = plt.figure(figsize=(9.6, 5.0), dpi=200)
    fig.patch.set_facecolor(t['surface'])
    W, H, gx, gy, x0, y0 = 0.47, 0.44, 0.02, 0.04, 0.02, 0.04
    for k, (title, acc, spd) in enumerate(cards):
        col, row = k % 2, 1 - k // 2
        ax = fig.add_axes([x0 + col * (W + gx), y0 + row * (H + gy), W, H])
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis('off')
        ax.add_patch(FancyBboxPatch((0, 0), 1, 1, boxstyle='round,pad=0,rounding_size=0.05', fc='white', ec='none',
                                    mutation_aspect=H / W * 9.6 / 5.0))
        ax.text(0.07, 0.82, title, ha='left', va='center', fontsize=15, fontweight='bold', color=t['text'])
        for x, (big, small), c in ((0.07, acc, t['text']), (0.53, spd, t['series'])):
            ax.text(x, 0.45, big, ha='left', va='center', fontsize=28, fontweight='bold', color=c)
            ax.text(x, 0.17, small, ha='left', va='center', fontsize=10.5, color=t['text2'])
    out = os.path.join(IMG, 'attar_vs_tools.png')
    fig.savefig(out, facecolor=t['surface']); plt.close(fig)
    print('wrote', out)


def proxy_agreement(mode):
    t = THEME[mode]
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150)
    fig.patch.set_facecolor(t['surface']); ax.set_facecolor(t['surface'])
    w = 0.32
    for i, v in enumerate(AGREE):                       # thin columns, rounded data end, square at the baseline
        r = 0.06
        ax.add_patch(FancyBboxPatch((i - w / 2, 0), w, v, boxstyle='round,pad=0,rounding_size=%g' % r,
                                    mutation_aspect=100 / 1.2, fc=t['series'], ec='none'))
        ax.add_patch(Rectangle((i - w / 2, 0), w, min(v, 10), fc=t['series'], ec='none'))
        ax.text(i, v + 1.5, ('%g%%' % v), ha='center', va='bottom', fontsize=9, color=t['text'])
    ax.axhline(50, color=t['text2'], lw=1, ls=(0, (4, 3)))
    ax.text(0.5, 51.5, 'coin flip', ha='center', va='bottom', fontsize=8.5, color=t['text2'])
    ax.set_xlim(-0.6, len(GAPS) - 0.4); ax.set_ylim(0, 108)
    ax.set_xticks(range(len(GAPS))); ax.set_xticklabels(GAPS, fontsize=9, color=t['text2'])
    ax.set_yticks([0, 25, 50, 75, 100]); ax.set_yticklabels(['0%', '25%', '50%', '75%', '100%'], fontsize=9, color=t['text2'])
    ax.yaxis.grid(True, color=t['grid'], lw=0.6); ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    ax.set_xlabel('HPWL difference between two placements of the same design', fontsize=9.5, color=t['text2'], labelpad=8)
    ax.set_title('Routed wirelength moves the same way as HPWL', loc='left', fontsize=12, color=t['text'], pad=22)
    ax.text(0, 1.02, 'share of placement pairs, 951 routed runs (pa_pdn, NS3K + Innovus)', transform=ax.transAxes,
            fontsize=9, color=t['text2'])
    fig.tight_layout()
    out = os.path.join(IMG, 'proxy_agreement.png')
    fig.savefig(out, facecolor=t['surface']); plt.close(fig)
    print('wrote', out)


def timing_map(d, path, title, sec, bins=180):
    """A slack map: per tile the worst setup slack of its cells (negative: amber to deep red; only non-negative: a
    pale tint; no cell: the surface), macros on top. Theme and title block as attar.viz's plots."""
    import numpy as np
    import torch
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from attar.io.distill import MACRO, TERMINAL
    from attar.viz import THEME as V
    res = d.timing()
    sm = res.summary()
    ps = res.pin_slack()
    C = len(d.flags)
    cs = torch.full((C,), float('inf'), device=ps.device).scatter_reduce_(0, d.p_cell, ps, 'amin').cpu().numpy()
    pos = d.pos.detach().cpu().numpy(); size = d.size.detach().cpu().numpy()
    flags = d.flags.cpu().numpy()
    std = (flags & (MACRO | TERMINAL)) == 0
    cen = pos + size / 2
    die = d.die_box[0].tolist()
    ix = np.clip(((cen[:, 0] - die[0]) / (die[2] - die[0]) * bins).astype(int), 0, bins - 1)
    iy = np.clip(((cen[:, 1] - die[1]) / (die[3] - die[1]) * bins).astype(int), 0, bins - 1)
    worst = np.full((bins, bins), np.inf); occ = np.zeros((bins, bins), bool)
    np.minimum.at(worst, (iy[std], ix[std]), np.where(np.isfinite(cs[std]), cs[std], np.inf))
    occ[iy[std], ix[std]] = True
    wns = min(sm['wns'], -1e-9)
    cmap = LinearSegmentedColormap.from_list('slack', ['#5a2015', '#c4402c', '#f1803f', '#ffd27a'])   # worst darkest
    norm = Normalize(vmin=wns, vmax=0)
    img = np.zeros((bins, bins, 4))
    img[occ] = matplotlib.colors.to_rgba('#efe2cf')
    neg = occ & (worst < 0)
    img[neg] = cmap(norm(worst[neg]))

    fig = plt.figure(figsize=(8.0, 8.0), dpi=160)
    fig.patch.set_facecolor(V['surface'])
    ax = fig.add_axes([0.07, 0.03, 0.76, 0.80])
    ax.set_facecolor(V['surface']); ax.set_aspect('equal'); ax.axis('off')
    ax.imshow(img, origin='lower', extent=(die[0], die[2], die[1], die[3]), interpolation='nearest', zorder=1)
    for i in np.flatnonzero((flags & MACRO) != 0):
        ax.add_patch(Rectangle(pos[i], size[i, 0], size[i, 1], fc=V['macro'], ec=V['macro_edge'], lw=0.6, zorder=2))
    ax.add_patch(Rectangle((die[0], die[1]), die[2] - die[0], die[3] - die[1], fc='none', ec=V['die'], lw=1.2, zorder=3))
    ax.set_xlim(die[0], die[2]); ax.set_ylim(die[1], die[3])
    cax = fig.add_axes([0.86, 0.2, 0.025, 0.42])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax)
    cb.outline.set_visible(False); cb.ax.tick_params(length=0, labelsize=9, colors=V['text2'])
    cb.set_ticks([wns, wns / 2, 0]); cb.set_ticklabels(['%.0f ps' % wns, '%.0f' % (wns / 2), '0'])
    cax.set_title('worst\nslack', fontsize=9, color=V['text2'], loc='left', pad=8)
    fig.text(0.07, 0.955, title, fontsize=17, fontweight='bold', color=V['text'], va='center')
    fig.text(0.07, 0.912, 'WNS %.0f ps  ·  TNS %s ps  ·  %s of %s endpoints violate  ·  placed and timed in %.1f s'
             % (sm['wns'], '{:,.0f}'.format(sm['tns']), '{:,}'.format(sm['setup_violations']),
                '{:,}'.format(sm['endpoints']), sec), fontsize=9.5, color=V['text2'], va='center')
    fig.text(0.07, 0.878, 'each tile colored by the worst setup slack of its cells', fontsize=9.5, color=V['text2'],
             va='center')
    fig.savefig(path, facecolor=V['surface']); plt.close(fig)
    print('wrote', path, '| WNS %.1f TNS %.0f' % (sm['wns'], sm['tns']))


def gallery(only=()):
    """What the Evaluator sees, one view per figure (attar.viz tiles), from real runs of attar.algo:
      eval_grov         cva6 (ASAP7) placed: global-routing load on OpenROAD's gcells (d.gr_overflow)
      eval_timing       cva6 (ASAP7) placed: the worst setup slack per tile (d.timing().pin_slack())
      eval_placed       the same global placement legalized by attar (default: pins kept reachable): legal, rails and
                        PDN included
      fp_n300           GSRC n300 floorplanned by B*-tree packing: legality and the macro / IO connections"""
    sys.path.insert(0, ROOT)
    import time
    import attar
    from attar import algo
    out = os.path.join(IMG, 'gallery')
    os.makedirs(out, exist_ok=True)

    def quiet(fn):
        t = time.time()
        with contextlib.redirect_stdout(io.StringIO()):
            r = fn()
        return r, time.time() - t

    def save(d, fn, title, **kw):
        d.plot(os.path.join(out, fn + '.png'), title=title, dpi=160, **kw).clf()
        print('wrote', fn, '|', title)

    if not only or 'eval_grov' in only:
        d = attar.load('after_fp/orfs_asap7/cva6', 'cuda')
        _, sec = quiet(d.place)
        g = d.gr_overflow()
        save(d, 'eval_grov', 'cva6    global-routing overflow after placement (%.1f s)' % sec, tiles='gr_overflow')
        print('   GROV %.2f%%' % g['grov_%'])
        del d
    if not only or 'eval_timing' in only:
        d = attar.load('after_fp/orfs_asap7/cva6', 'cuda')
        d.timing()                                         # Triton kernels compiled before the clock starts
        d = attar.load('after_fp/orfs_asap7/cva6', 'cuda')
        _, sec = quiet(lambda: (d.place(), d.timing()))
        timing_map(d, os.path.join(out, 'eval_timing.png'), 'cva6    setup slack after placement', sec)
        del d
    if not only or 'eval_placed' in only:
        d = attar.load('after_fp/ns3k_pl_u80/ariane136', 'cuda')
        ev = attar.Evaluator(d)
        _, gp_sec = quiet(lambda: algo.global_place(d))
        p0, o0 = d.pos.clone(), d.orient.clone()
        _, sec = quiet(lambda: algo.legalize(d, pin_access=False))
        n = ev.pin_access()['blocked_pins']
        d.pos, d.orient = p0, o0
        d.update_orient()
        _, sec = quiet(lambda: algo.legalize(d))
        lg = ev.legality()
        save(d, 'eval_placed', 'ariane136    legalized (%.1f s)' % sec)
        print('   legality', lg, '| unreachable pins: %d with dpl\'s rule only, %d by default'
              % (n, ev.pin_access()['blocked_pins']))
        del d
    if not only or 'fp_n300' in only:
        d = attar.load('before_fp/gsrc_hard/n300', 'cuda')
        _, sec = quiet(lambda: d.floorplan(utilization=0.85, packing=True))
        save(d, 'fp_n300', 'n300    floorplan by B*-tree packing (%.1f s)' % sec)
        print('   legal', d.floorplan_legal(), 'HPWL %.4g' % d.hpwl().item())
        del d

if __name__ == '__main__':
    os.makedirs(IMG, exist_ok=True)
    proxy_agreement('light')
    speed_vs_openroad('light')
    attar_vs_tools('light')
    if '--gallery' in sys.argv:
        gallery(sys.argv[sys.argv.index('--gallery') + 1:])
