#!/usr/bin/env python3
"""cugr against a variant of it (bench.py --kw ... --tag ...): per design the overflow before the maze (the end of the
second stage) and at the end, wirelength, vias, time (all, the maze's), and the suite summary.
usage: compare.py [variant.jsonl] [--base results.jsonl] [--a cugr] [--b <the variant's engine>]"""
import argparse
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))


def load(path):
    R = {}
    for line in open(path):
        r = json.loads(line)
        if 'error' not in r:
            R[(r['design'].split('/')[-1], r['engine'])] = r
    return R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('variant', nargs='?', default=os.path.join(HERE, 'results_detour.jsonl'))
    ap.add_argument('--base', default=os.path.join(HERE, 'results.jsonl'))
    ap.add_argument('--a', default='cugr')
    ap.add_argument('--b', default=None)
    a = ap.parse_args()
    R = load(a.base); V = load(a.variant)
    b = a.b or sorted({e for _, e in V})[0]
    designs = sorted({d for d, e in V if e == b and (d, a.a) in R}, key=lambda d: V[(d, b)]['nets'])
    maze = lambda r: r.get('seconds_maze', 0) + r.get('seconds_maze_layers', 0)  # noqa: E731
    print('%s (A) against %s (B)\n' % (a.a, b))
    print('| design | overflow before maze A / B | overflow A / B | WL B vs A | vias B vs A | time s A / B '
          '| maze s A / B | detour s | nets shifted per round |')
    print('|---|---|---|---|---|---|---|---|---|')
    s = dict(pre_a=0, pre_b=0, ov_a=0, ov_b=0, z_a=0, z_b=0, wr=[], vr=[], tr=[], t_a=0, t_b=0)
    for d in designs:
        x, y = R[(d, a.a)], V[(d, b)]
        pa, pb = x['maze_best'][0], y['maze_best'][0]
        print('| %s | %s / %s (%+.1f%%) | %d / %d | %+.2f%% | %+.2f%% | %.2f / %.2f | %.2f / %.2f | %.2f | %s |'
              % (d, '{:,}'.format(pa), '{:,}'.format(pb), 100 * (pb / pa - 1) if pa else 0.0, x['overflow_3d'],
                 y['overflow_3d'], 100 * (y['wirelength_um'] / x['wirelength_um'] - 1),
                 100 * (y['vias'] / x['vias'] - 1), x['wall'], y['wall'], maze(x), maze(y),
                 y.get('seconds_detour', 0), ','.join(str(r[2]) for r in y.get('detour', []))))
        s['pre_a'] += pa; s['pre_b'] += pb; s['ov_a'] += x['overflow_3d']; s['ov_b'] += y['overflow_3d']
        s['z_a'] += x['overflow_3d'] == 0; s['z_b'] += y['overflow_3d'] == 0
        s['wr'].append(y['wirelength_um'] / x['wirelength_um']); s['vr'].append(y['vias'] / x['vias'])
        s['tr'].append(y['wall'] / x['wall']); s['t_a'] += x['wall']; s['t_b'] += y['wall']
    if designs:
        gm = lambda v: math.exp(sum(map(math.log, v)) / len(v))  # noqa: E731
        print('\n**Summary (%d designs):** overflow before maze %s / %s (%+.1f%%); overflow %s / %s; overflow 0: %d / %d; '
              'WL %+.2f%%; vias %+.2f%%; time geomean %.3fx, total %.1f / %.1f s'
              % (len(designs), '{:,}'.format(s['pre_a']), '{:,}'.format(s['pre_b']),
                 100 * (s['pre_b'] / s['pre_a'] - 1) if s['pre_a'] else 0.0, '{:,}'.format(int(s['ov_a'])),
                 '{:,}'.format(int(s['ov_b'])), s['z_a'], s['z_b'], 100 * (gm(s['wr']) - 1), 100 * (gm(s['vr']) - 1),
                 gm(s['tr']), s['t_a'], s['t_b']))


if __name__ == '__main__':
    main()
