#!/usr/bin/env python3
"""Engines against cugr per zoo suite (bench.py --suites ... results): per suite and engine the designs ending at
overflow 0, the total overflow, vias and WL against cugr (geomean), time against cugr (geomean) and in total; then
per design the overflow, vias and time of each engine.
usage: compare_zoo.py [results_zoo.jsonl] [--a cugr] [--engines cugr,instantgr,pattern] [--designs]"""
import argparse
import json
import math
import os
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('files', nargs='*', default=[os.path.join(HERE, 'results_zoo.jsonl')])
    ap.add_argument('--a', default='cugr')
    ap.add_argument('--engines', default='cugr,instantgr,pattern')
    ap.add_argument('--designs', action='store_true', help='also the per design table')
    a = ap.parse_args()
    R = {}
    for f in a.files:
        for line in open(f):
            r = json.loads(line)
            if 'error' not in r:
                R[(r['design'], r['engine'])] = r
    eng = a.engines.split(',')
    designs = sorted({d for d, _ in R if all((d, e) in R for e in eng)}, key=lambda d: (d.split('/')[1], R[(d, a.a)]['nets']))
    suites = defaultdict(list)
    for d in designs:
        suites[d.split('/')[1]].append(d)
    gm = lambda v: math.exp(sum(map(math.log, v)) / len(v)) if v else float('nan')  # noqa: E731
    fmt = '{:,}'.format
    print('| suite | designs | ' + ' | '.join('%s: ov 0 / ov total / vias / WL / time gm / time s' % e for e in eng) + ' |')
    print('|---|---|' + '---|' * len(eng))
    rows = list(suites.items()) + [('**all**', designs)]
    for s, ds in rows:
        cells = []
        for e in eng:
            rs = [R[(d, e)] for d in ds]
            bs = [R[(d, a.a)] for d in ds]
            z = sum(r['overflow_3d'] == 0 for r in rs)
            ov = sum(int(r['overflow_3d']) for r in rs)
            v = 100 * (gm([r['vias'] / b['vias'] for r, b in zip(rs, bs) if b['vias']]) - 1)
            w = 100 * (gm([r['wirelength_um'] / b['wirelength_um'] for r, b in zip(rs, bs) if b['wirelength_um']]) - 1)
            t = gm([r['wall'] / b['wall'] for r, b in zip(rs, bs)])
            cells.append('%d / %s / %+.1f%% / %+.2f%% / %.2fx / %.1f' % (z, fmt(ov), v, w, t, sum(r['wall'] for r in rs)))
        print('| %s | %d | %s |' % (s, len(ds), ' | '.join(cells)))
    if a.designs:
        print('\n| design | nets | placement | ' + ' | '.join('%s ov / vias / s' % e for e in eng) + ' |')
        print('|---|---|---|' + '---|' * len(eng))
        for d in designs:
            print('| %s | %s | %s | ' % (d.split('/', 1)[1], fmt(R[(d, a.a)]['nets']), R[(d, a.a)].get('placement', '')) + ' | '.join(
                '%s / %s / %.2f' % (fmt(int(R[(d, e)]['overflow_3d'])), fmt(R[(d, e)]['vias']), R[(d, e)]['wall']) for e in eng) + ' |')


if __name__ == '__main__':
    main()
