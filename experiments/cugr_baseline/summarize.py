#!/usr/bin/env python3
"""Tables from bench.py's results: cugr against pattern per design (as docs/validation/global_routing.md), the suite
summary, cugr's stage times, and the doc's own numbers (GB10) next to ours.
usage: summarize.py [results.jsonl]"""
import json
import math
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DOC = os.path.join(HERE, '..', '..', 'docs', 'validation', 'global_routing.md')


def doc_rows():
    """The doc's per-design rows for ispd2015: {design: (ov_c, ov_p, vias_c, vias_p, wl_c, wl_p, t_c, t_p)}."""
    out = {}
    num = lambda s: float(s.replace(',', ''))  # noqa: E731
    for line in open(DOC):
        if not line.startswith('| ispd2015/'):
            continue
        c = [x.strip() for x in line.strip().strip('|').split('|')]
        ov = c[3].split('/'); vi = c[4].split('/'); wl = re.match(r'([\d,]+) / ([\d,]+)', c[5]); t = c[6].split('/')
        out[c[0].split('/')[1]] = (num(ov[0]), num(ov[1]), num(vi[0]), num(vi[1]), num(wl.group(1)), num(wl.group(2)),
                                   num(t[0]), num(t[1]))
    return out


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, 'results.jsonl')
    R = {}
    for line in open(path):
        r = json.loads(line)
        R[(r['design'].split('/')[-1], r['engine'])] = r          # the last record of a pair counts
    designs = sorted({d for d, _ in R}, key=lambda d: R.get((d, 'cugr'), R.get((d, 'pattern')))['nets'])
    ref = doc_rows()
    print('| design | nets | overflow 3D c / p | vias c / p | WL c / p | time s c / p (first run) | cugr: first / rrr / maze+layers s | maze rounds |')
    print('|---|---|---|---|---|---|---|---|')
    agg = dict(n=0, z_c=0, z_p=0, ov_c=0, ov_p=0, vr=[], wr=[], tr=[], t_c=0, t_p=0)
    for d in designs:
        c, p = R.get((d, 'cugr')), R.get((d, 'pattern'))
        if not c or not p or 'error' in c or 'error' in p:
            print('| %s | | %s |' % (d, 'error: ' + (c or p or {}).get('error', 'missing')))
            continue
        wl = c['wirelength_um'] / p['wirelength_um'] - 1
        maze = c.get('seconds_maze', 0) + c.get('seconds_maze_layers', 0)
        print('| %s | %s | %d / %d | %s / %s | %s / %s (%+.2f%%) | %.2f / %.2f (%.2f / %.2f) | %.2f / %.2f / %.2f | %d |'
              % (d, '{:,}'.format(c['nets']), c['overflow_3d'], p['overflow_3d'], '{:,}'.format(c['vias']),
                 '{:,}'.format(p['vias']), '{:,}'.format(c['wirelength_um']), '{:,}'.format(p['wirelength_um']),
                 100 * wl, c['wall'], p['wall'], c.get('wall_first', c['wall']), p.get('wall_first', p['wall']),
                 c.get('seconds_2d', 0), c.get('seconds_rrr', 0), maze, len(c.get('maze_seconds', []))))
        agg['n'] += 1; agg['z_c'] += c['overflow_3d'] == 0; agg['z_p'] += p['overflow_3d'] == 0
        agg['ov_c'] += c['overflow_3d']; agg['ov_p'] += p['overflow_3d']
        agg['vr'].append(c['vias'] / p['vias']); agg['wr'].append(c['wirelength_um'] / p['wirelength_um'])
        agg['tr'].append(c['wall'] / p['wall']); agg['t_c'] += c['wall']; agg['t_p'] += p['wall']
    if agg['n']:
        gm = lambda v: math.exp(sum(map(math.log, v)) / len(v))  # noqa: E731
        print('\n**Summary (%d designs):** overflow 0 cugr / pattern %d / %d; overflow total %s / %s; vias %+.1f%%; '
              'WL %+.2f%%; time geomean %.2fx (%.2f-%.2fx); time total %.1f / %.1f s'
              % (agg['n'], agg['z_c'], agg['z_p'], '{:,}'.format(int(agg['ov_c'])), '{:,}'.format(int(agg['ov_p'])),
                 100 * (gm(agg['vr']) - 1), 100 * (gm(agg['wr']) - 1), gm(agg['tr']), min(agg['tr']), max(agg['tr']),
                 agg['t_c'], agg['t_p']))
    print('\n**Against the doc (GB10):** ours / doc')
    print('| design | overflow cugr | overflow pattern | WL cugr vs pattern | time cugr s | time pattern s |')
    print('|---|---|---|---|---|---|')
    for d in designs:
        c, p = R.get((d, 'cugr')), R.get((d, 'pattern'))
        if d not in ref or not c or not p or 'error' in c or 'error' in p:
            continue
        o = ref[d]
        print('| %s | %d / %d | %d / %d | %+.2f%% / %+.2f%% | %.2f / %.2f | %.2f / %.2f |'
              % (d, c['overflow_3d'], o[0], p['overflow_3d'], o[1], 100 * (c['wirelength_um'] / p['wirelength_um'] - 1),
                 100 * (o[4] / o[5] - 1), c['wall'], o[6], p['wall'], o[7]))


if __name__ == '__main__':
    main()
