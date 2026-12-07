#!/usr/bin/env python3
"""Several engines (result files of bench.py) against cugr on the designs all of them ran: per engine the suite's
overflow after each stage (the first: overflow_initial; the second: before the maze, maze_best[0], or the end when
there is no maze), at the end, the designs ending at 0, wirelength and vias against cugr (geomean), total time; then
per design the final overflow and time.
usage: compare_all.py file.jsonl[:engine] ... [--base results.jsonl] [--a cugr]"""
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
    ap.add_argument('files', nargs='+')
    ap.add_argument('--base', default=os.path.join(HERE, 'results.jsonl'))
    ap.add_argument('--a', default='cugr')
    a = ap.parse_args()
    R = load(a.base)
    cols = [(a.a, R)]
    for f in a.files:
        path, _, eng = f.partition(':')
        V = load(path if os.path.exists(path) else os.path.join(HERE, path))
        cols.append((eng or sorted({e for _, e in V})[0], V))
    designs = sorted(set.intersection(*[{d for d, e in V if e == n} for n, V in cols]),
                     key=lambda d: R[(d, a.a)]['nets'])
    gm = lambda v: math.exp(sum(map(math.log, v)) / len(v))  # noqa: E731
    fmt = '{:,}'.format
    print('%d designs, against %s\n' % (len(designs), a.a))
    print('| engine | overflow stage 1 | stage 2 | final | final 0 | WL | vias | time s |')
    print('|---|---|---|---|---|---|---|---|')
    for n, V in cols:
        rs = [V[(d, n)] for d in designs]
        bs = [R[(d, a.a)] for d in designs]
        s1 = sum(int(r['overflow_initial']) for r in rs)
        s2 = sum(int(r['maze_best'][0]) if r.get('maze_best') else int(r['overflow_3d']) for r in rs)
        fin = sum(int(r['overflow_3d']) for r in rs)
        print('| %s | %s | %s | %s | %d | %+.2f%% | %+.2f%% | %.1f |'
              % (n, fmt(s1), fmt(s2), fmt(fin), sum(r['overflow_3d'] == 0 for r in rs),
                 100 * (gm([r['wirelength_um'] / b['wirelength_um'] for r, b in zip(rs, bs)]) - 1),
                 100 * (gm([r['vias'] / b['vias'] for r, b in zip(rs, bs)]) - 1), sum(r['wall'] for r in rs)))
    print('\nfinal overflow (time s) per design\n')
    print('| design | nets | ' + ' | '.join(n for n, _ in cols) + ' |')
    print('|---|---|' + '---|' * len(cols))
    for d in designs:
        print('| %s | %s | ' % (d, fmt(R[(d, a.a)]['nets'])) + ' | '.join(
            '%s (%.1f)' % (fmt(int(V[(d, n)]['overflow_3d'])), V[(d, n)]['wall']) for n, V in cols) + ' |')


if __name__ == '__main__':
    main()
