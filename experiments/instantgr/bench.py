#!/usr/bin/env python3
"""Baseline of the global routing engines on zoo placements (as docs/validation/global_routing.md: the design's own
placement where it has one, else its reference (ORFS: the GP), else d.place() with its defaults; the ISPD 2015 18 by
default), with the engines' stage times kept apart.

Placements made by d.place() are cached (cell positions and orientations) in ~/.cache/attar/placements/<suite>/<design>.pt, so every
engine and every later run routes the same placement. Results: one JSON line per (design, engine), appended to --out
as each finishes.
Each (design, engine) runs --repeat times under 400k nets (once above): the last run counts, the first one's time is
kept as wall_first (it includes kernel compiles for shapes the warm-up did not see).
usage: bench.py [design ...] [--suites after_fp/ispd2018,...] [--engines pattern,cugr] [--out results.jsonl] [--device cuda] [--repeat 2] [--skip-done]
                [--kw '{"detour_rounds": 3}' --tag cugr+detour]  (keyword arguments of cugr's global_route; the
                records' engine: the tag)"""
import argparse
import json
import os
import sys
import time
import traceback

import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, ROOT)
import attar  # noqa: E402

ISPD2015 = ['mgc_pci_bridge32_b', 'mgc_pci_bridge32_a', 'mgc_fft_a', 'mgc_fft_b', 'mgc_fft_1', 'mgc_fft_2',
            'mgc_des_perf_a', 'mgc_des_perf_1', 'mgc_des_perf_b', 'mgc_edit_dist_a', 'mgc_matrix_mult_b',
            'mgc_matrix_mult_c', 'mgc_matrix_mult_a', 'mgc_matrix_mult_1', 'mgc_matrix_mult_2', 'mgc_superblue19',
            'mgc_superblue14', 'mgc_superblue16_a']        # the 18 of the validation doc (superblue11_a / 12: not run)
CACHE = os.path.join(os.path.expanduser('~'), '.cache', 'attar', 'placements')
KEEP = ['overflow_initial', 'overflow_2d', 'overflow_3d', 'wirelength_um', 'vias', 'nets_routed', 'iterations',
        'seconds', 'seconds_capacity', 'seconds_tree', 'seconds_2d', 'seconds_layers', 'seconds_rrr', 'seconds_maze',
        'seconds_maze_layers', 'seconds_routes', 'maze_best', 'maze_seconds', 'seconds_detour', 'detour', 'detour_best',
        'overflow_dag', 'subnets', 'batches_pattern', 'batches_dag', 'dag_regions', 'dag_nets_shifted', 'flt_changes']


def placed(name, dev, log, source=None):
    """The design placed: its own placement, else its reference, else d.place() (cached on first use). With
    source=[], its kind ('design', 'reference', 'place') is appended to it."""
    d = attar.load(name, dev, download=True)
    src = source if source is not None else []
    if 'placement' in d.present:
        src.append('design')
        return d, 0.0
    if 'reference' in d.snapshots:
        d.load_reference()
        src.append('reference')
        return d, 0.0
    src.append('place')
    path = os.path.join(CACHE, name.split('/', 1)[1] + '.pt')
    if os.path.exists(path):
        s = torch.load(path, map_location=dev)
        d.pos = s['pos']; d.orient = s['orient']
        return d, 0.0
    t = time.time()
    d.place(verbose=False)
    t = time.time() - t
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({'pos': d.pos.detach().cpu(), 'orient': d.orient.detach().cpu(), 'seconds': t}, path)
    log('  placed in %.1fs -> %s' % (t, path))
    return d, t


def route(d, engine, dev, kw=None):
    if dev.startswith('cuda'):
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    t = time.time()
    _, st = d.global_route(engine=engine, verbose=False, **(kw or {}))
    if dev.startswith('cuda'):
        torch.cuda.synchronize()
    wall = time.time() - t
    r = {k: st[k] for k in KEEP if k in st}
    r['wall'] = wall
    r['peak_gb'] = torch.cuda.max_memory_allocated() / 1e9 if dev.startswith('cuda') else 0.0
    for k in ('nets_ripped', 'nets_mazed'):
        if k in st:
            r[k] = [int(x) for x in st[k]]
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('designs', nargs='*')
    ap.add_argument('--suites', default='', help='zoo suites (after_fp/ispd2018,...): their designs (fetched if missing)')
    ap.add_argument('--engines', default='pattern,cugr')
    ap.add_argument('--out', default=os.path.join(os.path.dirname(__file__), 'results.jsonl'))
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--repeat', type=int, default=2, help='runs per design and engine under 400k nets (the last counts)')
    ap.add_argument('--skip-done', action='store_true', help='skip (design, engine) pairs already in --out')
    ap.add_argument('--kw', default='{}', help="the engines' keyword arguments (JSON; not pattern's)")
    ap.add_argument('--tag', default=None, help="the records' engine name with --kw (default: the engine's; not pattern's)")
    a = ap.parse_args()
    names = [n if '/' in n else 'after_fp/ispd2015/' + n for n in a.designs]
    for s_ in filter(None, a.suites.split(',')):
        attar.fetch(s_)
        names += sorted(attar.zoo(s_))
    names = names or ['after_fp/ispd2015/' + n for n in ISPD2015]
    engines = a.engines.split(',')
    kw = json.loads(a.kw)
    tag = lambda e: (a.tag or e) if e != 'pattern' else e  # noqa: E731
    kwe = lambda e: kw if e != 'pattern' else {}  # noqa: E731
    done = set()
    if a.skip_done and os.path.exists(a.out):
        for line in open(a.out):
            r = json.loads(line)
            if 'error' not in r:
                done.add((r['design'], r['engine']))

    def log(s):
        print(s, flush=True)
    log('device %s (%s), engines %s, %d designs' % (a.device, torch.cuda.get_device_name(0) if a.device.startswith('cuda') else 'cpu', engines, len(names)))
    g = attar.load('after_fp/orfs_asap7/gcd', a.device, download=False); g.load_reference()
    for e in engines:                                           # warm-up: kernel compiles out of the timings
        g.global_route(engine=e, verbose=False, **kwe(e))
    del g
    w, _ = placed('after_fp/ispd2015/mgc_fft_1', a.device, log)   # one with rip-up stages (gcd has none)
    for e in engines:
        w.global_route(engine=e, verbose=False, **kwe(e))
    del w
    for name in names:
        todo = [e for e in engines if (name, tag(e)) not in done]
        if not todo:
            continue
        log('%s' % name)
        try:
            src = []
            d, t_place = placed(name, a.device, log, src)
        except Exception as ex:                                  # noqa: BLE001
            log('  placement failed: %r' % ex)
            continue
        for e in todo:
            rec = {'design': name, 'engine': tag(e), 'kw': kwe(e), 'placement': src[0], 'nets': int(len(d.raw['n_ptr']) - 1), 'gpu': torch.cuda.get_device_name(0) if a.device.startswith('cuda') else 'cpu',
                   'commit': os.popen('git -C %s rev-parse --short HEAD' % ROOT).read().strip()}
            try:
                n_rep = a.repeat if rec['nets'] < 400000 else 1
                first = None
                for _ in range(n_rep):                           # the last run counts (the first compiles kernels)
                    r = route(d, e, a.device, kwe(e))
                    first = r['wall'] if first is None else first
                rec.update(r); rec['wall_first'] = first; rec['runs'] = n_rep
                log('  %-8s ov %8d  WL %11d  vias %9d  %7.2fs  (maze %.2fs, %.1f GB)'
                    % (e, rec['overflow_3d'], rec['wirelength_um'], rec['vias'], rec['wall'],
                       rec.get('seconds_maze', 0) + rec.get('seconds_maze_layers', 0), rec['peak_gb']))
            except Exception as ex:                              # noqa: BLE001
                rec['error'] = repr(ex)
                log('  %-8s FAILED %r' % (e, ex)); traceback.print_exc()
            with open(a.out, 'a') as f:
                f.write(json.dumps(rec) + '\n')
        del d
        if a.device.startswith('cuda'):
            torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
