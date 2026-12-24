"""The 'routing' fact and global-routing congestion from it: OpenROAD's GCell grid and edge capacities, RUDY demand.

attach(ir_dir, lefs) distills what OpenROAD's GlobalRouter blocks capacity with into routing.safetensors:
  rm_master, rm_layer, rm_rect   every master's pin and OBS rectangles on the routing layers (dbu, master frame, N),
                                 in LEF order (= odb's)
  rm_obs, rm_pin                 OBS or pin shape; the pin's index into m_pin_* (-1: OBS, or a pin the names do not
                                 list), for grt's pin model
  sn_layer, sn_rect              the special nets' wires and vias on the routing layers (dbu, absolute; from the
                                 design's DEF frame, vias from its VIAS section and the LEF)
and records the routing layer range and the layer adjustment (manifest 'routing': ORFS's MIN / MAX_ROUTING_LAYER and
ROUTING_LAYER_ADJUSTMENT where the design comes from ORFS).

capacity(d) rebuilds OpenROAD's grid and capacities from the IR (GlobalRouter: initGrid, computeGCellCapacity,
computeObstructionsAdjustments, applyObstructionAdjustment + initBlockedIntervals, the global layer adjustment; the
rules gsta's FastRoute port reproduces): gcells of 15 x the median M2-M4 track pitch, each edge's capacity the tracks
of its layer inside the gcell strip, minus what instance pins / OBS (at the placement evaluated) and special nets block,
times (1 - adjustment). overflow(d) puts RUDY demand on that grid, per direction, and reports the share of gcell edges
whose demand exceeds their capacity (GROV).
"""
import gzip
import json
import math
import os
import re

import numpy as np
import torch

from ... import _d2h
from ...io import st
from ...orient import ABCD, abcd, place_rects

SCHEMA = 'attar-routing/0.1'


# -- distillation -----------------------------------------------------------------------------------------------------
def _def_tokens(text):
    return re.findall(r'[()+;]|[^\s()+;]+', text)


def _special_nets(frame_text, lid, tech_vias, dbu_lef):
    """Special-net wires and vias of a DEF as (level index, rect) on the routing layers (gsta collect_obstructions)."""
    out = []
    # DEF vias: fixed RECT vias and generated VIARULE vias (dbVia create_via_boxes)
    dvias = {}
    i, j = frame_text.find('\nVIAS'), frame_text.find('\nEND VIAS')
    if i >= 0 and j > i:
        tok = _def_tokens(frame_text[frame_text.index('\n', i + 1):j])
        k = 0
        while k < len(tok):
            if tok[k] != '-':
                k += 1; continue
            name = tok[k + 1]; k += 2
            boxes, gen = [], False
            p = {}
            while k < len(tok) and tok[k] != ';':
                w = tok[k]
                if w == 'RECT':
                    lay = tok[k + 1]
                    nums = [x for x in tok[k + 2:k + 10] if x not in '()']
                    if lay in lid:
                        a, b, c, d = (int(float(v)) for v in nums[:4])
                        boxes.append((lid[lay], (min(a, c), min(b, d), max(a, c), max(b, d))))
                    k += 2; continue
                if w == 'VIARULE':
                    gen = True
                elif w in ('CUTSIZE', 'CUTSPACING', 'ROWCOL', 'ORIGIN'):
                    p[w] = (int(tok[k + 1]), int(tok[k + 2]))
                elif w in ('ENCLOSURE', 'OFFSET'):
                    p[w] = tuple(int(tok[k + n]) for n in range(1, 5))
                elif w == 'LAYERS':
                    p[w] = (tok[k + 1], tok[k + 2], tok[k + 3])
                k += 1
            if gen and 'ROWCOL' in p and 'LAYERS' in p:
                cw, ch = p.get('CUTSIZE', (0, 0)); csx, csy = p.get('CUTSPACING', (0, 0))
                rows, cols = p['ROWCOL']
                ebx, eby, etx, ety = p.get('ENCLOSURE', (0, 0, 0, 0)); ox, oy = p.get('ORIGIN', (0, 0))
                bofx, bofy, tofx, tofy = p.get('OFFSET', (0, 0, 0, 0))
                maxx = maxy = y = 0
                for _ in range(rows):
                    x = 0
                    for _ in range(cols):
                        maxx, maxy = x + cw, y + ch
                        x = maxx + csx
                    y = maxy + csy
                dx, dy = maxx // 2, maxy // 2
                mnx, mny, mxx, mxy = -dx, -dy, maxx - dx, maxy - dy
                bot, _cut, top = p['LAYERS']
                if top in lid:
                    boxes.append((lid[top], (mnx - etx + ox + tofx, mny - ety + oy + tofy, mxx + etx + ox + tofx, mxy + ety + oy + tofy)))
                if bot in lid:
                    boxes.append((lid[bot], (mnx - ebx + ox + bofx, mny - eby + oy + bofy, mxx + ebx + ox + bofx, mxy + eby + oy + bofy)))
            dvias[name] = boxes
            k += 1
    vias = {n: [(lid[l], tuple(int(round(v * dbu_lef)) for v in r)) for l, r in b if l in lid] for n, b in tech_vias.items()}
    vias.update(dvias)
    i, j = frame_text.find('\nSPECIALNETS'), frame_text.find('\nEND SPECIALNETS')
    if i < 0 or j < i:
        return out
    tok = _def_tokens(frame_text[frame_text.index('\n', i + 1):j])
    k = 0
    while k < len(tok):
        if tok[k] not in ('ROUTED', 'NEW', 'FIXED', 'COVER', 'SHIELD') or k + 2 >= len(tok):
            k += 1; continue
        lay = tok[k + 1]
        try:
            width = int(tok[k + 2])
        except ValueError:
            k += 1; continue
        lv = lid.get(lay)
        k += 3
        prev = None
        while k < len(tok):
            s = tok[k]
            if s in ('NEW', ';', '-') or (s == '+' and k + 1 < len(tok) and tok[k + 1] not in ('SHAPE', 'MASK', 'STYLE')):
                break
            if s == '(':
                x = prev[0] if tok[k + 1] == '*' else int(tok[k + 1])
                y = prev[1] if tok[k + 2] == '*' else int(tok[k + 2])
                m = k + 3
                if tok[m] != ')':
                    m += 1                                   # extension: not part of OpenROAD's blockage
                if prev is not None and lv is not None and width > 0:
                    dw = width >> 1
                    if x == prev[0]:
                        out.append((lv, (x - dw, min(prev[1], y), x + dw, max(prev[1], y))))
                    elif y == prev[1]:
                        out.append((lv, (min(prev[0], x), y - dw, max(prev[0], x), y + dw)))
                prev = (x, y)
                k = m + 1
                continue
            if s not in ('+', 'SHAPE', 'MASK', 'STYLE', ')') and prev is not None and tok[k - 1] == ')':
                for lvv, r in vias.get(s, []):
                    out.append((lvv, (r[0] + prev[0], r[1] + prev[1], r[2] + prev[0], r[3] + prev[1])))
            k += 1
    return out


def _layer_rules(lef_paths, layers, tech, dbu):
    """Per IR routing layer (dbu): the largest of its plain SPACING and SPACINGTABLE values (dbTechLayer::getSpacing at
    the largest width and length; LEF58 property rules are not read there), and the width across its direction of its
    default via's box on it (dbBlock::getDefaultVias: the first tech via with the layer as its bottom layer)."""
    ext = {}
    for path in lef_paths:
        cur, table, prop = None, False, False
        for line in open(path):
            t = line.split('#')[0].split()
            if not t:
                continue
            if prop:                                   # a PROPERTY's quoted text: not a spacing rule of getSpacing
                prop = not line.rstrip().endswith(';') or line.count('"') % 2 == 1 and t[0] != '"'
                if '";' in line or line.strip().endswith('" ;'):
                    prop = False
                continue
            if t[0] == 'LAYER' and len(t) == 2:
                cur, table = t[1], False
            elif cur is None:
                continue
            elif t[0] == 'END' and t[1:2] == [cur]:
                cur = None
            elif t[0] == 'PROPERTY':
                prop = not line.rstrip().endswith(';')
            elif t[0] == 'SPACINGTABLE':
                table = True
            elif t[0] == 'SPACING' and len(t) > 1:
                try:
                    ext[cur] = max(ext.get(cur, 0.0), float(t[1]))
                except ValueError:
                    pass
            elif table and t[0] == 'WIDTH':
                vals = [float(v) for v in t[2:] if v != ';' and v.replace('.', '', 1).isdigit()]
                if vals:
                    ext[cur] = max(ext.get(cur, 0.0), max(vals))
                table = not line.rstrip().endswith(';')
    names = [l['name'] for l in tech['layers']]
    horiz = {l['name']: l.get('direction') == 'HORIZONTAL' for l in tech['layers']}
    via_w = {}
    for boxes in tech.get('vias', {}).values():
        ls = [l for l, _ in boxes if l in names]
        if not ls:
            continue
        bot = min(ls, key=names.index)
        if bot in via_w:
            continue
        r = next(r for l, r in boxes if l == bot)
        via_w[bot] = (r[2] - r[0]) if horiz[bot] else (r[3] - r[1])
    q = lambda v: int(round(v * dbu))  # noqa: E731
    return [q(ext.get(n, 0.0)) for n in layers], [q(via_w.get(n, 0.0)) for n in layers]


def cut_resistance(lef_paths, layer_names):
    """{routing level l (1-based, as layer_names): the LEF RESISTANCE (per cut, in kohm) of the cut layer between l and
    l + 1}: what OpenROAD's estimate_parasitics uses for vias when set_layer_rc gives no -via (Nangate45)."""
    res, order, cur, typ = {}, [], None, None
    for p in lef_paths:
        for line in open(p, errors='replace'):
            t = line.split()
            if not t:
                continue
            if t[0] == 'LAYER' and len(t) > 1:
                cur, typ = t[1], None
            elif t[0] == 'TYPE' and cur:
                typ = t[1].rstrip(';')
                order.append((cur, typ))
            elif t[0] == 'RESISTANCE' and typ == 'CUT' and cur:
                res[cur] = float(t[1].rstrip(';')) / 1000.0
            elif t[0] == 'END' and len(t) > 1 and t[1] == cur:
                cur = None
    lv = {n: i + 1 for i, n in enumerate(layer_names)}
    out, last = {}, None
    for name, typ in order:                         # a cut layer sits between the routing layers around it
        if typ == 'ROUTING':
            last = lv.get(name)
        elif typ == 'CUT' and last is not None and name in res:
            out[last] = res[name]
    return out


def attach(ir_dir, lef_paths, layers=None, adjustment=None, layer_adjustments=None):
    """Distill the 'routing' fact into the IR at ir_dir from its LEF files (see the module doc). layers (lowest,
    highest routing layer name) and adjustment default to the manifest's 'routing' entry (ORFS designs have one).
    layer_adjustments: {layer: share} where the flow holds back a different share per layer (Nangate45's
    fastroute.tcl); recorded with the cut layers' LEF resistance ('cut_res', kohm per cut, by routing level)."""
    from ...io.lef import read_lef
    with gzip.open(os.path.join(ir_dir, 'names.json.gz'), 'rt') as f:
        names = json.load(f)
    mf = os.path.join(ir_dir, 'manifest.json')
    with open(mf) as f:
        m = json.load(f)
    dbu = m['dbu']
    macros, tech = read_lef(list(lef_paths))
    lid = {n: i for i, n in enumerate(names['layers'])}
    q = lambda v: int(round(v * dbu))  # noqa: E731
    rm_master, rm_layer, rm_rect, rm_obs, rm_pin = [], [], [], [], []
    base = 0
    for mi, mn in enumerate(names['masters']):
        pins = names['master_pins'][mi]
        pid = {p: base + k for k, p in enumerate(pins)}      # m_pin_ptr[mi] + the pin's rank (pins sorted by name)
        base += len(pins)
        mac = macros.get(mn)
        if mac is None:
            continue
        for lay, r, kind, pin in mac.shapes:
            if lay in lid:
                rm_master.append(mi); rm_layer.append(lid[lay]); rm_rect.append([q(v) for v in r])
                rm_obs.append(kind == 'OBS'); rm_pin.append(-1 if kind == 'OBS' else pid.get(pin, -1))
    # per routing layer: the macro obstruction extension (findLayerExtensions: the largest spacing rule) and the
    # width of its default via on it (findTransitionLayers: fat vias make a transition layer)
    ext, via_w = _layer_rules(lef_paths, names['layers'], tech, dbu)
    frame = os.path.join(ir_dir, 'frame.def.gz')
    sn = []
    if os.path.exists(frame):
        with gzip.open(frame, 'rt') as f:
            sn = _special_nets(f.read(), lid, tech.get('vias', {}), dbu)
    # special nets: identical rectangles block nothing more (edges zeroed once, intervals merged), keep one
    sn_a = np.asarray([[s[0], *s[1]] for s in sn], np.int64).reshape(-1, 5)
    if len(sn_a):
        sn_a = sn_a[np.sort(np.unique(sn_a, axis=0, return_index=True)[1])]
    tens = {'rm_master': np.asarray(rm_master, np.int32), 'rm_layer': np.asarray(rm_layer, np.int16),
            'rm_rect': np.asarray(rm_rect, np.int32).reshape(-1, 4), 'rm_obs': np.asarray(rm_obs, np.uint8),
            'rm_pin': np.asarray(rm_pin, np.int32),
            'layer_ext': np.asarray(ext, np.int32), 'layer_via_w': np.asarray(via_w, np.int32),
            'sn_layer': sn_a[:, 0].astype(np.int16), 'sn_rect': sn_a[:, 1:].astype(np.int32)}
    st.save(os.path.join(ir_dir, 'routing.safetensors'), tens, {'schema': SCHEMA})
    r = dict(m.get('routing') or {})
    if layers:
        r['layers'] = list(layers)
    if adjustment is not None:
        r['adjustment'] = float(adjustment)
    if layer_adjustments:
        r['layer_adjustments'] = {k: float(v) for k, v in layer_adjustments.items()}
    cr = cut_resistance(lef_paths, names['layers'])
    if cr:
        r['cut_res'] = {str(k): v for k, v in sorted(cr.items())}
    else:
        r.pop('cut_res', None)
    r.setdefault('adjustment', 0.0)
    r.setdefault('source', 'default')
    m['routing'] = r
    m.setdefault('facts', {})['routing'] = 'lef+def'
    with open(mf, 'w') as f:
        json.dump(m, f, indent=1)
    return {'master_shapes': len(rm_master), 'special_net_rects': len(sn_a), 'routing': r}


# -- OpenROAD's grid and capacities -------------------------------------------------------------------------------------
def _layer_tracks(a, layer, horizontal):
    """(init, pitch, count) of a layer's preferred-direction tracks, as dbTrackGrid averages several patterns."""
    want = 1 if horizontal else 0                  # tr_axis: 0 'X' (vertical lines), 1 'Y'
    sel = np.nonzero((a['tr_layer'] == layer) & (a['tr_axis'] == want))[0]
    if not len(sel):
        return 0, 0, 0
    if len(sel) == 1:
        k = sel[0]
        return int(a['tr_start'][k]), int(a['tr_step'][k]), int(a['tr_num'][k])
    c = np.unique(np.concatenate([int(a['tr_start'][k]) + np.arange(int(a['tr_num'][k])) * int(a['tr_step'][k])
                                  for k in sel]))
    return int(c[0]), int(math.ceil(float(c[-1] - c[0]) / float(len(c)))), len(c)


def grt_tracks(d, g=None):
    """GlobalRouter's preferred-direction tracks per routing level (1-based, as names['layers'] + 1): ({level: (first
    track, pitch)} for the levels with tracks, {level: horizontal}). g: grid(d) or capacity(d)'s grid (default:
    grid(d))."""
    g = grid(d) if g is None else g
    horizontal = {i + 1: bool(h) for i, h in enumerate(g['horizontal'])}
    tracks = {}
    for i in range(len(d.names['layers'])):
        init, pitch, cnt = _layer_tracks(d.raw, i, horizontal[i + 1])
        if cnt:
            tracks[i + 1] = (init, pitch)
    return tracks, horizontal


def grid(d):
    """OpenROAD's GCell grid: tile = 15 x the median of the (even-rounded) M2..M4 track pitches, floor(die / tile) gcells."""
    a = d.raw
    tp, _ = st.load(os.path.join(d.path, 'tech_profile.safetensors'))
    horiz = tp['layer_dir'] == 0
    x0, y0, x1, y1 = (int(v) for v in a['die_box'][0])
    sp = []
    for lv in (1, 2, 3):                                     # M2, M3, M4 (layer indices)
        p = _layer_tracks(a, lv, bool(horiz[lv]))[1]
        sp.append(p if p % 2 == 0 else p - 1)
    tile = sorted(sp)[1] * 15
    return {'tile': tile, 'nx': max(1, (x1 - x0) // tile), 'ny': max(1, (y1 - y0) // tile),
            'die': (x0, y0, x1, y1), 'horizontal': horiz}


def capacity(d, adjustment=None, layers=None, pos=None, chunk=None):
    """Per layer, the capacity of every gcell edge as OpenROAD computes it: (g, h3 [L][ny][nx-1], v3 [L][ny-1][nx])
    (layer L = names['layers'][L]; outside the routing range 0). adjustment / layers override the manifest's; pos:
    the placement whose instance pins and OBS block (default the design's). adjustment: one share for every layer, or
    {layer name: share} (set_global_routing_layer_adjustment per layer range, as Nangate45's fastroute.tcl: metal2-3
    0.5, metal4 and up 0.25); the manifest's 'layer_adjustments' when it has them, else its 'adjustment'.
    Obstructions: on the CPU (numpy) below GPU_SHAPES standard-cell shapes; above, on a CUDA design, on the GPU in
    batches of GPU_CHUNK shapes (ISPD 2019 test10, 61M shapes: 36 -> 6 s, 1.5 GB), the numpy path when a batch would
    not fit. chunk: batches of that many shapes (0: numpy; -1: all at once on the GPU). The same capacities either
    way."""
    a, names = d.raw, d.names
    r = d.manifest.get('routing') or {}
    lay = layers or r.get('layers') or [names['layers'][1], names['layers'][-1]]
    if adjustment is None:
        adjustment = r.get('layer_adjustments') or r.get('adjustment', 0.0)
    lid = {n: i for i, n in enumerate(names['layers'])}
    if isinstance(adjustment, dict):
        per = {lid[k]: float(v) for k, v in adjustment.items() if k in lid}
        adj = None
    else:
        adj = float(adjustment)
        per = {}
    lo, hi = lid[lay[0]], lid[lay[1]]
    g = grid(d)
    tile, nx, ny = g['tile'], g['nx'], g['ny']
    x0, y0, x1, y1 = g['die']
    horiz = g['horizontal']
    L = len(names['layers'])
    # gcell rectangles (GlobalRouter::getGCellRect): the last row / column reaches the die edge
    def bounds(n, o, e):
        c = np.arange(n) * tile + tile // 2 + o
        mn, mx = c - tile // 2, c + tile // 2
        mx = np.where((e - mx) // tile < 1, e, mx)
        return mn, mx
    gx0, gx1 = bounds(nx, x0, x1)
    gy0, gy1 = bounds(ny, y0, y1)
    h3 = np.zeros((L, ny, max(nx - 1, 0)), np.int64); v3 = np.zeros((L, max(ny - 1, 0), nx), np.int64)
    pitch = np.ones(L, np.int64)
    for l in range(L):
        init, p, cnt = _layer_tracks(a, l, bool(horiz[l]))
        pitch[l] = max(p, 1)
        if not (lo <= l <= hi) or cnt == 0 or p == 0:
            continue
        mn, mx = (gy0, gy1) if horiz[l] else (gx0, gx1)
        first = np.where(mn <= init, 0, (mn - init + p - 1) // p)
        last = np.where(mx < init, -1, (mx - init - 1) // p)
        first = np.maximum(first, 0); last = np.minimum(cnt - 1, last)
        cap = np.where(first > last, 0, last - first + 1)
        if horiz[l]:
            h3[l] = cap[:, None]
        else:
            v3[l] = cap[None, :]
    # obstructions (computeObstructionsAdjustments): instances' pin / OBS shapes at the placement evaluated (macro OBS
    # extended), special nets; edges they cover go to 0 now, their partially blocked intervals are kept; then the
    # transition layers are halved over macros; then the intervals cost their tracks (initBlockedIntervals)
    t, _ = st.load(os.path.join(d.path, 'routing.safetensors'))
    dev = torch.device(d.device)
    mode = _obs_mode(d, t, lo, hi, dev) if chunk is None else 'cpu' if chunk == 0 else 'gpu' if chunk < 0 else 'chunks'
    if dev.type != 'cuda':
        mode = 'cpu'
    if mode == 'chunks':                            # bounded GPU memory, the same capacities
        macro_obs, totals = _obstructions_chunked(d, t, lo, hi, horiz, pos, dev, h3, v3, g, pitch,
                                                  chunk or GPU_CHUNK)
        _transition_layers(t, macro_obs, h3, v3, g, horiz, pitch, hi)
        for (ukey, total), cap in zip(totals, (h3, v3)):
            _apply_totals(ukey, total, cap, pitch)
    else:
        if mode == 'cpu':
            dev = torch.device('cpu')               # (the numpy path: the same capacities)
        rects, macro_obs = _obstructions(d, t, lo, hi, horiz, pos, dev)
        if dev.type == 'cuda':
            hint, vint = _apply_obstructions_cuda(rects, h3, v3, g, horiz, pitch, dev)
        else:
            hint, vint = _apply_obstructions(rects, h3, v3, g, horiz, pitch)
        _transition_layers(t, macro_obs, h3, v3, g, horiz, pitch, hi)
        _blocked_intervals(hint, vint, h3, v3, pitch, dev)
    for l in range(lo, hi + 1):
        al = per.get(l, 0.0) if adj is None else adj
        if al == 0.0:
            continue
        for c in (h3[l], v3[l]):
            nc = np.floor(c.astype(np.float32) * np.float32(1 - al)).astype(np.int64)
            if al != 1:
                nc = np.where(c > 0, np.maximum(nc, 1), nc)
            c[...] = nc
    g.update({'layers': (lo, hi), 'adjustment': adj if adj is not None else {names['layers'][k]: v for k, v in per.items()},
              'pitch': pitch})
    return g, h3, v3


GPU_SHAPES = 1 << 22          # standard-cell obstruction shapes from which a CUDA design's capacity uses the GPU
GPU_CHUNK = 1 << 20           # shapes per GPU batch (peak about 1.5 GB on ISPD 2019 test10)
_GPU_BYTES = 1400             # peak GPU bytes per shape of a batch (test10: 1M shapes, 1.46 GB)


def _std_shapes(d, t, lo, hi):
    """The standard-cell obstruction shapes capacity places (their count)."""
    m = t['rm_master'][(t['rm_layer'] >= lo) & (t['rm_layer'] <= hi)]
    if not len(m):
        return 0
    cm = d.raw['c_master'].astype(np.int64)
    per = np.bincount(m.astype(np.int64), minlength=len(d.raw['m_size']))
    return int(per[cm[cm >= 0]].sum())


def _obs_mode(d, t, lo, hi, dev):
    """capacity's obstruction path: 'cpu' (numpy: below GPU_SHAPES shapes, where it takes a second or two, with no
    GPU memory) or 'chunks' (GPU batches of GPU_CHUNK shapes; 'cpu' when a batch would not fit in half the free GPU
    memory)."""
    if dev.type != 'cuda' or _std_shapes(d, t, lo, hi) < GPU_SHAPES:
        return 'cpu'
    free, _ = torch.cuda.mem_get_info(torch.cuda.current_device() if dev.index is None else dev.index)
    return 'chunks' if GPU_CHUNK * _GPU_BYTES <= free // 2 else 'cpu'


def _obstructions_chunked(d, t, lo, hi, horiz, pos, dev, h3, v3, g, pitch, chunk):
    """_obstructions + _apply_obstructions_cuda + the merged lengths of _blocked_intervals in batches of `chunk`
    standard-cell shapes, with the same results: each rectangle keeps its rank (its place in _obstructions' order),
    edges zeroed by a scatter-min of ranks across batches, macros' intervals after every batch (they look at the
    edges' first zeroing ranks), and each edge's intervals merged whole (the intervals, sorted by edge on the GPU,
    wait on the host; merged in ranges of edges). h3 / v3: zeroed in place. Returns (macro_obs, ((edge keys, merged
    lengths) horizontal, vertical))."""
    from ...io.distill import M_BLOCK
    (Lh, Rh, MACh, OWNh), macro_obs = _obstructions(d, t, lo, hi, horiz, pos, None, std=False)
    keep = (t['rm_layer'] >= lo) & (t['rm_layer'] <= hi)
    rm_m, rm_l, rm_r = t['rm_master'][keep], t['rm_layer'][keep], t['rm_rect'][keep]
    a = d.raw
    cm = a['c_master'].astype(np.int64)
    msz = a['m_size'].astype(np.int64)
    if len(rm_m):
        has = np.zeros(len(msz), bool); has[rm_m] = True
        cells = np.nonzero((cm >= 0) & has[np.maximum(cm, 0)])[0]
    else:
        cells = np.zeros(0, np.int64)
    o = np.argsort(rm_m, kind='stable'); rs = np.searchsorted(rm_m[o], np.arange(len(msz) + 1))
    mi_all = cm[cells]
    sc = np.nonzero(a['m_class'][mi_all] != M_BLOCK)[0] if len(cells) else np.zeros(0, np.int64)
    cnt = (rs[mi_all[sc] + 1] - rs[mi_all[sc]]).astype(np.int64)
    # ranks: per placed instance its shapes' first place in the full order, then the special nets
    counts = np.zeros(len(cells), np.int64); counts[sc] = cnt
    own_m = OWNh[OWNh >= 0]
    np.add.at(counts, own_m, 1)
    off = np.cumsum(counts) - counts
    total = int(counts.sum())
    nm = len(own_m)
    rank_h = np.empty(len(OWNh), np.int64)
    rank_h[:nm] = off[own_m] + np.arange(nm) - np.searchsorted(own_m, own_m, 'left')
    rank_h[nm:] = total + np.arange(len(OWNh) - nm)
    T = lambda x: torch.as_tensor(np.ascontiguousarray(x), device=dev)  # noqa: E731
    P = d.pos if pos is None else pos
    ori = _d2h.numpy(d.orient)[cells]
    mh, mv_ = _obs_ranks(h3, v3, dev)
    out = ([], [])                                  # per direction, per batch: (key, start, end) sorted by key, host
    macs = []

    def batch(L, R, MAC, rank):
        G = _obs_geo(L, R, MAC, rank, g, horiz, dev)
        _obs_zero(G, mh, mv_, g, min(1 << 25, 4 * chunk))
        if bool(G['MAC'].any()):
            macs.append({k: v[G['MAC']] for k, v in G.items()})
            sel = ~G['MAC']
        else:
            sel = None
        put(_obs_expand(G, g, sel))

    def put(ints):
        for (key, s_, e_), lst in zip(ints, out):
            m = e_ > s_
            key, s_, e_ = key[m], s_[m], e_[m]
            if len(key):
                srt = torch.sort(key).indices
                lst.append(tuple(_d2h.numpy(x[srt]) for x in (key, s_, e_)))
    # standard cells, in batches of instances of about `chunk` shapes
    cum = np.cumsum(cnt)
    a0 = 0
    ABt = T(np.asarray(ABCD, np.int64)); ms = T(msz)
    while a0 < len(sc):
        a1 = max(int(np.searchsorted(cum, (cum[a0 - 1] if a0 else 0) + chunk, 'right')), a0 + 1)
        s_ = sc[a0:a1]; c_ = cnt[a0:a1]
        n = int(c_.sum())
        if n:
            ct = T(c_)
            own = torch.repeat_interleave(T(s_), ct)
            seq = torch.arange(n, device=dev) - torch.repeat_interleave(torch.cumsum(ct, 0) - ct, ct)
            k = T(o)[torch.repeat_interleave(T(rs[mi_all[s_]]), ct) + seq]
            m4 = ABt[T(ori.astype(np.int64))[own]]
            mo = T(mi_all)[own]
            pt = torch.round(P[torch.as_tensor(cells, device=P.device)][T(s_).to(P.device)].detach().double().to(dev)
                             * d.dbu).long()
            loc = torch.repeat_interleave(torch.arange(len(s_), device=dev), ct)
            rect = torch.stack(_place_rects_t(m4, ms[mo, 0], ms[mo, 1], pt[loc, 0], pt[loc, 1], T(rm_r)[k].long()), 1)
            batch(T(rm_l)[k].long(), rect, torch.zeros(n, dtype=torch.bool, device=dev), T(off)[own] + seq)
            del own, seq, k, m4, mo, pt, loc, rect
        a0 = a1
    # macros and special nets (host rectangles), in batches too
    for b0 in range(0, len(Lh), chunk):
        b1 = b0 + chunk
        batch(T(Lh[b0:b1]), T(Rh[b0:b1]), T(MACh[b0:b1]), T(rank_h[b0:b1]))
    if macs:
        G = {k: torch.cat([m[k] for m in macs]) for k in macs[0]}
        _obs_macros(G, mh, mv_, h3, v3, pitch, g, dev)
        span = (G['lastx'] - G['fx'] + 1) * (G['lasty'] - G['fy'] + 1)     # (a bound on a rectangle's intervals)
        cum_ = torch.cumsum(torch.minimum(span, torch.full_like(span, 4 * chunk)), 0)
        b0 = 0
        while b0 < len(span):                       # (macro OBS spans many gcells: expanded about 4 x chunk at a time)
            b1 = max(int(torch.searchsorted(cum_, (int(cum_[b0 - 1]) if b0 else 0) + 4 * chunk, right=True)), b0 + 1)
            put(_obs_expand({k: v[b0:b1] for k, v in G.items()}, g))
            b0 = b1
    _obs_zero_caps(mh, mv_, h3, v3)
    return macro_obs, tuple(_merge_batches(lst, chunk, dev) for lst in out)


def _merge_batches(lst, chunk, dev):
    """Per edge the merged length of its intervals, given as batches each sorted by edge (host): in ranges of edges
    of about 2 x chunk intervals, every edge's intervals together (so the same totals as at once)."""
    if not lst:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    n = sum(len(b[0]) for b in lst)
    parts = max(1, -(-n // (2 * chunk)))
    if parts == 1:
        cat = [np.concatenate([b[i] for b in lst]) for i in range(3)]
        return _merged_lengths_torch(*cat, dev)
    sample = np.concatenate([b[0][::max(1, len(b[0]) // 1024)] for b in lst])
    cuts = np.unique(np.quantile(sample, np.arange(1, parts) / parts, method='lower'))
    bounds = np.r_[np.iinfo(np.int64).min, cuts, np.iinfo(np.int64).max]
    keys, tots = [], []
    for lo_, hi_ in zip(bounds[:-1], bounds[1:]):
        sl = [(np.searchsorted(b[0], lo_, 'left'), np.searchsorted(b[0], hi_, 'left')) for b in lst]
        if hi_ == bounds[-1]:
            sl = [(i, len(b[0])) for (i, _), b in zip(sl, lst)]
        cat = [np.concatenate([b[i][x:y] for b, (x, y) in zip(lst, sl)]) for i in range(3)]
        if len(cat[0]):
            k_, t_ = _merged_lengths_torch(*cat, dev)
            keys.append(k_); tots.append(t_)
    return (np.concatenate(keys), np.concatenate(tots)) if keys else (np.zeros(0, np.int64), np.zeros(0, np.int64))


def _intersect(rs1, rs2, chunk=1 << 21, dev=None):
    """Every non-empty intersection of a rectangle of rs1 with one of rs2, rs1-major (as two nested loops): (n, 4).
    dev: a CUDA device for the pairs when they are many."""
    a = np.asarray(rs1, np.int64).reshape(-1, 4); b = np.asarray(rs2, np.int64).reshape(-1, 4)
    if not len(a) or not len(b):
        return np.zeros((0, 4), np.int64)
    if dev is not None and dev.type == 'cuda' and len(a) * len(b) > (1 << 16):
        at, bt = torch.as_tensor(a, device=dev), torch.as_tensor(b, device=dev)
        out = []
        step = max(1, (chunk * 8) // len(b))
        for i in range(0, len(a), step):
            x = at[i:i + step, None, :]
            r = torch.cat([torch.maximum(x[..., :2], bt[None, :, :2]), torch.minimum(x[..., 2:], bt[None, :, 2:])], -1)
            out.append(r[(r[..., 0] < r[..., 2]) & (r[..., 1] < r[..., 3])])
        return torch.cat(out).cpu().numpy()
    out = []
    step = max(1, chunk // len(b))
    for i in range(0, len(a), step):
        x = a[i:i + step, None, :]
        r = np.concatenate([np.maximum(x[..., :2], b[None, :, :2]), np.minimum(x[..., 2:], b[None, :, 2:])], -1)
        out.append(r[(r[..., 0] < r[..., 2]) & (r[..., 1] < r[..., 3])])
    return np.concatenate(out)


def _obstructions(d, t, lo, hi, horiz, pos=None, dev=None, std=True):
    """GlobalRouter::findInstancesObstructions and findNetsObstructions at pos (default the design's placement):
    ((layer (n,), rect (n, 4), is_macro (n,)) int64 / bool arrays in dbu, {layer: [macro OBS rects]}), rectangles in
    instance order (each instance's shapes in master order), then the special nets. A macro's (CLASS BLOCK) OBS on a
    layer also blocks a layer between two obstructed ones where both overlap, and the routing range's end layer next to
    an obstructed one (extendObstructions); macro OBS grows across the layer's direction by the layer's spacing
    extension. Every other shape (pins, standard-cell OBS, special nets) blocks as it is. Standard cells are placed in
    one batch; macros one by one (few). On dev, a CUDA device, the standard cells' shapes are placed there and the
    arrays returned are tensors on it. std=False: without the standard cells' shapes (on the host), and the rectangles'
    owners too (index into the placed instances; -1: a special net): ((L, R, MAC, OWN), macro_obs)."""
    from ...io.distill import M_BLOCK
    macro_obs = {}
    parts = []                                       # (instance rank, sequence, layer, rect, is_macro)
    keep = (t['rm_layer'] >= lo) & (t['rm_layer'] <= hi)
    rm_m, rm_l, rm_r = t['rm_master'][keep], t['rm_layer'][keep], t['rm_rect'][keep]
    rm_o = t['rm_obs'][keep] if 'rm_obs' in t else np.zeros(len(rm_m), np.uint8)
    ext = t['layer_ext'] if 'layer_ext' in t else np.zeros(len(horiz), np.int64)
    if len(rm_m):
        a = d.raw
        cm = a['c_master'].astype(np.int64)
        has = np.zeros(len(a['m_size']), bool); has[rm_m] = True
        cells = np.nonzero((cm >= 0) & has[np.maximum(cm, 0)])[0]
        if len(cells):
            P = d.pos if pos is None else pos
            pc = P[torch.as_tensor(cells, device=P.device)].detach().double()
            pos = np.rint(_d2h.numpy(pc) * d.dbu).astype(np.int64)
            ori = _d2h.numpy(d.orient)[cells]
            msz = a['m_size'].astype(np.int64); mcls = a['m_class']
            o = np.argsort(rm_m, kind='stable'); rs = np.searchsorted(rm_m[o], np.arange(len(msz) + 1))
            mi_all = cm[cells]
            blk = mcls[mi_all] == M_BLOCK
            # standard cells (every instance not CLASS BLOCK): all shapes at once
            sc = np.nonzero(~blk)[0]
            cnt = (rs[mi_all[sc] + 1] - rs[mi_all[sc]]).astype(np.int64)
            n = int(cnt.sum())
            cuda = dev is not None and dev.type == 'cuda'
            if not std:
                n = 0
            if n and cuda:
                T = lambda x: torch.as_tensor(np.ascontiguousarray(x), device=dev)  # noqa: E731
                ct = T(cnt)
                own = torch.repeat_interleave(T(sc), ct)
                seq = torch.arange(n, device=dev) - torch.repeat_interleave(torch.cumsum(ct, 0) - ct, ct)
                k = T(o)[torch.repeat_interleave(T(rs[mi_all[sc]]), ct) + seq]
                m4 = T(np.asarray(ABCD, np.int64))[T(ori.astype(np.int64))[own]]
                mo = T(mi_all)[own]
                ms = T(msz)
                pt = torch.round(P[torch.as_tensor(cells, device=P.device)].detach().double().to(dev) * d.dbu).long()
                rect = torch.stack(_place_rects_t(m4, ms[mo, 0], ms[mo, 1], pt[own, 0], pt[own, 1],
                                                  T(rm_r)[k].long()), 1)
                parts.append((own, seq, T(rm_l)[k].long(), rect, torch.zeros(n, dtype=torch.bool, device=dev)))
            elif n:
                own = np.repeat(sc, cnt)                                   # index into cells
                seq = np.arange(n) - np.repeat(np.cumsum(cnt) - cnt, cnt)  # shape order within the instance
                k = o[np.repeat(rs[mi_all[sc]], cnt) + seq]
                A, B, C, D = abcd(ori[own])
                rect = np.stack(place_rects(A, B, C, D, msz[mi_all[own], 0], msz[mi_all[own], 1], pos[own, 0],
                                            pos[own, 1], rm_r[k].astype(np.int64)), 1)
                parts.append((own, seq, rm_l[k].astype(np.int64), rect, np.zeros(n, bool)))
            # macros (CLASS BLOCK): one by one (each one's shapes as arrays)
            for ci in np.nonzero(blk)[0].tolist():
                mi = cm[cells[ci]]
                A, B, C, D = ABCD[int(ori[ci])]
                kk = o[rs[mi]:rs[mi + 1]]                           # the master's shapes in order
                sl = rm_l[kk].astype(np.int64); sob = rm_o[kk].astype(bool)
                sr = np.stack(place_rects(A, B, C, D, int(msz[mi][0]), int(msz[mi][1]), int(pos[ci, 0]),
                                          int(pos[ci, 1]), rm_r[kk].astype(np.int64).reshape(-1, 4)), 1)
                blocks = []                                         # (layer, rects, is_macro_obs) in output order
                if sob.any():
                    ol = sl[sob]
                    _, fi = np.unique(ol, return_index=True)
                    per = {int(l): [sr[sob & (sl == l)]] for l in ol[np.sort(fi)]}    # (first-appearance order)
                    bottom, top = min(per), max(per)
                    if bottom - 1 == lo:
                        bottom -= 1
                    if top + 1 == hi:
                        top += 1
                    cat = lambda l: np.concatenate(per[l]) if l in per else np.zeros((0, 4), np.int64)  # noqa: E731
                    for l in range(bottom, top + 1):         # extendObstructions / layerIsBlocked
                        extra = []
                        if l == hi and (l - 1) in per:
                            extra = [cat(l - 1)]
                        if l == lo and (l + 1) in per:
                            extra = [cat(l + 1)]
                        extra.append(_intersect(cat(l + 1), cat(l - 1), dev=dev))
                        extra = [x for x in extra if len(x)]
                        if extra:
                            per.setdefault(l, []).extend(extra)
                    for l in per:
                        e = int(ext[l])
                        r = cat(l).copy()
                        if horiz[l]:
                            r[:, 1] -= e; r[:, 3] += e
                        else:
                            r[:, 0] -= e; r[:, 2] += e
                        macro_obs.setdefault(l, []).append(r)
                        blocks.append((l, r, True))
                    sl, sr = sl[~sob], sr[~sob]
                if len(sl):
                    blocks.append((sl, sr, False))
                for l, r, mac in blocks:
                    n = len(r)
                    parts.append((np.full(n, ci, np.int64), np.zeros(n, np.int64), np.full(n, l, np.int64)
                                  if np.ndim(l) == 0 else l, r, np.full(n, mac)))
    if not std:
        dev = None
    if parts and dev is not None and dev.type == 'cuda':
        T = lambda x: torch.as_tensor(np.ascontiguousarray(x), device=dev)  # noqa: E731
        tp = [p for p in parts if torch.is_tensor(p[0])]; hp = [p for p in parts if not torch.is_tensor(p[0])]

        def cat(i):
            return torch.cat([p[i] for p in tp] + ([T(np.concatenate([p[i] for p in hp]))] if hp else []))
        o = torch.sort(cat(0), stable=True).indices if len(parts) > 1 else None
        L, R, MAC = (cat(i) if o is None else cat(i)[o] for i in (2, 3, 4))
        keep = (t['sn_layer'] >= lo) & (t['sn_layer'] <= hi)
        L = torch.cat([L, T(t['sn_layer'][keep].astype(np.int64))])
        R = torch.cat([R, T(t['sn_rect'][keep].astype(np.int64).reshape(-1, 4))])
        MAC = torch.cat([MAC, torch.zeros(int(keep.sum()), dtype=torch.bool, device=dev)])
        return (L, R, MAC), {l: np.concatenate(v) for l, v in macro_obs.items()}
    if parts:
        # instance order, each instance's shapes in sequence: every part lists its instances ascending, each one's
        # shapes in sequence (one part has an instance's every shape), so a stable sort on the instance alone does
        if len(parts) == 1:
            L, R, MAC = parts[0][2], parts[0][3], parts[0][4]
        else:
            o = np.argsort(np.concatenate([p[0] for p in parts]), kind='stable')
            L = np.concatenate([p[2] for p in parts])[o]
            R = np.concatenate([p[3] for p in parts])[o]
            MAC = np.concatenate([p[4] for p in parts])[o]
        OWN = np.concatenate([p[0] for p in parts])[o] if len(parts) > 1 else parts[0][0]
    else:
        L, R, MAC = np.zeros(0, np.int64), np.zeros((0, 4), np.int64), np.zeros(0, bool)
        OWN = np.zeros(0, np.int64)
    keep = (t['sn_layer'] >= lo) & (t['sn_layer'] <= hi)
    L = np.concatenate([L, t['sn_layer'][keep].astype(np.int64)])
    R = np.concatenate([R, t['sn_rect'][keep].astype(np.int64).reshape(-1, 4)])
    MAC = np.concatenate([MAC, np.zeros(int(keep.sum()), bool)])
    if not std:
        OWN = np.concatenate([np.asarray(OWN, np.int64), np.full(int(keep.sum()), -1, np.int64)])
        return (L, R, MAC, OWN), {l: np.concatenate(v) for l, v in macro_obs.items()}
    return (L, R, MAC), {l: np.concatenate(v) for l, v in macro_obs.items()}


def _apply_obstructions(rects, h3, v3, g, horiz, pitch):
    """GlobalRouter::applyObstructionAdjustment for every rectangle: edges it covers on its inner gcell rows (columns)
    go to 0; on its first and last row (column) the blocked interval is kept per edge (for initBlockedIntervals). For a
    macro's obstruction an interval that would leave one track grows by a track (Grid::computeTileReduceInterval).
    Rectangles in order: a macro's interval sees the edges the rectangles before it zeroed (each zeroed edge keeps the
    first rectangle that zeroes it). Vectorized over the rectangles (_apply_sequential is the one-at-a-time reference,
    used when the zeroed edges are too many to list). Returns the intervals per direction as (flat edge index into
    h3 / v3, start, end) arrays."""
    L, R, MAC = rects
    nx, ny, tile = g['nx'], g['ny'], g['tile']
    X0, Y0, X1, Y1 = g['die']
    x0, y0 = np.maximum(R[:, 0], X0), np.maximum(R[:, 1], Y0)
    x1, y1 = np.minimum(R[:, 2], X1), np.minimum(R[:, 3], Y1)
    ok = ~((x0 > x1) | (y0 > y1))
    L, MAC, x0, y0, x1, y1 = L[ok], MAC[ok], x0[ok], y0[ok], x1[ok], y1[ok]

    def on_grid(x, y):                                          # Grid::getBlockedTiles: gcell centers
        gx, gy = (x - X0) // tile, (y - Y0) // tile
        gx = gx - (gx >= nx); gy = gy - (gy >= ny)
        return gx * tile + tile // 2 + X0, gy * tile + tile // 2 + Y0
    lx, ly = on_grid(x0, y0); ux, uy = on_grid(x1, y1)
    t2 = tile // 2
    ft = (lx - t2, ly - t2, lx + t2, ly + t2)
    lt = (ux - t2, uy - t2, ux + t2, uy + t2)
    lt = (lt[0], lt[1], np.where((X1 - lt[2]) // tile < 1, X1, lt[2]), np.where((Y1 - lt[3]) // tile < 1, Y1, lt[3]))
    fx, fy, lastx, lasty = (lx - X0) // tile, (ly - Y0) // tile, (ux - X0) // tile, (uy - Y0) // tile
    vert = ~np.asarray(horiz, bool)[L]

    def interval(tl, first):
        in_v = (x0 >= tl[0]) & (x1 <= tl[2]); in_h = (y0 >= tl[1]) & (y1 <= tl[3])
        s = np.where(vert, np.where(in_v, x0, x0 if first else tl[0]), np.where(in_h, y0, y0 if first else tl[1]))
        e = np.where(vert, np.where(in_v, x1, tl[2] if first else x1), np.where(in_h, y1, tl[3] if first else y1))
        return s, e
    fs, fe = interval(ft, True)
    ls, le = interval(lt, False)
    hx_end = np.where(~vert & (fx == lastx) & (lastx + 1 < nx), lastx + 1, lastx)   # x range [fx, hx_end)
    vy_end = np.where(vert & (fy == lasty) & (lasty + 1 < ny), lasty + 1, lasty)    # y range [fy, vy_end)
    zeroing = np.where(vert, (vy_end > fy) & (lastx - fx >= 2), (hx_end > fx) & (lasty - fy >= 2))
    # zeroed edges: each with the first (lowest-ranked) rectangle that zeroes it; a macro rectangle reads its first and
    # last edge's capacity as the rectangles before it left it (0 once zeroed)
    W, Wv = max(nx - 1, 0), max(ny - 1, 0)
    zi = np.nonzero(zeroing)[0]
    zr0 = np.where(vert[zi], fy[zi], fy[zi] + 1); zr1 = np.where(vert[zi], vy_end[zi], lasty[zi])        # rows [zr0, zr1)
    zc0 = np.where(vert[zi], fx[zi] + 1, fx[zi]); zc1 = np.where(vert[zi], lastx[zi], hx_end[zi])        # columns
    ncol = np.maximum(zc1 - zc0, 0); cnt = np.maximum(zr1 - zr0, 0) * ncol
    if int(cnt.sum()) > 50_000_000:                         # too many edges to list: one rectangle at a time
        _apply_sequential(L, MAC, vert, zeroing, fx, fy, lastx, lasty, hx_end, vy_end, fs, fe, ls, le, h3, v3, nx, ny,
                          pitch)
        return _expand_all(L, vert, fx, fy, lastx, lasty, hx_end, vy_end, fs, fe, ls, le, nx, ny)
    rep = np.repeat(np.arange(len(zi)), cnt)
    j = np.arange(len(rep)) - np.repeat(np.cumsum(cnt) - cnt, cnt)
    zy = zr0[rep] + j // np.maximum(ncol[rep], 1); zx = zc0[rep] + j % np.maximum(ncol[rep], 1)
    zl, zv = L[zi][rep], vert[zi][rep]
    zkey = np.where(zv, ((zl * Wv + zy) * nx + zx) * 2 + 1, ((zl * ny + zy) * W + zx) * 2)   # direction in the low bit
    ukey, first = np.unique(zkey, return_index=True)        # stable: the first listed is the lowest rank
    urank = zi[rep[first]]
    mi = np.nonzero(MAC)[0]
    if len(mi):
        mv, ml = vert[mi], L[mi]
        p = pitch[ml]

        def cap_at(y, x, ok):
            """Capacity of edge (y, x) on the macro rectangles' layers as the rectangles before each one left it."""
            yc, xc = np.where(ok, y, 0), np.where(ok, x, 0)
            key = np.where(mv, ((ml * Wv + yc) * nx + xc) * 2 + 1, ((ml * ny + yc) * W + xc) * 2)
            k = np.minimum(np.searchsorted(ukey, key), max(len(ukey) - 1, 0))
            zeroed = (ukey[k] == key) & (urank[k] < mi) if len(ukey) else np.zeros(len(mi), bool)
            hv = h3[ml, yc, np.minimum(xc, max(W - 1, 0))] if h3.size else np.zeros(len(mi), np.int64)
            vv = v3[ml, np.minimum(yc, max(Wv - 1, 0)), xc] if v3.size else np.zeros(len(mi), np.int64)
            return np.where(ok & ~zeroed, np.where(mv, vv, hv), 0)
        okh, okv = nx > 1, ny > 1
        ok = np.where(mv, okv, okh)
        cap_f = cap_at(np.where(mv, np.minimum(fy[mi], ny - 2), fy[mi]), np.where(mv, fx[mi], np.minimum(fx[mi], nx - 2)), ok)
        cap_l = cap_at(np.where(mv, np.minimum(lasty[mi], ny - 2), lasty[mi]),
                       np.where(mv, lastx[mi], np.minimum(lastx[mi], nx - 2)), ok)
        fe[mi] = np.where(cap_f - np.ceil(np.abs(fe[mi] - fs[mi]) / p) == 1, fe[mi] + p, fe[mi])
        le[mi] = np.where(cap_l - np.ceil(np.abs(le[mi] - ls[mi]) / p) == 1, le[mi] + p, le[mi])
    hk, vk = ukey[ukey % 2 == 0] // 2, ukey[ukey % 2 == 1] // 2
    if len(hk):
        h3[np.unravel_index(hk, h3.shape)] = 0
    if len(vk):
        v3[np.unravel_index(vk, v3.shape)] = 0
    return _expand_all(L, vert, fx, fy, lastx, lasty, hx_end, vy_end, fs, fe, ls, le, nx, ny)


def _place_rects_t(m4, w, h, x, y, r):
    """orient.place_rects in torch: m4 (n, 4) the (A, B, C, D) per rectangle."""
    A, B, C, D = m4[:, 0], m4[:, 1], m4[:, 2], m4[:, 3]
    ox = x - torch.clamp(A * w + B * h, max=0); oy = y - torch.clamp(C * w + D * h, max=0)
    xa, xb = A * r[:, 0] + B * r[:, 1], A * r[:, 2] + B * r[:, 3]
    ya, yb = C * r[:, 0] + D * r[:, 1], C * r[:, 2] + D * r[:, 3]
    return (torch.minimum(xa, xb) + ox, torch.minimum(ya, yb) + oy, torch.maximum(xa, xb) + ox,
            torch.maximum(ya, yb) + oy)


def _apply_obstructions_cuda(rects, h3, v3, g, horiz, pitch, dev):
    """_apply_obstructions on a CUDA device (torch; the same integers): each edge's first zeroing rectangle from a
    scatter-min of the rectangles' ranks over the edges they zero (listed in chunks), so no one-at-a-time fallback.
    Returns the intervals as (flat edge index, start, end) tensors on dev."""

    def T(a):
        return a.to(dev) if torch.is_tensor(a) else torch.as_tensor(np.ascontiguousarray(a), device=dev)
    L, R, MAC = (T(a) for a in rects)
    G = _obs_geo(L, R, MAC, torch.arange(len(L), device=dev), g, horiz, dev)
    del L, R, MAC
    mh, mv_ = _obs_ranks(h3, v3, dev)
    _obs_zero(G, mh, mv_, g)
    _obs_macros(G, mh, mv_, h3, v3, pitch, g, dev)
    _obs_zero_caps(mh, mv_, h3, v3)
    return _obs_expand(G, g)


def _obs_geo(L, R, MAC, rank, g, horiz, dev):
    """_apply_obstructions_cuda's per-rectangle steps on rectangles (L, R, MAC) of the given ranks (their places in
    the full order): those inside the die, with their gcell spans, first / last intervals and zeroing flags."""
    nx, ny, tile = g['nx'], g['ny'], g['tile']
    X0, Y0, X1, Y1 = (int(v) for v in g['die'])
    x0, y0 = R[:, 0].clamp(min=X0), R[:, 1].clamp(min=Y0)
    x1, y1 = R[:, 2].clamp(max=X1), R[:, 3].clamp(max=Y1)
    ok = ~((x0 > x1) | (y0 > y1))
    rank = rank[ok]                                         # (only order matters)
    L, MAC, x0, y0, x1, y1 = L[ok], MAC[ok], x0[ok], y0[ok], x1[ok], y1[ok]
    del R, ok

    def on_grid(x, y):
        gx, gy = torch.div(x - X0, tile, rounding_mode='floor'), torch.div(y - Y0, tile, rounding_mode='floor')
        gx = gx - (gx >= nx).long(); gy = gy - (gy >= ny).long()
        return gx * tile + tile // 2 + X0, gy * tile + tile // 2 + Y0
    lx, ly = on_grid(x0, y0); ux, uy = on_grid(x1, y1)
    t2 = tile // 2
    fl = lambda a: torch.div(a, tile, rounding_mode='floor')  # noqa: E731
    ft = (lx - t2, ly - t2, lx + t2, ly + t2)
    lt2, lt3 = ux + t2, uy + t2
    lt = (ux - t2, uy - t2, torch.where(fl(X1 - lt2) < 1, X1, lt2), torch.where(fl(Y1 - lt3) < 1, Y1, lt3))
    fx, fy, lastx, lasty = fl(lx - X0), fl(ly - Y0), fl(ux - X0), fl(uy - Y0)
    del lx, ly, ux, uy
    vert = ~torch.as_tensor(np.asarray(horiz, bool), device=dev)[L]

    def interval(tl_, first):
        in_v = (x0 >= tl_[0]) & (x1 <= tl_[2]); in_h = (y0 >= tl_[1]) & (y1 <= tl_[3])
        s_ = torch.where(vert, torch.where(in_v, x0, x0 if first else tl_[0]),
                         torch.where(in_h, y0, y0 if first else tl_[1]))
        e_ = torch.where(vert, torch.where(in_v, x1, tl_[2] if first else x1),
                         torch.where(in_h, y1, tl_[3] if first else y1))
        return s_, e_
    fs, fe = interval(ft, True)
    ls, le = interval(lt, False)
    del ft, lt
    hx_end = torch.where(~vert & (fx == lastx) & (lastx + 1 < nx), lastx + 1, lastx)
    vy_end = torch.where(vert & (fy == lasty) & (lasty + 1 < ny), lasty + 1, lasty)
    zeroing = torch.where(vert, (vy_end > fy) & (lastx - fx >= 2), (hx_end > fx) & (lasty - fy >= 2))
    return dict(L=L, MAC=MAC, rank=rank, vert=vert, fx=fx, fy=fy, lastx=lastx, lasty=lasty, hx_end=hx_end,
                vy_end=vy_end, fs=fs, fe=fe, ls=ls, le=le, zeroing=zeroing)


_BIG = torch.iinfo(torch.int64).max


def _obs_ranks(h3, v3, dev):
    """Per edge its first zeroing rank (none yet: _BIG), horizontal and vertical."""
    return (torch.full((max(h3.size, 1),), _BIG, dtype=torch.int64, device=dev),
            torch.full((max(v3.size, 1),), _BIG, dtype=torch.int64, device=dev))


def _obs_zero(G, mh, mv_, g, lim=1 << 25):
    """The zeroing rectangles of G: scatter-min of their ranks over the edges they zero (listed lim at a time)."""
    nx, ny = g['nx'], g['ny']
    dev = G['L'].device
    vert, fx, fy, lastx, lasty = G['vert'], G['fx'], G['fy'], G['lastx'], G['lasty']
    hx_end, vy_end, L, rank = G['hx_end'], G['vy_end'], G['L'], G['rank']
    W, Wv = max(nx - 1, 0), max(ny - 1, 0)
    zi = torch.nonzero(G['zeroing']).flatten()
    zv = vert[zi]
    zr0 = torch.where(zv, fy[zi], fy[zi] + 1); zr1 = torch.where(zv, vy_end[zi], lasty[zi])
    zc0 = torch.where(zv, fx[zi] + 1, fx[zi]); zc1 = torch.where(zv, lastx[zi], hx_end[zi])
    ncol = (zc1 - zc0).clamp(min=0); cnt = (zr1 - zr0).clamp(min=0) * ncol
    cum = torch.cumsum(cnt, 0)
    a = 0
    tot = int(cum[-1]) if len(cum) else 0
    done = 0
    while done < tot:                                       # chunks of rectangles listing at most ~lim edges
        b = int(torch.searchsorted(cum, done + lim, right=True))
        b = max(b, a + 1)
        c = cnt[a:b]
        rep = torch.repeat_interleave(torch.arange(a, b, device=dev), c)
        j = torch.arange(len(rep), device=dev) - torch.repeat_interleave(torch.cumsum(c, 0) - c, c)
        nc = ncol[rep].clamp(min=1)
        zy = zr0[rep] + torch.div(j, nc, rounding_mode='floor'); zx = zc0[rep] + j % nc
        zl, zvv, zr = L[zi[rep]], zv[rep], rank[zi[rep]]
        hsel = ~zvv
        if bool(hsel.any()):
            mh.scatter_reduce_(0, ((zl * ny + zy) * W + zx)[hsel], zr[hsel], 'amin')
        if bool(zvv.any()):
            mv_.scatter_reduce_(0, ((zl * Wv + zy) * nx + zx)[zvv], zr[zvv], 'amin')
        done = int(cum[b - 1]); a = b


def _obs_macros(G, mh, mv_, h3, v3, pitch, g, dev):
    """The macro rectangles' first / last intervals one pitch longer where their edge has one track left after them
    (not zeroed by a rectangle before them): in place on G, after every rectangle's _obs_zero."""
    nx, ny = g['nx'], g['ny']
    W, Wv = max(nx - 1, 0), max(ny - 1, 0)
    mi = torch.nonzero(G['MAC']).flatten()
    if not len(mi):
        return
    vert, fx, fy, lastx, lasty, rank = G['vert'], G['fx'], G['fy'], G['lastx'], G['lasty'], G['rank']
    fs, fe, ls, le = G['fs'], G['fe'], G['ls'], G['le']
    mvv, ml = vert[mi], G['L'][mi]
    p = torch.as_tensor(np.ascontiguousarray(pitch), device=dev)[ml]
    h3t = torch.as_tensor(np.ascontiguousarray(h3), device=dev).reshape(-1)
    v3t = torch.as_tensor(np.ascontiguousarray(v3), device=dev).reshape(-1)
    okh, okv = nx > 1, ny > 1
    okm = torch.where(mvv, okv, okh)

    def cap_at(y, x):
        yc, xc = torch.where(okm, y, 0), torch.where(okm, x, 0)
        kh = (ml * ny + yc) * W + xc.clamp(max=max(W - 1, 0))
        kv = (ml * Wv + yc.clamp(max=max(Wv - 1, 0))) * nx + xc
        zh = mh[kh.clamp(max=len(mh) - 1)] < rank[mi]
        zv2 = mv_[kv.clamp(max=len(mv_) - 1)] < rank[mi]
        hv = h3t[kh.clamp(max=max(h3.size - 1, 0))] if h3.size else torch.zeros_like(kh)
        vv = v3t[kv.clamp(max=max(v3.size - 1, 0))] if v3.size else torch.zeros_like(kv)
        return torch.where(okm & ~torch.where(mvv, zv2, zh), torch.where(mvv, vv, hv), 0)
    cap_f = cap_at(torch.where(mvv, fy[mi].clamp(max=ny - 2), fy[mi]),
                   torch.where(mvv, fx[mi], fx[mi].clamp(max=nx - 2)))
    cap_l = cap_at(torch.where(mvv, lasty[mi].clamp(max=ny - 2), lasty[mi]),
                   torch.where(mvv, lastx[mi], lastx[mi].clamp(max=nx - 2)))
    pd = p.double()
    fe[mi] = torch.where(cap_f - torch.ceil((fe[mi] - fs[mi]).abs().double() / pd) == 1, fe[mi] + p, fe[mi])
    le[mi] = torch.where(cap_l - torch.ceil((le[mi] - ls[mi]).abs().double() / pd) == 1, le[mi] + p, le[mi])


def _obs_zero_caps(mh, mv_, h3, v3):
    """The edges a rectangle zeroed: capacity 0 (h3, v3 in place)."""
    if h3.size:
        h3.reshape(-1)[(mh < _BIG).cpu().numpy()] = 0
    if v3.size:
        v3.reshape(-1)[(mv_ < _BIG).cpu().numpy()] = 0


def _obs_expand(G, g, sel=None):
    """The blocked intervals of G's rectangles (sel: a mask of them): (flat edge index, start, end) per direction."""
    keys = ('L', 'vert', 'fx', 'fy', 'lastx', 'lasty', 'hx_end', 'vy_end', 'fs', 'fe', 'ls', 'le')
    a = [G[k] if sel is None else G[k][sel] for k in keys]
    return _expand_all_t(*a, g['nx'], g['ny'])


def _expand_all_t(L, vert, fx, fy, lastx, lasty, hx_end, vy_end, fs, fe, ls, le, nx, ny):
    """_expand_all in torch."""
    def expand(sel, a0, a1, fixed, other, s, e, s2, e2, two, flat):
        idx = torch.nonzero(sel).flatten()
        cnt = (a1[idx] - a0[idx]).clamp(min=0)
        rep = torch.repeat_interleave(idx, cnt)
        run = a0[rep] + torch.arange(len(rep), device=rep.device) - torch.repeat_interleave(torch.cumsum(cnt, 0) - cnt,
                                                                                            cnt)
        sec = two[rep]
        return (torch.cat([flat(L[rep], fixed[rep], run), flat(L[rep[sec]], other[rep[sec]], run[sec])]),
                torch.cat([s[rep], s2[rep[sec]]]), torch.cat([e[rep], e2[rep[sec]]]))
    W = max(nx - 1, 0)
    hint = expand(~vert, fx, hx_end, fy, lasty, fs, fe, ls, le, lasty != fy, lambda l, y, x: (l * ny + y) * W + x)
    vint = expand(vert, fy, vy_end, fx, lastx, fs, fe, ls, le, lastx != fx,
                  lambda l, x, y: (l * max(ny - 1, 0) + y) * nx + x)
    return hint, vint


def _apply_sequential(L, MAC, vert, zeroing, fx, fy, lastx, lasty, hx_end, vy_end, fs, fe, ls, le, h3, v3, nx, ny,
                      pitch):
    """_apply_obstructions' macro intervals and zeroing one rectangle at a time, in order (the reference)."""
    for i in np.nonzero(MAC | zeroing)[0].tolist():
        l = int(L[i])
        if MAC[i]:
            p = pitch[l]
            if not vert[i]:
                cap_f = h3[l, fy[i], min(fx[i], nx - 2)] if nx > 1 else 0
                cap_l = h3[l, lasty[i], min(lastx[i], nx - 2)] if nx > 1 else 0
            else:
                cap_f = v3[l, min(fy[i], ny - 2), fx[i]] if ny > 1 else 0
                cap_l = v3[l, min(lasty[i], ny - 2), lastx[i]] if ny > 1 else 0
            if cap_f - math.ceil(abs(fe[i] - fs[i]) / p) == 1:
                fe[i] += p
            if cap_l - math.ceil(abs(le[i] - ls[i]) / p) == 1:
                le[i] += p
        if zeroing[i]:
            if not vert[i]:
                h3[l, fy[i] + 1:lasty[i], fx[i]:hx_end[i]] = 0
            else:
                v3[l, fy[i]:vy_end[i], fx[i] + 1:lastx[i]] = 0


def _expand_all(L, vert, fx, fy, lastx, lasty, hx_end, vy_end, fs, fe, ls, le, nx, ny):
    """The blocked intervals of every rectangle on its first and last gcell row (column), per edge."""
    def expand(sel, a0, a1, fixed, other, s, e, s2, e2, two, flat):
        """Intervals of the rectangles sel along [a0, a1): at `fixed` (first) and, where two, at `other` (last)."""
        cnt = np.maximum(a1[sel] - a0[sel], 0)
        rep = np.repeat(np.nonzero(sel)[0], cnt)
        run = a0[rep] + np.arange(len(rep)) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        sec = two[rep]
        return (np.concatenate([flat(L[rep], fixed[rep], run), flat(L[rep[sec]], other[rep[sec]], run[sec])]),
                np.concatenate([s[rep], s2[rep[sec]]]), np.concatenate([e[rep], e2[rep[sec]]]))
    W = max(nx - 1, 0)
    hint = expand(~vert, fx, hx_end, fy, lasty, fs, fe, ls, le, lasty != fy,
                  lambda l, y, x: (l * ny + y) * W + x)
    vint = expand(vert, fy, vy_end, fx, lastx, fs, fe, ls, le, lastx != fx,
                  lambda l, x, y: (l * max(ny - 1, 0) + y) * nx + x)
    return hint, vint


def _transition_layers(t, macro_obs, h3, v3, g, horiz, pitch, hi):
    """GlobalRouter::findTransitionLayers + adjustTransitionLayers: a layer whose default via is wider than 0.8 of its
    track pitch has its edges halved (floor, at least 1) over the gcells a macro obstructs on the layer below.
    The gcells (x, y) are a set; an index below 0 counts from the end (numpy), so a gcell reached twice that way is
    halved twice."""
    via_w = t['layer_via_w'] if 'layer_via_w' in t else None
    if via_w is None:
        return
    tile, nx, ny = g['tile'], g['nx'], g['ny']
    X0, Y0 = g['die'][0], g['die'][1]
    for l in range(1, hi + 1):
        if not via_w[l] or via_w[l] / float(pitch[l]) <= 0.8 or not len(macro_obs.get(l - 1, ())):
            continue
        r = np.asarray(macro_obs[l - 1], np.int64).reshape(-1, 4)
        gx0, gy0 = (r[:, 0] - X0) // tile, (r[:, 1] - Y0) // tile          # Grid::getBlockedTiles: corner gcells
        gx1, gy1 = (r[:, 2] - X0) // tile, (r[:, 3] - Y0) // tile
        fx, fy = gx0 - (gx0 >= nx), gy0 - (gy0 >= ny)
        lastx, lasty = gx1 - (gx1 >= nx), gy1 - (gy1 >= ny)
        keep = ~((fx == lastx) & (fy == lasty)) & (lastx > fx) & (lasty > fy)   # tiles x in [fx, lastx), y in [fy, lasty)
        fx, fy, lastx, lasty = fx[keep], fy[keep], lastx[keep], lasty[keep]
        if not len(fx):
            continue
        # the set of tiles: coverage counts on the box around them (corner differences, 2D prefix sums)
        xm, ym = int(fx.min()), int(fy.min())
        XW, YH = int(lastx.max()) - xm + 1, int(lasty.max()) - ym + 1
        corner = lambda y, x: (y - ym) * XW + (x - xm)              # noqa: E731
        D = np.bincount(np.concatenate([corner(fy, fx), corner(fy, lastx), corner(lasty, fx), corner(lasty, lastx)]),
                        np.concatenate([np.ones(len(fx)), -np.ones(len(fx)), -np.ones(len(fx)), np.ones(len(fx))]),
                        minlength=YH * XW)
        cov = np.rint(D).astype(np.int64).reshape(YH, XW).cumsum(0).cumsum(1)
        yy, xx = np.nonzero(cov > 0)
        xy = np.stack([xx + xm, yy + ym], 1)
        arr = h3[l] if horiz[l] else v3[l]
        xy = xy[xy[:, 0] < h3.shape[2]] if horiz[l] else xy[xy[:, 1] < v3.shape[1]]
        if not len(xy):
            continue
        H, Wd = arr.shape
        if (xy[:, 1] >= H).any() or (xy[:, 1] < -H).any() or (xy[:, 0] >= Wd).any() or (xy[:, 0] < -Wd).any():
            raise IndexError('transition-layer gcell outside the grid')
        flat = np.where(xy[:, 1] < 0, xy[:, 1] + H, xy[:, 1]) * Wd + np.where(xy[:, 0] < 0, xy[:, 0] + Wd, xy[:, 0])
        u, times = np.unique(flat, return_counts=True)
        for k in range(int(times.max())):
            sel = u[times > k]
            yy, xx = sel // Wd, sel % Wd
            c = arr[yy, xx]
            arr[yy, xx] = np.where(c > 0, np.maximum(c // 2, 1), c)


def _blocked_intervals(hint, vint, h3, v3, pitch, dev=None):
    """FastRouteCore::initBlockedIntervals: an edge's blocked intervals, merged, cost ceil(length / pitch) tracks.
    hint / vint: (flat edge index, start, end) arrays (see _apply_obstructions). The merged length of an edge's
    intervals, sorted by start, is the sum of what each one adds beyond the furthest end before it (on dev, a CUDA
    device, the sort and the sums run there: the same totals)."""
    for (key, s, e), cap in ((hint, h3), (vint, v3)):
        m = e > s
        key, s, e = key[m], s[m], e[m]
        if not len(key) or not cap.size:
            continue
        if torch.is_tensor(key) or (dev is not None and dev.type == 'cuda'):
            ukey, total = _merged_lengths_torch(key, s, e, dev)
        else:
            o = np.lexsort((s, key))
            key, s, e = key[o], s[o], e[o]
            first = np.ones(len(key), bool); first[1:] = key[1:] != key[:-1]
            gid = np.cumsum(first) - 1
            base = int(e.min()); span = int(e.max()) - base + 1
            run = np.maximum.accumulate(gid * span + (e - base)) - gid * span + base   # furthest end so far, per edge
            prev = np.empty_like(run); prev[1:] = run[:-1]
            add = np.where(first, e - s, np.maximum(e - np.maximum(s, prev), 0))
            starts = np.nonzero(first)[0]
            total = np.add.reduceat(add, starts)
            ukey = key[starts]
        _apply_totals(ukey, total, cap, pitch)


def _apply_totals(ukey, total, cap, pitch):
    """An edge's capacity less ceil(its merged blocked length / pitch) tracks (at least 0; edges at 0 stay)."""
    if not len(ukey) or not cap.size:
        return
    idx = np.unravel_index(ukey, cap.shape)
    c = cap[idx]
    pos = c > 0
    idx, c, total = tuple(i[pos] for i in idx), c[pos], total[pos]
    cap[idx] = np.maximum(c - np.ceil(total / pitch[idx[0]]).astype(np.int64), 0)


def _merged_lengths_torch(key, s, e, dev):
    """_blocked_intervals' merged length per edge on a CUDA device: (edge keys ascending, totals) as numpy."""
    k = torch.as_tensor(key, device=dev); s = torch.as_tensor(s, device=dev); e = torch.as_tensor(e, device=dev)
    smin = int(s.min()); sspan = int(s.max()) - smin + 1
    if int(k.max()) < (1 << 62) // sspan:                       # one sort on (edge, start)
        o = torch.sort(k * sspan + (s - smin)).indices
    else:
        o = torch.sort(s, stable=True).indices
        o = o[torch.sort(k[o], stable=True).indices]
    k, s, e = k[o], s[o], e[o]
    first = torch.ones(len(k), dtype=torch.bool, device=dev); first[1:] = k[1:] != k[:-1]
    gid = torch.cumsum(first, 0) - 1
    base = int(e.min()); span = int(e.max()) - base + 1
    run = torch.cummax(gid * span + (e - base), 0).values - gid * span + base
    prev = torch.empty_like(run); prev[1:] = run[:-1]
    add = torch.where(first, e - s, torch.clamp(e - torch.maximum(s, prev), min=0))
    starts = torch.nonzero(first).flatten()
    total = torch.zeros(len(starts), dtype=add.dtype, device=dev).index_add_(0, gid, add)
    return k[starts].cpu().numpy(), total.cpu().numpy()


# -- RUDY demand and overflow ------------------------------------------------------------------------------------------
def rudy(d, g, pos=None):
    """RUDY per gcell and direction on grid g, in tracks: (H [ny][nx], V [ny][nx]). A net spreads its horizontal wire
    (bbox width) evenly over its bbox: horizontal demand density 1 / bbox height, vertical 1 / bbox width (bbox at
    least one gcell each way); times the gcell area over the gcell length = wires crossing the gcell."""
    from .. import metrics as M
    from ...kernels import Grid
    from ..evaluator import Evaluator
    ev = Evaluator(d)
    ev._prepare()
    s = 1.0 / d.dbu
    t = g['tile'] * s
    x0, y0 = g['die'][0] * s, g['die'][1] * s
    grid_ = Grid.over_box([x0, y0, x0 + g['nx'] * t, y0 + g['ny'] * t], g['nx'], g['ny'], d.pos.device)
    p = ev._pins(pos)
    lo, hi = M.net_bbox(p, ev.net, ev.E)
    ok = ev.deg >= 2
    lo, hi, w = lo[ok], hi[ok], ev.wmask[ok]
    c = (lo + hi) / 2
    sz = torch.maximum(hi - lo, torch.tensor([t, t], device=p.device))
    lo, hi = c - sz / 2, c + sz / 2
    # summed in a fixed order: the same map, hence the same GROV, every call on the same placement
    mh = grid_.accumulate(lo[:, 0], lo[:, 1], hi[:, 0], hi[:, 1], w / sz[:, 1], deterministic=True) / grid_.bin_area * t
    mv = grid_.accumulate(lo[:, 0], lo[:, 1], hi[:, 0], hi[:, 1], w / sz[:, 0], deterministic=True) / grid_.bin_area * t
    return mh.double().cpu().numpy().T, mv.double().cpu().numpy().T


def edge_overflow(dem_h, dem_v, cap_h, cap_v):
    """GROV from 2D maps: gcell-edge demand (H edges: the mean of the two gcells' H demand; V likewise) against the
    edge capacity summed over the layers of that direction. Shares of edges whose demand exceeds capacity, in %."""
    eh = (dem_h[:, :-1] + dem_h[:, 1:]) / 2 if dem_h.shape == (cap_h.shape[0], cap_h.shape[1] + 1) else dem_h
    ev = (dem_v[:-1, :] + dem_v[1:, :]) / 2 if dem_v.shape == (cap_v.shape[0] + 1, cap_v.shape[1]) else dem_v
    oh, ov = eh > cap_h, ev > cap_v
    n_h, n_v = oh.size, ov.size
    uh = eh / np.maximum(cap_h, 1e-9); uv = ev / np.maximum(cap_v, 1e-9)
    return {'grov_%': 100.0 * (oh.sum() + ov.sum()) / max(n_h + n_v, 1),
            'grov_h_%': 100.0 * oh.sum() / max(n_h, 1), 'grov_v_%': 100.0 * ov.sum() / max(n_v, 1),
            'overflow_edges': int(oh.sum() + ov.sum()), 'edges': int(n_h + n_v),
            'total_overflow': float(np.maximum(eh - cap_h, 0).sum() + np.maximum(ev - cap_v, 0).sum()),
            'max_util': float(max(uh.max(initial=0), uv.max(initial=0)))}


def overflow(d, pos=None, adjustment=None, layers=None, maps=False):
    """Global-routing overflow (GROV) estimated with RUDY on OpenROAD's grid and capacities: the share of gcell edges
    (horizontal and vertical) whose RUDY demand exceeds their capacity, in %, with per-direction values, the total
    overflow (tracks) and the worst edge utilization. maps=True adds the demand and capacity maps."""
    g, h3, v3 = capacity(d, adjustment, layers, pos)       # pins and OBS where pos puts the instances
    dh, dv = rudy(d, g, pos)
    cap_h, cap_v = h3.sum(0).astype(np.float64), v3.sum(0).astype(np.float64)
    r = edge_overflow(dh, dv, cap_h, cap_v)
    r.update({'gcells': (g['nx'], g['ny']), 'tile_um': g['tile'] / d.dbu, 'adjustment': g['adjustment'],
              'layers': [d.names['layers'][g['layers'][0]], d.names['layers'][g['layers'][1]]]})
    if maps:
        r.update({'demand_h': dh, 'demand_v': dv, 'cap_h': cap_h, 'cap_v': cap_v, 'cap3_h': h3, 'cap3_v': v3})
    return r
