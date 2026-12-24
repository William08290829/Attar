"""What Attar's legality check covers, and the placement rules a design states that it does not check.

Evaluator.legality() checks rows, sites, the row area, overlaps (each cell as its SIZE box, k = height / row height
rows tall), rail parity and PDN pin blockages. A design can state more: cell edge spacing, cells taller than their
SIZE box, cells bound to one type of row, hard placement blockages, fence regions, cell heights that are not a
whole number of rows. A placement can then pass every rule Attar checks and still be illegal, so legality() reports
'legal': None (unknown) instead of True, with the rules it did not check.

At distillation (from_sources) the LEF / DEF rules go into the manifest as 'rules_not_checked'; an IR distilled
before that has no such entry, and unchecked(d) recovers what it can: fence regions from 'not_stored', hard
placement blockages from the frame DEF. Cell heights are checked on the IR itself."""
import gzip
import os

EPS = 1e-6


def _rule(rule, detail, count):
    return {'rule': rule, 'detail': detail, 'count': int(count)}


def from_sources(macros, tech, used, def_data):
    """The placement rules of the LEF / DEF that Attar does not check, as [{'rule', 'detail', 'count'}] (empty: it
    checks every rule they state). macros, tech: read_lef's; used: the masters the design instantiates; def_data:
    read_def's."""
    out = []
    std = [m for m in used if macros[m].cls == 'CORE']
    typed = [m for m in std if macros[m].edge_type]
    if tech.get('cell_edge_spacing') and typed:
        out.append(_rule('cell_edge_spacing', 'cell edge spacing (LEF58_CELLEDGESPACINGTABLE) between %d masters '
                         'with edge types' % len(typed), len(typed)))
    ov = tech.get('overlap_layers') or set()
    beyond = [m for m in used if any(kind == 'OBS' and layer in ov and (b[0] < -EPS or b[1] < -EPS or
                                                                         b[2] > macros[m].w + EPS or b[3] > macros[m].h + EPS)
                                     for layer, b, kind, _ in macros[m].shapes)]
    if beyond:
        out.append(_rule('footprint', 'cells larger than their SIZE box (OBS on an OVERLAP layer reaching past it): '
                         '%d masters' % len(beyond), len(beyond)))
    # row types: rows of two or more sites of the same size, and cells bound to one of them by their SITE
    # (a site whose rows cover every row position of its size binds nothing: only the others restrict a cell)
    sites = tech.get('sites') or {}
    ys = {}
    for r in def_data['rows']:                       # (site, x, y, orient, nx, ny, step)
        ys.setdefault(r[0], set()).add(r[2])
    by_size = {}
    for s in ys:
        if s in sites:
            by_size.setdefault((round(sites[s][0], 6), round(sites[s][1], 6)), []).append(s)
    restricting = set()
    for group in by_size.values():
        if len(group) > 1:
            every = set().union(*(ys[s] for s in group))
            restricting |= {s for s in group if ys[s] != every}
    bound = [m for m in std if macros[m].site in restricting]
    if bound:
        out.append(_rule('row_types', 'row types: %d masters may only sit on the rows of site %s'
                         % (len(bound), ' / '.join(sorted(restricting))), len(bound)))
    if def_data.get('blockages_hard'):
        out.append(_rule('placement_blockages', '%d hard placement blockages' % def_data['blockages_hard'],
                         def_data['blockages_hard']))
    if def_data.get('regions_fence'):
        out.append(_rule('fence_regions', '%d fence regions' % def_data['regions_fence'], def_data['regions_fence']))
    return out


def _hard_blockages_in_frame(d):
    """Hard placement blockages in the frame DEF the IR keeps (IRs distilled before 'rules_not_checked')."""
    path = os.path.join(d.path, 'frame.def.gz')
    if not os.path.exists(path):
        return 0
    n, inside, stmt = 0, False, []
    with gzip.open(path, 'rt', errors='replace') as f:
        for line in f:
            if line.startswith('BLOCKAGES'):
                inside = True
                continue
            if not inside:
                continue
            if line.startswith('END BLOCKAGES'):
                break
            stmt.append(line)
            if line.rstrip().endswith(';'):
                t = ' '.join(stmt).split()
                stmt = []
                if t[1:2] == ['PLACEMENT'] and not {'SOFT', 'PARTIAL'} & set(t):
                    n += 1
    return n


def _heights(d):
    """Movable standard cells whose height is not a whole number of base rows (legality rounds it)."""
    if d.row_h is None or not len(d.row_h):
        return None
    from ...io.distill import MACRO, TERMINAL
    hb = float(d.row_h.min())
    std = d.movable & ((d.flags & (MACRO | TERMINAL)) == 0)
    k = d.size[:, 1] / hb
    off = std & ((k - k.round()).abs() > 1e-3)
    if not bool(off.any()):
        return None
    masters = len(set(d.raw['c_master'][off.cpu().numpy()].tolist()))
    return _rule('cell_heights', 'cell heights that are not a whole number of rows: %d masters' % masters, masters)


def unchecked(d):
    """The placement rules design d states that Attar's legality check does not cover: [{'rule', 'detail', 'count'}].
    Computed once per design."""
    got = d.__dict__.get('_rules_unchecked')
    if got is not None:
        return got
    m = d.manifest
    if 'rules_not_checked' in m:
        out = [dict(r) for r in m['rules_not_checked']]
    else:
        out = []
        ns = m.get('not_stored') or {}
        if ns.get('placement_blockages'):
            n = _hard_blockages_in_frame(d)
            if n:
                out.append(_rule('placement_blockages', '%d hard placement blockages' % n, n))
        if ns.get('fence_regions'):
            out.append(_rule('fence_regions', '%d fence regions' % ns['fence_regions'], ns['fence_regions']))
    h = _heights(d)
    if h is not None:
        out.append(h)
    d.__dict__['_rules_unchecked'] = out
    return out


def describe(rules):
    """One line: the rules' details joined."""
    return '; '.join(r['detail'] for r in rules)


def warn_unchecked(d, who):
    """Warn once per design and engine that its result can only keep the rules Attar checks."""
    rules = unchecked(d)
    seen = d.__dict__.setdefault('_rules_warned', set())
    if not rules or who in seen:
        return
    seen.add(who)
    import warnings
    warnings.warn('%s: %s states placement rules Attar does not check (%s); the result keeps only the rules it '
                  'checks, so its legality is unknown' % (who, d.manifest.get('design', 'the design'), describe(rules)),
                  stacklevel=3)
