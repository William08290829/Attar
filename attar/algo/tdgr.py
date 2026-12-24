"""Timing-driven global routing on the cugr engine (attar.algo.cugr; d.global_route(timing=True)): criticality
weights from static timing and the cugr cost's timing term (cugr's timing= dict).

timing_inputs(d, tm) turns a TimingResult into cugr's timing= dict:
  - per sink pin a criticality weight from its setup slack (pin_slack): w = sigmoid(k (-slack / |WNS| - b)), so the
    pins of the worst paths weigh about 1, pins with slack >= 0 about 0 (as GAP-LA's logistic weight), x (1 + tns x
    log(1 + the violating endpoints whose worst path passes the pin));
  - per pin its capacitance (the max analysis's, rise / fall mean), per net its driver's resistance (the slope of
    the driver's Liberty delay tables in the load at its present slew and load: ps / fF = kohm);
  - per routing layer r, c (set_layer_rc) and per cut its via resistance, as the GR parasitics use them.
route(d) routes with plain cugr, times its routes, and routes again with the timing term from that run's final state:
only the critical nets (a sink weighing warm_w or more) are ripped up and routed first. Per critical net (a sink
weighing alpha_w or more) the tree is the one of the lowest lam x weighted Elmore delay + length among Prim-Dijkstra
trees of alpha 0.3 (grt's) and alpha_crit, and the criticality-weighted one of alpha_sink (per pin alpha s x its
weight / the net's largest: critical sinks by short paths, the others as a spanning tree). A guard keeps the overflow
at most the plain run's; a congestion gate returns the plain run where its overflow is large. On 30 ORFS / ICCAD 2025
designs (seeds 0-2, geomean vs cugr): WNS x0.65-0.66, TNS x0.61, vias +0.5%, wirelength +0.5%, overflow 0, 2.3x
cugr's time.
"""
import numpy as np
import torch


def layer_rc(d, timer):
    """(r (L,), c (L,), vr (L,)) per cugr layer index (d.names['layers'] order): kohm / um, fF / um, and the via
    resistance between layer l and l + 1 (kohm)."""
    from ..eval.timing import grpar
    names = d.names['layers']
    L = len(names)
    rc = timer.info.get('rc') or {}
    r = np.zeros(L); c = np.zeros(L)
    for i, nm in enumerate(names):
        if nm in (rc.get('layer') or {}):
            r[i], c[i] = rc['layer'][nm]
    via_res = timer.via_res
    if via_res is None:
        cr = (d.manifest.get('routing') or {}).get('cut_res')
        via_res = {int(k): v for k, v in cr.items()} if cr else None
    vt = grpar._via_table(rc, L, via_res)            # by routing level (1-based): the cut between l and l + 1
    vr = np.array([vt[l + 1] for l in range(L)])
    return r, c, vr


def driver_res(tm):
    """Per net (E,) its driver's resistance, kohm: the largest d delay / d load over the driver's cell arcs (and
    launch arcs) at its present input slew and load, by a finite difference on the Liberty tables."""
    T = tm.timer
    g = tm.graph(); lib = tm.library(); arr = tm.arrivals()
    P = T.P
    dev = arr.load.device
    R = torch.zeros(P, device=dev)
    load = arr.load.amax(1)
    for fr, to, la in ((g.c_from, g.c_to, g.c_lib), (g.l_from, g.l_to, g.l_lib)):
        if not len(fr):
            continue
        sl = arr.slew_max[fr].amax(1).clamp(min=0)
        sl = torch.where(torch.isfinite(sl), sl, torch.zeros_like(sl))
        ld = load[to]
        dl = (0.2 * ld).clamp(min=0.5)
        best = torch.zeros(len(fr), device=dev)
        for slot in (0, 1):
            a = lib.lookup(la, slot, sl, ld)
            b = lib.lookup(la, slot, sl, ld + dl)
            v = (b - a) / dl
            best = torch.maximum(best, torch.where(torch.isfinite(v), v, torch.zeros_like(v)))
        R.scatter_reduce_(0, to, best, 'amax')
    nd = g.net_driver
    out = torch.where(nd >= 0, R[nd.clamp(min=0)], torch.zeros_like(nd, dtype=R.dtype))
    return out.cpu().numpy().astype(np.float64)


def pin_weights(tm, k=10.0, b=0.5, wns=None, floor=0.0):
    """Per pin (P,) criticality in [0, 1]: sigmoid(k (-slack / |WNS| - b)); 0 where unconstrained; values below
    floor set to 0. wns: the normalizer (default this result's; at least 1 ps)."""
    s = tm.pin_slack().double()
    w0 = abs(tm.wns if wns is None else wns)
    w0 = max(w0, 1.0)
    w = torch.sigmoid(k * (-s / w0 - b))
    w = torch.where(torch.isfinite(s), w, torch.zeros_like(w))
    w = torch.where(w < floor, torch.zeros_like(w), w)
    return w.cpu().numpy()


def timing_inputs(d, tm, lam=10.0, k=10.0, b=0.5, floor=0.0, rdrv=None, w=None, alpha=None, alpha_w=0.5, first=None, decay=None,
                  tns=0.0, alpha_pick=False, alpha_sink=None):
    """cugr's timing= dict from a TimingResult tm (see the module docstring). lam: cost (gcells of wire) per ps of
    weighted Elmore delay; k, b, floor: pin_weights; rdrv: per net driver resistance (default driver_res(tm));
    w: per pin weights instead of pin_weights'; alpha: the Prim-Dijkstra alpha of the trees of the nets with a sink
    weighing alpha_w or more (None: every tree as without timing; alpha_pick: alpha may be a list, per such net the
    tree, the default alpha's or one of these, of the lowest lam x weighted Elmore delay + length); alpha_sink (with
    alpha_pick): more candidates, per entry s (or (s, p)) the Prim-Dijkstra tree of per-pin alphas s x (weight / the
    net's largest)^p; first: the nets with a sink weighing that much or more are routed first (None: by half
    perimeter only); decay: lam x decay^round in cugr's rip-up rounds; tns: weights x (1 + tns x log(1 + the number
    of violating endpoints whose worst path passes the pin)) (TNS: shared path pins weigh more)."""
    T = tm.timer
    r, c, vr = layer_rc(d, T)
    cap = T.pin_cap.double().mean(1).cpu().numpy() if T.pin_cap.dim() > 1 else T.pin_cap.double().cpu().numpy()
    w = pin_weights(tm, k, b, floor=floor) if w is None else np.asarray(w, np.float64)
    if tns:
        cnt = tm.critical_paths().pin_count().double().cpu().numpy()
        w = w * (1.0 + tns * np.log1p(cnt))
    out = {'w': w, 'cap': cap, 'rdrv': driver_res(tm) if rdrv is None else rdrv, 'r': r, 'c': c, 'vr': vr,
           'lam': float(lam)}
    E = len(d.raw['n_ptr']) - 1
    nw = np.zeros(E); np.maximum.at(nw, d.p_net.cpu().numpy(), w)
    if alpha is not None:
        out['alpha_nets'], out['alpha'], out['alpha_pick'] = nw >= alpha_w, alpha, bool(alpha_pick)
        if alpha_sink is not None:
            out['alpha_sink'] = alpha_sink
    if first is not None:
        out['first'] = nw >= first
    if decay is not None:
        out['decay'] = float(decay)
    return out


def route(d, pos=None, verbose=False, lam=10.0, k=10.0, b=0.5, tns=0.5, decay=0.8, alpha_crit=(0.0, 0.45, 0.6, 0.8, 1.0),
          alpha_w=0.5, alpha_pick=True, alpha_sink=(1.0,), warm_w=0.5, via_cost=2.5, congested=1e-4, guard=True,
          guard_skip=1e-4, max_rip=None, **kw):
    """Timing-driven cugr (global_route(timing=True)). Plain cugr first (keeping its final state), timed; weights from
    that timing (timing_inputs: lam, k, b, tns, decay, alpha_crit as alpha, alpha_w, alpha_pick, alpha_sink); then
    cugr with the timing term, started from the plain run's final state: the nets of a weight of at least warm_w are
    ripped up and routed again first, then negotiation and maze as usual. kw: cugr's parameters, for both runs.
    via_cost: cugr's via cost in both runs (cugr's own default 1.5): the critical nets still climb to the
    low-resistance layers, the others keep fewer vias (30 designs: vias +0.5% vs cugr instead of +2.6%, WNS the same,
    TNS 1% of cugr's worse, wirelength +0.45%).
    max_rip: at most that share of the nets ripped up (warm_w raised to the weight quantile; None: no cap). For
    via-sensitive flows: where many nets are critical and the upper layers far less resistive (ns3k: M2 37x M11's
    r), the default buys large WNS gains with many vias (ns3k swerv: WNS x0.04 of cugr's, vias +30%); max_rip=0.25
    gives the same WNS at +16% there, but ns3k aes keeps half its gain (x0.086 instead of x0.044).
    congested: a plain run whose 3D overflow is above that share of its vias is too congested for the timing term:
    plain cugr also routes at its own via cost (1.5), and the plain run of the lower overflow is returned (the 1.5
    one on a tie), so the overflow is never above engine='cugr''s; its WNS can differ from cugr's when the via_cost
    run wins. guard: if the timed run has overflow, route again with the same weights on grt's trees
    (then also at decay 0.5), then take the plain run, keeping the lowest overflow; guard_skip: an overflow above that
    share of the vias goes to the plain run at once.
    Returns (routes, stats): cugr's stats, plus stats['timing_guard'] (the retries' overflow and which was returned)
    when the guard acted, stats['timing_congested'] (the plain run's overflow share) and stats['timing_gate'] (both
    plain runs' overflow and which was returned) when the gate fired;
    stats['timing_critical_nets'] 0 when no net had a sink of weight warm_w (the plain run returned). Small
    violations count as met: the weights' normaliser is at least 1 ps, so with WNS between about -0.7 ps and 0 every
    pin weighs below 0.5 (warm_w) and the plain run is returned although setup is violated.
    Needs the design's timing (d.require('sta'), checked before any routing); timing / warm / keep_state are set
    here, not arguments."""
    from .cugr import global_route as cugr
    own = sorted(set(kw) & {'timing', 'warm', 'keep_state'})
    if own:                             # (tdgr sets these for its runs itself)
        raise TypeError('tdgr.route sets %s itself: not an argument of global_route(timing=True)' % ', '.join(own))
    d.require('sta')                    # (before the plain run: no timing, no plain routes in its place)
    kw0, kw = kw, dict(kw, via_cost=via_cost)
    rp, sp = cugr(d, pos=pos, verbose=False, keep_state=True, **kw)
    state = sp.pop('state')
    share = sp['overflow_3d'] / max(sp['vias'], 1)
    if congested is not None and share > congested:
        # too congested: the plain run of the lower overflow, at via_cost or at cugr's own (engine='cugr''s routes)
        del state                       # (its GPU memory)
        r1, s1 = cugr(d, pos=pos, verbose=verbose, **kw0)
        g = {'overflow_3d_via_cost': sp['overflow_3d'], 'overflow_3d_default': s1['overflow_3d']}
        if s1['overflow_3d'] <= sp['overflow_3d']:
            rp, sp, g['used'] = r1, s1, 'default'
        else:
            g['used'] = 'via_cost'
        sp['timing_congested'], sp['timing_gate'] = share, g
        return rp, sp
    tm = d.timing(pos, routes=rp)
    tin = timing_inputs(d, tm, lam, k, b, alpha=alpha_crit, alpha_w=alpha_w, decay=decay, tns=tns,
                        alpha_pick=alpha_pick, alpha_sink=alpha_sink)
    nw = np.zeros(len(d.raw['n_ptr']) - 1); np.maximum.at(nw, d.p_net.cpu().numpy(), tin['w'])
    if max_rip is not None:             # at most that share of the (2+ pin) nets ripped up: warm_w raised to fit
        m = np.diff(d.raw['n_ptr']) >= 2
        warm_w = max(warm_w or 0.0, float(np.quantile(nw[m], 1.0 - float(max_rip)))) if m.any() else warm_w
    if not (nw >= (warm_w or 1e-12)).any():     # no critical net (e.g. timing met): the plain run
        sp['timing_critical_nets'] = 0
        return rp, sp
    if warm_w:
        tin['warm_w'] = warm_w
    kw = dict(kw, warm=state)
    rt, st = cugr(d, pos=pos, verbose=verbose, timing=tin, **kw)
    if guard and st['overflow_3d'] > 0:
        g = {'overflow_3d': st['overflow_3d']}
        if guard_skip is None or st['overflow_3d'] <= guard_skip * max(st['vias'], 1):
            # first: the same weights on grt's trees (the critical nets' own trees can leave a stubborn overflow),
            # then also with the timing term decaying faster over the rip-up rounds
            t1 = {k_: v_ for k_, v_ in tin.items() if k_ not in ('alpha_nets', 'alpha', 'alpha_pick', 'alpha_sink')}
            for tag, t_ in (('grt_trees', t1), ('grt_trees_decay_0.5', dict(t1, decay=0.5))):
                if st['overflow_3d'] == 0:
                    break
                rt1, st1 = cugr(d, pos=pos, verbose=verbose, timing=t_, **kw)
                g['overflow_3d_' + tag] = st1['overflow_3d']
                if st1['overflow_3d'] < st['overflow_3d']:
                    rt, st, g['used'] = rt1, st1, tag
        if st['overflow_3d'] > 0:       # then: the plain run
            g['overflow_3d_plain'] = sp['overflow_3d']
            if sp['overflow_3d'] < st['overflow_3d']:
                rt, st, g['used'] = rp, sp, 'plain'
        st['timing_guard'] = g
    return rt, st
