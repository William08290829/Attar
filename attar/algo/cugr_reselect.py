"""The reselect stage of attar.algo.cugr (global_route(reselect=N)): net-level concurrent rerouting after the maze.

Per round, on the state of the lowest overflow:
1. The nets with a wire over an overflowing edge (at most max_nets, those with the most overflow) are ripped up
   together; each gets candidate trees from cugr's maze
   (_maze_trees) on several cost maps: cugr's present costs, and 1 + M x per layer edge the overflow one more wire
   would add (M in penalties), each in windows of each of margins gcells around the net's pins.
2. Per net a choice among its present route and its candidates, all nets at once: a softmax per net over learnable
   logits (the present route's starting at warm), the expected 2D demand of all choices (with the other nets' demand)
   as a difference array and prefix sum per track row, and a smooth objective (w_wl x wirelength + w_via x bends +
   w_over x softplus overflow) minimised by Adam with Gumbel noise and an annealed temperature (a relaxation as DGR's:
   "DGR: Differentiable global router", DAC 2024; a clean-room implementation).
3. The changed choices are accepted in hashed groups of nets, a group only when it lowers the exact 2D overflow of
   the choices accepted so far: a round never makes the 2D overflow of the selection worse.
4. The nets with an accepted new tree get it (cugr's layer DP), then cugr's negotiation; cugr keeps the lowest
   overflow seen, so the result is never worse in 3D overflow than without the stage.
"""
import contextlib
import time
import types

import numpy as np
import torch


@contextlib.contextmanager
def _deterministic():
    """torch's deterministic algorithms within: on CUDA index_add and the indexing backward then accumulate in a
    fixed order (sorted, not float atomics), so a round's choices are bitwise the same from run to run.
    torch.use_deterministic_algorithms is process-global: other threads using torch during the joint choice run under
    it too (and can warn or take slower deterministic kernels)."""
    prev, warn = torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(True, warn_only=True)
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(prev, warn_only=warn)


def _demand(P, pf, nx, ny):
    """The 2D demand (dh [ny][nx - 1], dv [ny - 1][nx]) of the choices' weights pf (flat, per candidate)."""
    w = pf[P['ci']]
    dd = torch.zeros(P['size'], device=pf.device, dtype=pf.dtype).index_add(0, P['pos'], torch.cat([w, -w]))
    OH = ny * (nx + 1)
    dh = dd[:OH].view(ny, nx + 1).cumsum(1)[:, :nx - 1]
    dv = dd[OH:].view(nx, ny + 1).cumsum(1)[:, :ny - 1].T
    return dh, dv


def _overflow2d(dh, dv, CH, CV):
    """Per 2D edge ceil(demand - capacity) summed."""
    return float(torch.ceil((dh - CH).clamp(min=0)).sum() + torch.ceil((dv - CV).clamp(min=0)).sum())


def _tree_legs(T):
    """The straight edges of a maze result's trees (non-roots): (hz, line, a, b) and the non-root mask."""
    par = T['parent']
    m = par >= 0
    c = np.nonzero(m)[0]; p = par[m]
    hz = T['y'][c] == T['y'][p]
    return (hz, np.where(hz, T['y'][c], T['x'][c]), np.where(hz, T['x'][c], T['y'][c]),
            np.where(hz, T['x'][p], T['y'][p])), m


def _sub(new, nets):
    """The trees of the nets (a subset of new's) of a _maze_trees result, parents renumbered."""
    m = np.isin(new['net'], nets)
    idx = np.nonzero(m)[0]
    remap = np.full(len(m), -1, np.int64); remap[idx] = np.arange(len(idx))
    out = {k: new[k][idx] for k in ('net', 'x', 'y', 'fl', 'fh', 'depth')}
    par = new['parent'][idx]
    out['parent'] = np.where(par >= 0, remap[np.maximum(par, 0)], -1)
    return out


def _choose(P, nb, R, nx, ny, wl_t, bends_t, neg, BH, BV, CH, CV, bn, dev, iters, lr, t0, t_decay, t_every, w_wl,
            w_via, w_over, slope, gumbel, warm, accept_groups, accept_sweeps, seed):
    """Steps 2 and 3 of the module docstring: (choice per net, 2D overflow before, after)."""
    from . import cugr
    t = lambda v: torch.as_tensor(v, device=dev)  # noqa: E731
    w = torch.zeros(nb, R, device=dev); w[:, 0] = warm
    w.requires_grad_(True)
    adam = torch.optim.Adam([w], lr=lr)
    gen = torch.Generator(device=dev); gen.manual_seed(seed)
    for it in range(iters):
        tau = t0 * t_decay ** (it // t_every)
        z = w + neg
        if gumbel:
            u = torch.rand(z.shape, device=dev, generator=gen).clamp_(1e-10, 1 - 1e-10)
            z = z - gumbel * torch.log(-torch.log(u))
        q = torch.softmax(z / tau, 1)
        dh, dv = _demand(P, q.reshape(-1), nx, ny)
        pen = (torch.nn.functional.softplus(slope * (dh + BH - CH)).sum()
               + torch.nn.functional.softplus(slope * (dv + BV - CV)).sum()) / slope
        loss = w_wl * (q * wl_t).sum() + w_via * (q * bends_t).sum() + w_over * pen
        adam.zero_grad(set_to_none=True)
        loss.backward()
        adam.step()
    with torch.no_grad():
        kk = (w + neg).argmax(1)
        ar = torch.arange(nb, device=dev)

        def ov_of(choice):
            o = torch.zeros(nb, R, device=dev); o[ar, choice] = 1
            dh, dv = _demand(P, o.reshape(-1), nx, ny)
            return _overflow2d(dh + BH, dv + BV, CH, CV)
        cur = torch.zeros_like(kk)
        ov0 = best = ov_of(cur)
        for sweep in range(accept_sweeps):
            grp = t(cugr._hash(bn.astype(np.int64), seed + 17 * sweep) % accept_groups)
            for g in range(accept_groups):
                sel = (grp == g) & (kk != cur)
                if not bool(sel.any()):
                    continue
                trial = torch.where(sel, kk, cur)
                o = ov_of(trial)
                if o < best:
                    cur, best = trial, o
    return cur, ov0, best


def reselect(T, G, sol, idx, via_cost, margins=(40, 160), penalties=(None, 4.0, 30.0), maze_states=1 << 23,
             iters=300, lr=0.3, t0=1.0, t_decay=0.9, t_every=50, w_wl=1.0, w_via=1.5, w_over=20.0, slope=2.0,
             gumbel=1.0, warm=2.0, accept_groups=32, accept_sweeps=2, seed=0, max_nets=50000, workers=0,
             verbose=False):
    """One reselect round (see the module docstring) on cugr's state: trees T, grid G, routes sol, live nodes idx.
    Returns (new, stats): new the new trees of the nets that change (as _maze_trees returns them, with 'nets'), or
    None (no change accepted). max_nets: nets per round at most (None: no cap); with more over an overflowing edge,
    the round takes the max_nets with the most overflow on their wires (ties: lower net id), the rest keep their
    routes and count as the other nets' demand (the candidates of all of them, len(margins) x len(penalties) maze
    trees per net, are held at once: memory and time grow with them; the largest round on the zoo designs is 27,221
    nets, edit_dist_a). workers: processes for the CPU maze (_maze_trees; global_route passes maze_workers)."""
    from . import cugr
    t_s = time.time()
    dev = G.dev
    nx, ny, L = G.nx, G.ny, G.L
    net_of = T['net']
    alive = idx.cpu().numpy()
    OP = G.over_prefix()
    legs, _, _ = cugr._legs(T, sol, idx, dev)
    bad = torch.zeros(len(net_of), dtype=torch.bool, device=dev)
    over = torch.zeros(len(net_of), dtype=torch.float64, device=dev)
    for hz, line, a, b, lay, nd in legs:
        o = G.legs_over(hz, line, a, b, lay, OP)
        bad[nd] |= o > 0
        over.index_add_(0, nd, o.clamp(min=0).double())
    bn = np.unique(net_of[bad.cpu().numpy()])
    bn = bn[bn >= 0]
    st = {'nets': len(bn), 'changed': 0}
    if max_nets is not None and len(bn) > max_nets:   # the nets with the most overflow (stable: lower id on ties)
        ov_net = np.zeros(int(net_of.max()) + 1)
        nodes = np.nonzero(net_of >= 0)[0]
        np.add.at(ov_net, net_of[nodes], over.cpu().numpy()[nodes])
        bn = np.sort(bn[np.argsort(-ov_net[bn], kind='stable')[:max_nets]])
        st['nets_capped'] = len(bn)
    if not len(bn):
        return None, st
    bnodes_t = torch.as_tensor(alive[np.isin(net_of[alive], bn)], device=dev)
    cugr._commit(G, T, sol, bnodes_t, -1)                       # the candidates on the costs without these nets
    try:
        G.costs()
        CH, CV = G.ch.sum(0), G.cv.sum(0)
        BH, BV = G.dh.sum(0).clone(), G.dv.sum(0).clone()      # the other nets' 2D demand
        cands = []
        for margin in margins:
            for M in penalties:
                Gv = G if M is None else types.SimpleNamespace(
                    dev=dev, nx=nx, ny=ny, okh=G.okh, okv=G.okv,
                    eh=1.0 + M * (G.dh + 1 - G.ch).clamp(min=0, max=1),
                    ev=1.0 + M * (G.dv + 1 - G.cv).clamp(min=0, max=1))
                cands.append(cugr._maze_trees(Gv, T, bn, margin, via_cost, L, max_states=maze_states,
                                               workers=workers))
    finally:
        cugr._commit(G, T, sol, bnodes_t, 1)
    R = 1 + len(cands)
    nb = len(bn)
    lut = np.full(int(max(bn.max(), net_of.max())) + 2, -1, np.int64); lut[bn] = np.arange(nb)
    # candidates' legs: r = 0 the present route (its paths' legs), r >= 1 the maze trees' straight edges
    C, HZ, LN, A, B = [], [], [], [], []
    wl = np.zeros(nb * R); bends = np.zeros(nb * R); val = np.zeros(nb * R, bool)
    pl, _, pidx = cugr._legs(T, sol, bnodes_t, dev)
    pnet = lut[net_of[pidx.cpu().numpy()]]
    for hz, line, a, b, _, _ in pl:
        C.append(pnet * R); HZ.append(hz.cpu().numpy()); LN.append(line.cpu().numpy())
        A.append(a.cpu().numpy()); B.append(b.cpu().numpy())
    val[np.arange(nb) * R] = True
    nz = sum((np.abs(B[j] - A[j]) > 0).astype(np.int64) for j in range(3))
    np.add.at(bends, pnet * R, np.maximum(nz - 1, 0))
    for r, new in enumerate(cands, 1):
        if not len(new['x']):
            continue
        (hz, line, a, b), m = _tree_legs(new)
        C.append(lut[new['net'][m]] * R + r); HZ.append(hz); LN.append(line); A.append(a); B.append(b)
        val[lut[new['nets']] * R + r] = True
        np.add.at(bends, lut[new['net'][new['fl'] > new['fh']]] * R + r, 1)   # (a maze tree's non-pin nodes)
    C, HZ, LN, A, B = (np.concatenate(v) for v in (C, HZ, LN, A, B))
    lo, hi = np.minimum(A, B), np.maximum(A, B)
    np.add.at(wl, C, hi - lo)
    m = hi > lo
    OH = ny * (nx + 1)
    base = np.where(HZ, LN * (nx + 1), OH + LN * (ny + 1))
    t = lambda v: torch.as_tensor(v, device=dev)  # noqa: E731
    P = {'ci': t(C[m]), 'pos': t(np.concatenate([(base + lo)[m], (base + hi)[m]])), 'size': OH + nx * (ny + 1)}
    wl_t, bends_t = t(wl).float().view(nb, R), t(bends).float().view(nb, R)
    neg = torch.where(t(val).view(nb, R), 0.0, -1e9)
    with _deterministic():
        kk, ov0, best = _choose(P, nb, R, nx, ny, wl_t, bends_t, neg, BH, BV, CH, CV, bn, dev, iters, lr, t0, t_decay, t_every,
                     w_wl, w_via, w_over, slope, gumbel, warm, accept_groups, accept_sweeps, seed)
    kk = kk.cpu().numpy()
    parts = [_sub(new, bn[kk == r]) for r, new in enumerate(cands, 1) if (kk == r).any()]
    st.update(changed=int((kk > 0).sum()), overflow_2d_before=ov0, overflow_2d_after=best,
              seconds=round(time.time() - t_s, 2))
    if verbose:
        print('  cugr: reselect: %d nets over an overflowing edge (%d taken), %d get a new tree; 2D overflow %d -> %d '
              '(%.1fs)' % (st['nets'], nb, st['changed'], ov0, best, st['seconds']))
    if not parts:
        return None, st
    out = {k: [] for k in ('net', 'x', 'y', 'fl', 'fh', 'parent', 'depth')}
    n0 = 0
    for pr in parts:
        for k in ('net', 'x', 'y', 'fl', 'fh', 'depth'):
            out[k].append(pr[k])
        out['parent'].append(np.where(pr['parent'] >= 0, pr['parent'] + n0, -1))
        n0 += len(pr['x'])
    new = {k: np.concatenate(v) for k, v in out.items()}
    new['nets'] = np.unique(new['net'])
    return new, st
