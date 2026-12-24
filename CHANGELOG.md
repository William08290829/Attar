# Changelog

## 1.2.0

The package is split in two; results are unchanged.
- `attar.eval`: the measurements. `attar.timing`, `attar.route`, `attar.rules`, `attar.evaluator` and `attar.metrics`
  move under it.
- `attar.algo`: the engines, formerly `attar.naive`.
- The old paths (`attar.naive`, `attar.timing.sta`, ...) still give the same modules, with a `DeprecationWarning`; they
  are removed in 1.3.
- Messages name the new paths (`algo.legalize`, `attar.eval.timing`): adjust filters that match their text. Recorded
  names stay: fact provenance (`naive:...`), snapshots (`naive_gp`) and `GlobalRoutes.source`.
- The C++ helpers and changed Triton kernels are compiled once more on first use.
- `algo.global_route` on a design without the routing facts raises `MissingFacts` (it was an `IndexError`), as
  `d.global_route` does; also on an unplaced design when `pos` is not given (it routed the positions as loaded).
- The Colab notebooks still install 1.1.1 from PyPI and use its import paths.
- docs: a table of the old and new paths ([upgrading from 1.1](docs/api.md#upgrading-from-11)); the README's flow figure
  shows `attar.algo` and `attar.eval`, and its roadmap lists hotspot repair and timing-driven routing.

## 1.1.10

Fixes
- timing: `drv()` after an in-place netlist edit (`d.edit()`, the timer followed in place) failed with a pin-count
  mismatch: the per-timer DRV limits were the ones from before the edit renumbered the pins. They are built again
  when the design's nets or pin count changed.
- timing: after an in-place resize (`d.resize` to masters the design uses), `drv()` checked the old master pins'
  limits (max capacitance, slew, fanout load), silently: ORFS asap7 aes with 200 cells resized, the capacitance
  slacks differed from a new timer's. `Timer.resized` now drops them.
- timing: reading the timer's levels after an edit that added cells, before the next run (GPU timers, whose levels
  the edit drops), rebuilt the timer and ran it at the last run's positions, which had a row too few: a device-side
  assert on CUDA. The new cells now take the design's positions, the others the last run's.
- netlist: `d.pin_names()` / `d.pin_index()` after an edit that only moves pins returned the old netlist's names:
  the cache was keyed by the pin and cell counts, which such an edit keeps, while the pins are renumbered. An edit
  now drops it.
- Tests: `test_drv_after_an_edit`, `test_levels_after_an_edit_added_cells` (GPU), `test_drv_follows_an_in_place_resize`,
  `test_pin_names_follow_a_move` (each fails on 1.1.9, the GPU one on a GPU), `test_lookups_across_edits` (a guard
  for the lookups below).

Speed (outputs identical: netlist, positions, timing, DRV and name lookups hashed before and after)
- timing.inplace: the reachability of an edit's new cells was quadratic (and more) in the cells one edit adds; now
  one grouping, the new cells in topological order (a new cell after the new cells driving it), one pass and a
  check. NV_NVDLA_partition_c on the GPU (GB10-class hosts), one edit
  inserting 2000 buffers: applying it 41 s -> 1.7-1.9 s (two runs); 5000 buffers: 360 s -> 2.6 s (one run).
- timing.inplace: a chain of new cells each driven by a later one (a buffer inserted before the last one, again
  and again, in one edit) took one pass per cell with the passes above: 800 such buffers 4.5 s -> 0.35 s to apply, 200 0.62 s -> 0.20 s.
  Test: `test_a_chain_of_new_cells` (the timing a new timer's).
- netlist.Edit: `pin('inst/PIN')` looks among the cell's pins, `cell(name)` and `connect` use a dict and a set
  instead of scanning the edit's lists: building the 2000-buffer edit 2.0-2.2 s -> 1.2 s, the 5000-buffer one
  9.9 s -> 4.7 s.
- netlist.Edit: the default names of added cells and nets (`attar_buf_<k>`, `attar_cell_<k>`, `attar_net_<k>`, the
  first free k) were found by scanning k from 0 for every name, quadratic in the names one edit adds; the scan now
  resumes per base within an edit (whose names only grow), giving the same names: 10000 names 5.7 s -> 0.005 s,
  5000 names 1.4 s -> 0.003 s. Test: `test_generated_names_are_the_first_free`.
- Design: the cell-name maps grow with each edit instead of being rebuilt: 300 edits of one buffer each, each
  followed by a name lookup, 8.1-8.6 s -> 2.9 s (1000 edits: 30 s -> 11 s, with the other speedups).
- Design: the Liberty functions and `when` conditions are no longer deep-copied on every read of the timing
  settings (each Timer build): 200 reads 0.94-0.95 s -> 0.80-0.81 s on NV_NVDLA_partition_c.

## 1.1.9

Fixes
- naive.hotspot: a region's integer program could return routes with the present routes' overflow but more vias or
  wire, and the region kept them. Stage 2 (least via_weight x vias + wire at the stage-1 overflow) started from the
  stage-1 answer, which only bounds the overflow, and fell back to it when it found no better answer within its
  limits; the region check then compared the exact overflow only. Now the program's answers (the present routes,
  stage 1's, stage 2's) are compared in the program's order, overflow then cost, at a tie the present routes; and a
  region keeps its routes unless its exact overflow, or at the same overflow its changed nets' via_weight x vias +
  wire, goes down. The default routes change: on the 28 designs of the 1.1.8 table, 14 keep their routes bit for
  bit, overflow is lower on edit_dist_a (67687 -> 67640) and matrix_mult_b (4917 -> 4911), 7637 -> 7638 on
  des_perf_a, the same on the others; WL and vias move by at most 0.03% either way (later rounds start from other
  routes). des_perf_a takes 105 s instead of 67 s (one region of round 6 on other routes: 48 s instead of 12 s); the
  others the same time within noise (docs/validation/global_routing.md, 1.1.9 table). The wall-clock mode
  (`work_limit=None`) has the same fix. Stage 2 itself now falls back to its start only when its answer is worse in
  that order, overflow then cost: before, a stage-2 answer with less overflow but a higher cost than its start (stage
  1 stopped short of the least overflow by its node limit) was dropped. On the 28 designs this changes no route (route
  hashes as in the 1.1.9 table). Tests: `NeverWorseTest` (each check fails on 1.1.8; the stage-2 one also on 1.1.9's
  first version).

## 1.1.8

Changes
- naive.hotspot: with `work_limit` (the default), `cg_rounds='auto'` now runs column generation (10 rounds) when the
  first round re-solves fewer than `cg_pieces=4000` pieces (new parameter; counted before solving it, and only up to
  `cg_pieces`, so the choice stays deterministic and cheap), and none otherwise. 1.1.4-1.1.7 had none with
  `work_limit`, which lost quality on small repairs: ORFS asap7 riscv32i +14% overflow, +6% WL, +32% vias against the
  wall-clock mode (`work_limit=None, region_time=20`), and +5-16% vias on aes / ibex / jpeg / tinyRocket. Those now
  get the wall-clock mode's overflow, with WL and vias within 0.5%. Repairs of 4000 pieces or more (des_perf_a, fft_b,
  matrix_mult_b, edit_dist_a, superblue12, netcard_fast, bp_quad) keep 1.1.5's routes bit for bit, in 1.1.5's time
  (-2.5% to +5.0% next to it under the same load; docs/validation/global_routing.md): there column generation took
  2-3x the time for at most 2% less overflow. Few pieces do not always mean a fast column generation: on very
  congested small repairs (ORFS nangate45 bp_be_top / bp_multi_top / swerv_wrapper before floorplan, 722-942 pieces)
  it takes 2.8-4x the wall-clock mode's time (swerv_wrapper 804 s instead of 101 s with none) for 2.2-3.9% fewer vias
  than with none, at about the same overflow (column generation to its end, `cg_tol=0`:
  docs/validation/global_routing.md, under the 1.1.8 table). So with `work_limit` each region's column generation now
  also stops once a round's new columns lower its LP objective (overflow first, then vias and wire, as the program
  weighs them) by less than `cg_tol=0.02` of it (new parameter; deterministic: no clock; 0: to its end; the wall-clock
  mode is unchanged). Against the wall-clock mode: swerv_wrapper 183 s (0.91x), bp_multi_top 50 s (0.50x), bp_be_top
  36 s (0.46x) at its overflow or lower, vias within 0.2%; riscv32i and the other asap7 designs keep its overflow and
  vias (within 0.5%); small repairs (column generation on) take 0.46-1.19x its time
  (docs/validation/global_routing.md, 1.1.8 table, the source of the other overflow, WL and vias figures here; test10,
  2 pieces, measured 1.84x next to a concurrent job). The price: pci_bridge32_a 1132 instead of 1110 overflow (+2.0%;
  1.1.5: 1137), test4 242 instead of 241, matrix_mult_a 1311 instead of 1310 (columns that do not lower the LP bound
  still help the integer program there). `stats` gains `cg_rounds` and `pieces_first` (the count, at least `cg_pieces`
  once it reached it; None unless `cg_rounds='auto'` with `work_limit` counted it); without overflow `cg_rounds` is 0.
  `cg_tol` is relative to the program's whole weighted LP objective (overflow at weight 1000 plus vias and wire).
  Invalid `cg_rounds` / `cg_pieces` / `cg_tol` raise ValueError, and so does a knob that would be ignored: `cg_tol`
  with `work_limit=None` or `cg_rounds=0`, `cg_pieces` unless `cg_rounds='auto'` with `work_limit`. Opt-outs:
  `cg_rounds=0` gives 1.1.5-1.1.7's routes, `cg_tol=0` runs the column generation to its end. How the two defaults
  were chosen: both are budgets, like `work_limit`, set on validation designs. `cg_tol=0.02` is the only one of 0,
  0.001, 0.005 and 0.02 that kept nangate45 bp_be_top / bp_multi_top / swerv_wrapper within 1.2x of the wall-clock
  mode's time. `cg_pieces=4000` lies in the gap between 2781 (matrix_mult_c) and 6802 (des_perf_a) first-round pieces:
  any value from 2782 to 6802 gives the same routes on all 28 designs of the 1.1.8 table.

## 1.1.7

Fixes
- timing: `Design.resize` no longer updates the timer in place with stale Liberty arc ids. The timer's library arrays
  held the arcs of the used masters only, block by block in master order; a resize that dropped one master's last user
  while another master came into use with as many arcs kept their count (the only check `Timer.resized` made) but
  shifted the arc ids of the masters in between, so the incremental timing read other cells' tables, silently (ICCAD
  2025 des, INVx13_SL -> INVx8_SL: TNS -9563 ps incremental instead of -2029.22 ps fresh). The arrays now hold every
  master of the design's master list (`d.names['masters']`, which only grows; on every zoo design with a library it
  is exactly the used masters when loaded), Late and Early alike, so a resize never shifts an arc id: freeing a master
  updates the timer in place, and only a master new to the design rebuilds it. Arc ids depend on the design's master list, not on
  what was timed before; the list only grows, so a resize to a master new to the design and back keeps that master's
  arcs (the ids then differ from the design loaded again; the timing does not); `Timer.resized` and the arrays' cache compare the whole master list (a list rewritten at the
  same length is not taken for the old one). An
  interim fix that rebuilt the timer whenever the used masters changed was exact but made gate sizing rebuild on most
  resizes (NVDLA greedy sizing stalled for hours). Netlist edits (`attar.timing.inplace`) already remapped the ids
  (`lib_map`) and were not affected.
  `tests/test_resize_arcs.py` reaches the equal-arc-count swap (one resize frees a master, a second brings it back
  in place of another); it fails on 1.1.6.

## 1.1.6

Fixes
- timing: pin clock latencies (`set_clock_latency` on pins; timing.json `pin_latency`, by pin index) now follow
  netlist edits (`d.edit()`, which renumbers pins: `Edit.pin_map`), in timing.json's in-memory copy and in
  `set_timing`'s. Before, the timer rebuilt after an edit read the old indices, so the latencies landed on other
  pins, silently (ICCAD 2025 aes with clock buffers inserted by an ECO edit: TNS -11776 ps instead of -230 ps). Latencies on removed
  pins are dropped with a warning, given after the timers are released (`d.pin_latency_dropped`, 0 on a new
  design, counts the removed pins that had one in the copy the timer reads; those only in timing.json's copy that
  `set_timing` overrides get a warning of their own and are not counted; the warnings point at the caller's line); `d.debuffer()` goes through the same path. Other constraints are by cell or port index
  (not renumbered) and were not affected. `pin_latency_dropped` and the warning are in `docs/api.md` (Design).

## 1.1.5

Changes
- naive.hotspot: `work_budget='auto'` (the default: 300000 with `work_limit`, None in the wall-clock mode
  `work_limit=None`) bounds the rounds by re-solved pieces (deterministic; one budget for all the timing guard's
  tries; a string other than 'auto' raises ValueError). The deterministic default (`work_limit=50`,
  `work_budget` 300000) against the wall-clock mode `work_limit=None, region_time=20` (`work_budget` None), on cugr's
  seed-0 routes (GB10; overflow before -> after / seconds; [validation](docs/validation/global_routing.md)):
  pci_bridge32_b 122 -> 116 / 3.8 (116 / 5.7), des_perf_a 10295 -> 7637 / 68 (7483 / 181), matrix_mult_b 17058 ->
  4917 / 316 (5128 / 263), edit_dist_a 84333 -> 67687 / 404 (65766 / 476). Routes are bit-identical across aarch64 machines; x86 and aarch64 can give different routes of the
  same overflow.
- route: `global_route(hotspot=True)` (off by default) on the default pattern engine too: `attar.naive.hotspot.repair`
  on its routes when overflow remains, `hotspot_params` as with cugr. With `hotspot=False` the routes are bit for bit
  1.1.4's.
- naive.hotspot: `region_time=T` (None by default; wall-clock mode only, `work_limit=None`): a per-region time budget
  (negotiation <= 0.4 T, checked between nets, then column generation and the integer programs share what is left:
  a bound up to one Steiner tree and HiGHS's 0.5 s floor per program; with `work_limit` set it raises ValueError), so
  rounds wait less on one large region (figures in the work_budget entry above: edit_dist_a 65766 in 476 s with
  `work_budget` None; 1.1.4's wall-clock mode with `time_budget=1800` took 640-665 s to 68024-68191).
  `region_time=None` is only the closest to 1.1.4's wall-clock routes, not bit for bit.
- naive.hotspot: the candidate negotiation's Steiner steps search only to a distance limit (raised until a terminal
  is in reach): the same trees (a test compares them with the unbounded search edge for edge), negotiation 1.3-2.7x
  faster on large regions (hotspot end to end: test4 -18%, des_perf_a -15%, fft_b -31%, edit_dist_a -7%).

## 1.1.4

Changes
- cugr: `hotspot=True` (off by default; `attar.naive.hotspot.repair`, also callable on any router's routes): an exact
  repair of the overflow left after routing. The overflowing gcell edges are grouped into disjoint regions; in each,
  the nets on full edges are re-solved inside the region (pins and border crossings fixed, layers kept) by an integer
  program over candidate trees (negotiated rerouting plus column generation; `scipy.optimize.milp`): least overflow
  first, then vias and wire. A region never gets worse, regions are solved in parallel processes, rounds run while the
  overflow goes down. On designs with static timing the routes are timed first and the critical nets keep their
  routes; a WNS / TNS guard repairs again with more nets frozen, or keeps the routes (`timing='auto'`). With
  `wl_cap='auto'`, rounds where no piece gets longer come first on large repairs (with `work_limit`: from the first
  round when it re-solves 10,000 (region, net) pairs or more; with `work_limit=None`: under a `time_budget` the first
  round's pace would overrun). `global_route(timing=True, hotspot=True)` repairs after the timing-driven routing. On
  the zoo's overflowing designs (three seeds, in the wall-clock mode `work_limit=None, time_budget=1800`; the default
  `work_limit=50` takes no `time_budget` and gives other numbers): overflow -5% (pci_bridge32_b, fft_a) to -70%
  (matrix_mult_b), -100% on mempool_tile_wrap and on two of three test10 seeds (the third unchanged, 16), test5 to its
  lower bound 202, netcard_fast -55 to -60%, NS3K pl_u80 bp_quad -25%; vias -0.3 to -7.7% (mempool_tile_wrap +4 / +8
  vias, test10 unchanged), wirelength down by up to 5% (netcard with `timing=True`: +0.03 to +0.26%); on these runs
  WNS was never worse and TNS unchanged or better (bp_quad -10%), though the timing guard itself accepts WNS within
  `timing_tol=1` ps and TNS within 1 ps + 1% of the routes before. Routes without overflow are not touched (156
  designs bit for bit); with `hotspot=False` the routes are bit for bit 1.1.3's. Dependencies: numpy, scipy >= 1.10
  (`scipy.optimize.milp` takes `node_limit`, which the deterministic default needs, from 1.9.3 and `mip_rel_gap` from
  1.10; an older scipy raises ImportError). Deterministic by default: `work_limit=50` (each integer program stops
  after 50 branch-and-bound nodes, LPs run to their end, no column generation: `cg_rounds='auto'` is 0 with
  `work_limit`, 10 without; no decision reads the clock), the same routes under any load within one CPU architecture;
  on cugr's seed-0 routes (GB10) pci_bridge32_b 122 -> 116 overflow in 4.5 s (with column generation, `cg_rounds=10`:
  116 in 6.4 s), test4 245 / test5 207 (241 / 202 with it); `work_limit=None` is the opt-in wall-clock mode
  (`time_limit`, `time_budget`; with the timing guard one budget for all its tries: none starts once it is spent).
  Region workers: `max(1, torch.get_num_threads())` processes, each using about one core (torch at one thread; HiGHS's
  and BLAS's own pools stay idle), spawned: a script that runs the repair keeps its top-level code under
  `if __name__ == '__main__':` (the caller's `__main__` is not modified). `timing=1` / `np.bool_` are flags; per-net
  weights must have shape (E,). A knob that would be ignored or misread raises ValueError: `time_budget` with
  `work_limit` set, a `cg_rounds` / `wl_cap` string other than 'auto', `hotspot_params` without `hotspot=True`.
  `hotspot_params` may set `verbose` (else the router's). With the timing guard, `stats['hotspot']['seconds']` covers
  all its tries and timing runs.

## 1.1.3

Changes
- cugr: `reselect=N` (off by default; `attar.naive.cugr_reselect`): up to N rounds of net-level concurrent
  rerouting after the maze stage while overflow remains. The nets over an overflowing edge get candidate trees from
  the maze on several cost maps; a relaxed joint choice (as DGR, DAC 2024) picks one per net, accepted in groups
  only where the exact 2D overflow drops; then the layer DP and negotiation. A state counts only at lower overflow
  and no more wirelength and vias than before the stage, so the result is never worse in any of the three
  (`reselect_kw={'tol': None}` drops the wirelength / via guard: lower overflow at more of both, on edit_dist_a +13% wirelength and +14% vias). On the
  15 zoo designs with overflow after cugr (three seeds): overflow -14% (des_perf_a) to -57% (matrix_mult_b),
  -2.7 to -3.2% vias and -2.3 to -2.7% wirelength on des_perf_a, unchanged on 4; routes without overflow are not
  touched (171 designs bit for bit). The maze's tree replacement is a function now (`replace`), as is the final
  routes' construction (`build_routes`); with `reselect=0` the routes are bit for bit 1.1.2's.
  Each round starts from the lowest-overflow state kept so far (a rejected round is undone first), and no round
  runs once the 2D overflow is 0 (rounds can lower only the 2D overflow). Against continuing from the last round
  (seed 0, 13 designs): total overflow -1.8% (fft_b 3,788 -> 3,428), 6 better, 5 slightly worse, 2 the same.
  `reselect` and `reselect_kw` are the last parameters of `cugr.global_route`; `maze_margin_max` stays where 1.1.2
  put it (after `maze_grow`), so positional calls as in 1.1.2 still work. A round takes at most
  `reselect_kw={'max_nets': 50000}` nets (those with the most overflow on their wires; the largest round on the zoo
  designs is 27,221, so it binds only on larger ones), and its CPU maze runs in `maze_workers` processes as the maze
  stage's does.
  The reselect round's joint choice runs under torch's deterministic algorithms (no float atomics on CUDA): routes
  with `reselect=N` are bitwise reproducible. Its wirelength / via guard counts from the route tensors instead of
  building the GlobalRoutes at each new lowest overflow.

## 1.1.2

Changes
- cugr (`engine='cugr'`, and `timing=True`, which routes with it): the maze window's margin, 10 x 4^round gcells,
  now stops growing at 160 (`maze_margin_max=160`; None: no cap, as before). On the most congested designs a
  round of 640-gcell windows took hours (NS3K pl_u60 bp_quad did not finish in 6 hours; the stop rules are
  checked only between rounds); it now finishes in about an hour with overflow 467,691. The cap is deterministic.
  Over the zoo (172 designs, seed 0) 168 route bit for bit as in 1.1.1; ISPD 2015 mgc_fft_a (overflow 176 -> 177),
  mgc_fft_b (3,897 -> 3,888), mgc_matrix_mult_a (1,537 -> 1,550) and mgc_superblue16_a (2,109 -> 1,987, 4.5x
  faster) change.

## 1.1.1

Changes
- `d.global_route(timing=True)`: timing-driven global routing on the cugr engine (`attar.naive.tdgr`). It implies
  `engine='cugr'`, and `engine='pattern'` with it is an error; the default (the evaluation router) is unchanged. Plain
  cugr routes first, keeping its state (cugr's new `keep_state=` / `warm=`), and its routes are timed. Each sink pin
  gets a criticality weight from that setup slack. cugr then routes again from that state: only the critical nets are
  ripped up, and each of their wires and vias also costs its first-order change of the sinks' weighted Elmore delay
  (cugr's new `timing=` term: per-layer r and c, via resistance, the driver's Liberty resistance; in the torch DP and
  the Triton kernels). Each critical net's tree is the one of the lowest weighted Elmore delay plus length among
  Prim-Dijkstra trees of several alphas and one with a per-sink alpha by criticality
  (`steiner_big.pd_edges(palpha=)`). Vias cost 2.5 instead of cugr's 1.5 in both runs. A guard keeps the overflow at
  most the plain run's; where the plain run's overflow is above 1e-4 of its vias, a gate returns the plain run of the
  lower overflow at via cost 2.5 or at cugr's 1.5 (so never above `engine='cugr'`'s), and a design with no critical
  net gets the plain run. `max_rip=` caps the share of nets ripped up (fewer vias where many nets are critical; off by
  default). Geomean against cugr:
  - 30 ORFS / ICCAD 2025 designs over three seeds: WNS x0.65-0.66, TNS x0.61, vias +0.5%, wirelength +0.5%,
    overflow 0, 2.3x cugr's time on the GPU (asap7 riscv32i closes timing: -10.1 ps to 0);
  - the zoo's 127 timed designs below 1M cells: WNS x0.25, TNS x0.23, vias +8.7% (NS3K, whose lower layers are 37x
    as resistive as its top one: +12%, WNS x0.16-0.19; the others +0.5%), wirelength +0.4%, overflow never above
    cugr's;
  - designs without per-layer RC (ICCAD 2015 superblue: `set_wire_rc` only): the routed parasitics have no wire RC,
    as in OpenROAD, so wires carry no timing cost; nets made critical by cell delay are still ripped up and routed
    again (their picked trees, via terms where cut resistances are given), so routes can differ from plain cugr at
    via cost 2.5.

  Review fixes (#5): the design's timing is checked before the plain run (`MissingFacts` at once, no plain routes
  returned in its place); `timing=` takes 1 / `np.True_` as True and other non-dict values raise `TypeError`, as do
  more than five positional arguments, a positional argument also given by keyword, and `timing=` / `warm=` /
  `keep_state=` passed through to `tdgr.route` (it sets them); the Triton DP's `lam` terms are float64 (they were
  float32 scalars; the same routes on the designs checked); no `IndexError` in the maze stage when no node of the
  earlier trees carries a weight. A WNS between about -0.7 ps and 0 counts as met (1 ps normaliser: no pin reaches
  `warm_w`), documented.

## 1.1.0

**Upgrading.** An IR whose first Liberty file is not in fF and kohm (SKY130: `capacitive_load_unit (1, pf)`) and
that was given an RC script needs `attar.timing.attach` run again: the wire RC stored before is in the Liberty's
units. ASAP7, Nangate45 and NS3K (fF, kohm) are unchanged, bit for bit.

Changes
- The RC script (`set_layer_rc` / `set_wire_rc`, as ORFS's `setRC.tcl`) is read in OpenSTA's user units, the first
  Liberty file's, as OpenROAD reads it, and converted to the timer's fF and kohm (`attar.timing.ir.rc_units`). On
  SKY130 the wire capacitance used to be 1000x too small while the summary still said `exact`: on 6 ORFS sky130hd
  designs WNS errors of 8.5-100% against OpenROAD's placement timing are now 0.00-0.29% (endpoint MAE 0.2-1.5 ns to
  under 3 ps). Contributed by SheridanM551 (#1).
- cugr, a new global routing engine in `attar.naive` (`attar.naive.global_route`; `d.global_route(engine='cugr')`):
  a CUGR / CUGR 2.0-style 3D global router on the evaluation router's grid, capacities, pins and trees, with much
  lower overflow and fewer vias. A batched layer DP over L / Z candidate paths of each tree (all nets of a batch at
  once, level by level), negotiated rip-up and reroute, and a maze stage (new trees) for what remains; it returns the
  state of the lowest overflow seen. `d.global_route()` remains the OpenROAD-aligned evaluation router
  (`engine='pattern'`, the default), its routes unchanged, bit for bit; `stats['engine']` names the one that ran. On
  a GPU the DP, costs, commits and maze run as Triton kernels; without Triton, and on the CPU, the same algorithm runs
  in torch (the maze in CPU processes). No incremental mode (`previous=` stays the evaluation router's). On 177 zoo
  designs against the evaluation router: overflow 0 on 156 (it: 12), total 3D overflow 6.82M against 9.63M, 7.9%
  fewer vias, wirelength +0.15% (geomean; ISPD 2015 +3.8%, the maze detours), about the same time (0.98x geomean;
  ISPD 2015 4.6x, where the maze runs) and 1.36x peak GPU memory (docs/validation/global_routing.md). On the 14 ORFS
  placements no overflow (the evaluation router: up to 378), vias within -2.2 / +2.2% of OpenROAD's, wirelength
  within -1.4 / +0.3%. It is not timing-driven: WNS is better on 85, the same on 18 and worse on 31 of 134 timed
  designs; on asap7 jpeg_x20 -13.1 ns against -5.9 ns (its 20-way `ena` input net runs on the low layers: 9.0 ns of
  wire delay against 2.8 ns), on ICCAD 2025 ariane -44 ps against -28 ps (a timing-driven cugr, `timing=True`, is
  planned for 1.2).
  Its maze stage runs up to 16 rounds of 64 hashed batches while they lower the overflow: it stops after 4 without a new
  lowest (`maze_stall`), 3 that never went below the overflow before them (`maze_patience`), or once a round brings no
  new lowest and the time since the last lowest exceeds `maze_slack` (2) x the time up to it: each round widens the
  window 4x, so on designs the maze cannot repair the rounds grew to hours (ICCAD 2015 superblue18: over 2.5 h -> 962 s,
  overflow 1.29M against the evaluation router's 1.71M; Attar's netcard_fast placement 1,722 -> 945 s, same routes).
  `maze_time=` caps the maze stage's seconds (default: no cap).
- `attar.rules.routing.capacity` (the capacities of both): below 4M standard-cell shapes (`GPU_SHAPES`) on the CPU
  as before (a second or two, no GPU memory: `d.global_route()`'s peak GPU memory is 1.0.13's); above, on a CUDA
  design, on the GPU in batches of 1M shapes (`GPU_CHUNK`; each rectangle keeps its place in the order, each edge's
  blocked intervals are merged whole), a macro's OBS shapes as arrays: the same capacities, bit for bit. ISPD 2019
  test6-10 (12-61M shapes) on a GB10: 12-36 s -> 3.5-6.4 s at 1.2-1.5 GB (all at once would take 6-15 GB; test10
  overflowed a 12 GB GPU). `capacity(chunk=)`: 0 numpy, -1 all at once, n batches of n shapes. Standard-cell
  pins from the IR's shapes are placed on the GPU from 1M pins, also bit for bit (test10 1.8 -> 1.0 s).
- cugr on older Triton (review of #4, on an RTX 3080 Ti with torch 2.4.1 / Triton 3.0.0): the GPU maze's kernels use
  blocks of at least 32 (a warp): with 16-wide blocks on Triton 3.0 the trace-back's threads disagreed and a launch
  never returned. Same routes on newer Triton; below Triton 3.0 cugr takes its torch / CPU paths. The maze's host
  sweep loop is capped (an error, not a hang); the Triton DP's candidate index is 32-bit (`zk` >= 127 wrapped in 8
  bits); `_trees` with no net spanning two gcells no longer raises; `rrr_batching` other than `'hash'` / `'boxes'`
  raises; `maze_time` is also checked between the maze's negotiation rounds; `stats['restores']` counts returns to
  the lowest-overflow state. Tests: a congested gcd (rip-up, Z candidates, maze, restore) for the Triton-vs-torch
  DP, determinism, CPU and both mazes.
- Large GPU-to-host copies in timer setup, global routing (both engines) and the PDN pin-access repair after
  legalization go through `attar._d2h.numpy`, which touches the host pages before the copy. On a GB10 (unified memory) a
  copy into never-touched pageable memory runs at about 100 MB/s: on superblue7 the first `d.timing()` spent 2-2.4 s and
  `d.global_route()` 3.4-3.7 s in such copies, now 0.05 s each (the first timing on large designs about 16% faster: 14.5
  s -> 12.2 s; routing 66 s -> 64 s); cugr's copies (ISPD 2019 test10: 4 s for 450 MB) too. Results are bit for bit the
  same.
- The Liberty reader returns `res_unit_kohm` (`pulling_resistance_unit`; 1 when absent), and library units carry
  `res_kohm`; RC script resistances are scaled by it.

## 1.0.13

**Upgrading.** `Evaluator.legality()['legal']` can now be `None`: every rule Attar checks holds, but the design states
placement rules it does not check, so the placement's legality is unknown. Code that needs Attar's own verdict reads
the new `legal_checked`; `unchecked` lists the other rules. Designs with none of them (224 of the 262 in the zoo) are
unchanged.

Changes
- Placement rules Attar does not check are named, not passed over (`attar.rules.scope`): cell edge spacing
  (`LEF58_CELLEDGESPACINGTABLE` with `LEF58_EDGETYPE` masters), cells larger than their SIZE box (OBS on an `OVERLAP`
  layer reaching past it), row types (cells bound to a site whose rows cover only some row positions, as
  half-row-extended cells' `_UP` / `_DN` rows), hard placement blockages (soft and partial ones bind nothing), fence
  regions (guides bind nothing), and cell heights that are not a whole number of rows. Distillation writes the LEF /
  DEF ones to the manifest (`rules_not_checked`); for IRs distilled before, fence regions come from `not_stored` and
  hard blockages from the frame DEF; cell heights are checked on the IR.
- `legality()` adds `legal_checked` and `unchecked`; `legal` is `None` when only unchecked rules stand between the
  placement and a verdict. `d.status()` shows the rules (❓ rules) and the placement's legality, checked when it is
  called; `d.plot()`'s badge reads "legality unknown"; `naive.place` prints it; `naive.legalize` and
  `naive.detailed_place` warn once per design that they keep only the rules Attar checks (their own pre- and
  post-conditions use `legal_checked`).
- On a half-row-extended benchmark (ASAP7 with `_UP` / `_DN` cells), `d.place()` used to report legal while
  67% of the `_UP` / `_DN` cells sat on the wrong row type, 988 of 1007 extensions overlapped another cell and 1041
  pairs broke the edge spacing; it now reports legality unknown and names the three rules.
- In the zoo: the fence regions and hard blockages of 11 ISPD 2015 designs and ispd19_test5, and the soft blocks of
  the 26 IBM-HB+ designs (heights off the row grid), now report legality unknown.
- README: "Why Attar" is four cards, each measure's accuracy against the tool it stands in for and its speed
  (global routing, timing on placement parasitics, timing on global routes, power); the gallery shows a setup-slack
  map; the roadmap lists what is done and what is not yet. `tools/bench_loop_vs_openroad.py` measures the loops
  behind the timing-on-routes and power speedups (docs/validation/speed_vs_openroad.md).
- Colab notebooks pin 1.0.13.
## 1.0.12

No change to the package's code: this release carries the README and the Colab notebooks as they are now to PyPI.

Changes
- The Colab notebooks show the baselines their papers compare against, in the same run, and end with each paper's
  claims next to our full reproduction and the run itself, plus a verdict.
- `p11_attar_superblue18.ipynb` places superblue18 four ways in one run (wirelength only, net weights by slack,
  DATE 2025's pin pairs, P11) and checks both papers' claims; `date25_attar_superblue18.ipynb` is gone (its method is
  section 2 there).
- LATTE (now on aes) and SROA start from Attar's own placement; no embedded DREAMPlace or ABCDPlace placements. Their
  tables say what that changes against the papers' DREAMPlace start.
- Figures restyled, one palette fixed per method across the notebooks.

## 1.0.11

**Upgrading.** The global router's pins and trees are now OpenROAD's; it reads the pins' shapes from the zoo's
routing fact (`rm_pin`, on the Hub since this release). Designs downloaded before it keep working and route from the
pins' centers as before; `attar.fetch(<names or suites>, force=True)` downloads them again with the shapes.
`d.global_route()` results change (see Changes); placement, timing and every other result are unchanged.

Changes
- Global routing builds each net's tree as OpenROAD's global router does, the same trees on every net checked
  (367,197 nets of 14 ORFS designs against `stt::report_pd_tree` on grt's input; `orfs_runs/tree_check`):
  - Pins: grt's pin model (`GlobalRouter::findOnGridPositions` without access points, `computePinPositionOnGrid`):
    the most common gcell of the pin's connection-layer shapes' middles, moved to a single track it overlaps; the
    connection layer is the highest shape layer in the routing range; IO pins from the frame DEF's ports (or the
    shapes an export writes for Attar's own IO placement). Equal to OpenROAD's `write_pin_locations` for all 1.73M
    pins of those designs; before, 1.6-3% of pins sat in another gcell (the center of the pin's box), changing the
    input of 5-9% of the nets. `attar.route.groutes.pins_from_ir_shapes`, on the CPU: 0.4 s for cva6's 421k pins, 3.2 s for
    superblue1's 3.8M.
  - Trees: Prim-Dijkstra with alpha 0.3 (stt's default; it was 0), rooted at the driver (was the first pin), over the
    pins as `findFastRoutePins` passes them: instance pins then IO pins, deduplicated by gcell and connection layer
    (was by gcell), unsorted.
  - Effect on `tools/validate_router.py` (7 designs, the same zoo before and after): mean |WL error| vs OpenROAD
    1.12% -> 0.52%, per-net p90 error 8-13% -> 3-9%, mean |WNS - OpenROAD's| 8.0 -> 1.0 ps (nangate45 ibex
    -8.6 -> 29.8 ps vs 29.6). Endpoint slack MAE better on 6 designs, worse on tinyRocket (4.8 -> 11.5 ps): the
    2D stage and layer assignment after the trees are still not FastRoute's. Ranking placements as OpenROAD's router
    does (`tools/rank_router.py`, 147 pairs, the same placements and OpenROAD routes): pairs under 1% apart 90.9% ->
    95.5%, all pairs 1% or more apart still 100%; wirelength -2.4% to +0.5% of OpenROAD's (was 0.5-3.6% below).
  - Not modeled: FastRoute's FLUTE fallback where stt's `checkTree` rejects a Prim-Dijkstra tree. The router counts
    such nets (`stats['trees_flute']`): none on the 14 designs.
- `steiner_big.pd_edges(..., sort=False)` keeps the points in the given order (global routing) instead of sorting
  them as estimate-parasitics does; `check=True` also returns stt's `checkTree` verdict per net.
- The routing fact records each pin shape's master pin (`rm_pin`) and the LEF reader each shape's pin name.
- Code structure, no result changes (a golden snapshot of loading, metrics, timing, DRV, power, routing, export,
  placement, CTS and floorplanning on 6 designs is identical on the CPU and the GPU):
  - `attar/timing/sta.py` (3,173 lines) is split into the timer's parts: `tables.py`, `clocks.py`, `graph.py`,
    `wires.py`, `prepare.py`, `propagate.py`, `result.py`; `Timer` is assembled from them and `sta.py` still
    exports every name.
  - Shared helpers for code that was repeated: `attar/orient.py` (orientations and OpenROAD's transforms),
    `attar/cbuild.py` (the C++ helpers' build; cached libraries are reused), `kernels.expand`,
    `rowops.nearest_row`, `rules.routing.grt_tracks`; one release path for the timers and one name cache in
    `Design`; `global_route` and its incremental path share their stages.
  - Code nothing reached is gone (the per-op Triton kernels, `Grid.integrate`, `deffile.write_placement`, unused
    parameters), and docstrings that no longer matched the code are rewritten.
- Docs: `docs/overview.md` (what is supported, how exact, how fast, what is not done, on one page, every number
  linked to its validation page); `features.md` and the READMEs keep only numbers the validation pages hold;
  `api.md` covers `TimingResult` attributes, DRV / power results, the router's arguments and stats; `examples/README.md`.
  The internal product spec left the public docs.

Fixes
- `Design.pin_names()` / `pin_index()` failed on designs without pin names (Bookshelf, YAL, GSRC blocks: TypeError);
  their pins are now named `instance/k`, the cell's k-th pin.
- `set_min_delay`, and `set_max_delay` without both `-from` and `-to`, were dropped silently: they are not modeled,
  and now listed in `TimingResult.limitations` (`summary()['exact']` False). No zoo design has one.
- Looking a cell up by name in sizing (`d.equivalents`, `d.resize`) missed cells a netlist edit had added.
- The Prim-Dijkstra port's spanning tree popped the smallest (weight, parent, node) key, but OpenROAD's boost
  mutable heap only sifts an entry up when a neighbor lowers or ties its weight with a new parent: on a tie with a
  larger parent id the heap is no longer ordered and pops another node. Now the same heap. It changed 0.1% of the
  global router's trees (integer gcells tie often) and none of the timer's estimate-parasitics trees on the designs
  checked (dbu coordinates rarely tie).
- `d.place()` / `naive.global_place` twice on the same Design gave another placement for the same seed, even with
  `deterministic=True`: the second global placement started from the orientations and pin offsets the first
  legalizer had flipped (rail parity, PDN mirroring). Global placement now puts the cells it places back in the
  orientation they were distilled with (`Design.reset_orient`). A first placement after `attar.load` is unchanged.
  Found by a 465-run study of timing-driven placement that looped over seeds on one Design.
- A timing callback inside `global_place(deterministic=True)` failed on designs with latches (nangate45/ibex:
  `CUDA error: operation not permitted when stream is capturing`): under torch's deterministic flag, scatters in
  the timer switch to sorting versions that a CUDA graph cannot capture. The timer, which has no float atomics,
  now captures its graph with the flag off (`kernels.deterministic_off`); its results are the same bits.

## 1.0.10

**Upgrading.** Nothing to do: the zoo is unchanged. GPU timing results can differ from 1.0.9's in the last bits
(under 1e-4 ps on aes), because the float64 GPU kernels now use OpenSTA's double constants (see Fixes); the CPU
and the GPU timer now give the same bits.

New
- Incremental re-timing on the GPU (`attar.timing.incremental`): after cells move, `d.timing()` re-times only the
  cone of the nets whose parasitics changed, as OpenSTA's incremental search: the drivers of those nets, then only
  the arcs whose input arrival or slew changed, level by level, until nothing changes. Each recomputed pin takes
  every arc into it with the same kernels as a full run, so the result is bit for bit a full run's (tested on
  ASAP7, Nangate45, NS3K, ICCAD 2015 and 2025 designs). The timer keeps the average time of both kinds of run and
  uses the faster one. Moving 1 / 10 / 100 cells of jpeg_x20 (1.05M cells, RTX 4090): 54-67 / 78-82 / 92 ms
  instead of 490 ms; superblue18 27-51 / 65-78 / 143-169 ms instead of 292 ms. Small designs, the CPU, latch time
  borrowing, pin clock latencies, global-routing parasitics, a resize and changes on a propagated clock network
  run in full as before.
- The timer follows netlist edits in place (`attar.timing.inplace`), as OpenSTA updates its graph instead of
  building it again: after `d.edit()` (`insert_buffer`, `clone`, `remove_cell`, `move`, ...) or `d.debuffer()`, the
  pin-indexed arrays follow the new pin numbers, the new cells' arcs join the graph, levels and stages are made
  again, and the last run's arrivals are kept, so the next `d.timing()` re-times only the cone of the edited nets.
  The result is a new timer's bit for bit (tested on ASAP7, NS3K, ICCAD 2015 and 2025 designs, up to jpeg_x20).
  One buffer inserted on jpeg_x20: 1.3-1.7 s for the edit and 65-70 ms for the timing, instead of a 9-10 s
  rebuild and a 2.3 s first run. Edits on a clock network, a constant net, a net an input port drives, latches, pin clock
  latencies, combinational loops or global-routing parasitics still rebuild the timer (`d._timer_edit` says why).
- Building a timer: its stages, levels and reachability are made on the device (jpeg_x20: 5-6 s instead of 9-10 s).
- The incremental re-timing sweeps small cones on the CPU (`attar/timing/csrc/inc.cpp`): a worklist of driver pins
  in level order, OpenSTA's search order, with a C++ twin of the GPU kernels that gives the same bits; the timer's
  state is mirrored on the host and the recomputed rows are copied back. Cones over 10,000 arcs (or 5% of the
  design) go to the GPU sweep as before. jpeg_x20, one cell moved: the sweep takes 4-6 ms instead of 21-34 ms, the
  whole `d.timing()` about 25 ms instead of 55-65 ms.
- Netlist edits no longer rebuild the timer's levels (`attar.timing.inplace.update_light`, `attar.timing.cpu_inc`):
  on a timed GPU timer the CPU engine follows the edit under its own pin handles (the design renumbers its pins;
  the engine only remaps its handle maps), adds the new cells' arcs and the edited nets' loads, and gives each new
  driver a level key between its fanin and its readers, as OpenSTA updates its graph. The levels and stages are
  dropped and rebuilt only when something reads them (required times, `graph()`, `stages()`) or a run is too
  large for the CPU (over a fifth of the arcs); once the levels are read between edits, later edits keep them up
  to date instead. jpeg_x20, one buffer inserted: the edit takes 130-150 ms and the next `d.timing()` 27-30 ms
  (was 1.3-1.7 s and 65-70 ms; 9-10 s and 2.3 s before in-place edits); the first edit after a full run also
  builds the engine (about 2 s). Every result is a new timer's bit for bit (tested on aes, NS3K aes, jpeg_x20:
  buffers, clones, removed buffers, cells moved between edits). Propagated clocks (CRPR) still take the full
  in-place update.
- The CPU and the GPU timer give the same bits: the C++ delay calculation keeps the driver waveform in float64
  between an arc and its loads, as the GPU kernels do, and the PyTorch reference, the C++ and the Triton kernels
  agree bit for bit (tested).

Fixes
- The driver loads of a timing run (`arrivals().load`, read by `d.drv()` and `d.power()`) are summed in a fixed
  order on the GPU; CUDA's atomic adds made their last bits differ from run to run. They are summed when read.
- `Design.resize` kept the incremental re-timing's copies of the old Liberty arcs: after the full run that follows
  a resize, a cone re-timing used the old cells' tables. They are made again.
- Netlist edits on large designs: `Edit.apply` moves the pin arrays by slices (the stable sort by net moves blocks)
  and updates the manifest's pin direction counts from what changed; timing.json is read once per design.
- The GPU delay kernels in float64 used float32 values of OpenSTA's constants (1.4, 0.01, 1e-3, ...: Triton reads a
  float literal as float32) and float32 differences of table axis values, and contracted multiply-adds into FMAs;
  they now use the double constants and separate operations, as OpenSTA on x86. GPU arrivals change in the last
  bits (under 1e-4 ps on aes).

## 1.0.9

**Upgrading.** Nothing to do: results are the same as 1.0.8's and the zoo is unchanged.

New
- `TimingResult.stages()`: the level schedule of the last timing run, with the delays the timer computed. Stages
  come in run order: the ideal clocks' launch arcs, then one stage per level. Each holds its cell arcs (Liberty arc,
  pins, transitions, whether searched or a latch D -> Q arc), the wire arcs leaving them, and the gate and wire
  delays of both analyses. The arrivals of `arrivals(per_tag=True)` follow from them exactly (tested on CPU and
  GPU). With it, the LATTE notebook reads no private timer fields.

Fixes
- The GPU timer's first-compile notice asks Triton where its kernel cache is, so it honours `TRITON_CACHE_DIR`.
  Before, it checked Triton's default folder only and printed the notice on every run with the variable set,
  though the kernels were cached. (Attar itself still reads no environment variable.)
- Tests: `test_examples` and `test_paths` read UTF-8 explicitly, so the suite passes under a non-UTF-8 locale.

Docs
- The docs are about half as long: one line per call in api.md, no tables repeated across pages, and a
  summary table of every validation in docs/validation/README.md. Earlier CHANGELOG entries are condensed.

## 1.0.8

**Upgrading.** Refresh the zoo designs downloaded by an older attar in five suites:
`attar.fetch('after_fp/ispd2015', 'after_fp/ispd2018', 'after_fp/ispd2019', 'after_fp/iccad2025', 'after_fp/orfs_asap7',
'before_fp/orfs_asap7', force=True)`. Their layer widths were misread (fixes below), and ISPD 2018/2019 now route
from metal1. Without the refresh, `pin_access` leaves out the misread layers with a warning, and placement behaves
as in 1.0.7.

On NS3K designs, legalization and detailed placement now keep signal pins reachable past the PDN. The placements
differ (HPWL +0.01-0.24%), and `pin_access=False` gives 1.0.7's. ASAP7 and Nangate45 placements are bit for bit
1.0.7's. Global routing changes on ISPD 2018/2019 only (metal1). Timing is unchanged.

New
- `Evaluator.pin_access` (metric `'pin_access'`, facts `pdn` and `tracks`): the signal pins the router cannot reach
  past the PDN. Each track of the layer above that crosses a pin is an access point; the via lands a square of the
  layer width on both layers; a pin is blocked when every landing comes closer than the layer spacing to PG metal
  (Euclidean); pins below the lowest signal routing layer only (a pin on a routing layer can be left along it).
  Geometry comes from the IR alone (layer directions, widths, spacings, every DEF TRACKS pattern), so
  it runs on any PDK: 0.2 s on 62k cells, 2.6 s on bp_quad (1.18M cells, GPU). On 988 routed Innovus runs of
  i3dPDK_NS3K (pa_pdn) the blocked pins are exactly the pins with a signal-to-PG M1/M2 DRV (156,665 of 156,665,
  no others). OpenROAD dpl's PDN rule (`legality()['pdn_blocked']`, `plot(tiles='pin_access')`) is unchanged;
  on those runs it flags 66 cells, 23 of them failing: a single-access M1 pin one M1 spacing from a PG via is
  legal, but its M2 landing is 0.040 um from the via's M2 pad (M2 spacing 0.048). Signal-to-signal DRVs (58% of
  the M2 markers there) are not modelled.
- `tools/validate_pin_access.py` reproduces that check from the pa_pdn archive; the tables are in
  `docs/validation/pin_access.md`.
- `plot(tiles='unreachable_pins')`: those pins per tile. The README gallery shows them on ariane136 legalized with
  dpl's PDN rule only (1,254 pins); the roadmap marks blocked pin checking done.

Changed
- `naive.legalize` and `naive.detailed_place` keep signal pins reachable (`pin_access=True`, the default, with facts
  `pdn` and `tracks`): the PDN-aware row DP counts a pin the router cannot reach like a pin on a blockage, the
  in-place mirroring of multi-row cells clears them too, and the detailed placer rejects moves that make one
  unreachable.
  NS3K u80, from the same global placement: unreachable pins 66 -> 0 (aes), 603 -> 0 (jpeg), 1,235 -> 0
  (ariane136), 4,360 -> 4 (bp_quad); HPWL +0.01-0.24%; the PDN step of legalization +0.2-0.6 s (bp_quad +2 s),
  detailed placement +1.5 s on 60k cells (bp_quad +4 s). Where no pin can be blocked (no pin layer below the lowest
  routing layer), nothing is checked and nothing costs more.
  ASAP7 and Nangate45: the same placements as before (no pin is unreachable there; a strip test skips every
  pin), at most +0.4 s. Legality is still OpenROAD dpl's; `pin_access=False` gives 1.0.7's placements.

Fixes
- LEF reader: a layer's width was taken from the last line starting with WIDTH, which in a SPACINGTABLE is a table
  row (ISPD 2015/2018/2019: 4.1 um for a 0.1 um wire; ASAP7: 1-12 um for M8, M9, Pad). Only a one-value WIDTH
  statement counts now. The width went into the tech profile (`layer_width`), used by DEF export and now by
  `pin_access`; the zoo's 73 IRs concerned (ispd2015, ispd2018, ispd2019, iccad2025, orfs_asap7) were rewritten
  from their LEFs. `pin_access` leaves out pins on layers whose width exceeds the pitch, with a warning, so an IR
  distilled before this fix does not stall the detailed placer.
- Zoo: the ISPD 2018 and 2019 designs route from metal1 (the contests route on every metal layer; their guides use
  metal1), not from metal2 (a default). Their pins are then never unreachable for `pin_access` (ispd19_test4 had
  28k at +0.86% HPWL). Global routing there: wirelength within 0.1%, half the vias on ispd19_test4, overflow
  slightly lower.

## 1.0.7

**Upgrading.** Nothing to do. Two fixes found while reproducing SROA (ICCAD 2025) on Attar: detailed placement no
longer runs out of memory on designs with long PG stripes, and incremental legalization no longer takes many
minutes when a few cells are far from free space. Results are the same as 1.0.6's except where noted below (the
legalizer on designs with PDN pin blockages, and incremental legalization where windows used to grow). Timing,
routing and the zoo are unchanged.

Fixes
- `naive.detailed_place` ran out of memory on designs with long PG stripes over the pin layers (ispd19_test4: OOM
  on a 24 GB GPU and at 98 GB on the CPU); it now takes 3.6 s and 1.2 GB there (GPU; CPU 7 s, 1.7 GB). Two causes:
  - the PDN pin-blockage index (`attar.rules.pdn.Index`) sized its bins by the largest blockage, so a stripe a whole
    chip high made every bin the whole chip and every query a scan of all the blockages. Bins are now small and a
    blockage is listed in every bin it covers; queries run in slices of bounded memory;
  - global and vertical swap checked the PDN for every candidate move; now only for the moves that gain.
  Results are unchanged where it ran before (test1, iccad2025 aes: bit for bit).
- The same index missed blockages under the middle of a query box larger than two bins. Pin boxes were never that
  large, but the legalizer's "cells near the PDN" filter (a cell grown by its shift range) was: on NS3K aes it found
  2,294 of 5,533 such cells, and the cells it missed were left to the final PDN repair. The legalizer's output can
  therefore change slightly on designs with pin blockages (NS3K aes: 6 cells; still legal, same HPWL).
- `naive.legalize(incremental=True)` took 1,250 s (RTX 4090) to put back the 2,038 cells ABCDPlace leaves outside
  the rows of ispd19_test8; now 15 s (RTX 3080 Ti). When any cell saw no free spot in its window, every cell's
  window doubled, so the few cells far from free space made all the others search hundreds of rows by thousands
  of sites, a few cells at a time (544 rounds, as they compete for the same spots). Now each cell keeps its own
  window; a single-row cell that sees no free spot in its first window looks at every row at once, from the free
  runs of each row (exact: the same distance as a dense search over the whole chip); a taller cell doubles its own
  window. Placements that only need nearby spots are unchanged in speed (ispd19_test8 with 1 % of the cells moved
  up to 100 um: 0.4 -> 0.3 s); where the window used to grow, the cells can land on different spots
  (test4 repair: 6-9 cells differ, HPWL within 0.001 %). Full legalization does not use this step unless a cell
  does not fit its class (ispd19 test1 / test8, ASAP7 aes, NS3K ariane133: bit for bit).

## 1.0.6

**Upgrading.** Nothing to do: results are the same as 1.0.5's (timing bit for bit), only faster when a design is
timed or routed again after a change. `d.global_route(previous=routes)` is new and opt-in. The zoo is unchanged.

Errors
- A CUDA out-of-memory error in `d.timing`, `d.place`, `d.global_route`, `d.drv`, `d.power`, `naive.global_place`,
  `naive.legalize` or `naive.detailed_place` says which step ran out on which design, how much of the GPU was free and
  held by other processes, and the ways out (free memory, a larger GPU, `device='cpu'`): `attar.gpu.GPUOutOfMemory`,
  still a `torch.cuda.OutOfMemoryError`.

Timing
- Timing with global-route parasitics (`d.timing(routes=...)`) is 9-17x faster on large designs, with bit-identical
  results: netcard_fast (300k cells) 67 -> 3.8 s per call (83 -> 10 s the first time), superblue18 88 -> 8.8 s.
  `attar.timing.grpar.reduce` went over every node once per tree depth (thousands of gcell-long nodes deep), now once
  per node on the breadth-first order's depth runs; `grpar.build` sorts its node keys as packed int64 instead of
  structured records.
- Re-timing recomputes only the parasitics that changed, bit for bit as a new timer would:
  - placement parasitics: `d.timing()` redoes the Steiner trees and their RC of the nets with a pin that moved or
    changed (a resize) since the last call, up to 30 % of the nets (`Timer.INCREMENTAL_WIRES`), else all; the wires
    now run before the CUDA graph's replay. netcard_fast 352 -> 222-251 ms per call, superblue18 590 -> 277-317 ms
    (nothing moved / 0.1-1 % of the cells moved);
  - global-routing parasitics: `d.timing(routes=other)` keeps its timer and rebuilds and reduces only the nets whose
    route or pins changed (`Timer.set_routes`, `grpar.net_signatures`). netcard_fast after 1 % of the cells moved
    and a new route: 11 -> 5 s; superblue18: 19 -> 12 s. A new route changes 30-47 % of the nets' routes there.
  - Timing again on the same routes no longer reduces them again (its cache key was a temporary tensor's address):
    netcard_fast 3.8 -> 0.45 s.

Routing
- Incremental global routing: `d.global_route(previous=routes)` routes again only the nets with a pin in another
  gcell or on another layer since `routes`, against the other nets' routes, which stay as they were through the
  negotiation and the layer assignment (as OpenROAD's `grt -incremental`); more than 30 % of the nets changed
  (`max_changed`), or other parameters: a full route. Not what a full route gives (the other nets do not make room):
  after 1 % of the cells moved, overflow ends a little higher (netcard_fast: 2D 5 against 0, 3D +10 %), timing about
  the same. The unchanged nets keep their segments bit for bit, so `d.timing(routes=new)` then redoes only the
  rerouted nets' parasitics. superblue18: 16-25 s -> 4.6-4.8 s for a new route after 0.1-1 % of the cells moved,
  timing 3.5 s; netcard_fast after 0.1 %: 12 -> 3.6 s (after 1 % about as long as a full route: its new branches
  need as many negotiation rounds). A full route is unchanged (the same segments).
- `d.global_route()` on designs whose tech stops at four routing layers (ICCAD 2015 superblue18: metal1-4)
  failed choosing the IO pins' layers (`export.pin_layers` looked for a horizontal layer above the third only); it
  now takes the highest horizontal layer with a vertical one above.

Examples
- The Colab notebooks are in English and walk through their methods step by step, each piece in its own cell with
  its explanation. `p11_attar_superblue18.ipynb` (the DAC 2026 net-pin weighting) and `date25_attar_superblue18.ipynb`
  (DATE 2025's pin-pair weighting) are independent of each other. Their DATE25 pin pairs are updated at every timing
  update: the code they came from kept the pairs of the first update only, which made DATE25 end at TNS -5.3e6 or,
  more often, -8.2e6 to -9.0e6 on superblue18; updated, it ends near -3.45e6, and P11 near -2.59e6.
  `latte_on_attar.ipynb` splits LATTE into its differentiable timer, the independent sets, the set optimizer and the
  round loop, with a check that the timer equals the exact one at the anchor; its results are unchanged. The README
  lists the notebooks without a runtime column.

Docs
- docs/features.md: the global placer's gap to DREAMPlace in a timing-driven loop is withdrawn. It came from a
  DATE'25 port that, by a bug, kept its first pin pairs; fixed, the port's TNS on the 8 superblue designs is 0.93x
  DATE25-TDP's own (Attar-timed). The wirelength-only gap stays.

## 1.0.5

**Upgrading.** `naive.legalize` uses Abacus by default (needs g++; `method='columns'` gives 1.0.4's legalizer), so
placements differ, mostly with less displacement and HPWL. For hold on Early delays, fetch the ICCAD 2015 designs
again: `attar.fetch('after_fp/iccad2015', force=True)`.

- Abacus legalization in C++: cells left on macros go to the nearest free space (superblue18: HPWL +10.13% ->
  +2.74%, max displacement 3062 -> 317 um).
- Net weights changed during global placement reach the placer (the 1.0.4 callback had no effect);
  `precond='net_weight'`; `callback(it, pos, info)`; `global_place(deterministic=True)`; `d.hpwl(weighted=False)`.
- Early libraries for the min analysis (`library_min`), as OpenSTA `read_liberty -min`: superblue hold MAE
  0.11-0.21 ps (52-78 ps before).
- The timer's data for research code: `graph()`, `library()`, `arrivals()`, `endpoint_required()`,
  `parasitics()`, `trees()`, with `TIMING_DATA_VERSION`.
- Pin clock latencies on ideal clocks modeled; `clock_arrivals()` fixed on ideal clocks; `limitations` and
  `summary()['exact']`; constraints editable in memory (`timing_settings`, `set_timing`, `ideal_clocks`).
- `d.pin_names`, `pin_index`, `cell_index`; `d.read_placement`, `d.set_positions`.
- Four Colab notebooks in `examples/colab/`.
- Global router: IndexError on grids wider than tall fixed.

## 1.0.4

**Upgrading.** The zoo's timing data changed (ICCAD 2025 distilled again, library bundles rebuilt): fetch the
suites you time again, e.g. `attar.fetch('after_fp/iccad2025', force=True)`.

- Timing equals the ICCAD 2025 contest evaluation on all 13 designs (TNS / WNS within 0.01%, power within 0.06%):
  tie cells, `set_input_transition -min`, loop breaking, latches, wire-delay merging and recovery / removal checks
  ported from OpenSTA.
- `TimingResult.critical_paths()`: the worst path into many endpoints at once; `path()` 20-100x faster.
- C++ helpers use PyTorch's thread count (CPU timing up to 24x faster); `d.power()` 10-20x faster with less memory.
- `naive.global_place(extra=..., callback=...)`: hooks for research objectives.

## 1.0.3

**Upgrading.** New suites `after_fp/iccad2015` and `before_fp/orfs_nangate45`. The routing fact gained Nangate45's
layer adjustments and via resistances: fetch older designs again (`force=True`) for global routing on Nangate45.

- `d.global_route()`: a GPU global router on OpenROAD's grid, 16-41x faster; `d.timing(routes=...)`:
  global-routing parasitics equal to OpenROAD's SPEF.
- `naive.legalize` incremental mode; `naive.detailed_place` (OpenROAD dpo's moves, batched);
  `Evaluator.displacement`, `legality(per_cell=True)`.
- CPU timing in C++ (superblue18: over an hour -> 12-26 s per run); `d.resize()` updates the timer in place.
- DEF reader: decimal coordinates.

## 1.0.2

**Upgrading.** Libraries now carry design-rule limits and power data: `attar.fetch(<suite>, force=True)`.

- `d.drv()`, `d.power()`, propagated clocks with CRPR, `naive.cts`, `attar.fetch(force=True)`.

## 1.0.1

- The README demo as a Colab notebook; `d.plot()` no longer hides a notebook's own plots.

## 1.0.0

The first release on PyPI (`pip install attar`): 246 designs in 22 suites on the
[Attar zoo](https://huggingface.co/datasets/RayChang987/attar-zoo); readers for LEF/DEF, Bookshelf, YAL and GSRC
blocks; exact HPWL, legality, RUDY, global-routing overflow and GPU static timing; `attar.naive` engines; netlist
edits, gate sizing and DEF export. The top-level API (`attar.load`, `zoo`, `fetch`, `distill`, `Design`,
`Evaluator`, `attar.naive`) is what 1.x keeps stable.
