# Engines and evaluators

What Attar does to a design and how it measures one. [api.md](api.md) lists the arguments; [overview.md](overview.md)
puts it on one page with the speed numbers.

## Engines

The engines (`attar.algo`) give complete, legal results to start from and to compare against; their parameters are
function arguments with chosen defaults. Each checks the facts it needs and writes its answer back into the design
(global routing returns its routes). The table also lists the design's own methods: sizing, netlist edits, and
`d.global_route()`, which without `engine=` is the OpenROAD-aligned router of `attar.eval.route`.

| Engine | Mode | Call | What it does |
| --- | --- | --- | --- |
| **Die sizing** | `before_fp` | `algo.make_die` | die and rows for a target utilization and aspect ratio, on the design's site grid |
| **IO placement** | `before_fp` | `algo.place_io` | IO pins on the die boundary, net-aware once cells are placed |
| **Macro placement** | `before_fp` | `algo.place_macros` | mixed-size global placement, then macros legalized on their pin-track grid with a halo (constraint graphs + LP by default) |
| **Packing** | `before_fp` | `algo.place_macros(packing=True)` | block-level designs: B*-tree packing, annealed into the core |
| **Global placement** | both | `algo.global_place` | electrostatic (ePlace / DREAMPlace style: DCT Poisson, Nesterov, CUDA graphs); `routability=True` inflates cells; `extra=` and `callback=` hooks; `deterministic=True` repeats bit for bit on the GPU |
| **Legalization** | `after_fp` | `algo.legalize` | Abacus (C++) or batched columns; multi-row-height cells, rail parity, signal pins clear of the PDN and reachable past it; incremental with `cells=`, as OpenROAD's `dpl -incremental` |
| **Detailed placement** | `after_fp` | `algo.detailed_place` | ports of OpenROAD dpo's global swap, vertical swap, reordering and flipping, batched on any device; stays legal |
| **Clock tree synthesis** | `after_fp` | `algo.cts` | buffered clock trees balanced on the propagated-clock timer; against TritonCTS on 4 designs: 1.4-2.7x less spread, 2.3-3.8x less clock power ([table](validation/drv_power_cts.md#clock-tree-synthesis-attaralgocts)) |
| **Global routing** | `after_fp` | `d.global_route()` | OpenROAD's gcell grid, capacities, pins and Steiner trees; pattern routing with negotiated rip-up, chunked layer assignment; `previous=routes` reroutes only the nets that moved |
| **Global routing engine** | `after_fp` | `d.global_route(engine='cugr')`, `algo.global_route` | cugr: CUGR-style 3D routing on the same grid, capacities, pins and trees (layer DP over L / Z paths, negotiated rip-up and reroute, maze stage); on 177 zoo designs overflow 0 on 156 (the OpenROAD-aligned router: 12), 7.9% fewer vias ([zoo table](validation/global_routing.md#cugr-against-the-evaluation-router-on-the-zoo)) |
| **cugr reselect** | `after_fp` | `d.global_route(engine='cugr', reselect=8)`, `algo.cugr_reselect` | after cugr's maze, the nets over overflowing edges re-choose one route each jointly among maze candidates (a relaxation as DGR's), accepted only where the exact overflow drops and, by default, never at more wirelength or vias (`reselect_kw={'tol': None}` drops that guard: then more of both, on edit_dist_a +13% wirelength and +14% vias); off by default; of the 15 zoo designs with overflow 4 are unchanged, the others have 2% to 65% less (means of 3 seeds, [table](validation/global_routing.md)) |
| **Hotspot repair** | `after_fp` | `d.global_route(engine='cugr', hotspot=True)`, `algo.hotspot.repair` | after routing, the overflowing gcell edges grouped into regions and each region's nets re-chosen by an integer program (HiGHS) over negotiated candidate trees: never more overflow, and a region changes only when it gets better (overflow, then vias and wire); deterministic by default (node-limited programs, column generation on small repairs only (`cg_pieces`); `work_budget` bounds the rounds; `work_limit=None, region_time=T`: wall-clock mode); also after the pattern engine (`d.global_route(hotspot=True)`); on any router's routes; off by default ([api](api.md)) |
| **Timing-driven global routing** | `after_fp` | `d.global_route(timing=True)`, `algo.tdgr.route` | cugr routed again with each critical net's wires and vias also costing their sinks' weighted Elmore delay; on 30 ORFS / ICCAD 2025 designs WNS x0.66 and TNS x0.61 of cugr's at +0.5% vias, no overflow, 2.3x cugr's time ([validation](validation/global_routing.md#timingtrue-timing-driven-gr-on-the-cugr-engine-attaralgotdgr)) |
| **Gate sizing** | `after_fp` | `d.resize`, `d.equivalents` | swap cells within their equivalence class (drive strength, threshold voltage), as OpenROAD's `replace_cell` |
| **Buffering and cloning** | `after_fp` | `d.edit()` | `insert_buffer`, `clone`, `add_cell`, `add_net`, `connect`, `move`, `remove_cell`, applied as one batch |
| **Debuffering** | `after_fp` | `d.debuffer()` | removes buffers and double inversions, as OpenROAD's `remove_buffers` |

## Evaluators

Each is compared with OpenROAD, OpenSTA or Innovus on the same netlist and placement; the tables are in
[validation/](validation/).

| Evaluator | Call | Compared with | Agreement |
| --- | --- | --- | --- |
| **HPWL** | `ev.hpwl` | OpenROAD; 23 ORFS designs up to 1.05M cells | within **0.00002%** ([table](validation/orfs_check.md)) |
| **Legality** | `ev.legality` | OpenROAD `check_placement`; 23 ORFS designs | the same verdict on all 23, and all 23 broken placements rejected ([table](validation/orfs_check.md)) |
| **Timing** | `d.timing()` | OpenSTA after `estimate_parasitics -placement`; 52 designs up to 1.93M cells | WNS error at most **0.00%** (21 ORFS, 13 ICCAD 2025), **0.01%** (10 NS3K), **0.33%** (8 superblue) ([table](validation/timing_routing.md)) |
| **Timing after sizing** | `d.resize` + `d.timing()` | OpenROAD `replace_cell` + OpenSTA; 16 designs | WNS error **0.00%**, TNS at most **0.04%** |
| **Timing after netlist edits** | `d.edit()`, `d.debuffer()` | OpenSTA on the exported DEF; 20 designs | WNS error at most **0.04%** (debuffer), **1.18%** (NS3K edits) |
| **Design rules** | `d.drv()` | OpenSTA `report_check_types`; 21 designs | the same violating pins ([table](validation/drv_power_cts.md)) |
| **Power** | `d.power()` | OpenSTA `report_power`; 20 designs, ICCAD 2025 scoring | total **0.00%** on every design, every instance equal; at most **0.06%** per component on ICCAD 2025 |
| **Propagated clocks and CRPR** | `d.propagate_clocks()`, `d.timing(crpr=...)` | OpenSTA on TritonCTS trees; 4 designs | setup slack MAE at most **0.03 ps** |
| **Global-routing parasitics** | `d.timing(routes=...)` | OpenSTA on OpenROAD's routes; 14 designs | wire R and C equal OpenROAD's SPEF ([table](validation/global_routing.md)) |
| **Global routing** | `d.global_route()` | OpenROAD `global_route`; 14 designs | pins and Steiner trees identical; wirelength within **0.9%**; WNS on the routes within 2 ps on 13 of 14; orders placements as OpenROAD does in **100%** of pairs 1% or more apart, **95.5%** of closer ones ([table](validation/global_routing.md#2-the-global-router-dglobal_route-attarevalrouteglobal_route)) |
| **Global routing overflow** | `d.gr_overflow()` | OpenROAD capacities and global route; 13 designs | capacities within **0.156%**; ranks designs as OpenROAD does (Spearman **0.966**) |
| **Pin access** | `ev.pin_access` | Innovus `verify_drc`; 988 routed NS3K runs | blocked pins = pins with a signal-to-PG M1/M2 DRV (**156,665** of 156,665, no false positive) ([table](validation/pin_access.md)) |
| **Steiner wirelength, RUDY, density overflow** | `ev.steiner_wirelength`, `ev.rudy`, `ev.density_overflow` | not compared | estimates for placement objectives |
