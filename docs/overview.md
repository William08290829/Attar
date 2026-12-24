# Attar at a glance

Attar loads placement and floorplanning benchmarks as PyTorch tensors, moves them with its engines (or your
code), and measures them the way OpenROAD and OpenSTA do, on a GPU or a CPU. This page says what that covers, how
exact it is, how fast it is, and what it does not do. Every number links to the page that measured it.

## What you can load

262 designs from 24 suites, distilled into one format ([benchmarks.md](benchmarks.md)): 199 placement problems
(`after_fp`: floorplan fixed, cells to place) and 63 floorplanning problems (`before_fp`), from 9 cells to 2.2M.
What a design can do follows from what its source provides:

| suites | designs | place | timing, sizing, edits | global routing, GROV | DEF export | PDN |
| --- | ---: | :---: | :---: | :---: | :---: | :---: |
| ORFS ASAP7 and Nangate45 (`after_fp`, `before_fp`) | 36 | yes | yes | yes | yes | `after_fp` |
| NS3K (Innovus kit) and its 6 floorplan variants | 98 | yes | yes | yes | yes | yes |
| ICCAD 2015 (superblue), ICCAD 2025 | 21 | yes | yes | yes | yes | ICCAD 2025 |
| ISPD 2015, 2018, 2019, 2024 (LEF/DEF) | 45 | yes | no Liberty | yes | yes | ISPD 2015, most of 2019 |
| ISPD 2005, GSRC placement (Bookshelf) | 12 | yes | no | no | no | no |
| MCNC, GSRC, IBM-HB+ (YAL, blocks, Bookshelf; `before_fp`) | 50 | floorplan | no | no | no | no |

Counted from the zoo's manifests: timing on 155 designs, routing and export on 200, a PDN on 162. Your own LEF/DEF
design: `attar.distill`, then `attar.eval.timing.ir.attach` for Liberty and SDC ([benchmarks.md](benchmarks.md#your-own-design)).

## What it does, and how exact it is

Each evaluator is checked against OpenROAD / OpenSTA from the ORFS image `openroad/orfs:26Q4-368-g9ca2a9e76` (or
against routed Innovus runs) on the same netlist and placement.

| measure | call | checked on | agreement |
| --- | --- | --- | --- |
| HPWL, legality | `Evaluator.hpwl`, `.legality` | 23 ORFS designs up to 1.05M cells | HPWL within 0.00002%; 23 of 23 legality verdicts, 23 of 23 broken placements rejected ([orfs_check](validation/orfs_check.md)) |
| setup / hold timing | `d.timing()` | 13 ASAP7, 8 Nangate45, 10 NS3K, 8 superblue, 13 ICCAD 2025 designs | WNS error at most 0.00% (ORFS, ICCAD 2025), 0.01% (NS3K), 0.33% (superblue, Late and Early libraries) ([timing_routing](validation/timing_routing.md)) |
| timing after sizing | `d.resize` | 16 designs, 20% of the cells swapped | WNS error 0.00%, TNS at most 0.04% ([timing_routing](validation/timing_routing.md#sizing)) |
| timing after netlist edits | `d.edit()`, `d.debuffer()` | 10 NS3K designs (1,548 buffers, 443 clones); 10 debuffered | WNS error at most 1.18% (edits), 0.04% (debuffer) ([timing_routing](validation/timing_routing.md#netlist-edits)) |
| DRV (slew, capacitance, fanout) | `d.drv()` | 21 designs | the same violating pins as `report_check_types` ([drv_power_cts](validation/drv_power_cts.md)) |
| power | `d.power()` | 20 designs; ICCAD 2025 scoring | 0.00% on every design; at most 0.06% per component on ICCAD 2025 ([drv_power_cts](validation/drv_power_cts.md), [timing_routing](validation/timing_routing.md#iccad-2025-contest-evaluation)) |
| propagated clocks, CRPR | `d.propagate_clocks()` | 4 designs with TritonCTS trees | setup slack MAE at most 0.03 ps ([drv_power_cts](validation/drv_power_cts.md)) |
| global-routing parasitics | `d.timing(routes=...)` | OpenROAD's own routes, 14 designs | wire R and C equal OpenROAD's SPEF ([global_routing](validation/global_routing.md)) |
| global routing | `d.global_route()` | 14 ORFS designs | pins and Steiner trees identical to OpenROAD's (1.73M pins, 367k nets); wirelength within 0.9%; WNS on the routes within 2 ps on 13 of 14; orders placements as OpenROAD does (all 125 pairs 1% or more apart, 21 of 22 closer ones) ([global_routing](validation/global_routing.md)) |
| GR capacity and overflow | `d.gr_overflow()` | 13 designs | gcell capacities within 0.156% (exact on 18 of 26 runs); overflow ranks designs as OpenROAD does (Spearman 0.966) ([timing_routing](validation/timing_routing.md)) |
| pin access | `Evaluator.pin_access` | 988 routed Innovus runs | blocked pins = pins with a signal-to-PG DRV: 156,665 of 156,665, no false positive ([pin_access](validation/pin_access.md)) |
| floorplans | `d.floorplan()` | ORFS hand-off | 12 of 14 (ASAP7) and 15 of 16 (Nangate45 macro designs) pass ORFS detailed placement ([fp_handoff](validation/fp_handoff.md)) |

The engines (`attar.algo`) give results to start from and to compare against: die sizing, IO and
macro placement, B*-tree packing, global placement (ePlace / DREAMPlace style), legalization (Abacus, rail and PDN
aware), detailed placement (ports of OpenROAD dpo's passes), clock tree synthesis and global routing (cugr:
`d.global_route(engine='cugr')`). Gate sizing, buffering, cloning and debuffering are design methods
([features.md](features.md)).

## How fast

| task | design | Attar | OpenROAD / OpenSTA | source |
| --- | --- | --- | --- | --- |
| full timing run (parasitics included) | jpeg_x20, 1.05M cells | 1.40 s | 40.1 s | [timing_routing](validation/timing_routing.md#orfs-asap7) (RTX 3080 Ti) |
| full timing run | superblue, 0.77-1.93M cells | 0.72-1.66 s | 36-98 s | [timing_routing](validation/timing_routing.md#iccad-2015-superblue) |
| timing after every move of a placement loop | superblue7, 1.87M cells | 1.22 s per GP update, 0.57 s per DP round | 33.6 s, 30.6 s (kept warm) | [speed_vs_openroad](validation/speed_vs_openroad.md) (RTX 4090, Attar 1.0.6) |
| re-timing after 1 / 10 / 100 cells move | jpeg_x20 | 54-67 / 78-82 / 92 ms | | [CHANGELOG 1.0.10](../CHANGELOG.md) (RTX 4090) |
| one buffer inserted, then re-timed | jpeg_x20 | 130-150 ms edit + 27-30 ms timing | | [CHANGELOG 1.0.10](../CHANGELOG.md) |
| global routing | cva6, 421k pins | 1.7 s | 18.6 s (4 threads) | [global_routing](validation/global_routing.md) (RTX 3080 Ti) |
| power | 20 designs | 0.03-1.1 s | 0.03-35 s | [drv_power_cts](validation/drv_power_cts.md) |
| pin access | bp_quad, 1.18M cells | 2.6 s | | [CHANGELOG 1.0.8](../CHANGELOG.md) |
| clock tree synthesis | swerv, cva6, coralnpu, jpeg_x20 (0.1-1.05M cells) | 13-118 s | | [drv_power_cts](validation/drv_power_cts.md#clock-tree-synthesis-attaralgocts) |
| re-placement to a legal placement | superblue, 0.77-1.93M cells | 16-45 s | | [benchmarks.md](benchmarks.md#the-zoo-today) |

On the CPU everything gives the same results; timing is about 2-4x faster than OpenROAD per placement-loop update
with 8 threads ([speed_vs_openroad](validation/speed_vs_openroad.md)), and the CPU and GPU timers give the same bits.
On small designs (a few thousand cells) the GPU's fixed costs dominate: OpenSTA's first run is faster than Attar's
(ICCAD 2025 table), and OpenROAD routes gcd faster.

## What you can build on it

- **Your own placer, sizer or router.** A design is tensors (`d.pos`, `d.orient`, the netlist in CSR form); set
  `d.pos` and every evaluator measures it ([concepts.md](concepts.md)).
- **Timing-driven placement.** `global_place(extra=, callback=)` adds objective terms or re-weights nets during
  placement; `d.timing(pos)` inside the loop re-times only what moved
  ([examples/timing_driven.py](../examples/timing_driven.py), the Colab notebooks in the [README](../README.md)).
- **Timing optimization.** `d.resize`, `d.edit()` (buffers, clones, cell moves) and `d.debuffer()`, each re-timed
  incrementally, bit for bit a fresh timer.
- **Research data.** `TimingResult.graph()`, `library()`, `arrivals()`, `stages()`, `parasitics()`, `trees()`
  expose the timer's data, versioned ([api.md](api.md#timingresult)).
- **A hand-off.** `d.export()` writes a DEF in the source's frame for OpenROAD, Innovus or ICC2.

## What it does not do

- Detailed routing, DRC, PDN synthesis, sign-off extraction: left to your P&R tool.
- Timing: no generated clocks, path exceptions other than `set_max_delay -from -to`, derates, case analysis,
  clock-gating checks, or CCS / AOCV; a design that needs them says so (`TimingResult.limitations`,
  `summary()['exact']`).
- Global routing (`d.global_route()`): the pins and trees are OpenROAD's, the routing after them is not (no maze
  stage, no FastRoute layer assignment): overflow can remain where OpenROAD has none, and up to 10% more vias. The
  engine `engine='cugr'` leaves far less overflow, but its routes are its own, not OpenROAD's. OpenROAD's pin model
  needs the zoo's routing fact with pin shapes (`rm_pin`); designs downloaded before it route from pin centers.
- Placement: region and fence constraints are counted, not enforced; detailed placement has no independent-set
  matching; CTS does not balance delay to a target skew.
- Engines for soft blocks; DEF export of Bookshelf, YAL and GSRC designs (they have no cell library).

## Requirements

Python 3.8+ and PyTorch 2.0+ (pip installs numpy, scipy, matplotlib, huggingface_hub, zstandard with it). CUDA is optional (any device PyTorch supports runs everything); the
first GPU timing run compiles its Triton kernels (about two minutes, once per machine). `g++` builds the C++
helpers on first use (Abacus legalization, CPU timing, large-net Steiner trees); without it the PyTorch paths
are used. Memory: the largest designs (superblue, jpeg_x20) need about 10 GB of GPU memory for timing.
