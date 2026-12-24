# Global routing: parasitics and router against OpenROAD

Truth: OpenROAD (ORFS image `openroad/orfs:26Q4-368-g9ca2a9e76`) on the same netlist and placement: the zoo design
`after_fp/orfs_<platform>` at ORFS's `3_3_place_gp`. OpenROAD routes with the flow's settings (routing layers from
the manifest, the platform's `fastroute.tcl`, `global_route -congestion_iterations 30 -allow_congestion`) but without
`pin_access`, so pins connect from their shapes, as in the IR (`tools/gr_truth.py`, cached in `orfs_runs/gr_par/`).

## 1. Parasitics from global routes (`Timer(parasitics='global_routing')`, `d.timing(routes=...)`)

`attar.eval.timing.grpar` ports OpenROAD's `estimate_parasitics -global_routing` (`est::MakeWireParasitics`) and OpenSTA's
reduction (`reduceToPiElmore`). Input: OpenROAD's routes (`write_global_route_segments`) and grt's pin model
(`attar.eval.route.pins_from_shapes`, checked against `write_pin_locations`). Truth: OpenSTA after `estimate_parasitics
-global_routing` on the same routes, and its SPEF (`tools/validate_gr_parasitics.py`).

| design | pins | pin gcell = grt | loop nets | wire C (per net / total) | wire R (per net / total) | setup Pearson | setup MAE ps | max ps | WNS ours / OpenSTA ps | TNS err | hold MAE ps | re-time |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| asap7 aes | 42,885 | 100% | 0 | 1.00000 / 0.000% | 1.0000 / 0.000% | 1.00000 | 0.000 | 0.00 | -9.38 / -9.38 | 0.00% | 0.00 | 26 ms |
| asap7 gcd | 1,218 | 100% | 0 | 1.00000 / 0.000% | 1.0000 / 0.000% | 1.00000 | 0.000 | 0.00 | -34.89 / -34.89 | 0.00% | 0.00 | 10 ms |
| asap7 jpeg | 184,248 | 100% | 0 | 1.00000 / 0.000% | 1.0000 / 0.000% | 1.00000 | 0.000 | 0.00 | -95.50 / -95.50 | 0.00% | 0.00 | 79 ms |
| asap7 ethmac | 193,857 | 100% | 0 | 1.00000 / 0.000% | 1.0000 / 0.000% | 1.00000 | 0.000 | 0.00 | -84.87 / -84.87 | 0.00% | 0.00 | 67 ms |
| asap7 cva6 | 420,842 | 100% | 2 | 1.00000 / 0.000% | 1.0000 / 0.000% | 1.00000 | 0.005 | 18.69 | -62.81 / -62.81 | 0.00% | 0.00 | 202 ms |
| asap7 swerv | 365,817 | 100% | 2 | 1.00000 / 0.000% | 1.0000 / 0.000% | 1.00000 | 0.000 | 0.00 | -110.48 / -110.48 | 0.00% | 0.00 | 216 ms |
| asap7 dynamic_node | 49,055 | 100% | 0 | 1.00000 / 0.000% | 1.0000 / 0.000% | 1.00000 | 0.000 | 0.00 | -35.19 / -35.19 | 0.00% | 0.00 | 45 ms |
| asap7 riscv32i-mock-sram | 35,930 | 100% | 0 | 1.00000 / 0.000% | 1.0000 / 0.000% | 1.00000 | 0.000 | 0.00 | -64.49 / -64.49 | 0.00% | 0.00 | 56 ms |
| asap7 picorv32 | 64,774 | 100% | 0 | 1.00000 / 0.000% | 1.0000 / 0.000% | 1.00000 | 0.000 | 0.00 | -136.16 / -136.16 | 0.00% | 0.00 | 53 ms |
| nangate45 gcd | 1,947 | 100% | 0 | 1.00000 / 0.000% | 1.0000 / 0.000% | 1.00000 | 0.000 | 0.00 | -153.90 / -153.90 | 0.00% | 0.00 | 17 ms |
| nangate45 ibex | 55,364 | 100% | 0 | 1.00000 / 0.000% | 1.0000 / 0.000% | 1.00000 | 0.000 | 0.00 | 29.56 / 29.55 | – | 0.00 | 39 ms |
| nangate45 jpeg | 193,096 | 100% | 0 | 1.00000 / 0.000% | 1.0000 / 0.000% | 1.00000 | 0.000 | 0.00 | -82.88 / -82.88 | 0.00% | 0.00 | 59 ms |
| nangate45 tinyRocket | 101,959 | 100% | 0 | 1.00000 / 0.000% | 1.0000 / 0.000% | 1.00000 | 0.000 | 0.00 | -117.33 / -117.33 | 0.00% | 0.00 | 46 ms |
| nangate45 picorv32 | 60,295 | 100% | 0 | 1.00000 / 0.000% | 1.0000 / 0.000% | 1.00000 | 0.000 | 0.00 | -311.20 / -311.20 | 0.00% | 0.00 | 31 ms |

Re-time: one `Timer.run()` on a shared RTX 3080 Ti (Attar 1.0.6; `--device cuda`, the script defaults to the CPU).
The cva6 residual comes from its two nets whose route forms a resistor loop: OpenSTA reduces a loop over a
depth-first tree, Attar over a breadth-first one. Nangate45 cut resistances are the LEF's (`RESISTANCE`, zoo
`routing.cut_res`); the table uses the zoo alone (no `via_res=`, no `adjustment=`).

## 2. The global router (`d.global_route()`, `attar.eval.route.global_route`)

Gcell grid and edge capacities are OpenROAD's (exact per layer; Nangate45 with its fastroute.tcl per-layer
adjustments). So are the pins and the trees: each pin's on-grid position and connection layer from its shapes
(grt's pin model without access points), and per net the tree grt builds (Prim-Dijkstra, alpha 0.3, from the driver,
over the pins in grt's order). Both are checked equal to OpenROAD's on the 14 designs below: every pin against
`write_pin_locations` (1.73M pins), every tree against `stt::report_pd_tree` on grt's input (367,197 nets;
`orfs_runs/tree_check/tree_check.py`). The rest is not a FastRoute port: Z / L pattern routes with negotiated rip-up
and reroute, then chunked layer assignment (runs of up to 10 gcells) and via stacks.

`tools/validate_router.py` compares Attar's routes with OpenROAD's on the same placement. WL is as grt reports it
(each segment + one gcell). Per-net figures cover nets OpenROAD routes beyond two gcells. Overflow: Attar's 3D total;
OpenROAD's from its final congestion report. Timing: Attar's timer on Attar's routes vs OpenSTA on OpenROAD's
routes. Times: Attar on an RTX 3080 Ti after a warm-up run; OpenROAD's `global_route` with 4 threads.

| design | WL | WL OpenROAD | WL err | per-net Pearson | per-net median / p90 err | overflow (Attar / OpenROAD) | vias / OpenROAD's | time / OpenROAD's | WNS on Attar routes / OpenSTA | slack Pearson | slack MAE ps |
|---|---|---|---|---|---|---|---|---|---|---|---|
| asap7 aes | 66,061 | 66,329 | -0.40% | 0.999 | 0.0% / 9.1% | 9 / 0 | 72,566 / 66,998 | 0.59 s / 1.01 s | -8.6 / -9.4 | 0.9998 | 1.06 |
| asap7 gcd | 1,093 | 1,096 | -0.27% | 1.000 | 0.0% / 0.0% | 0 / 0 | 1,614 / 1,608 | 0.16 s / 0.05 s | -34.9 / -34.9 | 1.0000 | 0.06 |
| asap7 jpeg | 200,942 | 200,857 | +0.04% | 1.000 | 0.0% / 3.3% | 15 / 0 | 234,594 / 226,541 | 0.78 s / 5.32 s | -97.3 / -95.5 | 0.9996 | 3.11 |
| asap7 ethmac | 240,825 | 241,005 | -0.07% | 1.000 | 0.0% / 4.0% | 36 / 0 | 264,564 / 253,609 | 0.85 s / 13.41 s | -83.3 / -84.9 | 1.0000 | 0.55 |
| asap7 cva6 | 695,084 | 699,395 | -0.62% | 1.000 | 0.0% / 6.5% | 424 / 0 | 648,793 / 595,922 | 1.67 s / 18.56 s | -64.2 / -62.8 | 0.9999 | 1.75 |
| asap7 swerv | 822,125 | 817,743 | +0.54% | 1.000 | 0.0% / 5.6% | 357 / 0 | 630,829 / 571,891 | 1.47 s / 31.91 s | -110.2 / -110.5 | 0.9998 | 3.12 |
| asap7 dynamic_node | 66,306 | 66,088 | +0.33% | 1.000 | 0.0% / 5.7% | 7 / 0 | 69,251 / 64,835 | 0.56 s / 1.28 s | -34.8 / -35.2 | 0.9982 | 2.21 |
| asap7 riscv32i-mock-sram | 64,005 | 64,584 | -0.90% | 0.999 | 0.0% / 6.8% | 11 / 0 | 59,041 / 54,074 | 0.87 s / 1.15 s | -74.1 / -64.5 | 0.9998 | 4.57 |
| asap7 picorv32 | 91,265 | 91,390 | -0.14% | 1.000 | 0.0% / 7.1% | 4 / 0 | 93,435 / 89,952 | 0.53 s / 1.93 s | -136.1 / -136.2 | 1.0000 | 0.54 |
| nangate45 gcd | 5,580 | 5,580 | +0.00% | 0.999 | 0.0% / 0.0% | 0 / 0 | 2,416 / 2,419 | 0.19 s / 0.14 s | -154.3 / -153.9 | 1.0000 | 0.21 |
| nangate45 ibex | 332,954 | 334,786 | -0.55% | 1.000 | 0.0% / 6.3% | 44 / 0 | 86,914 / 80,346 | 0.88 s / 1.92 s | 29.8 / 29.6 | 1.0000 | 2.87 |
| nangate45 jpeg | 740,487 | 745,733 | -0.70% | 1.000 | 0.0% / 3.0% | 92 / 0 | 248,554 / 236,900 | 0.95 s / 6.33 s | -84.4 / -82.9 | 0.9998 | 3.40 |
| nangate45 tinyRocket | 640,688 | 645,601 | -0.76% | 1.000 | 0.0% / 6.7% | 143 / 0 | 156,526 / 142,837 | 1.04 s / 4.95 s | -118.6 / -117.3 | 0.9986 | 11.48 |
| nangate45 picorv32 | 322,440 | 323,942 | -0.46% | 1.000 | 0.0% / 5.6% | 40 / 0 | 88,632 / 83,961 | 0.84 s / 1.84 s | -309.8 / -311.2 | 0.9999 | 2.26 |

Wirelength is within 0.9% of OpenROAD's on every design (it was 0.6-2.3% below with the pins' centers and alpha 0
trees). Per-net Pearson is 0.999-1.000; half the nets are exact. Attar is 7-22x faster on jpeg, ethmac, cva6 and
swerv, and slower on gcd. Limits: Attar leaves overflow where OpenROAD has none (no maze stage; a chunk keeps one
layer) and uses up to 10% more vias. Slacks differ by a few ps per endpoint: WNS within 2 ps on 13 of 14; asap7
riscv32i-mock-sram 9.6 ps apart; nangate45 tinyRocket's endpoint MAE is 11.5 ps, as its paths take other layers.

### `engine='cugr'`: the global routing engine (`attar.algo.global_route`)

`d.global_route(engine='cugr')` (`attar.algo.cugr`) routes the same pins and trees on the same grid and capacities, but
as CUGR / CUGR 2.0 (Liu et al., DAC 2020; Liu & Young, DAC 2023) do: a layer DP over L / Z candidates per tree edge for
all nets of a batch at once, negotiated rip-up and reroute, then maze routing (new trees) for what still overflows; the
result is the state of the lowest overflow seen. It is an engine (`attar.algo`), not the evaluation router:
`d.global_route()` stays the OpenROAD-aligned router above ("pattern", or "default" in the tables below), whose routes
score a placement as OpenROAD's would. Same 14 designs and placements; both routers run on a GB10 with other jobs
running (times are not comparable to the table above):

| design | WL cugr / OpenROAD | overflow cugr (default router) | vias cugr / default / OpenROAD | WNS cugr / default |
|---|---|---|---|---|
| asap7 aes | 66,051 / 66,329 (-0.42%) | 0 (9) | 68,473 / 72,566 / 66,998 (+2.2%) | -7.2 / -8.6 |
| asap7 gcd | 1,093 / 1,096 (-0.27%) | 0 (0) | 1,601 / 1,614 / 1,608 (-0.4%) | -34.9 / -34.9 |
| asap7 jpeg | 200,305 / 200,857 (-0.27%) | 0 (15) | 226,407 / 234,571 / 226,541 (-0.1%) | -93.5 / -97.4 |
| asap7 ethmac | 240,089 / 241,005 (-0.38%) | 0 (33) | 254,038 / 264,633 / 253,609 (+0.2%) | -82.8 / -83.2 |
| asap7 cva6 | 689,932 / 699,395 (-1.35%) | 0 (341) | 593,494 / 648,472 / 595,922 (-0.4%) | -63.5 / -64.4 |
| asap7 swerv | 816,332 / 817,743 (-0.17%) | 0 (378) | 570,294 / 631,317 / 571,891 (-0.3%) | -112.8 / -111.8 |
| asap7 dynamic_node | 66,301 / 66,088 (+0.32%) | 0 (11) | 65,074 / 69,195 / 64,835 (+0.4%) | -36.0 / -34.8 |
| asap7 riscv32i-mock-sram | 63,940 / 64,584 (-1.00%) | 0 (17) | 54,832 / 59,051 / 54,074 (+1.4%) | -63.4 / -74.0 |
| asap7 picorv32 | 90,944 / 91,390 (-0.49%) | 0 (3) | 90,235 / 93,467 / 89,952 (+0.3%) | -135.4 / -136.1 |
| nangate45 gcd | 5,594 / 5,580 (+0.25%) | 0 (0) | 2,365 / 2,416 / 2,419 (-2.2%) | -153.3 / -154.3 |
| nangate45 ibex | 335,667 / 334,786 (+0.26%) | 0 (43) | 80,610 / 86,843 / 80,346 (+0.3%) | met / met |
| nangate45 jpeg | 742,407 / 745,733 (-0.45%) | 0 (114) | 236,293 / 248,339 / 236,900 (-0.3%) | -81.4 / -84.9 |
| nangate45 tinyRocket | 640,454 / 645,601 (-0.80%) | 0 (100) | 143,828 / 156,345 / 142,837 (+0.7%) | -117.5 / -118.6 |
| nangate45 picorv32 | 323,192 / 323,942 (-0.23%) | 0 (48) | 83,288 / 88,531 / 83,961 (-0.8%) | -305.4 / -309.8 |

No overflow on any of the 14 (OpenROAD: none either); vias 0-10% below the default router's and within -2.2 / +2.2%
of OpenROAD's; wirelength within -1.4 / +0.3% of OpenROAD's. Its DP, rip-up and reroute and maze run on the GPU
(Triton kernels). On a GB10 with this run's other jobs paused (another user's jobs still on the GPU), it takes
0.1-3.8 s on these designs (the default router: 0.2-1.6 s); on the ISPD contest placements below, 0.4-5 s on ISPD
2018, 0.4-26 s on ISPD 2019 test1-9 and 74 s on test10 (the default router: up to 12 s, and 48 s on test10). The
current code, on an otherwise idle GB10, takes 39 s on test10 (capacity 6.2, trees 2.3, first pass 1.6, rip-up and
reroute 13.3, maze 5.3, maze layers 8.2, routes 1.6 s); there, device-to-host copies into never-touched pageable
memory were 20x slower (450 MB: 4 s against 0.2 s), so large ones go through pre-touched host pages
(`attar._d2h`).

The maze stage runs up to 16 rounds (`maze_rounds`) of 64 hashed batches (`maze_batches`) while they lower the
overflow: it stops after 4 rounds without a new lowest (`maze_stall`), after 3 that never went below the overflow
before the maze (`maze_patience`), or once a round brings no new lowest and the time since the last lowest exceeds
`maze_slack` (2) x the time from the start up to it; `maze_time=` caps the maze in seconds (default: no cap). Each
round widens the maze window 4x (`maze_grow`), so on designs the maze cannot repair a round costs 4x the last; the
slack rule stops those. On 76 zoo designs (ORFS, ISPD 2015 / 2018 / 2019 / 2024, ICCAD 2025, jpeg_x20) the routes
are bit for bit those without it, three ISPD 2015 superblue placements aside (their cached placement loses the
cell orientations, so they differ with or without the rule). cugr times, before and after the slack rule (GB10):

| design | overflow 3D (cugr) | before | after |
|---|---|---|---|
| ISPD 2015 mgc_matrix_mult_b | 17,058 | 88.2 s | 47.9 s |
| ISPD 2015 mgc_edit_dist_a | 84,333 | 37.4 s | 6.8 s |
| ISPD 2015 mgc_des_perf_a | 10,295 | 37.5 s | 22.0 s |
| ISPD 2015 mgc_superblue16_a | 1,913 / 2,109 (orientations) | 587 s | 584 s |
| ISPD 2019 test4 | 310 | 25.5 s | 24.9 s |
| ICCAD 2025 NV_NVDLA_partition_c | 10 | 52.8 s | 52.4 s |
| ORFS asap7 jpeg_x20 | 0 | 88.6 s | 87.3 s |
| ICCAD 2015 superblue18 (pattern: 1.71M) | 1,289,144 | over 2.5 h | 962 s |
| NS3K bp_quad, Attar placement at 70% utilization (pattern: 1.86M) | 1,391,672 | over 1 h | 518 s |
| ICCAD 2025 netcard_fast, Attar placement | 285,543 | 1,722 s | 945 s |

Since 1.1.2 the window's margin stops growing at 160 gcells (`maze_margin_max`; None: no cap): the slack rule is
checked only between rounds, and on NS3K bp_quad (1.4M nets, ~200k still over an overflowing edge) a single round of
640-gcell windows took hours. On the zoo (172 designs, seed 0) 168 route bit for bit as before; ISPD 2015 mgc_fft_a
(overflow 176 -> 177), mgc_fft_b (3,897 -> 3,888), mgc_matrix_mult_a (1,537 -> 1,550) and mgc_superblue16_a (2,109 ->
1,987; 804 s -> 179 s) change; ns3k_pl_u60 bp_quad now finishes (overflow 467,691) where it did not in 6 hours.

**Reselect** (`reselect=8`, 1.1.3; off by default). After the maze, while overflow remains: the nets over an
overflowing edge are ripped up together, each gets candidate trees from the maze on several cost maps, a relaxed
joint choice (softmax per net, expected 2D demand, Adam with Gumbel noise and an annealed temperature, as DGR, DAC
2024) picks one per net, and the choices are accepted in hashed groups only where they lower the exact 2D overflow;
then the layer DP and negotiation. A state counts only at lower overflow and no more wirelength and vias than
before the stage, so it never trades them. On the 15 zoo designs with overflow after cugr, three seeds (GB10):

| design | overflow 3D, cugr -> reselect (seeds 0 / 1 / 2) | vias | WL |
|---|---|---|---|
| ISPD 2015 mgc_des_perf_a | 10,295 / 10,363 / 10,504 -> 8,885 / 8,962 / 8,781 | -2.7 to -3.2% | -2.3 to -2.7% |
| ISPD 2015 mgc_matrix_mult_b | 17,058 / 14,861 / 17,906 -> 7,320 / 7,232 / 7,462 | -3.0 to -5.0% | -5.9 to -7.5% |
| ISPD 2015 mgc_matrix_mult_a | 1,550 / 1,543 / 1,524 -> 1,354 / 1,366 / 1,327 | -0.1% | -0.0 to -0.3% |
| ISPD 2015 mgc_matrix_mult_c | 1,207 / 1,213 / 1,214 -> 1,055 / 1,060 / 1,055 | -0.0% | -0.1% |
| ISPD 2015 mgc_pci_bridge32_a | 1,596 / 1,452 / 1,562 -> 1,492 / 1,443 / 1,528 | -0.0 to -0.1% | -0.4 to -1.6% |
| ISPD 2015 mgc_pci_bridge32_b | 122 / 127 / 131 -> 116 / 118 / 124 | -0.0% | -0.0 to -0.1% |
| ISPD 2015 mgc_fft_a | 177 / 177 / 176 -> 170 / 172 / 172 | -0.0% | -0.0% |
| ISPD 2015 mgc_fft_b | 3,888 / 3,851 / 3,714 -> 3,786 / 3,746 / 3,714 | -0.0 to -2.9% | -0.0 to -0.9% |
| ISPD 2019 test4 | 310 / 303 / 308 -> 271 / 267 / 288 | -0.0% | -0.0 to -0.1% |
| ISPD 2019 test5 | 227 / 230 / 227 -> 206 / 205 / 205 | -0.0 to -0.1% | -0.0% |
| ICCAD 2025 NV_NVDLA_partition_c | 10 / 13 / 29 -> 4 / 3 / 11 | -0.0% | -0.0% (WNS the same) |
| ISPD 2019 test10, ICCAD 2025 mempool_tile_wrap, ISPD 2015 mgc_edit_dist_a, mgc_superblue16_a | unchanged | 0 | 0 |

Unchanged: no candidate lowered the 2D overflow (superblue16_a, test10), the overflow left is 3D only (mempool),
or every lower-overflow state cost wirelength (edit_dist_a). Designs routed without overflow: reselect does not
run, the routes are bit for bit cugr's (171 designs).

On Attar's own placements of the congested ICCAD 2025 designs, over hashing seeds (`seed` 0-2): mempool_tile_wrap
877-1321 (pattern) -> 0 / 4 / 3 (50-55 s), NV_NVDLA_partition_c 4040 -> 53 / 8 / 78 (370-396 s), netcard_fast
383,591 -> 285,543 (seed 0); ISPD 2015 des_perf_a 6-12% lower.

### cugr against the evaluation router on the zoo

cugr and the evaluation router ("pattern") on 177 zoo designs: the design's placement where it has one (ICCAD 2025,
ORFS, NS3K), else the contest's reference placement, else `d.place()` (seed 0; ISPD 2015, the NS3K `_pl` / `_st`
utilization variants). GB10, one run each; time is the whole `global_route` call (capacities and trees included), peak
memory `torch.cuda.max_memory_allocated`. WNS from `d.timing(routes=routes)` where the design has timing; "same" is
within 1 ps. NS3K `_pl` / `_st` designs ran on a second, shared GB10. Not measured: the ICCAD 2015 superblue designs
besides superblue18 (above).

| suite | designs | overflow 0, cugr / pattern | overflow 3D total, cugr / pattern | vias | WL | time, geomean (range) | time total s, cugr / pattern | peak GPU memory | WNS better / same (1 ps) / worse |
|---|---|---|---|---|---|---|---|---|---|
| iccad2025 | 13 | 11 / 0 | 11 / 20,623 | -8.4% | -0.18% | 0.92x (0.18-9.02x) | 69.6 / 28.1 | 1.45x | 6 / 2 / 5 |
| ispd2015 | 18 | 8 / 0 | 122,330 / 372,310 | -7.7% | +3.82% | 4.56x (0.68-25.03x) | 883.0 / 86.5 | 1.75x | - |
| ispd2018 | 10 | 10 / 0 | 0 / 5,169 | -10.5% | -0.55% | 1.21x (0.35-1.73x) | 15.2 / 11.5 | 1.05x | - |
| ispd2019 | 10 | 7 / 1 | 553 / 167,895 | -8.8% | +0.58% | 1.72x (0.76-10.00x) | 100.5 / 69.0 | 1.01x | - |
| ispd2024 | 5 | 5 / 0 | 0 / 10,227 | -6.2% | -0.60% | 1.23x (1.00-1.42x) | 11.3 / 10.1 | 1.20x | - |
| ns3k | 14 | 14 / 2 | 0 / 7,202 | -6.2% | +0.04% | 0.70x (0.17-2.14x) | 70.7 / 104.2 | 1.48x | 11 / 1 / 2 |
| ns3k_pl_u60 | 14 | 13 / 1 | 603,872 / 842,432 | -8.1% | -0.40% | 0.57x (0.17-2.59x) | 425.6 / 248.9 | 1.37x | 12 / 0 / 2 |
| ns3k_pl_u70 | 14 | 13 / 1 | 1,391,672 / 1,869,255 | -8.9% | -0.41% | 0.54x (0.10-3.96x) | 597.0 / 257.4 | 1.44x | 9 / 1 / 4 |
| ns3k_pl_u80 | 14 | 13 / 1 | 1,383,105 / 1,852,475 | -8.5% | -0.56% | 0.72x (0.30-2.82x) | 329.3 / 243.2 | 1.23x | 8 / 1 / 5 |
| ns3k_st_u60 | 14 | 13 / 1 | 581,579 / 787,946 | -7.7% | -0.45% | 0.51x (0.08-4.07x) | 417.2 / 199.7 | 1.42x | 11 / 0 / 3 |
| ns3k_st_u70 | 14 | 13 / 1 | 1,368,294 / 1,823,662 | -8.7% | -0.44% | 0.67x (0.20-3.66x) | 427.4 / 207.9 | 1.42x | 10 / 1 / 3 |
| ns3k_st_u80 | 14 | 13 / 1 | 1,372,059 / 1,848,567 | -8.3% | -0.50% | 0.74x (0.24-4.81x) | 593.5 / 231.4 | 1.40x | 9 / 1 / 4 |
| orfs_asap7 | 15 | 15 / 2 | 0 / 21,060 | -5.9% | -0.16% | 1.45x (0.89-3.66x) | 97.6 / 31.0 | 1.38x | 4 / 8 / 3 |
| orfs_nangate45 | 8 | 8 / 1 | 0 / 3,120 | -6.2% | +0.60% | 1.35x (0.33-4.58x) | 10.6 / 4.7 | 1.04x | 5 / 3 / 0 |
| **all** | 177 | 156 / 12 | 6,823,475 / 9,631,943 | -7.9% | +0.15% | 0.98x (0.08-25.03x) | 4048.4 / 1733.6 | 1.36x | 85 / 18 / 31 |

<details><summary>Per design (177)</summary>

| design | nets | placement | overflow 3D | vias | WL (um) | time s | peak GB | WNS ps | TNS ns |
|---|---|---|---|---|---|---|---|---|---|
| iccad2025/des3 | 2,420 | design | 0 / 2 | 14,880 / 16,147 | 12,764 / 12,762 (+0.02%) | 0.16 / 0.46 | 0.04 / 0.01 | -258.2 / -257.1 | -24.7 / -24.4 |
| iccad2025/des | 2,449 | design | 0 / 1 | 12,412 / 13,073 | 9,858 / 9,845 (+0.13%) | 0.14 / 0.35 | 0.05 / 0.03 | -72.1 / -72.8 | -2.1 / -2.1 |
| iccad2025/tv80s | 3,748 | design | 0 / 5 | 24,082 / 25,607 | 21,043 / 20,991 (+0.25%) | 0.15 / 0.84 | 0.09 / 0.05 | -221.3 / -222.7 | -79.0 / -79.5 |
| iccad2025/aes | 4,659 | design | 0 / 4 | 30,418 / 33,097 | 32,456 / 32,557 (-0.31%) | 0.17 / 0.18 | 0.14 / 0.09 | -70.2 / -74.3 | -9.1 / -10.1 |
| iccad2025/mc_top | 5,535 | design | 0 / 2 | 32,704 / 34,778 | 31,074 / 31,038 (+0.12%) | 0.17 / 0.16 | 0.18 / 0.13 | -184.0 / -184.1 | -75.3 / -75.9 |
| iccad2025/ac97_top | 7,834 | design | 0 / 2 | 47,400 / 49,563 | 42,280 / 42,300 (-0.05%) | 0.18 / 0.14 | 0.24 / 0.18 | -336.7 / -344.0 | -252.9 / -255.5 |
| iccad2025/aes_cipher_top | 11,891 | design | 0 / 28 | 73,135 / 78,990 | 66,418 / 66,340 (+0.12%) | 0.29 / 0.24 | 0.25 / 0.16 | -136.9 / -123.0 | -24.0 / -19.9 |
| iccad2025/pci_bridge32 | 12,262 | design | 0 / 7 | 75,861 / 80,596 | 76,606 / 76,733 (-0.17%) | 0.23 / 0.22 | 0.35 / 0.25 | -776.5 / -792.6 | -647.0 / -676.1 |
| iccad2025/fpu | 22,456 | design | 0 / 8 | 110,449 / 116,293 | 91,931 / 91,903 (+0.03%) | 0.31 / 0.25 | 0.81 / 0.65 | -521.2 / -519.2 | -10.0 / -10.1 |
| iccad2025/ariane | 108,828 | design | 0 / 1155 | 797,251 / 902,121 | 1,120,861 / 1,123,165 (-0.21%) | 4.57 / 3.26 | 1.37 / 2.16 | -44.2 / -28.4 | -0.5 / -0.3 |
| iccad2025/NV_NVDLA_partition_c | 177,665 | design | 10 / 11376 | 1,306,967 / 1,511,172 | 2,538,690 / 2,516,514 (+0.88%) | 52.38 / 5.81 | 2.23 / 2.07 | -864.3 / -863.2 | -35829.9 / -35428.1 |
| iccad2025/mempool_tile_wrap | 184,806 | design | 1 / 1188 | 1,159,569 / 1,298,885 | 1,467,410 / 1,479,526 (-0.82%) | 2.81 / 3.29 | 2.07 / 1.81 | -1096.0 / -1106.4 | -11338.8 / -11447.0 |
| iccad2025/netcard_fast | 300,220 | design | 0 / 6845 | 2,262,636 / 2,714,734 | 4,388,087 / 4,488,692 (-2.24%) | 8.03 / 12.86 | 4.07 / 2.25 | -50950.6 / -52462.6 | -877580.3 / -905867.9 |
| ispd2015/mgc_pci_bridge32_b | 29,417 | place | 122 / 17600 | 120,270 / 124,875 | 1,013,997 / 951,927 (+6.52%) | 10.00 / 0.90 | 0.06 / 0.05 | - / - | - / - |
| ispd2015/mgc_pci_bridge32_a | 29,985 | place | 1596 / 6035 | 114,010 / 114,511 | 746,355 / 584,145 (+27.77%) | 8.38 / 0.87 | 0.05 / 0.02 | - / - | - / - |
| ispd2015/mgc_fft_a | 32,088 | place | 176 / 20400 | 134,165 / 142,274 | 1,075,122 / 953,268 (+12.78%) | 19.46 / 0.96 | 0.08 / 0.06 | - / - | - / - |
| ispd2015/mgc_fft_b | 32,088 | place | 3897 / 18441 | 146,467 / 155,457 | 1,204,575 / 1,144,770 (+5.22%) | 19.35 / 1.00 | 0.15 / 0.06 | - / - | - / - |
| ispd2015/mgc_fft_1 | 33,307 | place | 0 / 28 | 124,645 / 133,158 | 656,103 / 654,195 (+0.29%) | 0.57 / 0.45 | 0.05 / 0.04 | - / - | - / - |
| ispd2015/mgc_fft_2 | 33,307 | place | 0 / 21 | 125,052 / 130,643 | 617,580 / 613,386 (+0.68%) | 0.55 / 0.81 | 0.05 / 0.03 | - / - | - / - |
| ispd2015/mgc_des_perf_a | 110,281 | place | 10295 / 20079 | 449,303 / 456,120 | 2,884,230 / 2,794,101 (+3.23%) | 21.99 / 1.83 | 0.30 / 0.10 | - / - | - / - |
| ispd2015/mgc_des_perf_1 | 112,878 | place | 0 / 120 | 407,460 / 427,462 | 1,870,101 / 1,844,130 (+1.41%) | 2.10 / 1.68 | 0.21 / 0.13 | - / - | - / - |
| ispd2015/mgc_des_perf_b | 112,878 | place | 0 / 40 | 418,181 / 429,921 | 2,270,130 / 2,275,152 (-0.22%) | 0.70 / 0.65 | 0.25 / 0.17 | - / - | - / - |
| ispd2015/mgc_edit_dist_a | 131,134 | place | 84333 / 103673 | 615,814 / 709,841 | 5,703,780 / 5,860,248 (-2.67%) | 6.79 / 6.31 | 0.54 / 0.21 | - / - | - / - |
| ispd2015/mgc_matrix_mult_b | 151,612 | place | 17058 / 37219 | 581,353 / 583,083 | 4,518,660 / 3,848,451 (+17.42%) | 47.93 / 2.71 | 0.85 / 0.28 | - / - | - / - |
| ispd2015/mgc_matrix_mult_c | 151,612 | place | 1207 / 43696 | 554,214 / 569,250 | 3,819,258 / 3,664,077 (+4.24%) | 31.68 / 2.45 | 0.60 / 0.33 | - / - | - / - |
| ispd2015/mgc_matrix_mult_a | 154,284 | place | 1537 / 29057 | 562,310 / 595,850 | 4,245,825 / 4,134,570 (+2.69%) | 34.85 / 2.66 | 0.59 / 0.39 | - / - | - / - |
| ispd2015/mgc_matrix_mult_1 | 158,527 | place | 0 / 4479 | 629,243 / 677,920 | 3,396,165 / 3,446,418 (-1.46%) | 5.90 / 2.96 | 0.47 / 0.39 | - / - | - / - |
| ispd2015/mgc_matrix_mult_2 | 158,527 | place | 0 / 1687 | 613,813 / 657,137 | 3,335,874 / 3,409,935 (-2.17%) | 3.77 / 2.78 | 0.52 / 0.44 | - / - | - / - |
| ispd2015/mgc_superblue19 | 511,606 | place | 0 / 9598 | 3,230,374 / 3,939,825 | 20,562,792 / 20,745,285 (-0.88%) | 30.36 / 14.48 | 1.35 / 0.98 | - / - | - / - |
| ispd2015/mgc_superblue14 | 619,697 | place | 0 / 10748 | 3,943,561 / 4,985,839 | 29,848,920 / 30,229,227 (-1.26%) | 54.43 / 19.65 | 1.74 / 1.04 | - / - | - / - |
| ispd2015/mgc_superblue16_a | 697,303 | place | 2109 / 49389 | 4,044,252 / 5,293,713 | 32,958,063 / 32,992,227 (-0.10%) | 584.22 / 23.35 | 2.20 / 1.15 | - / - | - / - |
| ispd2018/test1 | 3,153 | design | 0 / 2 | 13,409 / 14,547 | 125,805 / 125,868 (-0.05%) | 0.22 / 0.62 | 0.08 / 0.07 | - / - | - / - |
| ispd2018/test3 | 36,698 | design | 0 / 217 | 149,369 / 178,448 | 2,190,591 / 2,207,643 (-0.77%) | 0.63 / 0.47 | 0.47 / 0.44 | - / - | - / - |
| ispd2018/test2 | 36,832 | design | 0 / 435 | 147,761 / 173,910 | 2,011,743 / 2,024,388 (-0.62%) | 0.60 / 0.43 | 0.43 / 0.43 | - / - | - / - |
| ispd2018/test5 | 72,394 | design | 0 / 595 | 623,388 / 693,626 | 3,306,396 / 3,333,093 (-0.80%) | 1.22 / 1.03 | 1.95 / 1.87 | - / - | - / - |
| ispd2018/test4 | 72,410 | design | 0 / 408 | 370,815 / 445,495 | 3,205,116 / 3,224,797 (-0.61%) | 1.30 / 0.78 | 1.85 / 1.77 | - / - | - / - |
| ispd2018/test6 | 107,701 | design | 0 / 362 | 926,429 / 996,421 | 4,381,981 / 4,404,309 (-0.51%) | 1.29 / 0.87 | 2.50 / 2.39 | - / - | - / - |
| ispd2018/test9 | 178,858 | design | 0 / 192 | 1,516,592 / 1,607,594 | 6,804,592 / 6,828,042 (-0.34%) | 2.13 / 1.24 | 2.75 / 2.57 | - / - | - / - |
| ispd2018/test7 | 179,863 | design | 0 / 962 | 1,523,291 / 1,663,773 | 7,855,942 / 7,901,466 (-0.58%) | 2.84 / 1.99 | 3.18 / 2.99 | - / - | - / - |
| ispd2018/test8 | 179,863 | design | 0 / 923 | 1,526,113 / 1,667,097 | 7,881,856 / 7,928,148 (-0.58%) | 2.73 / 2.15 | 3.48 / 3.28 | - / - | - / - |
| ispd2018/test10 | 182,000 | design | 0 / 1073 | 1,601,729 / 1,742,946 | 8,146,618 / 8,201,550 (-0.67%) | 2.23 / 1.96 | 3.40 / 3.30 | - / - | - / - |
| ispd2019/test1 | 3,153 | design | 0 / 0 | 28,363 / 29,219 | 86,944 / 86,974 (-0.03%) | 0.24 / 0.31 | 0.15 / 0.15 | - / - | - / - |
| ispd2019/test3 | 8,953 | design | 0 / 17 | 48,923 / 50,545 | 120,093 / 120,277 (-0.15%) | 0.34 / 0.16 | 0.32 / 0.32 | - / - | - / - |
| ispd2019/test5 | 29,416 | design | 227 / 21917 | 55,488 / 62,784 | 1,106,721 / 1,041,105 (+6.30%) | 4.77 / 0.94 | 0.88 / 0.87 | - / - | - / - |
| ispd2019/test2 | 72,410 | design | 0 / 363 | 612,330 / 661,549 | 3,007,317 / 3,022,656 (-0.51%) | 1.42 / 1.08 | 3.89 / 3.82 | - / - | - / - |
| ispd2019/test4 | 151,612 | design | 310 / 85869 | 244,840 / 326,138 | 6,328,683 / 6,181,029 (+2.39%) | 24.88 / 2.49 | 1.29 / 1.30 | - / - | - / - |
| ispd2019/test6 | 179,863 | design | 0 / 989 | 1,534,940 / 1,654,850 | 7,933,699 / 7,970,418 (-0.46%) | 3.80 / 3.33 | 8.57 / 8.37 | - / - | - / - |
| ispd2019/test7 | 358,720 | design | 0 / 1830 | 2,973,794 / 3,224,799 | 14,683,204 / 14,752,572 (-0.47%) | 6.01 / 5.35 | 13.18 / 12.82 | - / - | - / - |
| ispd2019/test8 | 537,577 | design | 0 / 1443 | 4,555,862 / 4,917,024 | 22,643,164 / 22,756,794 (-0.50%) | 8.61 / 7.55 | 16.62 / 16.43 | - / - | - / - |
| ispd2019/test9 | 895,252 | design | 0 / 2971 | 7,540,260 / 8,080,008 | 34,826,446 / 34,981,815 (-0.44%) | 13.42 / 8.96 | 23.18 / 23.26 | - / - | - / - |
| ispd2019/test10 | 895,253 | design | 16 / 52496 | 7,477,045 / 8,000,285 | 34,496,430 / 34,533,018 (-0.11%) | 37.03 / 38.81 | 22.77 / 23.22 | - / - | - / - |
| ispd2024/ariane133_68 | 127,026 | design | 0 / 452 | 666,646 / 702,518 | 4,613,041 / 4,639,919 (-0.58%) | 1.01 / 0.81 | 1.21 / 1.01 | - / - | - / - |
| ispd2024/ariane133_51 | 128,673 | design | 0 / 412 | 661,964 / 697,981 | 4,469,791 / 4,498,505 (-0.64%) | 0.99 / 0.75 | 1.34 / 1.10 | - / - | - / - |
| ispd2024/mempool_tile | 135,919 | design | 0 / 333 | 732,702 / 761,717 | 4,256,606 / 4,271,639 (-0.35%) | 1.04 / 0.74 | 1.19 / 1.04 | - / - | - / - |
| ispd2024/nvdla | 176,765 | design | 0 / 4689 | 1,012,404 / 1,140,405 | 9,584,014 / 9,664,207 (-0.83%) | 2.10 / 1.71 | 2.27 / 1.93 | - / - | - / - |
| ispd2024/bsg_chip | 768,239 | design | 0 / 4341 | 4,260,541 / 4,501,440 | 28,206,931 / 28,371,499 (-0.58%) | 6.13 / 6.11 | 6.20 / 4.97 | - / - | - / - |
| ns3k/gcd | 334 | place | 0 / 0 | 1,433 / 1,475 | 2,105 / 2,105 (+0.00%) | 0.13 / 0.07 | 0.02 / 0.02 | 0.0 / 0.0 | 0.0 / 0.0 |
| ns3k/serv | 1,168 | place | 0 / 0 | 5,187 / 5,364 | 8,582 / 8,583 (-0.01%) | 0.10 / 0.11 | 0.03 / 0.03 | -269.7 / -275.6 | -14.8 / -15.8 |
| ns3k/riscv32i | 9,837 | place | 0 / 32 | 47,704 / 50,027 | 107,202 / 106,927 (+0.26%) | 0.76 / 2.45 | 0.15 / 0.11 | -7039.3 / -7157.0 | -8089.6 / -8218.0 |
| ns3k/aes | 11,278 | place | 0 / 24 | 61,812 / 64,856 | 120,072 / 119,440 (+0.53%) | 0.57 / 0.78 | 0.24 / 0.19 | -1920.5 / -2288.8 | -281.5 / -329.2 |
| ns3k/dynamic_node | 13,358 | place | 0 / 45 | 64,959 / 69,555 | 155,756 / 156,036 (-0.18%) | 0.43 / 0.47 | 0.64 / 0.58 | -19446.2 / -19437.1 | -7193.2 / -7221.3 |
| ns3k/tinyRocket | 31,675 | place | 0 / 51 | 146,037 / 152,357 | 313,832 / 313,683 (+0.05%) | 1.17 / 6.79 | 0.49 / 0.37 | -15616.0 / -15908.3 | -9229.9 / -9749.6 |
| ns3k/ethmac | 61,570 | place | 0 / 23 | 258,484 / 262,756 | 493,446 / 493,243 (+0.04%) | 2.31 / 1.08 | 0.66 / 0.43 | -708189.2 / -694506.1 | -4184383.0 / -4535439.4 |
| ns3k/jpeg | 66,463 | place | 0 / 14 | 266,008 / 270,456 | 469,416 / 468,869 (+0.12%) | 1.35 / 4.54 | 0.74 / 0.51 | -4171325.2 / -4796029.5 | -5242425.3 / -6095950.8 |
| ns3k/bp_multi_top | 102,088 | place | 0 / 948 | 480,375 / 527,956 | 1,520,360 / 1,533,820 (-0.88%) | 4.38 / 4.55 | 0.98 / 0.59 | -3013480.0 / -3434170.0 | -7472776.7 / -8591148.0 |
| ns3k/swerv | 108,169 | place | 0 / 779 | 586,436 / 653,465 | 1,548,799 / 1,542,980 (+0.38%) | 8.79 / 10.04 | 0.97 / 0.50 | -18273916.0 / -19366472.0 | -126056808.4 / -132678205.4 |
| ns3k/swerv_wrapper | 111,257 | place | 0 / 1865 | 626,020 / 717,257 | 1,840,327 / 1,829,299 (+0.60%) | 16.65 / 16.34 | 1.18 / 0.65 | -142386864.0 / -148282496.0 | -455174389.8 / -474594345.0 |
| ns3k/black_parrot | 164,292 | place | 0 / 916 | 769,559 / 834,156 | 2,344,008 / 2,361,130 (-0.73%) | 10.16 / 19.24 | 1.47 / 0.77 | -237797.4 / -342264.6 | -993931.8 / -1313630.5 |
| ns3k/ariane133 | 185,686 | place | 0 / 1145 | 915,357 / 997,508 | 2,438,448 / 2,432,806 (+0.23%) | 13.84 / 22.00 | 1.80 / 1.04 | -19287478.0 / -33157786.0 | -302094188.5 / -518936821.8 |
| ns3k/ariane136 | 192,379 | place | 0 / 1360 | 962,400 / 1,050,932 | 2,592,685 / 2,589,829 (+0.11%) | 10.07 / 15.77 | 2.04 / 1.20 | -46812672.0 / -47033116.0 | -794919174.1 / -798056251.4 |
| ns3k_pl_u60/serv | 1,168 | place | 0 / 0 | 5,271 / 5,505 | 9,122 / 9,138 (-0.18%) | 0.10 / 0.12 | 0.04 / 0.04 | -252.8 / -255.6 | -13.4 / -14.1 |
| ns3k_pl_u60/riscv32i | 9,837 | place | 0 / 13 | 47,298 / 49,628 | 105,261 / 105,081 (+0.17%) | 0.23 / 0.32 | 0.19 / 0.15 | -6654.6 / -8030.8 | -7240.1 / -9174.7 |
| ns3k_pl_u60/aes | 11,278 | place | 0 / 18 | 61,837 / 64,936 | 123,570 / 123,243 (+0.27%) | 0.31 / 1.43 | 0.30 / 0.24 | -4326.6 / -4689.9 | -583.7 / -653.8 |
| ns3k_pl_u60/dynamic_node | 13,358 | place | 0 / 49 | 64,769 / 69,128 | 160,331 / 160,650 (-0.20%) | 0.32 / 1.79 | 0.31 / 0.25 | -16812.9 / -16986.4 | -6424.8 / -6499.1 |
| ns3k_pl_u60/tinyRocket | 31,675 | place | 0 / 36 | 146,926 / 153,352 | 320,041 / 320,086 (-0.01%) | 0.72 / 4.28 | 0.52 / 0.40 | -9524.2 / -9480.2 | -5996.8 / -7022.1 |
| ns3k_pl_u60/ethmac | 61,570 | place | 0 / 11 | 257,498 / 261,743 | 493,511 / 493,408 (+0.02%) | 1.82 / 4.35 | 0.74 / 0.51 | -972320.8 / -972144.3 | -2510569.5 / -2515229.7 |
| ns3k_pl_u60/jpeg | 66,463 | place | 0 / 10 | 265,417 / 269,870 | 467,939 / 467,369 (+0.12%) | 1.08 / 4.75 | 0.76 / 0.54 | -7425539.0 / -7913020.5 | -9879038.0 / -10525685.8 |
| ns3k_pl_u60/bp_multi_top | 102,088 | place | 0 / 608 | 479,036 / 522,717 | 1,535,548 / 1,549,236 (-0.88%) | 8.06 / 3.29 | 1.12 / 0.73 | -2169968.8 / -2924411.2 | -5245741.6 / -7125059.1 |
| ns3k_pl_u60/swerv | 108,169 | place | 0 / 748 | 590,453 / 655,278 | 1,581,592 / 1,573,385 (+0.52%) | 17.64 / 20.19 | 1.07 / 0.60 | -26636650.0 / -36150000.0 | -186054410.2 / -251889614.8 |
| ns3k_pl_u60/swerv_wrapper | 111,257 | place | 0 / 1599 | 628,499 / 718,850 | 1,843,120 / 1,830,219 (+0.70%) | 17.66 / 20.26 | 1.21 / 0.68 | -81521672.0 / -82606680.0 | -265466347.5 / -269042679.8 |
| ns3k_pl_u60/black_parrot | 164,292 | place | 0 / 1031 | 768,419 / 834,768 | 2,368,615 / 2,385,987 (-0.73%) | 7.99 / 15.67 | 1.65 / 0.95 | -300605.9 / -410809.3 | -1324334.2 / -1617436.9 |
| ns3k_pl_u60/ariane133 | 185,686 | place | 0 / 1133 | 912,942 / 987,742 | 2,407,426 / 2,403,496 (+0.16%) | 12.60 / 21.75 | 1.91 / 1.14 | -19512950.0 / -40353728.0 | -306208702.5 / -634122141.7 |
| ns3k_pl_u60/ariane136 | 192,379 | place | 0 / 1174 | 951,844 / 1,036,088 | 2,567,059 / 2,566,166 (+0.03%) | 10.21 / 16.95 | 2.01 / 1.22 | -42378948.0 / -46634140.0 | -714366124.0 / -785326997.5 |
| ns3k_pl_u60/bp_quad | 1,404,820 | design | 603872 / 836002 | 9,593,577 / 13,411,244 | 35,931,503 / 38,029,019 (-5.52%) | 346.85 / 133.74 | 2.19 / 3.60 | -40511.8 / -40641.6 | -374415.5 / -490463.8 |
| ns3k_pl_u70/serv | 1,168 | place | 0 / 0 | 5,294 / 5,487 | 8,966 / 8,968 (-0.02%) | 0.22 / 0.55 | 0.06 / 0.05 | -255.3 / -255.3 | -12.3 / -13.4 |
| ns3k_pl_u70/riscv32i | 9,837 | place | 0 / 43 | 47,473 / 49,686 | 107,998 / 107,687 (+0.29%) | 0.74 / 2.31 | 0.23 / 0.19 | -6275.0 / -7004.8 | -6961.7 / -7967.1 |
| ns3k_pl_u70/aes | 11,278 | place | 0 / 14 | 61,949 / 64,797 | 122,155 / 121,871 (+0.23%) | 0.72 / 0.28 | 0.35 / 0.30 | -3466.1 / -3502.7 | -433.5 / -441.7 |
| ns3k_pl_u70/dynamic_node | 13,358 | place | 0 / 27 | 65,131 / 69,521 | 158,768 / 159,132 (-0.23%) | 0.35 / 2.51 | 0.36 / 0.31 | -15666.4 / -15881.4 | -6183.6 / -6275.1 |
| ns3k_pl_u70/tinyRocket | 31,675 | place | 0 / 32 | 146,252 / 152,913 | 315,892 / 316,026 (-0.04%) | 0.51 / 4.93 | 0.63 / 0.51 | -16189.5 / -15010.0 | -10090.6 / -9460.8 |
| ns3k_pl_u70/ethmac | 61,570 | place | 0 / 11 | 257,228 / 261,444 | 492,276 / 492,226 (+0.01%) | 0.39 / 1.78 | 0.74 / 0.51 | -710118.9 / -703738.8 | -2204000.8 / -2202577.9 |
| ns3k_pl_u70/jpeg | 66,463 | place | 0 / 8 | 265,145 / 269,179 | 467,098 / 466,591 (+0.11%) | 1.22 / 2.62 | 0.98 / 0.74 | -5323136.0 / -5695578.5 | -7083850.8 / -7578265.6 |
| ns3k_pl_u70/bp_multi_top | 102,088 | place | 0 / 805 | 478,959 / 524,093 | 1,514,429 / 1,527,658 (-0.87%) | 4.73 / 5.63 | 1.12 / 0.72 | -2806574.8 / -2923924.5 | -6935786.5 / -7282070.5 |
| ns3k_pl_u70/swerv | 108,169 | place | 0 / 643 | 586,992 / 653,201 | 1,561,259 / 1,554,287 (+0.45%) | 11.17 / 20.71 | 1.08 / 0.61 | -20316986.0 / -29040616.0 | -142435876.9 / -203321835.5 |
| ns3k_pl_u70/swerv_wrapper | 111,257 | place | 0 / 1776 | 629,662 / 723,509 | 1,847,354 / 1,834,899 (+0.68%) | 20.25 / 23.66 | 1.22 / 0.70 | -133962024.0 / -155549120.0 | -428166938.6 / -501049720.8 |
| ns3k_pl_u70/black_parrot | 164,292 | place | 0 / 1073 | 769,945 / 837,113 | 2,357,832 / 2,374,489 (-0.70%) | 9.67 / 19.18 | 1.65 / 0.95 | -247996.3 / -370029.5 | -1029710.8 / -1354622.2 |
| ns3k_pl_u70/ariane133 | 185,686 | place | 0 / 1116 | 911,193 / 986,963 | 2,399,136 / 2,395,339 (+0.16%) | 15.13 / 20.42 | 1.91 / 1.15 | -7821245.0 / -25075104.0 | -122431250.4 / -393022406.7 |
| ns3k_pl_u70/ariane136 | 192,379 | place | 0 / 1122 | 959,460 / 1,046,628 | 2,573,832 / 2,568,219 (+0.22%) | 13.71 / 21.91 | 2.00 / 1.22 | -27543958.0 / -27469102.0 | -465980227.6 / -464690806.8 |
| ns3k_pl_u70/bp_quad | 1,404,820 | design | 1391672 / 1862585 | 9,543,036 / 15,087,779 | 41,843,040 / 44,432,655 (-5.83%) | 518.15 / 130.93 | 10.22 / 5.93 | -127719.7 / -74513.6 | -907563.0 / -879929.9 |
| ns3k_pl_u80/serv | 1,168 | place | 0 / 0 | 5,339 / 5,530 | 8,853 / 8,853 (+0.00%) | 0.11 / 0.38 | 0.07 / 0.06 | -275.3 / -276.1 | -15.2 / -15.9 |
| ns3k_pl_u80/riscv32i | 9,837 | place | 0 / 75 | 47,479 / 49,922 | 107,146 / 107,004 (+0.13%) | 0.19 / 0.34 | 0.28 / 0.24 | -7662.3 / -8904.1 | -8442.1 / -10113.1 |
| ns3k_pl_u80/aes | 11,278 | place | 0 / 15 | 61,997 / 64,816 | 120,690 / 120,355 (+0.28%) | 0.54 / 1.72 | 0.41 / 0.36 | -2430.5 / -2344.2 | -372.6 / -367.5 |
| ns3k_pl_u80/dynamic_node | 13,358 | place | 0 / 66 | 64,992 / 69,731 | 157,491 / 157,656 (-0.10%) | 0.90 / 0.74 | 0.41 / 0.36 | -19135.1 / -19267.4 | -7305.7 / -7382.2 |
| ns3k_pl_u80/tinyRocket | 31,675 | place | 0 / 50 | 146,224 / 152,395 | 314,363 / 314,478 (-0.04%) | 1.80 / 2.68 | 0.53 / 0.41 | -13308.8 / -13533.3 | -7887.2 / -8310.2 |
| ns3k_pl_u80/ethmac | 61,570 | place | 0 / 18 | 257,883 / 262,168 | 491,827 / 491,909 (-0.02%) | 1.16 / 1.45 | 0.74 / 0.70 | -692061.1 / -690826.5 | -2462925.3 / -2778081.8 |
| ns3k_pl_u80/jpeg | 66,463 | place | 0 / 12 | 265,398 / 269,746 | 467,760 / 467,501 (+0.06%) | 0.51 / 0.85 | 0.76 / 0.53 | -6614345.5 / -6956057.5 | -8831224.8 / -9299540.0 |
| ns3k_pl_u80/bp_multi_top | 102,088 | place | 0 / 605 | 469,331 / 531,205 | 1,492,824 / 1,524,977 (-2.11%) | 7.98 / 2.83 | 0.18 / 0.72 | -3196970.2 / -3040558.2 | -8074080.3 / -7741822.0 |
| ns3k_pl_u80/swerv | 108,169 | place | 0 / 670 | 587,188 / 654,896 | 1,553,067 / 1,546,424 (+0.43%) | 20.70 / 22.04 | 1.09 / 0.61 | -26371662.0 / -28852308.0 | -181656698.9 / -199010926.6 |
| ns3k_pl_u80/swerv_wrapper | 111,257 | place | 0 / 1806 | 630,363 / 722,968 | 1,873,497 / 1,862,593 (+0.59%) | 20.22 / 26.46 | 1.22 / 0.70 | -105489576.0 / -107277344.0 | -331197317.1 / -336981426.2 |
| ns3k_pl_u80/black_parrot | 164,292 | place | 0 / 1177 | 771,674 / 840,864 | 2,351,721 / 2,370,608 (-0.80%) | 10.21 / 22.32 | 1.65 / 0.95 | -304381.4 / -381610.6 | -1082536.8 / -1291969.3 |
| ns3k_pl_u80/ariane133 | 185,686 | place | 0 / 1237 | 912,171 / 990,561 | 2,413,880 / 2,407,858 (+0.25%) | 10.47 / 22.22 | 1.91 / 1.16 | -34131916.0 / -17328060.0 | -534270115.8 / -270767226.9 |
| ns3k_pl_u80/ariane136 | 192,379 | place | 0 / 1323 | 966,894 / 1,056,836 | 2,656,602 / 2,653,591 (+0.11%) | 11.23 / 20.98 | 2.00 / 1.22 | -24243858.0 / -30063972.0 | -410889158.7 / -509203120.1 |
| ns3k_pl_u80/bp_quad | 1,404,820 | design | 1383105 / 1845421 | 10,357,334 / 14,660,288 | 34,568,647 / 36,941,669 (-6.42%) | 243.23 / 118.13 | 10.64 / 6.31 | -138224.8 / -95287.6 | -963091.2 / -1192404.0 |
| ns3k_st_u60/serv | 1,168 | place | 0 / 0 | 5,271 / 5,504 | 9,108 / 9,122 (-0.15%) | 0.11 / 0.31 | 0.07 / 0.07 | -248.1 / -249.9 | -13.1 / -13.7 |
| ns3k_st_u60/riscv32i | 9,837 | place | 0 / 13 | 47,243 / 49,596 | 105,004 / 105,063 (-0.06%) | 0.30 / 1.77 | 0.32 / 0.28 | -6611.2 / -7725.8 | -7364.9 / -8878.1 |
| ns3k_st_u60/aes | 11,278 | place | 0 / 13 | 62,033 / 64,762 | 123,786 / 123,523 (+0.21%) | 0.53 / 1.65 | 0.47 / 0.42 | -3873.5 / -3867.3 | -499.7 / -500.4 |
| ns3k_st_u60/dynamic_node | 13,358 | place | 0 / 45 | 64,539 / 68,755 | 160,110 / 160,480 (-0.23%) | 0.30 / 3.53 | 0.47 / 0.42 | -11509.4 / -11534.8 | -4564.2 / -4590.7 |
| ns3k_st_u60/tinyRocket | 31,675 | place | 0 / 51 | 147,386 / 153,056 | 320,323 / 320,617 (-0.09%) | 1.60 / 4.03 | 0.64 / 0.52 | -8497.5 / -8754.1 | -5523.7 / -6657.7 |
| ns3k_st_u60/ethmac | 61,570 | place | 0 / 19 | 258,377 / 262,539 | 496,677 / 496,569 (+0.02%) | 1.51 / 4.51 | 0.93 / 0.70 | -659622.3 / -652369.6 | -2554555.6 / -2508664.8 |
| ns3k_st_u60/jpeg | 66,463 | place | 0 / 13 | 265,494 / 269,438 | 468,342 / 467,884 (+0.10%) | 0.80 / 1.81 | 0.98 / 0.74 | -5925180.0 / -6457782.5 | -7884849.7 / -8612181.0 |
| ns3k_st_u60/bp_multi_top | 102,088 | place | 0 / 625 | 479,583 / 522,327 | 1,534,750 / 1,549,081 (-0.93%) | 5.52 / 3.38 | 0.84 / 0.44 | -1448575.1 / -2083628.0 | -3297060.1 / -4919257.1 |
| ns3k_st_u60/swerv | 108,169 | place | 0 / 598 | 589,119 / 649,984 | 1,573,935 / 1,567,535 (+0.41%) | 13.59 / 13.56 | 1.10 / 0.63 | -25549656.0 / -36702324.0 | -177764450.3 / -256059408.4 |
| ns3k_st_u60/swerv_wrapper | 111,257 | place | 0 / 1318 | 628,819 / 710,613 | 1,836,925 / 1,826,812 (+0.55%) | 22.95 / 22.22 | 1.23 / 0.71 | -66186536.0 / -87570296.0 | -214871408.6 / -284935585.8 |
| ns3k_st_u60/black_parrot | 164,292 | place | 0 / 887 | 770,912 / 835,203 | 2,368,742 / 2,386,994 (-0.76%) | 9.51 / 21.30 | 1.68 / 0.96 | -285212.2 / -409270.3 | -1307296.3 / -1661961.2 |
| ns3k_st_u60/ariane133 | 185,686 | place | 0 / 1091 | 912,672 / 983,099 | 2,404,634 / 2,403,149 (+0.06%) | 10.05 / 20.28 | 1.93 / 1.16 | -16074812.0 / -32945114.0 | -252896935.9 / -518494486.5 |
| ns3k_st_u60/ariane136 | 192,379 | place | 0 / 1165 | 952,980 / 1,033,363 | 2,564,249 / 2,563,272 (+0.04%) | 10.07 / 17.71 | 2.06 / 1.23 | -45921796.0 / -49222604.0 | -773987500.0 / -829815455.7 |
| ns3k_st_u60/bp_quad | 1,404,820 | design | 581579 / 782108 | 9,666,464 / 13,295,850 | 35,928,918 / 37,973,544 (-5.38%) | 340.33 / 83.68 | 15.07 / 10.67 | -67015.1 / -44110.6 | -407139.9 / -471919.1 |
| ns3k_st_u70/serv | 1,168 | place | 0 / 0 | 5,310 / 5,485 | 8,948 / 8,948 (+0.00%) | 0.16 / 0.42 | 0.08 / 0.08 | -263.7 / -264.0 | -13.2 / -14.6 |
| ns3k_st_u70/riscv32i | 9,837 | place | 0 / 23 | 47,645 / 49,877 | 107,488 / 107,375 (+0.11%) | 0.65 / 0.50 | 0.37 / 0.33 | -6640.7 / -6399.7 | -7525.6 / -7302.3 |
| ns3k_st_u70/aes | 11,278 | place | 0 / 14 | 62,043 / 64,844 | 122,178 / 122,029 (+0.12%) | 0.52 / 2.65 | 0.53 / 0.48 | -3785.5 / -3787.3 | -437.5 / -465.0 |
| ns3k_st_u70/dynamic_node | 13,358 | place | 0 / 26 | 64,821 / 69,067 | 158,742 / 159,040 (-0.19%) | 0.65 / 1.22 | 0.52 / 0.47 | -14899.3 / -14852.3 | -5871.2 / -5907.3 |
| ns3k_st_u70/tinyRocket | 31,675 | place | 0 / 28 | 146,496 / 152,308 | 316,637 / 316,958 (-0.10%) | 2.14 / 2.11 | 0.53 / 0.41 | -10686.5 / -15717.4 | -6875.2 / -9791.7 |
| ns3k_st_u70/ethmac | 61,570 | place | 0 / 10 | 256,916 / 260,925 | 491,325 / 491,315 (+0.00%) | 1.23 / 2.97 | 0.74 / 0.51 | -633645.2 / -649839.8 | -2076613.9 / -2097895.9 |
| ns3k_st_u70/jpeg | 66,463 | place | 0 / 11 | 264,810 / 268,829 | 467,130 / 466,581 (+0.12%) | 0.68 / 1.34 | 0.76 / 0.53 | -6454748.0 / -6793355.0 | -8592094.2 / -9039085.6 |
| ns3k_st_u70/bp_multi_top | 102,088 | place | 0 / 839 | 479,489 / 522,903 | 1,515,968 / 1,528,984 (-0.85%) | 5.17 / 7.62 | 0.88 / 0.47 | -2678937.8 / -2916317.5 | -6799543.3 / -7426857.0 |
| ns3k_st_u70/swerv | 108,169 | place | 0 / 674 | 585,791 / 647,820 | 1,560,127 / 1,555,205 (+0.32%) | 12.28 / 11.69 | 1.11 / 0.63 | -24377556.0 / -30581076.0 | -168202436.6 / -211549274.1 |
| ns3k_st_u70/swerv_wrapper | 111,257 | place | 0 / 1632 | 629,072 / 719,627 | 1,844,040 / 1,831,936 (+0.66%) | 15.00 / 20.68 | 1.24 / 0.72 | -122581688.0 / -143000512.0 | -391413432.3 / -457473065.0 |
| ns3k_st_u70/black_parrot | 164,292 | place | 0 / 846 | 772,686 / 833,968 | 2,356,964 / 2,371,394 (-0.61%) | 9.44 / 21.61 | 1.68 / 0.97 | -275088.2 / -383348.0 | -987371.1 / -1329675.9 |
| ns3k_st_u70/ariane133 | 185,686 | place | 0 / 1331 | 912,765 / 984,253 | 2,398,109 / 2,394,142 (+0.17%) | 13.37 / 20.25 | 1.93 / 1.17 | -13573776.0 / -25447818.0 | -212803321.9 / -399104278.5 |
| ns3k_st_u70/ariane136 | 192,379 | place | 0 / 1188 | 960,465 / 1,040,552 | 2,572,830 / 2,568,876 (+0.15%) | 12.48 / 18.08 | 2.05 / 1.22 | -31921320.0 / -34542956.0 | -540477849.6 / -584494088.2 |
| ns3k_st_u70/bp_quad | 1,404,820 | design | 1368294 / 1817040 | 9,457,004 / 14,973,792 | 41,796,797 / 44,378,280 (-5.82%) | 353.68 / 96.77 | 19.45 / 15.03 | -134033.1 / -83661.0 | -788289.9 / -875525.6 |
| ns3k_st_u80/serv | 1,168 | place | 0 / 0 | 5,345 / 5,523 | 8,775 / 8,769 (+0.07%) | 0.11 / 0.09 | 0.10 / 0.09 | -298.1 / -298.2 | -16.2 / -16.9 |
| ns3k_st_u80/riscv32i | 9,837 | place | 0 / 101 | 47,868 / 50,108 | 107,258 / 107,220 (+0.04%) | 1.02 / 1.69 | 0.41 / 0.37 | -6158.1 / -7291.6 | -6822.6 / -8279.2 |
| ns3k_st_u80/aes | 11,278 | place | 0 / 12 | 62,316 / 64,996 | 121,296 / 120,742 (+0.46%) | 0.32 / 0.35 | 0.58 / 0.53 | -2222.1 / -2734.3 | -362.9 / -414.7 |
| ns3k_st_u80/dynamic_node | 13,358 | place | 0 / 76 | 65,324 / 70,005 | 157,088 / 157,476 (-0.25%) | 0.97 / 0.57 | 0.34 / 0.29 | -15102.9 / -15231.4 | -5940.1 / -5999.6 |
| ns3k_st_u80/tinyRocket | 31,675 | place | 0 / 37 | 145,693 / 151,443 | 313,093 / 313,063 (+0.01%) | 2.33 / 4.51 | 0.64 / 0.52 | -14703.7 / -13057.8 | -8774.4 / -8237.2 |
| ns3k_st_u80/ethmac | 61,570 | place | 0 / 9 | 256,590 / 260,724 | 491,247 / 491,394 (-0.03%) | 0.90 / 3.74 | 0.74 / 0.51 | -613106.6 / -616990.1 | -1727871.9 / -2806030.6 |
| ns3k_st_u80/jpeg | 66,463 | place | 0 / 12 | 265,898 / 269,901 | 469,368 / 469,146 (+0.05%) | 0.72 / 2.32 | 0.76 / 0.53 | -6026162.5 / -6187792.5 | -8056054.8 / -8284595.2 |
| ns3k_st_u80/bp_multi_top | 102,088 | place | 0 / 692 | 483,010 / 530,409 | 1,510,796 / 1,525,140 (-0.94%) | 6.49 / 8.20 | 0.88 / 0.48 | -2906289.2 / -2804823.0 | -7411541.0 / -7137008.6 |
| ns3k_st_u80/swerv | 108,169 | place | 0 / 664 | 585,476 / 649,028 | 1,552,262 / 1,546,963 (+0.34%) | 12.55 / 16.96 | 1.11 / 0.64 | -20143202.0 / -22722612.0 | -140358910.0 / -158107566.1 |
| ns3k_st_u80/swerv_wrapper | 111,257 | place | 0 / 1698 | 630,474 / 718,977 | 1,874,203 / 1,863,083 (+0.60%) | 22.15 / 22.95 | 1.24 / 0.73 | -93533392.0 / -103374984.0 | -292842373.1 / -323808002.0 |
| ns3k_st_u80/black_parrot | 164,292 | place | 0 / 1177 | 772,086 / 840,775 | 2,358,125 / 2,375,206 (-0.72%) | 12.01 / 23.00 | 1.68 / 0.98 | -225642.2 / -323093.0 | -945939.0 / -1187109.6 |
| ns3k_st_u80/ariane133 | 185,686 | place | 0 / 1314 | 913,584 / 988,185 | 2,412,745 / 2,408,114 (+0.19%) | 10.01 / 20.30 | 1.92 / 1.18 | -34385364.0 / -17116312.0 | -538368376.8 / -267480842.2 |
| ns3k_st_u80/ariane136 | 192,379 | place | 0 / 1359 | 968,339 / 1,052,495 | 2,653,994 / 2,652,847 (+0.04%) | 10.26 / 20.05 | 2.00 / 1.23 | -29625128.0 / -35402632.0 | -499667337.2 / -596859682.8 |
| ns3k_st_u80/bp_quad | 1,404,820 | design | 1372059 / 1841416 | 10,050,722 / 14,568,855 | 34,431,899 / 36,896,211 (-6.68%) | 513.64 / 106.70 | 23.75 / 19.41 | -138920.8 / -98161.5 | -1000185.8 / -1155090.7 |
| orfs_asap7/gcd | 390 | reference | 0 / 0 | 1,601 / 1,614 | 1,093 / 1,093 (+0.00%) | 0.65 / 0.34 | 0.00 / 0.00 | -34.9 / -34.9 | -0.1 / -0.1 |
| orfs_asap7/gcd-ccs | 390 | reference | 0 / 0 | 1,602 / 1,617 | 1,144 / 1,144 (+0.00%) | 0.10 / 0.05 | 0.00 / 0.00 | -35.6 / -34.8 | -0.1 / -0.1 |
| orfs_asap7/riscv32i | 9,923 | reference | 0 / 19 | 53,406 / 57,103 | 66,159 / 66,597 (-0.66%) | 0.26 / 0.24 | 0.12 / 0.07 | -10.1 / -10.9 | -1.4 / -1.6 |
| orfs_asap7/riscv32i-mock-sram | 9,970 | reference | 0 / 17 | 54,832 / 59,051 | 63,940 / 63,989 (-0.08%) | 0.35 / 0.39 | 0.16 / 0.11 | -63.4 / -74.0 | -18.8 / -22.4 |
| orfs_asap7/aes | 12,268 | reference | 0 / 9 | 68,473 / 72,566 | 66,051 / 66,061 (-0.02%) | 0.24 / 0.22 | 0.40 / 0.34 | -7.2 / -8.6 | -0.1 / -0.1 |
| orfs_asap7/mock-alu | 14,007 | reference | 0 / 22 | 57,130 / 61,990 | 58,416 / 58,252 (+0.28%) | 0.37 / 0.27 | 0.45 / 0.39 | -293.4 / -293.3 | -29.1 / -29.7 |
| orfs_asap7/dynamic_node | 14,841 | reference | 0 / 11 | 65,074 / 69,195 | 66,301 / 66,299 (+0.00%) | 0.32 / 0.25 | 0.45 / 0.44 | -36.0 / -34.8 | -0.2 / -0.2 |
| orfs_asap7/picorv32 | 20,548 | reference | 0 / 3 | 90,235 / 93,467 | 90,944 / 91,268 (-0.35%) | 0.26 / 0.21 | 0.59 / 0.51 | -135.4 / -136.1 | -29.7 / -30.5 |
| orfs_asap7/jpeg | 56,645 | reference | 0 / 15 | 226,407 / 234,571 | 200,305 / 200,936 (-0.31%) | 0.53 / 0.34 | 0.55 / 0.34 | -93.5 / -97.4 | -21.2 / -22.0 |
| orfs_asap7/ethmac | 58,416 | reference | 0 / 33 | 254,038 / 264,633 | 240,089 / 240,828 (-0.31%) | 0.61 / 0.39 | 0.77 / 0.54 | -82.8 / -83.2 | -1.4 / -1.4 |
| orfs_asap7/tpu | 61,498 | reference | 0 / 5 | 204,861 / 208,321 | 150,336 / 150,492 (-0.10%) | 0.40 / 0.32 | 1.12 / 0.89 | -388.2 / -388.8 | -510.9 / -513.8 |
| orfs_asap7/swerv | 103,597 | reference | 0 / 378 | 570,290 / 631,317 | 816,336 / 822,142 (-0.71%) | 1.07 / 0.80 | 2.02 / 1.52 | -112.8 / -111.8 | -1.4 / -1.3 |
| orfs_asap7/cva6 | 126,963 | reference | 0 / 341 | 593,494 / 648,472 | 689,932 / 694,934 (-0.72%) | 1.22 / 0.95 | 0.99 / 1.58 | -63.5 / -64.4 | -3.6 / -3.6 |
| orfs_asap7/coralnpu | 173,640 | reference | 0 / 1695 | 964,060 / 1,099,694 | 1,517,033 / 1,525,041 (-0.53%) | 3.92 / 2.35 | 1.76 / 1.09 | -1908.8 / -1919.4 | -10090.0 / -10194.0 |
| orfs_asap7/jpeg_x20 | 1,036,124 | reference | 0 / 18512 | 5,868,668 / 6,459,810 | 9,437,301 / 9,336,523 (+1.08%) | 87.30 / 23.86 | 9.40 / 4.47 | -13086.8 / -5882.2 | -759213.7 / -355141.4 |
| orfs_nangate45/gcd | 724 | reference | 0 / 0 | 2,365 / 2,416 | 5,594 / 5,580 (+0.25%) | 0.14 / 0.43 | 0.01 / 0.00 | -153.3 / -154.3 | -6.8 / -6.8 |
| orfs_nangate45/ibex | 16,758 | reference | 0 / 43 | 80,610 / 86,843 | 335,667 / 332,925 (+0.82%) | 0.43 / 0.35 | 0.51 / 0.44 | 0.0 / 0.0 | 0.0 / 0.0 |
| orfs_nangate45/picorv32 | 21,668 | reference | 0 / 48 | 83,288 / 88,531 | 323,192 / 322,374 (+0.25%) | 0.39 / 0.35 | 0.65 / 0.58 | -305.4 / -309.8 | -26.9 / -27.2 |
| orfs_nangate45/tinyRocket | 33,583 | reference | 0 / 100 | 143,828 / 156,345 | 640,454 / 640,685 (-0.04%) | 0.65 / 0.43 | 0.29 / 0.81 | -117.5 / -118.6 | -49.6 / -54.8 |
| orfs_nangate45/tpu | 59,832 | reference | 0 / 10 | 195,745 / 199,612 | 565,588 / 565,462 (+0.02%) | 0.47 / 0.34 | 0.90 / 0.73 | -413.8 / -413.8 | -336.5 / -337.0 |
| orfs_nangate45/jpeg | 71,148 | reference | 0 / 114 | 236,293 / 248,339 | 742,407 / 740,566 (+0.25%) | 0.74 / 0.45 | 1.30 / 1.10 | -81.4 / -84.9 | -29.5 / -30.3 |
| orfs_nangate45/swerv | 98,031 | reference | 0 / 2068 | 538,604 / 601,580 | 2,733,107 / 2,655,020 (+2.94%) | 6.39 / 1.39 | 1.53 / 1.51 | -700.7 / -705.3 | -369.0 / -351.1 |
| orfs_nangate45/cva6 | 120,251 | reference | 0 / 737 | 539,149 / 589,448 | 2,298,163 / 2,290,083 (+0.35%) | 1.38 / 0.92 | 1.59 / 1.20 | -1424.9 / -1474.5 | -5185.6 / -5228.3 |

</details>

Overflow: cugr reaches 0 on 156 of 177 designs (pattern: 12) and lowers the total by 29%; where neither reaches 0 (the
ISPD 2015 designs, the NS3K bp_quad variants, a few ICCAD 2025 / ISPD 2019 ones) it is 19% (mgc_edit_dist_a) to 99.9%
lower. Vias 7.9% fewer (geomean), wirelength +0.15% (ISPD 2015 +3.8%: the maze detours around congestion; up to +28% on
mgc_pci_bridge32_a). Time: about the same in geomean (0.98x), faster on most NS3K designs, slower where the maze runs
(ISPD 2015 4.6x, up to 25x). Peak GPU memory 1.36x.

**Timing.** WNS is better on 85, the same on 18 and worse on 31 of the 134 timed designs; on half of them within 4% of
pattern's WNS, but not always. On asap7 jpeg_x20, WNS -13.1 ns against -5.9 ns: its 20-way `ena` input net runs on the
low layers under cugr (9.0 ns of wire delay against 2.8 ns); on ICCAD 2025 ariane -44 ps against -28 ps; on the
overfilled NS3K ariane133 placements it swings both ways (80% utilization about 2x worse, 70% about 3x better). cugr
alone is not timing-driven: for timing-critical designs keep the default `engine='pattern'`, or add its timing term with
`timing=True` (below).

ISPD 2018 / 2019 contest placements against OpenROAD's `global_route` (`-congestion_iterations 30
-allow_congestion`, adjustment 0) run by an older OpenROAD build (aarch64 docker image; not the image above). Its
gcell is 5,700 dbu on ISPD 2018 test1-3 (Attar: 6,000), the same elsewhere. Vias: level changes summed over its
`write_global_route_segments` output, as `GlobalRoutes.vias()` counts them. Overflow: Attar's 3D total for the two
Attar routers; OpenROAD's from its own congestion report and its own capacities.

| design | WL cugr / OpenROAD | vias cugr / default / OpenROAD | overflow cugr / default / OpenROAD (its own) |
|---|---|---|---|
| ispd2018 test1 | 125,805 / 125,437 (+0.29%) | 13,409 / 14,547 / 15,095 (-11.2%) | 0 / 2 / 0 |
| ispd2018 test2 | 2,011,743 / 2,008,514 (+0.16%) | 147,761 / 173,910 / 163,476 (-9.6%) | 0 / 435 / 0 |
| ispd2018 test3 | 2,190,591 / 2,195,870 (-0.24%) | 149,369 / 178,448 / 164,191 (-9.0%) | 0 / 217 / 0 |
| ispd2018 test4 | 3,205,116 / 3,218,413 (-0.41%) | 370,815 / 445,495 / 396,764 (-6.5%) | 0 / 408 / 0 |
| ispd2018 test5 | 3,306,396 / 3,307,672 (-0.04%) | 623,388 / 693,626 / 618,051 (+0.9%) | 0 / 595 / 0 |
| ispd2018 test6 | 4,381,981 / 4,378,644 (+0.08%) | 926,429 / 996,421 / 917,139 (+1.0%) | 0 / 362 / 0 |
| ispd2018 test7 | 7,855,944 / 7,859,017 (-0.04%) | 1,523,296 / 1,663,773 / 1,506,301 (+1.1%) | 0 / 962 / 0 |
| ispd2018 test8 | 7,881,846 / 7,886,887 (-0.06%) | 1,526,128 / 1,667,097 / 1,509,898 (+1.1%) | 0 / 923 / 0 |
| ispd2018 test9 | 6,804,592 / 6,804,706 (-0.00%) | 1,516,592 / 1,607,594 / 1,503,690 (+0.9%) | 0 / 192 / 0 |
| ispd2018 test10 | 8,146,650 / 8,154,376 (-0.09%) | 1,601,812 / 1,742,946 / 1,591,174 (+0.7%) | 0 / 1073 / 0 |
| ispd2019 test1 | 86,944 / 86,884 (+0.07%) | 28,363 / 29,219 / 27,708 (+2.4%) | 0 / 0 / 0 |
| ispd2019 test2 | 3,007,317 / 3,010,254 (-0.10%) | 612,330 / 661,549 / 604,213 (+1.3%) | 0 / 363 / 0 |
| ispd2019 test3 | 120,093 / 121,261 (-0.96%) | 48,923 / 50,545 / 48,882 (+0.1%) | 0 / 17 / 0 |
| ispd2019 test4 | 6,328,683 / 6,271,539 (+0.91%) | 244,840 / 326,138 / 301,970 (-18.9%) | 310 / 85869 / 61 |
| ispd2019 test5 | 1,106,721 / 1,108,497 (-0.16%) | 55,488 / 62,784 / 64,576 (-14.1%) | 227 / 21917 / 0 |
| ispd2019 test6 | 7,933,699 / 7,941,469 (-0.10%) | 1,534,940 / 1,654,850 / 1,514,643 (+1.3%) | 0 / 989 / 0 |
| ispd2019 test7 | 14,683,204 / 14,682,543 (+0.00%) | 2,973,794 / 3,224,799 / 2,934,994 (+1.3%) | 0 / 1830 / 0 |
| ispd2019 test8 | 22,643,164 / 22,657,471 (-0.06%) | 4,555,862 / 4,917,024 / 4,513,773 (+0.9%) | 0 / 1443 / 0 |
| ispd2019 test9 | 34,826,416 / 34,825,965 (+0.00%) | 7,540,282 / 8,080,008 / 7,464,866 (+1.0%) | 0 / 2971 / 0 |
| ispd2019 test10 | 34,496,430 / 34,513,494 (-0.05%) | 7,477,045 / 8,000,285 / 7,394,996 (+1.1%) | 16 / 52496 / 0 |

Overflow is not like for like on ISPD 2019 test4 / test5 / test10: this OpenROAD's capacities and pins differ from
Attar's there. Its routes, put on Attar's capacities, overflow by 489 (test4), 194 (test5) and 222 (test10). On
test5, Attar puts 71 pins in gcells whose edges all have capacity 0 (its routes end three gcell rows away from
Attar's pin for such nets), so under Attar's model at least 202 overflow is forced. Vias are 1-2.4% above this
OpenROAD's on the large designs; the excess is in nets of 11 pins or more, and this OpenROAD derates the upper
layers by their line-to-via pitch (Metal6 / Metal8 2.5x less capacity than Attar's track count), which keeps its
routes lower.

### `timing=True`: timing-driven GR on the cugr engine (`attar.algo.tdgr`)

`d.global_route(timing=True)` (`attar.algo.tdgr`; it implies `engine='cugr'`) is cugr with one more cost term. Each
sink pin gets a criticality weight from its setup slack in the timing of plain cugr's routes:
`sigmoid(10 (-slack / |WNS| - 0.5))`, boosted by the number of violating worst paths through the pin. Every wire and
via of a tree edge then also costs `lam` times its first-order change of the sinks' weighted Elmore delay. This uses
the per-layer r and c of the GR parasitics, the downstream weights and capacitance, the upstream wire resistance,
and the driver's resistance (the slope of its Liberty delay table). So critical nets take low-R layers and short
paths. The weight decays over the rip-up rounds, so critical nets still give way where overflow remains.

The tree of each critical net is picked among several by its weighted Elmore delay plus length. The candidates
are Prim-Dijkstra trees of alpha 0.3 (grt's), 0, 0.45, 0.6, 0.8 and 1, plus one tree with a per-sink alpha (the
sink's weight over the net's largest). That last tree gives the critical sinks short paths from the driver and joins
the other sinks as a spanning tree. The weights come from routed timing (placement slack misses critical pins:
asap7 riscv32i has no violation at placement). TDGR first routes with plain cugr and times its routes. The timed run
then starts from that run's final state: only the nets with a weight of at least 0.5 are ripped up and routed again
with the timing term, first, and the negotiation and maze stages clean up the overflow as usual. Where overflow
remains, a guard routes again with the same weights on grt's trees (then also at decay 0.5), and otherwise returns
the plain run, keeping the lowest overflow.

Starting from cugr's state halves the run time against routing from scratch with weights from the evaluation router
(the table's numbers), with the same results: on 30 designs WNS x0.657 against x0.659 and TNS x0.609 against x0.604
of cugr's, vias +2.6% against +2.8%, overflow 0. Over seeds 1 and 2 on nine noisy designs it is within 0.4%. On 12
designs timed one at a time on one GPU it takes 2.3x cugr's time (from 4.1x); most of the rest is the plain run, the
timing analysis, and the timed run, which still rips up most nets on designs where most paths fail (coralnpu: 94% of
the pins carry a weight).

Most of the extra vias are on the most critical nets, which climb to the low-resistance layers. That climb is the
gain: a via cost in the timing term (a fictitious via resistance; the ICCAD 2025 tech's vias have none) gives the
gain up at once (aes_cipher_top WNS -57 back to -100 ps). Ripping up fewer nets (a weight of 0.8 or 0.95 instead of
0.5) saves only 0.3-0.6% of vias. Instead TDGR routes with a via cost of 2.5 instead of cugr's 1.5 (`via_cost=`), in
both runs. Critical nets still climb, and the others keep fewer vias. On 30 designs at seeds 0, 1 and 2:

| seed | vias vs cugr (1.5 / 2.5) | WNS vs cugr (1.5 / 2.5) | TNS vs cugr (1.5 / 2.5) | WL (1.5 / 2.5) |
|---|---|---|---|---|
| 0 | +2.56% / +0.56% | x0.657 / x0.660 | x0.609 / x0.616 | +0.02% / +0.43% |
| 1 | +2.62% / +0.52% | x0.650 / x0.653 | x0.608 / x0.614 | +0.04% / +0.50% |
| 2 | +2.59% / +0.53% | x0.652 / x0.655 | x0.605 / x0.613 | +0.04% / +0.47% |

Designs without per-layer RC (e.g. ICCAD 2015 superblue: only `set_wire_rc`): the routed parasitics have no wire RC,
as in OpenROAD (`estimate_parasitics -global_routing` takes `set_layer_rc`, else the LEF's layer RC, never
`set_wire_rc`), so `timing=True` is plain cugr there (at `via_cost=2.5`, or at cugr's own where the gate picks it).

On NS3K (91 designs of the full zoo) vias grow 12% on average: that tech's lower layers are 37x as resistive as M11
and most nets are critical, so the climb pays (WNS x0.16-0.19 of cugr's). `max_rip=0.25` (at most a quarter of the
nets ripped up) halves the extra vias on ns3k swerv at the same WNS, but ns3k aes then keeps half its gain (x0.086
instead of x0.044); it stays off by default.

Overflow is 0 on all of them. The dearer via only in the timed run (the plain run at 1.5) gives vias +0.9% at
slightly worse timing. Re-weighting after the timed run (time it, rip up the nets that became critical, from the
timed run's state) gained nothing.

It was compared with cugr on 30 designs (at cugr's via cost); the table shows 15 of them. ORFS designs use the reference placements; the ICCAD 2025 designs use
a `d.place()` placement. WNS and TNS come from `d.timing(routes=...)`, in ps:

| design | WNS cugr / tdgr | TNS cugr / tdgr | vias tdgr vs cugr | WL | overflow cugr / tdgr |
|---|---|---|---|---|---|
| asap7 aes | -7.2 / -6.3 | -62 / -50 | -0.0% | +0.0% | 0 / 0 |
| asap7 cva6 | -63.5 / -61.1 | -3,557 / -3,288 | +0.0% | +0.0% | 0 / 0 |
| asap7 jpeg | -93.5 / -87.5 | -21,218 / -19,301 | +0.7% | +0.1% | 0 / 0 |
| asap7 riscv32i | -10.1 / 0.0 | -1,378 / 0 | +0.1% | +0.1% | 0 / 0 |
| asap7 riscv32i-mock-sram | -63.4 / -30.1 | -18,828 / -3,722 | +1.1% | +0.2% | 0 / 0 |
| asap7 swerv | -112.8 / -105.3 | -1,426 / -1,247 | +0.0% | +0.0% | 0 / 0 |
| nangate45 jpeg | -81.4 / -76.1 | -29,508 / -25,698 | +0.8% | -0.1% | 0 / 0 |
| nangate45 swerv | -700.7 / -666.0 | -399,109 / -340,697 | -0.1% | -0.3% | 0 / 0 |
| iccad2025 aes | -98.3 / -48.0 | -11,578 / -3,462 | +1.9% | -0.0% | 0 / 0 |
| iccad2025 aes_cipher_top | -135.7 / -56.1 | -17,697 / -5,489 | +3.3% | -0.3% | 0 / 0 |
| iccad2025 ac97_top | -372.8 / -153.8 | -269,451 / -129,634 | +12.0% | +0.0% | 0 / 0 |
| iccad2025 fpu | -511.7 / -465.1 | -11,044 / -8,679 | +2.5% | -0.2% | 0 / 0 |
| iccad2025 mc_top | -168.2 / -135.2 | -68,298 / -49,277 | +5.6% | -0.3% | 0 / 0 |
| iccad2025 pci_bridge32 | -819.7 / -257.5 | -739,448 / -185,517 | +7.2% | +0.2% | 0 / 0 |
| iccad2025 ariane | -303.8 / -276.4 | -302,494 / -248,386 | +0.9% | -0.1% | 0 / 0 |

Geometric means over the 29 designs with negative WNS, leaving out riscv32i (which closes):

- WNS x0.82 and TNS x0.75 of cugr's.
- By suite: asap7 x0.91 / x0.83; nangate45 x0.98 / x0.94; iccad2025 x0.64 / x0.58.
- Vias +2.9% (iccad2025 +6.8%, the others +1.0%).
- Wirelength +0.0%.
- Run time 2.3x cugr's on the GPU (see above).
- Overflow 0 on all 30; the guard acted on ariane, mc_top and nangate45 swerv.

The gains hold on placements the defaults were not tuned on. On 16 designs placed by `d.place()` at another seed
(the ORFS ones without their reference placement), WNS goes to x0.70 and TNS to x0.60 of cugr's, with vias +4.3%.
WNS improves on all 16 (ac97 -387 to -149, pci -776 to -312, nangate45 ibex -74 to -23), and overflow is 0
throughout.

On the congested ICCAD 2025 designs, cugr with 16 maze rounds now routes mempool_tile_wrap to an overflow of 1-3
and NV_NVDLA_partition_c to 14-20, far below the gate (1e-4 of the vias, about 110-135). TDGR therefore runs on
both. Over three seeds (WNS ps, TNS M ps):

| design | seed | cugr WNS / TNS / ov | TDGR at via cost 1.5 | TDGR at 2.5 (default) |
|---|---|---|---|---|
| mempool_tile_wrap | 0 | -1320 / -12.88 / 3 | -1273 / -12.62 / 1, vias +7.4% | -1276 / -13.00 / 1, vias +2.6% |
| mempool_tile_wrap | 1 | -1310 / -13.18 / 1 | -1277 / -13.06 / 0, vias +8.5% | -1314 / -13.21 / 1, vias -1.5% |
| mempool_tile_wrap | 2 | -1313 / -13.18 / 1 | -1274 / -13.07 / 0, vias +8.5% | -1281 / -12.70 / 0, vias +1.7% |
| NV_NVDLA_partition_c | 0 | -1964 / -43.79 / 20 | -1972 / -43.73 / 1, vias +3.7% | -1851 / -43.13 / 2, vias -0.3% |
| NV_NVDLA_partition_c | 1 | -1958 / -43.61 / 17 | -1928 / -42.93 / 5, vias +3.6% | -1803 / -43.47 / 2, vias -0.4% |
| NV_NVDLA_partition_c | 2 | -1986 / -43.56 / 14 | -1809 / -43.19 / 0, vias +3.5% | -1776 / -43.70 / 2, vias -0.2% |

Overflow is never above cugr's (the guard's retry on grt's trees often brings it lower). The gains there are small,
because most of the path delay is not in the wires. The gate (`congested=1e-4`) stays: it only catches the old
regime, where cugr leaves an overflow of about 1000 and the timing term adds more. Where it fires, plain cugr also
routes at its own via cost (1.5) and the plain run of the lower overflow is returned (the 1.5 one on a tie), so the
overflow is never above `engine='cugr'`'s; WNS can then differ from cugr's when the 2.5 run wins (large designs
below).

WNS is worse than cugr's on two designs, asap7 and nangate45 picorv32, by 1.3 and 0.9 ps. Hold slack is never worse.

The gain depends on how much of the path delay is wire resistance. Scaling the routed wires' R by 0.3 on the
violating nets bounds it: riscv32i-mock-sram -63 to -23 ps, pci_bridge32 -820 to -228 ps, but nangate45 jpeg only
-81 to -78 ps. There, cell delay dominates.

**Hotspot repair** (`hotspot=True`, 1.1.4; off by default; `attar.algo.hotspot.repair`). After routing, while
overflow remains: the overflowing gcell edges grouped into disjoint regions; in each, its nets on full edges
re-solved inside it, pins and border crossings fixed, by an integer program over candidate trees (least overflow,
then vias and wire); a region never gets worse (since 1.1.9 in that order: it keeps its routes unless its exact overflow,
or at the same overflow its changed nets' via_weight x vias + wire, goes down). On designs with static timing the critical nets keep their routes
and a WNS / TNS guard checks the result. Zoo designs with overflow after cugr, in the wall-clock mode: `hotspot_params={'work_limit':
None, 'time_budget': 1800}` (so `cg_rounds` 10, `time_limit=20` s per program, `work_budget` None (its default in
this mode since 1.1.5), `region_time=None`, the other parameters their defaults; from 1.1.5 on the closest setting, not bit for bit), GB10 (1.1.1 base; spot checks on 1.1.4 match; the default `work_limit=50` gives other numbers):

| design | overflow 3D, cugr -> hotspot (seeds 0 / 1 / 2) | vias | WL | WNS / TNS |
|---|---|---|---|---|
| ispd2019 test5 | 227 / 230 / 227 -> 202 / 202 / 202 (lower bound 202) | -0.4 to -0.5% | -0.01 to -0.08% | – |
| ispd2019 test4 | 310 / 303 / 308 -> 241 / 241 / 241 | -0.5% | -0.15% | – |
| ispd2019 test10 | 16 / 16 / 16 -> 16 / 0 / 0 | 0% | 0% | – |
| mgc_pci_bridge32_a | 1596 / 1452 / 1562 -> 1110 / 1120 / 1296 | -1.6 to -2.0% | -1.0 to -1.2% | – |
| mgc_pci_bridge32_b | 122 / 127 / 131 -> 116 / 117 / 116 | -0.3 to -0.4% | -0.3% | – |
| mgc_fft_a | 176 / 177 / 176 -> 166 / 166 / 166 | -1.1 to -1.3% | -1.0 to -1.4% | – |
| mgc_fft_b | 3897 / 3845 / 3801 -> 2898 / 2855 / 2867 | -7.0 to -7.7% | -2.2 to -2.6% | – |
| mgc_des_perf_a | 10295 / 10363 / 10504 -> 7498 / 7458 / 7545 | -4.3 to -4.9% | -2.2 to -2.5% | – |
| mgc_edit_dist_a | 84333 / 84131 / 84047 -> 70988 / 70267 / 70197 | -3.7 to -4.3% | -2.4 to -2.8% | – |
| mgc_matrix_mult_a | 1537 / 1537 / 1529 -> 1307 / 1307 / 1306 | -0.6 to -0.8% | -0.3 to -0.4% | – |
| mgc_matrix_mult_b | 17058 / 14861 / 17906 -> 5182 / 4776 / 5053 | -4.1 to -4.8% | -4.3 to -5.0% | – |
| mgc_matrix_mult_c | 1207 / 1213 / 1214 -> 1031 / 1031 / 1031 | -0.4% | -0.2% | – |
| iccad2025 NV_NVDLA_partition_c | 10 / 13 / 29 -> 2 / 3 / 17 | -0.02 to -0.04% | -0.02 to -0.05% | same / same |
| iccad2025 mempool_tile_wrap | 1 / 3 / 0 -> 0 / 0 / 0 | +4 / +8 vias | 0% | same / same |
| iccad2025 netcard_fast (placed) | 285543 / 284690 / 290479 -> 118260 / 128337 / 126490 | -5.8 to -6.9% | -0.04 to -0.26% | same / same |
| ns3k pl_u80 bp_quad | 1383105 / 1381567 / 1391801 -> 1047334 / 1034545 / 1040839 | -3.3 to -3.9% | -0.4 to -0.5% | same or better / -9 to -10% |

Default mode against the wall-clock mode with a per-region budget (1.1.5, column generation off in the default mode;
from 1.1.8 it runs on repairs under 4000 first-round pieces, so pci_bridge32_b (563 pieces) takes 5 s there, same
overflow: see the 1.1.8 table below; GB10; cugr's seed-0
routes in the zoo placement; the deterministic default `work_limit=50` with `work_budget` 300000, and `work_limit=None,
region_time=20` with `work_budget` None; overflow 3D after / seconds of the repair):

| design | cugr overflow 3D | default | `work_limit=None, region_time=20` |
|---|---|---|---|
| mgc_pci_bridge32_b | 122 | 116 / 3.8 s | 116 / 5.7 s |
| mgc_des_perf_a | 10295 | 7637 / 68 s | 7483 / 181 s |
| mgc_matrix_mult_b | 17058 | 4917 / 316 s | 5128 / 263 s |
| mgc_edit_dist_a | 84333 | 67687 / 404 s | 65766 / 476 s |

1.1.8 default against the wall-clock mode (GB10, with a second GB10-class host for some reference runs, same host per
design; cugr's seed-0 routes; the default `work_limit=50`, `cg_pieces=4000`, `cg_tol=0.02` against `work_limit=None,
region_time=20`; 1.1.5 default: column generation off; WL in um; Δ and (x) against the wall-clock mode; times carry
about ±20% noise from concurrent jobs, test10's 1.84x included). With column generation on, small repairs take
0.46-1.19x the wall-clock mode's time:

| design | first-round pieces | wall-clock mode: overflow / WL / vias / s | 1.1.5 default: overflow (Δ) / WL Δ / vias Δ | 1.1.8 default: overflow (Δ) / WL Δ / vias Δ / s (x) | column generation |
|---|---|---|---|---|---|
| ns3k_pl_u80_bp_quad | 318712 | 1126693 / 34512661 / 9917003 / 497 s | 1216342 (+8.0%) / -0.61% / +2.52% | 1216342 (+8.0%) / -0.61% / +2.52% / as 1.1.5 (next table) | off |
| ispd2015_mgc_superblue12 (posdir) | 147391 | 73097 / 40979068 / 9177848 / 429 s | 78611 (+7.5%) / -0.24% / +0.41% | 78611 (+7.5%) / -0.24% / +0.41% / as 1.1.5 (next table) | off |
| iccad2025_netcard_fast (posdir) | 102822 | 155407 / 4017988 / 2721283 / 766 s | 105815 (-31.9%) / -0.10% / +5.25% | 105815 (-31.9%) / -0.10% / +5.25% / as 1.1.5 (next table) | off |
| ispd2015_mgc_edit_dist_a | 31751 | 66860 / 5574321 / 590561 / 459 s | 67687 (+1.2%) / -0.16% / +0.49% | 67687 (+1.2%) / -0.16% / +0.49% / as 1.1.5 (next table) | off |
| ispd2015_mgc_matrix_mult_b | 14626 | 5285 / 4295316 / 554355 / 253 s | 4917 (-7.0%) / -0.31% / -0.29% | 4917 (-7.0%) / -0.31% / -0.29% / as 1.1.5 (next table) | off |
| ispd2015_mgc_fft_b | 7369 | 2838 / 1183542 / 136698 / 87 s | 2907 (+2.4%) / +0.21% / +0.50% | 2907 (+2.4%) / +0.21% / +0.50% / as 1.1.5 (next table) | off |
| ispd2015_mgc_des_perf_a | 6802 | 7497 / 2814660 / 428536 / 179 s | 7637 (+1.9%) / +0.01% / +0.12% | 7637 (+1.9%) / +0.01% / +0.12% / as 1.1.5 (next table) | off |
| ispd2015_mgc_matrix_mult_c (posdir) | 2781 | 1031 / 3809352 / 551994 / 26 s | 1041 (+1.0%) / +0.02% / +0.01% | 1031 (+0.0%) / +0.01% / +0.01% / 15 s (0.59x) | on |
| ispd2015_mgc_matrix_mult_a (posdir) | 2468 | 1310 / 4217226 / 558037 / 30 s | 1325 (+1.1%) / +0.03% / +0.06% | 1311 (+0.1%) / +0.03% / +0.04% / 19 s (0.63x) | on |
| ispd2015_mgc_pci_bridge32_a | 2385 | 1110 / 738822 / 111684 / 56 s | 1137 (+2.4%) / +0.03% / +0.12% | 1132 (+2.0%) / +0.02% / +0.08% / 55 s (0.97x) | on |
| iccad2025_NV_NVDLA_partition_c (posdir) | 1791 | 3 / 2784554 / 1345854 / 30 s | 6 (+100.0%) / +0.01% / +0.01% | 3 (+0.0%) / +0.01% / +0.01% / 20 s (0.65x) | on |
| ispd2019_test4 | 1033 | 241 / 6319272 / 243547 / 27 s | 245 (+1.7%) / +0.01% / +0.03% | 242 (+0.4%) / +0.01% / +0.04% / 14 s (0.53x) | on |
| before_fp orfs_nangate45_swerv_wrapper | 942 | 32791 / 174220 / 215559 / 201 s | 32481 (-0.9%) / +3.36% / +2.83% | 32478 (-1.0%) / +3.25% / +0.20% / 183 s (0.91x) | on |
| before_fp orfs_nangate45_bp_multi_top | 800 | 79848 / 301951 / 255717 / 101 s | 79797 (-0.1%) / +0.57% / +2.21% | 79753 (-0.1%) / +0.43% / +0.01% / 50 s (0.50x) | on |
| before_fp orfs_nangate45_bp_be_top | 722 | 30127 / 126728 / 145658 / 79 s | 30110 (-0.1%) / +0.48% / +3.87% | 30100 (-0.1%) / +0.35% / -0.14% / 36 s (0.46x) | on |
| ispd2015_mgc_fft_a (posdir) | 585 | 166 / 1050402 / 132637 / 14 s | 166 (+0.0%) / +0.11% / +0.09% | 166 (+0.0%) / +0.06% / +0.10% / 8 s (0.57x) | on |
| ispd2015_mgc_pci_bridge32_b (posdir) | 563 | 116 / 1010835 / 119942 / 6 s | 116 (+0.0%) / +0.01% / +0.02% | 116 (+0.0%) / +0.01% / +0.02% / 5 s (0.82x) | on |
| iccad2025_NV_NVDLA_partition_c | 522 | 0 / 2537800 / 1306422 / 15 s | 0 (+0.0%) / +0.00% / +0.01% | 0 (+0.0%) / +0.02% / +0.03% / 8 s (0.55x) | on |
| ispd2019_test5 | 464 | 202 / 1105785 / 55243 / 6 s | 207 (+2.5%) / +0.00% / +0.04% | 202 (+0.0%) / -0.00% / +0.03% / 5 s (0.86x) | on |
| before_fp orfs_asap7_riscv32i | 415 | 2724 / 7090 / 14004 / 21 s | 3115 (+14.4%) / +6.16% / +31.62% | 2724 (+0.0%) / +0.04% / +0.00% / 22 s (1.06x) | on |
| before_fp orfs_nangate45_ariane136 | 400 | 44675 / 213849 / 433459 / 12 s | 44675 (+0.0%) / +0.06% / +1.30% | 44675 (+0.0%) / +0.00% / +0.00% / 12 s (1.03x) | on |
| before_fp orfs_asap7_ibex | 400 | 5335 / 5476 / 33659 / 15 s | 5335 (+0.0%) / +0.05% / +10.90% | 5335 (+0.0%) / -0.11% / +0.22% / 10 s (0.67x) | on |
| before_fp orfs_asap7_jpeg | 400 | 5966 / 6911 / 77577 / 8 s | 5966 (+0.0%) / +0.00% / +5.21% | 5966 (+0.0%) / +0.06% / +0.01% / 8 s (1.12x) | on |
| before_fp orfs_asap7_aes | 400 | 869 / 1126 / 13360 / 8 s | 869 (+0.0%) / +0.27% / +16.24% | 869 (+0.0%) / -0.09% / +0.46% / 8 s (0.93x) | on |
| before_fp orfs_asap7_tinyRocket | 400 | 5295 / 5783 / 51351 / 11 s | 5295 (+0.0%) / +0.03% / +7.90% | 5295 (+0.0%) / +0.02% / +0.01% / 12 s (1.10x) | on |
| ispd2015_mgc_superblue11_a | 138 | 0 / 42945397 / 5648781 / 11 s | 0 (+0.0%) / +0.00% / +0.00% | 0 (+0.0%) / +0.00% / +0.00% / 12 s (1.12x) | on |
| iccad2025_mempool_tile_wrap | 18 | 0 / 1467411 / 1159573 / 3 s | 0 (+0.0%) / +0.00% / +0.00% | 0 (+0.0%) / +0.00% / +0.00% / 3 s (1.19x) | on |
| ispd2019_test10 | 2 | 16 / 34495978 / 7477029 / 32 s | 16 (+0.0%) / +0.00% / +0.00% | 16 (+0.0%) / +0.00% / +0.00% / 58 s (1.84x) | on |

Column generation to its end (`cg_tol=0`, the 1.1.8 code before the early stop, 651cb99) on the three congested
small repairs, against none (1.1.5) and the early stop (1.1.8); the wall-clock, 1.1.5 and `cg_tol=0` runs on a second
GB10-class host, the 1.1.8 runs on GB10; Δ and (x) against the wall-clock mode:

| design | first-round pieces | wall-clock mode: overflow / s | 1.1.5 (none): overflow / vias Δ / s | `cg_tol=0`: overflow / vias Δ / s (x) | 1.1.8: overflow / vias Δ / s (x) |
|---|---|---|---|---|---|
| before_fp orfs_nangate45_swerv_wrapper | 942 | 32791 / 201 s | 32481 / +2.83% / 101 s | 32501 / +0.24% / 804 s (4.00x) | 32478 / +0.20% / 183 s (0.91x) |
| before_fp orfs_nangate45_bp_multi_top | 800 | 79848 / 101 s | 79797 / +2.21% / 39 s | 79735 / +0.06% / 322 s (3.19x) | 79753 / +0.01% / 50 s (0.50x) |
| before_fp orfs_nangate45_bp_be_top | 722 | 30127 / 79 s | 30110 / +3.87% / 32 s | 30062 / -0.04% / 222 s (2.82x) | 30100 / -0.14% / 36 s (0.46x) |

Repairs of 4000 first-round pieces or more (column generation off): 1.1.8 against 1.1.5 (`release-1.1.5`), the same
routes bit for bit and the same overflow; the first three ran one after the other, the other four as
1.1.5 / 1.1.8 pairs side by side under a load of about 55-60, so compare times within a row only (their absolute times
are 1.8-3.3x the sweep's above). 1.1.8 counts the first round's pieces only up to `cg_pieces`:

| design | route hash (both) | 1.1.5 | 1.1.8 |
|---|---|---|---|
| ispd2015_mgc_fft_b | fa0341b11996 | 31.4 s | 30.6 s |
| ispd2015_mgc_des_perf_a | 954633471626 | 73.9 s | 77.6 s |
| ispd2015_mgc_superblue12 (posdir) | 8cf248556553 | 208.6 s | 214.0 s |
| ns3k_pl_u80_bp_quad | ca19e9c1eef2 | 705.0 s | 714.1 s |
| ispd2015_mgc_matrix_mult_b | f99f8546076c | 842.6 s | 847.3 s |
| ispd2015_mgc_edit_dist_a | 182cd40d141d | 1292.1 s | 1310.5 s |
| iccad2025_netcard_fast (posdir) | 4217b3e335fd | 3722.2 s | 3715.6 s |

1.1.9 default against 1.1.8 default (`release-1.1.8`), the same 28 designs and settings as the 1.1.8 table (cugr's
seed-0 routes, `work_limit=50`, `cg_pieces=4000`, `cg_tol=0.02`). 1.1.9 fixes the region program's fallback: before,
stage 2 started from the stage-1 answer and fell back to it, and the region was kept at equal overflow; so a region
could come back with the same overflow and more vias or wire. Each pair ran one after the other on one host (netcard_fast, test5,
pci_bridge32_b, mempool_tile_wrap and the asap7 aes / ibex / jpeg on GB10, the others on a second GB10-class host, one
job at a time); WL in um; Δ against 1.1.8; route hashes as in the table above (1.1.8's equal those measured for its
table). 14 of 28 keep their routes bit for bit; overflow is lower on edit_dist_a (-47) and matrix_mult_b (-6), one
higher on des_perf_a, the same on the other 25; WL and vias move by at most 0.03%, either way (a region is never worse when it is solved,
but the later rounds then start from other routes). Times are the same within noise
except des_perf_a: 105 s instead of 67 s, in three runs of each (104-105 s against 67 s); its rounds 0-5 take the
same time, and its slowest region in round 6, on other routes than 1.1.8's there, takes 48 s instead of 12 s. The
wall-clock mode (`work_limit=None`) has the same fix; its rows above were measured before it, and were not run again:

| design | first-round pieces | 1.1.8: overflow / WL / vias / s | 1.1.9: overflow (Δ) / WL Δ / vias Δ / s | route hash 1.1.8 -> 1.1.9 |
|---|---|---|---|---|
| ns3k_pl_u80_bp_quad | 318712 | 1216342 / 34303295 / 10166853 / 171 s | 1216342 (+0) / +0 / +0 / 171 s | same (ca19e9c1eef2) |
| ispd2015_mgc_superblue12 (posdir) | 147391 | 78611 / 40881783 / 9215808 / 164 s | 78611 (+0) / -8 / +0 / 173 s | 8cf248556553 -> d65517181abe |
| iccad2025_netcard_fast (posdir) | 102822 | 105815 / 4014122 / 2864249 / 1618 s | 105815 (+0) / +10 / -30 / 1637 s | 4217b3e335fd -> 58680088494e |
| ispd2015_mgc_edit_dist_a | 31751 | 67687 / 5565540 / 593433 / 392 s | 67640 (-47) / -27 / -27 / 382 s | 182cd40d141d -> a3698a5fb19b |
| ispd2015_mgc_matrix_mult_b | 14626 | 4917 / 4281873 / 552731 / 296 s | 4911 (-6) / -75 / +25 / 305 s | f99f8546076c -> ad19857c4d9a |
| ispd2015_mgc_fft_b | 7369 | 2907 / 1186077 / 137377 / 27 s | 2907 (+0) / -273 / +20 / 27 s | fa0341b11996 -> cd1b3d1a6f65 |
| ispd2015_mgc_des_perf_a | 6802 | 7637 / 2814975 / 429064 / 67 s | 7638 (+1) / +231 / +52 / 105 s | 954633471626 -> 1c90c5fc7479 |
| ispd2015_mgc_matrix_mult_c (posdir) | 2781 | 1031 / 3809643 / 552042 / 14 s | 1031 (+0) / -51 / -16 / 14 s | 81f8b14f1601 -> 29b13cba7b6a |
| ispd2015_mgc_matrix_mult_a (posdir) | 2468 | 1311 / 4218354 / 558241 / 17 s | 1311 (+0) / -99 / -5 / 17 s | ca927931acca -> 7f02f36d5293 |
| ispd2015_mgc_pci_bridge32_a | 2385 | 1132 / 738993 / 111774 / 51 s | 1132 (+0) / +0 / +0 / 50 s | same (b1d2784203c2) |
| iccad2025_NV_NVDLA_partition_c (posdir) | 1791 | 3 / 2784910 / 1345960 / 18 s | 3 (+0) / -88 / -28 / 18 s | 06e8f9e17448 -> 6a94e59d018b |
| ispd2019_test4 | 1033 | 242 / 6319857 / 243640 / 13 s | 242 (+0) / -117 / -51 / 13 s | 1c9edb200731 -> b3b39f9d83e3 |
| before_fp orfs_nangate45_swerv_wrapper | 942 | 32478 / 179874 / 215986 / 176 s | 32478 (+0) / +29 / +8 / 177 s | 7bdc66e0b5ce -> 0795cd6ffda2 |
| before_fp orfs_nangate45_bp_multi_top | 800 | 79753 / 303245 / 255747 / 47 s | 79753 (+0) / +0 / +0 / 48 s | same (3682dc624501) |
| before_fp orfs_nangate45_bp_be_top | 722 | 30100 / 127169 / 145459 / 34 s | 30100 (+0) / +0 / +0 / 34 s | same (f9525407525c) |
| ispd2015_mgc_fft_a (posdir) | 585 | 166 / 1051077 / 132764 / 7 s | 166 (+0) / -3 / -1 / 7 s | acfd78d974a7 -> b3285fcf1e65 |
| ispd2015_mgc_pci_bridge32_b (posdir) | 563 | 116 / 1010931 / 119966 / 4 s | 116 (+0) / -3 / +0 / 4 s | 6da59fa1432a -> 661580e910dc |
| iccad2025_NV_NVDLA_partition_c | 522 | 0 / 2538265 / 1306794 / 6 s | 0 (+0) / +0 / +0 / 6 s | same (a6548922438d) |
| ispd2019_test5 | 464 | 202 / 1105773 / 55260 / 4 s | 202 (+0) / +9 / +0 / 4 s | 36af5ed583f6 -> 3bc207569dc8 |
| before_fp orfs_asap7_riscv32i | 415 | 2724 / 7093 / 14004 / 19 s | 2724 (+0) / +0 / +0 / 19 s | same (817c6bd5a1d4) |
| before_fp orfs_asap7_aes | 400 | 869 / 1125 / 13422 / 6 s | 869 (+0) / +0 / +0 / 6 s | same (850de79728de) |
| before_fp orfs_asap7_ibex | 400 | 5335 / 5470 / 33733 / 7 s | 5335 (+0) / +0 / +0 / 7 s | same (3ee70cf8b981) |
| before_fp orfs_asap7_jpeg | 400 | 5966 / 6915 / 77586 / 6 s | 5966 (+0) / +0 / +0 / 6 s | same (f7e897b03c10) |
| before_fp orfs_asap7_tinyRocket | 400 | 5295 / 5784 / 51357 / 9 s | 5295 (+0) / +0 / +0 / 10 s | same (5d334b274514) |
| before_fp orfs_nangate45_ariane136 | 400 | 44675 / 213849 / 433459 / 10 s | 44675 (+0) / +0 / +0 / 10 s | same (4c31717daa49) |
| ispd2015_mgc_superblue11_a | 138 | 0 / 42945430 / 5648792 / 11 s | 0 (+0) / +0 / +0 / 11 s | same (1341f4382f12) |
| iccad2025_mempool_tile_wrap | 18 | 0 / 1467411 / 1159573 / 2 s | 0 (+0) / +0 / +0 / 2 s | same (fa3c0d9374dc) |
| ispd2019_test10 | 2 | 16 / 34495978 / 7477029 / 55 s | 16 (+0) / +0 / +0 / 53 s | same (dce3cfd2fa7e) |

With `timing=True, hotspot=True`: netcard_fast overflow -58 to -60% (vias -4.0 to -5.8%, WL +0.03 to +0.26%, WNS
the same), bp_quad -25% (TNS -10%), NV_NVDLA_partition_c 1 / 4 / 4 -> 0 / 0 / 4. Routes without overflow are not
touched: 156 zoo designs (seed 0) bit for bit with `hotspot=True`. The region programs run under a per-program time
limit (`time_limit=20` s), so on a loaded machine a result can be a little weaker (pci_bridge32_a seed 0: 1110 alone,
1194 next to other jobs). Without timing (`timing=None`) the repair is timing-blind: on netcard_fast WNS went from
-91.1 to -150.8 ns; with the critical nets frozen it does not move. `wl_cap='auto'`: on netcard_fast the uncapped
rounds alone reach 206142 in the budget, capped from the first round (it re-solves over 10000 nets) 109413; with no budget, or a budget the first round's pace
fits, it is not used (results as uncapped, bit for bit).

## 3. Ranking placements as OpenROAD's router does

`tools/rank_router.py`: 7 placements of the same netlist per design: ORFS's global placement, the same with 10% of
the cells moved, and Attar's `place()` at target density 0.60 / 0.75 (two seeds) / 0.90 / 0.95. OpenROAD and Attar
route each. 7 designs (asap7 aes, jpeg, dynamic_node, picorv32, riscv32i-mock-sram; nangate45 ibex, picorv32), 147
pairs. A pair agrees when a predictor orders the two placements as OpenROAD's wirelength does. Pairs are binned by
how far apart OpenROAD puts them. Attar 1.0.11 (OpenROAD's pins and trees); the placements and OpenROAD's routes are
those of the 1.0.10 measurement, routed again by Attar (`rank_router.py --reroute`).

| OpenROAD GR wirelength difference | pairs | HPWL agrees | Attar's router agrees |
|---|---|---|---|
| under 1% | 22 | 72.7% | **95.5%** (1.0.10: 90.9%) |
| 1-2% | 19 | 73.7% | **100%** |
| 2-5% | 49 | 87.8% | **100%** |
| 5% and more | 57 | 100% | **100%** |

Attar's wirelength is within -2.4% / +0.5% of OpenROAD's on the 49 placements (1.0.10: 0.5-3.6% below): within
1.3% on six designs; on riscv32i-mock-sram, the one with macros, 0.9-2.4% below. The one pair Attar orders the other
way is under 1% apart.
