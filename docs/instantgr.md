# instantgr: InstantGR 2.0's flow

`instantgr` is a 3D global routing engine after InstantGR 2.0 (L. Xiao, S. Lin, J. Liu, Q. Duan, T.-Y. Ho,
E. F. Y. Young, "InstantGR: Scalable GPU Parallelization for 3-D Global Routing", IEEE TCAD 45(1), 2026; the 1.0
version: S. Lin, L. Xiao, J. Liu, E. F. Y. Young, ICCAD 2024). It has CUGR 2.0's first two stages: pattern routing,
then one rip-up and DAG routing pass with trunk detours. Each runs once on conflict-free batches of nets, as in
InstantGR. The 2.0 additions are in as well: large nets split into subnets, batches made from the segments of the
nets' routing graphs, and layer changes along the DAG's edges (flexible layer transition). `instantgr` runs on
Attar's gcell grid, capacities, pins and Steiner trees (those of the evaluation router, aligned with OpenROAD's grt)
and returns `(routes, stats)` in `d.global_route()`'s format.

The public InstantGR code (github.com/cuhk-eda/InstantGR) is the 1.0 version. The 2.0 parts here follow the TCAD
paper.

```python
import attar

d = attar.load('after_fp/ispd2018/test1')
routes, stats = d.global_route(engine='instantgr')           # or attar.algo.instantgr.global_route(d)
print(stats['overflow_3d'], stats['wirelength_um'], stats['vias'])
d.timing(routes=routes)                                       # global-routing parasitics
```

## Flow

0. **Subnets.** A net with more than `split` pins (12, as InstantGR 2.0) is cut into subnets of about that many
   pins. Its tree (grt's) is cut bottom up: at a pin gcell, other than the root, whose part below holds `split` pins
   or more, a piece starts. The pin then belongs to both pieces: it is the root of the lower one and a leaf of the
   upper one. Each piece is then routed as a net of its own: its own batch, its own rip-up. The pieces meet at the
   shared pin's layers, as InstantGR's subnets meet at a shared pin.
1. **Pattern routing.** Every tree edge is routed as an L-shape (or a straight wire). CUGR's layer DP over the tree
   picks the layers of the edge's legs and the via stacks at its nodes. The nets are split into conflict-free batches
   (below), ranked by half perimeter, largest first. The batches are routed in reverse order (InstantGR's), each
   against the demand of the batches routed before it, all the nets of a batch at once.
2. **DAG routing (once).** The nets with a wire over an overflowing gcell edge are ripped up together and routed again
   on their routing DAGs. A DAG holds the net's tree plus, for each congested region, copies of the region's nodes on
   shifted lines (trunk detours). The regions are InstantGR's: a straight tree edge over the congestion view, or an
   L-shaped edge with a congested leg. A shift is kept when the stems grow by at most `ratio` times the trunk's length
   (InstantGR's 0.15), with about `tracks` shifts per region (InstantGR's 9). The batches come from the segments of the
   DAGs, detour copies included (InstantGR 2.0: the augmented DAG's segments). The layer DP over the DAG picks per net
   its new tree and layers, with flexible layer transitions (below).

The routes are the state at the end: one pass of each stage, no "best state" kept.

**Batches (InstantGR 2.0).** A net's routing graph is a set of segments: per tree or DAG edge, the horizontal sides
of its box (rows y0 and y1 over x0..x1) where it spans columns, and its vertical sides (columns x0 and x1 over y0..y1)
where it spans rows. These are the gcells the edge's two L-shapes can use. Two nets conflict when a horizontal segment
of one and a horizontal segment of the other share a gcell, or likewise for two vertical segments. A horizontal and a
vertical segment never conflict: they are on different layers. Each net goes into the first batch where it has no
conflict, in rank order (first fit). The batches are built one at a time by InstantGR 2.0's commit-check rounds:
- the nets left commit their gcells, and each gcell goes to the lowest-ranked net that wants it;
- a net holding all of its gcells joins the batch;
- a net that shares a gcell with one that joined is out of this batch;
- rounds repeat until no net is left for the batch.

The overlap check is exact (InstantGR 2.0's point exhaustion, with every point checked, not only the representative
end points).

**Flexible layer transition (InstantGR 2.0).** A DAG link is an L-shape: two legs and a bend. Each leg may change its
layer once, at one of its candidate points:
- the candidate points of a leg of `k` gcells lie every `d = max(k // 20, 1)` gcells, strictly inside the leg;
- the cost from layer `ls` at the leg's start to `la` at its end is that of the best point `p`: the wire up to `p` on
  `ls`, the via stack `ls..la` at `p`, and the wire from `p` on `la`.

The DP takes, per near layer, the least over the far layers (`a1 = min_i cost(A, i) + edgeCost(A -> B, i -> 1)` in
the paper). On a GPU these costs are computed inside the edge's kernel program (InstantGR 2.0's edge precompute,
fused). After each batch's traceback, the change points of the picked pairs are found again from the same costs. A
change becomes a tree node at its point, a Steiner node with a via stack from `ls` to `la`, so the routes, the demand
and the vias are those of plain links from there on.

## Differences from the original InstantGR

| | InstantGR 2.0 | instantgr |
| --- | --- | --- |
| Stages | pattern routing, one rip-up and DAG routing pass | the same |
| Cost model | the ISPD 2024 contest's exponential overflow cost | CUGR 2.0's logistic cost with CUGR 2.0's weights by default; the ISPD 2024 cost as `cost='ispd24'` |
| Grid, pins, trees | the contest's gcell graph; FLUTE trees | Attar's gcell grid, capacities and pins (OpenROAD's model); grt's Prim-Dijkstra trees |
| Subnets | nets of more than 12 pins split into small subnets | trees cut at pin gcells into pieces of about 12 pins |
| Segments | wires, and the wire demand of vias (the ISPD 2024 via model) | wires only: vias add no demand in Attar's model |
| Overlap check | representative point exhaustion (end points only, about 2% overlap) | exact |
| Rip-up | (1.0 code) nets crossing more than 12 overflowing edges | nets crossing any overflowing edge |
| DAG stage | a DAG per batch | on CUDA, one DAG for all the ripped nets (it depends only on their trees and the congestion view), its DP run batch by batch |
| Implementation | CUDA C++ | PyTorch, with Triton kernels for the costs and the layer DPs |

## Cost model

All costs are in units of one gcell of wire (`wl=1.0`).

**Default, `cost='cugr'`.** The logistic cost of CUGR 2.0 (shared with `attar.algo.cugr`), with no negotiation or
history term:

- a gcell edge on layer `l` with capacity `c` and demand `d`: `wl + short_l * logistic(c - d)`, the logistic with
  slope `slope` (1.0) and taken as 1 when `c < 1`;
- a via between layers `l` and `l + 1` at a gcell: `via_cost + via_area * (the mean congestion term of the gcell's edges
  on layer l + the same on layer l + 1)`.

With `via_cost=None` and `short_cost=None` (the defaults), the weights are CUGR 2.0's (wire 0.5 per M2 pitch of
length, via 4, short 500 per M2 pitch squared of area), normalized to one gcell of wire:

- `via_cost = 8 * p2 / tile`, where `p2` is the pitch of the lowest routing layer and `tile` the gcell size;
- `short_l = 500 * pitch_l / p2` for layer `l` (CUGR 2.0: `1000 * width_l / p2`; here half the layer's pitch stands
  for its width).

Numbers can be given instead (`via_cost=1.5, short_cost=5.0`, or `'default'` for those two values). The short weight
sets the trade-off between vias and overflow: a large weight prices wires on nearly full edges, which avoids overflow
but also makes the layer DP change layers more often, so easy designs get more vias.

**`cost='ispd24'`.** InstantGR's own cost (the ISPD 2024 contest's, `attar.algo.instantgr.cost`): a gcell edge with
capacity `c` and demand `d` has overflow cost `short_l * f(c, d)`, `f = exp(0.5 (d - c))` (or `exp(1.5 d)` when `c`
is about 0); a wire costs `wl` plus the overflow cost one more wire adds; a via costs `via_cost` plus the overflow
cost half a wire adds on each of its layer's two edges at the gcell. The default weights are the ISPD 2024
benchmarks' (via 0.8, short 1.0 gcells of wire); `slope` and `via_area` are unused.

## Parameters

`global_route(d, pos=None, adjustment=None, layers=None, device=None, verbose=True, **params)`. `pos`, `adjustment`
and `layers` are as the evaluation router's (default: the design's placement and its layer adjustments); `device`
defaults to the design's.

| parameter | default | meaning |
| --- | --- | --- |
| `cost` | `'cugr'` | `'cugr'`: the logistic cost; `'ispd24'`: InstantGR's exponential cost |
| `wl` | `1.0` | cost of one gcell of wire |
| `via_cost` | `None` | per via; `None`: CUGR 2.0's (`8 * p2 / tile`), `'default'`: 1.5 |
| `short_cost` | `None` | per layer short weight (a number or one per layer); `None`: CUGR 2.0's (`500 * pitch_l / p2`), `'default'`: 5.0 |
| `slope` | `1.0` | the logistic's slope |
| `via_area` | `0.1` | weight of the congestion term in a via's cost |
| `alpha` | `None` | the trees' Prim-Dijkstra trade-off (default: grt's) |
| `split` | `12` | pins per subnet (nets of more pins are cut); `0` or `None`: no subnets |
| `dag` | `True` | run the DAG stage |
| `detour` | `True` | trunk detours in the DAG stage (`False`: the ripped nets are routed again on their own trees) |
| `ratio` | `0.15` | a shift's stems grow by at most `ratio` times the trunk's length |
| `tracks` | `9` | about this many shifts per region |
| `flt` | `True` | flexible layer transitions in the DAG stage |
| `max_batches` | `1 << 20` | conflict-free batches per stage at most (the last takes the rest) |
| `chunk` | `1 << 24` | work per launch in the torch DAG DP (memory) |

## Stats

As `d.global_route()`'s (`wirelength_um`, `vias`, `nets_routed`, `overflow_2d`, `overflow_3d`, `tile`, `grid`,
`seconds`, `seconds_capacity`, `seconds_tree`, ...), with:

- `overflow_initial`: the 3D overflow after the pattern routing; `overflow_dag`: after the DAG routing (the end);
- `seconds_2d`: the pattern routing; `seconds_rrr`: the DAG routing;
- `subnets`: the routed pieces of nets; `batches_pattern`, `batches_dag`; `nets_ripped` (`[subnets]`);
- `dag_regions`, `dag_shifts`, `dag_nets_shifted`; `flt_changes` (legs that change their layer); `tree_nodes`;
  `cost`; `engine` (`'instantgr'`).

## Results

`engine='instantgr'` with default arguments on 93 zoo designs (`after_fp`). The placement is the design's own where it
has one (ICCAD 2025, ISPD 2018 / 2019 / 2024), the ORFS reference placement (ORFS asap7, nangate45), else
`d.place()` with its defaults (ISPD 2015, NS3K). NVIDIA RTX PRO 6000 Blackwell; time is the whole `global_route` call
(capacities and trees included), the second of two runs for designs under 400k nets; in parentheses its pattern and
DAG stages. Overflow is the 3D overflow after the pattern routing and at the end (after the DAG routing).

| suite | designs | nets | overflow 0 | overflow 3D, after pattern -> end | vias | WL um | time total s (pattern / DAG) |
|---|---|---|---|---|---|---|---|
| ispd2015 | 18 | 3,260,531 | 0 | 1,841,630 -> 600,220 (-67.4%) | 19,393,854 | 117,597,950 | 125.6 (27.0 / 78.7) |
| iccad2025 | 13 | 844,773 | 8 | 224,716 -> 32,419 (-85.6%) | 7,576,337 | 9,858,792 | 29.1 (8.0 / 14.7) |
| ispd2018 | 10 | 1,049,772 | 8 | 57,697 -> 10 (-99.9%) | 9,568,721 | 45,913,354 | 34.5 (9.5 / 7.8) |
| ispd2019 | 10 | 3,132,209 | 5 | 436,737 -> 240,548 (-44.9%) | 26,667,844 | 124,562,450 | 85.3 (23.2 / 11.3) |
| ispd2024 | 5 | 1,336,622 | 1 | 284,666 -> 13,059 (-95.4%) | 7,622,503 | 51,139,557 | 18.4 (6.0 / 4.7) |
| ns3k | 14 | 1,059,554 | 5 | 29,583 -> 2,364 (-92.0%) | 5,774,428 | 13,888,560 | 20.1 (7.2 / 8.7) |
| orfs_asap7 | 15 | 1,699,220 | 9 | 146,098 -> 70,779 (-51.6%) | 11,259,140 | 13,282,480 | 45.5 (5.4 / 32.8) |
| orfs_nangate45 | 8 | 421,995 | 2 | 27,770 -> 18,623 (-32.9%) | 2,272,001 | 7,603,056 | 8.0 (2.6 / 4.2) |
| **all** | 93 | 12,804,676 | 38 | 3,048,897 -> 978,022 (-67.9%) | 90,134,828 | 383,846,199 | 366.5 (88.9 / 162.9) |

- **Overflow.** The DAG stage lowers the overflow after pattern routing by 68% in total and raises it on no design;
  21 designs have none after pattern routing, 38 end at 0. With one pass and no maze stage, overflow is left on the
  congested designs, above all ISPD 2015 and ISPD 2019.
- **Time.** 367 s for the 93 designs (12.8M nets): the DAG stage 44%, the pattern stage 24%, the rest the
  capacities, the trees and the routes' output.
- **Layer changes.** The DAG stage's flexible layer transitions change the layer of 884,634 legs in all.

Per design: `experiments/instantgr/summary.md` (from `results_tcad.jsonl`; `bench.py`, `summarize.py`).

## Implementation

The engine is the package `attar.algo.instantgr` (`attar/algo/instantgr/`); its `__init__.py` exports `global_route`.

| module | what |
| --- | --- |
| `attar/algo/instantgr/flow.py` | `global_route`, the flow: subnets, batches, the two stages, the tree and solution buffers, the routes and stats |
| `attar/algo/instantgr/dag.py` | the routing DAG with trunk detours, and its layer DP in torch (the reference, and the CPU path) |
| `attar/algo/instantgr/kernels.py` | the DAG's layer DP as Triton kernels: one launch per DAG height, one per height for the traceback |
| `attar/algo/instantgr/flt.py` | flexible layer transitions: a leg's costs between layers, the change points, a change as a tree node |
| `attar/algo/instantgr/cost.py` | the ISPD 2024 cost (`cost='ispd24'`) |

The trees, the pattern stage's layer DP and the cost prefix sums are `attar.algo.cugr`'s (`cugr.py`,
`cugr_triton.py`). On a GPU with Triton, the costs and the DPs run as Triton kernels; elsewhere in torch, with the same
routes. Tests: `tests/test_instantgr_dag.py`:
- the DAG DP against a brute force over the trees its DAG holds;
- the flexible layer transitions against a brute force over every way to lay a link;
- the Triton DP against torch's;
- the batches against first fit;
- the subnets;
- the ISPD 2024 cost;
- full routes, also a congested one.

Benchmark scripts and results: `experiments/instantgr/`.
