# instantgr: InstantGR's flow with CUGR 2.0's maze stage

`instantgr` is a 3D global routing engine after InstantGR (S. Lin, L. Xiao, J. Liu, E. F. Y. Young, "InstantGR:
Scalable GPU Parallelization for Global Routing", ICCAD 2024): CUGR 2.0's first two stages (pattern routing, then a
rip-up and DAG routing with trunk detours), each run once on conflict-free batches of nets, followed by CUGR 2.0's
third stage (maze routing on a sparsified grid), which InstantGR does not have. It runs on Attar's gcell grid,
capacities, pins and Steiner trees (those of the evaluation router, aligned with OpenROAD's grt) and returns
`(routes, stats)` in `d.global_route()`'s format.

```python
import attar

d = attar.load('after_fp/ispd2018/test1')
routes, stats = d.global_route(engine='instantgr')           # or attar.naive.instantgr.global_route(d)
print(stats['overflow_3d'], stats['wirelength_um'], stats['vias'])
d.timing(routes=routes)                                       # global-routing parasitics
```

## Flow

1. **Pattern routing.** Every net's tree edge is routed as an L-shape (or a straight wire), the layers of its legs
   and the via stacks at its nodes picked by CUGR's layer DP over the tree. The nets are ranked by half perimeter,
   largest first, and split into conflict-free batches: a net's footprint is the set of gcells on the bounding-box
   border of each of its tree edges (every L of the edge lies there), and a net joins a batch once every
   higher-ranked net sharing a gcell with it is in an earlier batch. The batches are routed in reverse order
   (InstantGR's), each against the demand of the batches routed before it; all the nets of a batch at once.
2. **DAG routing (once).** The nets with a wire over an overflowing gcell edge are ripped up together and routed again
   in conflict-free batches (largest first) on their routing DAGs: per net its tree plus, for each congested region
   (InstantGR's regions: a straight tree edge over the congestion view, or an L-shaped edge with a congested leg),
   copies of the region's nodes on shifted lines (trunk detours). A shift is kept when the stems grow by at most
   `ratio` times the trunk's length (InstantGR's 0.15), about `tracks` shifts per region (InstantGR's 9). The layer DP
   over the DAG picks per net its new tree and layers.
3. **Maze routing (CUGR 2.0's third stage, added).** The nets still over an overflowing edge are ripped up together
   and routed again in conflict-free batches, smallest half perimeter first (CUGR 2.0's order). Per net, a 2D graph
   over the whole die on a sparse grid (every `maze_interval`-th column and row, from an offset that steps by one per
   net, plus the columns and rows of its pins), two vertices per grid point (one per direction) joined by a via. Its
   edges cost CUGR 2.0's wire cost view; a shortest-path search from the first pin joins one pin at a time to the
   tree. The tree's nodes are the pins, the path ends and the junctions; the layer DP then assigns its layers. The
   wire cost view is taken again before each batch.

The routes are the state at the end (one pass of each stage, no "best state" kept).

## Differences from the original InstantGR

| | InstantGR | instantgr |
| --- | --- | --- |
| Stages | pattern routing, one rip-up and DAG routing pass | the same two stages, once each, plus CUGR 2.0's maze stage (`maze=True`) |
| Cost model | the ISPD 2024 contest's exponential overflow cost | CUGR 2.0's logistic cost with CUGR 2.0's weights by default; the ISPD 2024 cost as `cost='ispd24'` |
| Grid, pins, trees | the contest's gcell graph; FLUTE trees | Attar's gcell grid, capacities and pins (OpenROAD's model); grt's Prim-Dijkstra trees |
| Batching | first fit over the nets' boxes | rounds of a priority independent set over the nets' footprints (the gcells their L-shapes can use) |
| DAG stage | a DAG per batch | on CUDA, one DAG for all the ripped nets (it depends only on their trees and the congestion view), its DP run batch by batch |
| Implementation | CUDA C++ | PyTorch, with Triton kernels for the costs, the layer DPs and the maze search |

The maze stage follows CUGR 2.0 (its `MazeRoute`, `SparseGrid` and wire cost view) with two changes: the nets of a
batch are routed at once (each batch against the routes of the ones before it, where CUGR 2.0 updates the cost view
after every net), and the shortest paths are found by GPU sweeps (row and column prefix-minimum scans, repeated until
no distance changes) instead of a Dijkstra heap. A bend costs `via_cost` everywhere, pins included (free at a pin in
CUGR 2.0).

## Cost model

All costs are in units of one gcell of wire (`wl=1.0`).

**Default, `cost='cugr'`.** The logistic cost of CUGR 2.0 (shared with `attar.naive.cugr`), with no negotiation or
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
sets the trade-off between vias and overflow: a large weight prices wires on nearly full edges, which makes the
maze stage clear more overflow but also makes the layer DP change layers more often, so easy designs get more vias.

**`cost='ispd24'`.** InstantGR's own cost (the ISPD 2024 contest's, `attar.naive.instantgr_cost`): a gcell edge with
capacity `c` and demand `d` has overflow cost `short_l * f(c, d)`, `f = exp(0.5 (d - c))` (or `exp(1.5 d)` when `c`
is about 0); a wire costs `wl` plus the overflow cost one more wire adds; a via costs `via_cost` plus the overflow
cost half a wire adds on each of its layer's two edges at the gcell. The default weights are the ISPD 2024
benchmarks' (via 0.8, short 1.0 gcells of wire); `slope` and `via_area` are unused.

**Maze stage.** CUGR 2.0's wire cost view: per gcell edge and direction, its length times (`wl` + the least short
weight among that direction's layers x `logistic(their summed capacity - their summed demand)`), the logistic with
slope `maze_slope` (CUGR 2.0's 0.5); with `cost='ispd24'`, the ISPD 2024 cost's view instead.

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
| `slope` | `1.0` | the logistic's slope in the pattern and DAG stages |
| `via_area` | `0.1` | weight of the congestion term in a via's cost |
| `alpha` | `None` | the trees' Prim-Dijkstra trade-off (default: grt's) |
| `dag` | `True` | run the DAG stage |
| `detour` | `True` | trunk detours in the DAG stage (`False`: the ripped nets are routed again on their own trees) |
| `ratio` | `0.15` | a shift's stems grow by at most `ratio` times the trunk's length |
| `tracks` | `9` | about this many shifts per region |
| `maze` | `True` | run the maze stage |
| `maze_interval` | `10` | the sparse grid's spacing |
| `maze_slope` | `0.5` | the wire cost view's logistic slope |
| `maze_cells` | `1 << 25` | sparse-graph cells per maze launch at most (memory) |
| `max_batches` | `1 << 20` | conflict-free batches per stage at most (the last takes the rest) |
| `chunk` | `1 << 24` | work per launch in the torch DAG DP (memory) |

## Stats

As `d.global_route()`'s (`wirelength_um`, `vias`, `nets_routed`, `overflow_2d`, `overflow_3d`, `tile`, `grid`,
`seconds`, `seconds_capacity`, `seconds_tree`, ...), with:

- `overflow_initial`: the 3D overflow after the pattern routing; `overflow_dag`: after the DAG routing;
  `maze_best`: `[after the DAG routing, after the maze]`;
- `seconds_2d`: the pattern routing; `seconds_rrr`: the DAG routing; `seconds_maze`: the maze routing;
- `batches_pattern`, `batches_dag`, `batches_maze`; `nets_ripped` (`[DAG stage, maze stage]`), `nets_mazed`;
- `dag_regions`, `dag_shifts`, `dag_nets_shifted`; `tree_nodes`; `cost`; `engine` (`'instantgr'`).

## Implementation

| module | what |
| --- | --- |
| `attar/naive/instantgr.py` | the flow: batching, the three stages, the tree and solution buffers, the routes and stats |
| `attar/naive/instantgr_dag.py` | the routing DAG with trunk detours, and its layer DP in torch (the reference, and the CPU path) |
| `attar/naive/instantgr_triton.py` | the DAG's layer DP as Triton kernels: one launch per DAG height, one per height for the traceback |
| `attar/naive/instantgr_maze.py` | the maze stage: the sparse grids, the wire cost view, the search launched as a CUDA graph per batch |
| `attar/naive/instantgr_cost.py` | the ISPD 2024 cost (`cost='ispd24'`) |

The trees, the pattern stage's layer DP, the cost prefix sums and the maze search kernels are `attar.naive.cugr`'s
(`cugr.py`, `cugr_triton.py`, `cugr_maze.py`). On a GPU with Triton, the costs, the DPs and the maze run as Triton
kernels; elsewhere the pattern and DAG stages run in torch, and the maze stage needs CUDA. Tests:
`tests/test_instantgr_dag.py` (the DAG DP against a brute force over the trees its DAG holds, the Triton DP against
torch's, the batches against plain rounds, the maze search against cugr's, the ISPD 2024 cost, a full route).
Benchmark scripts and results: `experiments/instantgr/`.
