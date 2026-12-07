#!/bin/sh
# instantgr with the maze stage on the 18 designs: cugr's cost parameters, then CUGR 2.0's short cost
cd "$(dirname "$0")/../.."
.venv/bin/python experiments/instantgr/bench.py --engines instantgr --tag instantgr-maze \
    --out experiments/instantgr/results_instantgr_maze.jsonl > experiments/instantgr/run_instantgr_maze.log 2>&1
.venv/bin/python experiments/instantgr/bench.py --engines instantgr --kw '{"short_cost": null}' --tag instantgr-cugr2cost \
    --out experiments/instantgr/results_instantgr_cugr2cost.jsonl > experiments/instantgr/run_instantgr_cugr2cost.log 2>&1
