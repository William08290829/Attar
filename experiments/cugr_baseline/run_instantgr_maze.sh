#!/bin/sh
# instantgr with the maze stage on the 18 designs: cugr's cost parameters, then CUGR 2.0's short cost
cd "$(dirname "$0")/../.."
.venv/bin/python experiments/cugr_baseline/bench.py --engines instantgr --tag instantgr-maze \
    --out experiments/cugr_baseline/results_instantgr_maze.jsonl > experiments/cugr_baseline/run_instantgr_maze.log 2>&1
.venv/bin/python experiments/cugr_baseline/bench.py --engines instantgr --kw '{"short_cost": null}' --tag instantgr-cugr2cost \
    --out experiments/cugr_baseline/results_instantgr_cugr2cost.jsonl > experiments/cugr_baseline/run_instantgr_cugr2cost.log 2>&1
