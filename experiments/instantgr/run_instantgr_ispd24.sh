#!/bin/sh
# after run_instantgr_maze.sh: its CUGR 2.0 short cost run's fft_a / fft_b / fft_1 again (their timings overlapped
# another GPU job), then instantgr with its default (InstantGR's ISPD 2024) costs on the 18 designs
cd "$(dirname "$0")/../.."
# (run_instantgr_maze.sh finishes first)
R=experiments/instantgr/results_instantgr_cugr2cost.jsonl
grep -v -e '"mgc_fft_a"' -e 'ispd2015/mgc_fft_a"' -e 'ispd2015/mgc_fft_b"' -e 'ispd2015/mgc_fft_1"' $R > $R.tmp && mv $R.tmp $R
.venv/bin/python experiments/instantgr/bench.py mgc_fft_a mgc_fft_b mgc_fft_1 --engines instantgr \
    --kw '{"short_cost": null, "cost": "cugr"}' --tag instantgr-cugr2cost --out $R >> experiments/instantgr/run_instantgr_cugr2cost.log 2>&1
.venv/bin/python experiments/instantgr/bench.py --engines instantgr --tag instantgr-ispd24 \
    --out experiments/instantgr/results_instantgr_ispd24.jsonl > experiments/instantgr/run_instantgr_ispd24.log 2>&1
