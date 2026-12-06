#!/bin/sh
set -eu
python scripts/run_eval.py --envs tooluse --policies heuristic --n-seeds 1
