#!/usr/bin/env bash
set -euo pipefail

cellmotif2domain run \
  --cell-table examples/example_cells.csv \
  --n-domains 3 \
  --output-dir example_output \
  --walk-length 6 \
  --walks-per-cell 50 \
  --motif-min-len 3 \
  --motif-max-len 3 \
  --max-selected-motifs 50 \
  --n-jobs 4 \
  --export-csv
