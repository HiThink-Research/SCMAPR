#!/usr/bin/env bash
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
CODE_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$CODE_DIR"

python -m refinement.classifier \
  --output_dir results \
  --input_txt data/compbench1400.txt \
  --output_name category_compbench1400.jsonl \
  --include_non_difficult