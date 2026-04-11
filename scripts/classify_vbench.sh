#!/usr/bin/env bash
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
CODE_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$CODE_DIR"

python -m refinement.classifier \
  --output_dir results \
  --input_txt data/vbench_full_info.txt \
  --output_name category_vbench946_.jsonl \
  --include_non_difficult