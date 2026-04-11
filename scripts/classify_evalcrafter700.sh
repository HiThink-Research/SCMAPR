#!/usr/bin/env bash
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
CODE_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$CODE_DIR"

python -m refinement.classifier \
  --output_dir results \
  --input_txt data/evalcrafter700.txt \
  --output_name category_evalcrafter700.jsonl \
  --include_non_difficult