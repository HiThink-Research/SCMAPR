#!/usr/bin/env bash
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
CODE_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$CODE_DIR"

python -m refinement.refiner \
  --input_jsonl results/policy_compbench1400.jsonl \
  --output_jsonl results/refined_compbench1400.jsonl \
  --log_every 20