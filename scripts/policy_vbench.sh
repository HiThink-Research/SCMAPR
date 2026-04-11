#!/usr/bin/env bash
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
CODE_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$CODE_DIR"

python -m refinement.policy \
  --input_jsonl results/category_vbench946.jsonl \
  --output_jsonl results/policy_vbench946.jsonl \
  --log_every 20