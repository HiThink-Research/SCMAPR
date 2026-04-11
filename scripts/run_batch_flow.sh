#!/usr/bin/env bash
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
CODE_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$CODE_DIR"

python3 run_batch_flow.py \
    --input data/t2v_complexity1000.txt \
    --output_txt results/verified_t2vcomplexity1000.txt \
    --output_jsonl results/verified_t2vcomplexity1000.jsonl \
    --category_jsonl benchmark/prompts.jsonl \
    --policy_jsonl results/policy_t2vcomplexity1000.jsonl \
    --refined_jsonl results/refined_t2vcomplexity1000.jsonl \
    --resume_from verify


#python3 run_batch_flow.py \
#    --input data/vbench_full_info.txt \
#    --output_txt results/verified_vbench946.txt \
#    --output_jsonl results/verified_vbench946.jsonl \
#    --category_jsonl results/category_vbench946.jsonl \
#    --policy_jsonl results/policy_vbench946.jsonl \
#    --refined_jsonl results/refined_vbench946.jsonl \
#    --resume_from verify