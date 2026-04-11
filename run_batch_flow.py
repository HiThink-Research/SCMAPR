import os
import json
import argparse
from pathlib import Path
from typing import List, Dict, Any, Set, Optional, Iterable, Tuple

from refinement.classifier import ScenarioClassifier
from refinement.refiner import PromptRefiner
from refinement.policy import PolicyGenerator
from verification.verify import verify
from config import CFG_PR, CFG_CHUNK, CFG_LLM
from revision.reviser import ConstraintReviser, need_revision


def load_prompts_txt(input_path: str) -> List[str]:
    with open(input_path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def safe_mkdir(p: str) -> None:
    d = os.path.dirname(p)
    if d:
        os.makedirs(d, exist_ok=True)


def iter_jsonl(path: str):
    if not path or (not os.path.exists(path)):
        return
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except Exception:
                continue


def normalize_id(v) -> Optional[int]:
    if v is None:
        return None
    if isinstance(v, int):
        return v
    try:
        return int(v)
    except Exception:
        return None


def load_done_ids(jsonl_path: str) -> Set[int]:
    done: Set[int] = set()
    for obj in iter_jsonl(jsonl_path):
        _id = normalize_id(obj.get("id", None))
        if _id is not None:
            done.add(_id)
    return done


def infer_base_id_from_jsonl(jsonl_path: Optional[str]) -> Optional[int]:
    """Return min(id) in jsonl if exists, else None."""
    if not jsonl_path or (not os.path.exists(jsonl_path)):
        return None
    min_id = None
    for obj in iter_jsonl(jsonl_path):
        _id = normalize_id(obj.get("id"))
        if _id is None:
            continue
        if min_id is None or _id < min_id:
            min_id = _id
    return min_id


def infer_base_id(
    output_jsonl: str,
    category_jsonl: Optional[str],
    policy_jsonl: Optional[str],
    refined_jsonl: Optional[str],
) -> int:
    """
    Infer base_id (0 or 1 typically) from existing checkpoint files.
    Priority: output_jsonl (source of truth) -> refined -> policy -> category.
    Fallback: 0.
    """
    for p in [output_jsonl, refined_jsonl, policy_jsonl, category_jsonl]:
        b = infer_base_id_from_jsonl(p)
        if b is not None:
            return b
    return 0


def max_contiguous_from_start(done_ids: Set[int], start_id: int) -> int:
    """
    Return the largest id in the contiguous prefix starting at start_id.
    If start_id not done, returns start_id-1.
    """
    cur = start_id - 1
    while (cur + 1) in done_ids:
        cur += 1
    return cur


def start_idx_from_done(done_ids: Set[int], base_id: int) -> int:
    """
    Convert done_ids (real ids) to start_idx (0-based prompt index).
    If none done, start_idx=0.
    """
    last_done = max_contiguous_from_start(done_ids, base_id)
    if last_done < base_id:
        return 0
    return (last_done - base_id) + 1


def build_obj_map(jsonl_path: Optional[str]) -> Dict[int, Dict[str, Any]]:
    """
    Build {id(int): obj} map; skips invalid ids.
    """
    m: Dict[int, Dict[str, Any]] = {}
    if not jsonl_path:
        return m
    for obj in iter_jsonl(jsonl_path):
        _id = normalize_id(obj.get("id"))
        if _id is None:
            continue
        m[_id] = obj
    return m


def rebuild_txt_from_jsonl(output_txt: str, output_jsonl: str, base_id: int) -> None:
    """
    Make output_txt consistent with output_jsonl.
    We rewrite the whole txt each run.
    """
    safe_mkdir(output_txt)
    refined_by_id: Dict[int, str] = {}

    for obj in iter_jsonl(output_jsonl):
        _id = normalize_id(obj.get("id"))
        refined = obj.get("refined")
        if _id is not None and isinstance(refined, str):
            refined_by_id[_id] = refined

    done_ids = set(refined_by_id.keys())
    last_id = max_contiguous_from_start(done_ids, base_id)

    with open(output_txt, "w", encoding="utf-8") as f:
        # 写 base_id..last_id 的连续段（避免 partial run 的空洞）
        for rid in range(base_id, last_id + 1):
            s = refined_by_id.get(rid, "")
            f.write(s.rstrip("\n") + "\n")
        f.flush()
        os.fsync(f.fileno())


def call_policy(policy_gen: PolicyGenerator, prompt: str, label: str) -> str:
    """
    Try several common method names to stay compatible with different PolicyGenerator implementations.
    Expected to return a policy string.
    """
    if hasattr(policy_gen, "generate"):
        try:
            out = policy_gen.generate(prompt, label)
            return out.policy if hasattr(out, "policy") else str(out)
        except TypeError:
            pass

    if hasattr(policy_gen, "predict"):
        try:
            out = policy_gen.predict(prompt, label)
            return out.policy if hasattr(out, "policy") else str(out)
        except TypeError:
            pass

    if callable(policy_gen):
        try:
            out = policy_gen(prompt, label)
            return out.policy if hasattr(out, "policy") else str(out)
        except TypeError:
            pass

    return (
        f"Scenario tag: {label}. "
        "Make implicit constraints explicit; preserve all user intent; do not add new facts."
    )


def run_batch(
    input_txt: str,
    output_txt: str,
    output_jsonl: str,
    category_jsonl: Optional[str] = None,
    policy_jsonl: Optional[str] = None,
    refined_jsonl: Optional[str] = None,
    resume_from: Optional[str] = None,  # 'classifier','policy','refiner','verify', or None/'none'
):
    if resume_from == "none":
        resume_from = None

    prompts = load_prompts_txt(input_txt)
    total = len(prompts)

    safe_mkdir(output_jsonl)
    safe_mkdir(output_txt)

    # 关键：推断 base_id（0/1），并统一 idx<->rid 映射
    base_id = infer_base_id(output_jsonl, category_jsonl, policy_jsonl, refined_jsonl)

    def rid_from_idx(idx: int) -> int:
        return idx + base_id

    # Initialize modules
    clf = ScenarioClassifier()
    policy_gen = PolicyGenerator()
    refiner = PromptRefiner(use_refine_llm=CFG_PR.use_refine_llm)
    chunk_cfg = CFG_CHUNK

    done_ids: Set[int] = set()

    # Build maps only when needed
    category_data: Dict[int, Dict[str, Any]] = {}
    policy_data: Dict[int, Dict[str, Any]] = {}
    refined_data: Dict[int, Dict[str, Any]] = {}

    # Logic for determining the stage to resume from
    if resume_from == "classifier":
        done_ids = load_done_ids(category_jsonl) if category_jsonl else set()
        start_idx = start_idx_from_done(done_ids, base_id)

    elif resume_from == "policy":
        done_ids = load_done_ids(policy_jsonl) if policy_jsonl else set()
        start_idx = start_idx_from_done(done_ids, base_id)
        category_data = build_obj_map(category_jsonl)

    elif resume_from == "refiner":
        done_ids = load_done_ids(refined_jsonl) if refined_jsonl else set()
        start_idx = start_idx_from_done(done_ids, base_id)
        category_data = build_obj_map(category_jsonl)
        policy_data = build_obj_map(policy_jsonl)

    elif resume_from == "verify":
        done_ids = load_done_ids(output_jsonl)
        start_idx = start_idx_from_done(done_ids, base_id)
        category_data = build_obj_map(category_jsonl)
        policy_data = build_obj_map(policy_jsonl)
        refined_data = build_obj_map(refined_jsonl)

    else:
        # Default: resume from output_jsonl (verify)
        done_ids = load_done_ids(output_jsonl)
        start_idx = start_idx_from_done(done_ids, base_id)

    # Always rebuild txt from output_jsonl to avoid mismatch
    if os.path.exists(output_jsonl):
        rebuild_txt_from_jsonl(output_txt, output_jsonl, base_id)

    print(f"[RESUME] base_id={base_id} | done={len(done_ids)} | start_idx={start_idx} | total={total}")
    if start_idx >= total:
        print("[OK] Nothing to do. All prompts already processed (contiguous).")
        return

    # Open in append mode for streaming writes
    with open(output_jsonl, "a", encoding="utf-8") as outj, open(output_txt, "a", encoding="utf-8") as outt:
        for idx in range(start_idx, total):
            rid = rid_from_idx(idx)
            original = prompts[idx]

            print(f"\n=== Processing {idx+1}/{total} (rid={rid})")
            print(f"[Input] {original}")

            # 1) Router
            if resume_from == "classifier":
                pred = clf.predict(original)
                label = pred.label
                reason = (pred.stats or {}).get("reason", "")
                print(f"[Scenario] {label} | reason={reason}")
            else:
                entry = category_data.get(rid, {})
                label = (entry.get("label") or entry.get("category") or "")
                print(f"[Scenario] {label}")

            # 2) Policy
            if resume_from in ["classifier", "policy"]:
                policy = call_policy(policy_gen, original, label)
                print(f"[Policy] {policy}")
            else:
                entry = policy_data.get(rid, {})
                policy = entry.get("policy", None)
                print(f"[Policy] {policy}")

            # 3) Refine
            if resume_from in ["classifier", "policy", "refiner"]:
                refined = refiner.refine_with_policy(policy, original, label)
                print(f"[Refined] {refined}")
            else:
                entry = refined_data.get(rid, {})
                refined = entry.get("refined_prompt", None)
                print(f"[Refined] {refined}")

            # 4) Verify (+ optional revise)
            ver = verify(
                original_prompt=original,
                expanded_prompt=refined,
                chunk_cfg=chunk_cfg,
            )
            print("[Verify]", ver)

            reviser = ConstraintReviser(llm_cfg=CFG_LLM)
            if need_revision(ver):
                revised = reviser.revise(original, refined, ver, policy=policy).revised_prompt
                ver = verify(original_prompt=original, expanded_prompt=revised, chunk_cfg=chunk_cfg)

            rec: Dict[str, Any] = {
                "id": rid,  # ✅ 写真实 id（跟你的 jsonl 保持一致）
                "prompt": original,
                "scenario_label": label,
                "policy": policy,
                "refined": refined,
                "verify": ver,
            }
            print(f"[Output] {rec}")

            # Atomic write order: jsonl first (source of truth), then txt derived
            outj.write(json.dumps(rec, ensure_ascii=False) + "\n")
            outj.flush()
            os.fsync(outj.fileno())

            if refined is not None:
                outt.write(refined.rstrip("\n") + "\n")
            else:
                outt.write("\n")
            outt.flush()
            os.fsync(outt.fileno())

    print(f"\n[OK] Finished. jsonl={output_jsonl} | txt={output_txt}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser("Batch refine prompts (jsonl checkpoint + txt output)")
    parser.add_argument("--input", type=str, default="data/evalcrafter700.txt")
    parser.add_argument("--output_txt", type=str, default="results/evalcrafter700_refined.txt")
    parser.add_argument("--output_jsonl", type=str, default="results/evalcrafter700_refined.jsonl")
    parser.add_argument("--category_jsonl", type=str, help="Path to category_jsonl (optional)")
    parser.add_argument("--policy_jsonl", type=str, help="Path to policy_jsonl (optional)")
    parser.add_argument("--refined_jsonl", type=str, help="Path to refined_jsonl (optional)")
    parser.add_argument("--resume_from", type=str, choices=["none", "classifier", "policy", "refiner", "verify"], help="Stage to resume from")
    args = parser.parse_args()

    run_batch(
        args.input,
        args.output_txt,
        args.output_jsonl,
        category_jsonl=args.category_jsonl,
        policy_jsonl=args.policy_jsonl,
        refined_jsonl=args.refined_jsonl,
        resume_from=args.resume_from,
    )


