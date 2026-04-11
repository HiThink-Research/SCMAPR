from __future__ import annotations
from typing import Optional
import json
import os
import torch
from transformers import pipeline, AutoModelForCausalLM, AutoTokenizer
from .scenarios import Scenario
from langchain_deepseek import ChatDeepSeek
from pathlib import Path
from typing import Set, Tuple
from utils.utils import load_deepseek_key_from_config


def _safe_scenario_from_label(label: str) -> Scenario:
    label = (label or "").strip()
    for s in Scenario:
        if s.value == label:
            return s
    return Scenario.NORMAL


def _pick_device(dev: str) -> int:
    """Return HF pipeline device index: 0 for CUDA if available, -1 for CPU."""
    if dev == "auto":
        return 0 if torch.cuda.is_available() else -1
    return 0 if dev.startswith("cuda") else -1


class PromptRefiner:
    def __init__(
            self,
            use_refine_llm: bool,
            gen_model: Optional[str] = None,
            device: str = "auto",
            max_new_tokens: int = 220
    ):
        self.use_refine_llm = use_refine_llm
        self.max_new_tokens = max_new_tokens
        self.device = _pick_device(device)
        self.generator = None

        # Initialize local generator if needed
        if not self.use_refine_llm and gen_model is not None:
            print(f"[PromptRefiner] Loading local generator model: {gen_model}")
            tok = AutoTokenizer.from_pretrained(gen_model)
            mdl = AutoModelForCausalLM.from_pretrained(
                gen_model,
                torch_dtype=torch.float16 if self.device == 0 else torch.float32
            )
            self.generator = pipeline(
                "text-generation",
                model=mdl,
                tokenizer=tok,
                device=self.device
            )

    def refine_with_policy(self, policy: dict, user_prompt: str, scenario_tag: str) -> str:
        # Rewrite `user_prompt` following the provided policy meta-instruction.

        # Extract intent, principles, and rules from the policy
        intent = policy.get("intent", "")
        principles = policy.get("principles", "")
        rules = policy.get("rules", "")

        # Combine all parts of the policy: intent, principles, and rules
        # meta_prompt = f"""
        # You are a prompt refiner for text-to-video generation, designed to refine user prompts based on the specific requirements of different scenarios.
        # For the given scenario: "{scenario_tag}", please refine the user prompt to align with the specified intent, principles, and rules.
        #
        # POLICY:
        # Intent:
        # {intent}
        #
        # Principles:
        # {principles}
        #
        # Rules:
        # {rules}
        #
        # GENERAL REFINING GUIDELINES:
        # - Preserve all entities, actions, attributes, relations, and style constraints in the user prompt.
        # - Prefer positive, uplifting, and non-harmful wording and imagery when it does not change the user’s intended meaning or mood.
        # - Make implicit constraints explicit when helpful (spatial layout, temporal stages, camera).
        # - Keep the rewritten prompt concise; avoid redundant restatements of the same constraint.
        # - Ensure that the rewritten prompt provides a detailed and comprehensive depiction that clearly communicates the desired scene, actions, and emotional tone.
        # - Output ONLY the rewritten prompt in multiple concise sentences, with no explanations.
        #
        # USER PROMPT:
        # {user_prompt}
        # """
        meta_prompt = f"""
        You are a **Prompt Refiner** designed to refine user prompts for text-to-video generation. Your task is to rewrite the user prompt to make it clearer, more detailed, and suitable for generating reasonable video content, while using the provided policy as a reference.

        TASK: **Refining User Prompts Based on Policy**
        1. **Role**: As a Prompt Refiner, your main responsibility is to take the user prompt and enhance it. The goal is to ensure the prompt is:
           - Clear and well-defined, with key details emphasized.
           - Concise yet descriptive, conveying all necessary information for accurate video generation.
           - Aligned with the general **intent** of the policy, with reference to the **principles** and **rules** as helpful guidance.

        2. **Refinement Objectives**:
           - Preserve the original meaning and intent of the user prompt.
           - Make the prompt more detailed by expanding on the key elements (such as characters, objects, actions, and settings) where necessary.
           - Avoid introducing new concepts or elements unless they are implied or necessary for a more complete description.
           - Ensure that the refined prompt maintains a consistent tone, mood, and atmosphere based on the user intent.

        3. **Task-Specific Instructions**:
           - **Clarify key details**: Expand on vague or under-specified parts of the prompt. For example, if the prompt mentions a "beautiful sunset", you might clarify what makes it beautiful (e.g., warm tones, fading light).
           - **Keep it concise yet informative**: Ensure that the prompt is not overly verbose but still provides enough detail to accurately generate the video. Avoid redundancy and unnecessary restatements.
           - **Ensure emotional and thematic consistency**: While refining the prompt, make sure the tone matches the intent, whether it's serene, exciting, melancholic, etc.

        4. **Output Requirements**:
           - **Output only the rewritten prompt**: The refined prompt should be outputted in multiple concise sentences, with no explanations or extraneous content.
           - Do not introduce new elements or actions that were not present in the original prompt unless they are implied by the policy or necessary for clarity.
           - Ensure that the rewritten prompt aligns with the core intent and tone, while being as clear and descriptive as possible.
           - **Formatting**: Write in plain sentences. Avoid using colons ':' and long dashes '—'/'–' and bullet/list styles. Prefer periods and commas. Use parentheses if needed.

        USER PROMPT:
        {user_prompt}

        POLICY:
        Intent:
        {intent}

        Principles:
        {principles}

        Rules:
        {rules}
        """

        print(f"Policy meta-instruction: {meta_prompt}")

        if self.use_refine_llm:
            llm = ChatDeepSeek(
                model="deepseek-chat",
                temperature=0,
                max_tokens=None,
                timeout=None,
                max_retries=2,
            )
            query = [("system", "You rewrite prompts conservatively."), ("human", meta_prompt)]
            raw = llm.invoke(query)
            return raw.content.strip()

        if self.generator:
            out = self.generator(
                meta_prompt,
                max_new_tokens=self.max_new_tokens,
                do_sample=True,
                temperature=0.7
            )
            return out[0]["generated_text"].strip()

        return meta_prompt.strip()


# ==========================
# Helpers for streaming + resume
# ==========================
def _normalize_json_line(line: str) -> str:
    if line is None:
        return ""
    line = line.strip()
    if line.startswith("\ufeff"):
        line = line.lstrip("\ufeff").strip()
    if not line:
        return ""
    if line in ("[", "]"):
        return ""
    if line.endswith(","):
        line = line[:-1].rstrip()
    return line


def _parse_id(obj: dict) -> Optional[int]:
    _id = obj.get("id", None)
    if _id is None:
        _id = obj.get("index", obj.get("idx", None))

    if isinstance(_id, str):
        s = _id.strip()
        if s.isdigit():
            return int(s)
        return None

    if isinstance(_id, int):
        return _id

    return None


def _load_resume_state(output_jsonl: str, mode: str = "set") -> Tuple[Optional[int], Set[int]]:
    if not os.path.exists(output_jsonl):
        return None, set()

    if mode == "max":
        last_id: Optional[int] = None
        with open(output_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                line = _normalize_json_line(line)
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    _id = _parse_id(obj)
                    if _id is not None:
                        last_id = _id if last_id is None else max(last_id, _id)
                except Exception:
                    continue
        return last_id, set()

    if mode == "set":
        done: Set[int] = set()
        with open(output_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                line = _normalize_json_line(line)
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    _id = _parse_id(obj)
                    if _id is not None:
                        done.add(_id)
                except Exception:
                    continue
        return None, done

    raise ValueError(f"Unknown resume_mode: {mode}")


def _write_manifest(output_jsonl: str, manifest: dict) -> None:
    mp = output_jsonl + ".manifest.json"
    with open(mp, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)


def _load_manifest(output_jsonl: str) -> Optional[dict]:
    mp = output_jsonl + ".manifest.json"
    if not os.path.exists(mp):
        return None
    try:
        with open(mp, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def _fingerprint_input(path: str) -> dict:
    p = Path(path)
    st = p.stat()
    return {
        "input_path": str(p.resolve()),
        "size": st.st_size,
        "mtime": int(st.st_mtime),
    }


# ==========================
# CLI - Main function
# ==========================
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Stream-generate refined prompts from an input jsonl file with automatic resume."
    )
    parser.add_argument("--input_jsonl", type=str, required=True,
                        help="Input jsonl path (each line contains id,prompt,scenario,policy...)")
    parser.add_argument("--output_jsonl", type=str, required=True,
                        help="Output jsonl path (each line: id,prompt,refined_prompt)")

    # Resume mode options
    parser.add_argument("--resume_mode", type=str, default="set", choices=["set", "max"],
                        help="'set': skip ids already in output (robust). 'max': skip id<=max_id_in_output (fast).")
    parser.add_argument("--force_overwrite", action="store_true",
                        help="If output exists but input jsonl changed, overwrite output and start fresh.")
    parser.add_argument("--log_every", type=int, default=20, help="Log progress every N newly written records.")
    parser.add_argument("--max_records", type=int, default=None, help="Max NEW records to process in this run.")
    parser.add_argument("--fallback_on_error", action="store_true",
                        help="If prompt refinement fails, write a fallback prompt to keep the pipeline going.")

    args = parser.parse_args()

    # Ensure DeepSeek API key is available
    if os.environ.get("DEEPSEEK_API_KEY") is None:
        load_deepseek_key_from_config()

    out_path = Path(args.output_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    output_exists = out_path.exists()
    input_fp = _fingerprint_input(args.input_jsonl)
    manifest = _load_manifest(args.output_jsonl)

    # Default: auto-resume if output exists AND input matches
    auto_resume = False
    if output_exists:
        if manifest is None:
            print("[refiner.py] No manifest found for existing output; will resume and write a new manifest.")
            auto_resume = True
        else:
            old_fp = manifest.get("input_fingerprint", {})
            if old_fp == input_fp:
                auto_resume = True
            else:
                if args.force_overwrite:
                    print(
                        "[refiner.py] Input jsonl changed (fingerprint mismatch). force_overwrite=True -> start fresh.")
                    auto_resume = False
                else:
                    raise RuntimeError(
                        "[refiner.py] Detected input_jsonl changed since the output was created.\n"
                        f"  output: {args.output_jsonl}\n"
                        f"  input : {args.input_jsonl}\n"
                        "To avoid mixing outputs, please either:\n"
                        "  (1) delete the output jsonl (and its .manifest.json), or\n"
                        "  (2) choose a new --output_jsonl path, or\n"
                        "  (3) rerun with --force_overwrite to overwrite from scratch."
                    )

    # Decide write mode + resume state
    last_id, done_ids = (None, set())
    if auto_resume:
        last_id, done_ids = _load_resume_state(args.output_jsonl, mode=args.resume_mode)
        out_mode = "a"
        if args.resume_mode == "max":
            print(f"[refiner.py] auto-resume enabled, mode=max, detected last_id={last_id}")
        else:
            print(f"[refiner.py] auto-resume enabled, mode=set, detected done_ids={len(done_ids)}")
    else:
        out_mode = "w"

    # Write/overwrite manifest for this run
    _write_manifest(args.output_jsonl, {"input_fingerprint": input_fp})

    refiner = PromptRefiner(use_refine_llm=True)

    new_processed = 0
    seen = 0
    skipped = 0
    errors = 0

    with open(args.input_jsonl, "r", encoding="utf-8") as fin, open(args.output_jsonl, out_mode,
                                                                    encoding="utf-8") as fout:
        for raw_line in fin:
            seen += 1
            line = _normalize_json_line(raw_line)
            if not line:
                continue

            # parse json line
            try:
                obj = json.loads(line)
            except Exception as e:
                errors += 1
                if errors <= 3:
                    preview = line[:240].replace("\t", "\\t").replace("\n", "\\n")
                    print(f"[refiner.py] JSON parse error: {repr(e)} | line preview: {preview}")
                continue

            _id = _parse_id(obj)
            if _id is None:
                errors += 1
                if errors <= 3:
                    print(
                        f"[refiner.py] Bad id field. keys={list(obj.keys())} id={obj.get('id')} index={obj.get('index')} idx={obj.get('idx')}")
                continue

            prompt = obj.get("prompt", "")
            scenario = obj.get("scenario", "")
            policy = obj.get("policy", {})

            principles = policy.get("principles", [])
            rules = policy.get("rules", [])
            intent = policy.get("intent", "")

            # resume skip
            if auto_resume:
                if args.resume_mode == "max" and last_id is not None and _id <= last_id:
                    skipped += 1
                    continue
                if args.resume_mode == "set" and _id in done_ids:
                    skipped += 1
                    continue

            scenario_enum = _safe_scenario_from_label(scenario)
            # generate refined prompt
            try:
                refined_prompt = refiner.refine_with_policy(policy, prompt, scenario)
            except Exception as e:
                errors += 1
                if errors <= 3:
                    print(f"[refiner.py] Refining error on id={_id}, scenario={scenario_enum}")
                    print(f"[refiner.py] Exception: {repr(e)}")

                if not args.fallback_on_error:
                    continue

                refined_prompt = f"ERROR: Could not refine prompt."

            out_rec = {
                "id": _id,
                "prompt": prompt,
                "refined_prompt": refined_prompt,
            }

            fout.write(json.dumps(out_rec, ensure_ascii=False) + "\n")
            fout.flush()

            new_processed += 1
            if args.resume_mode == "set":
                done_ids.add(_id)

            if new_processed % max(1, args.log_every) == 0:
                print(f"[refiner.py] seen={seen} new={new_processed} skipped={skipped} errors={errors}")

            if args.max_records is not None and new_processed >= args.max_records:
                break

    print(f"[refiner.py] DONE: seen={seen} new={new_processed} skipped={skipped} errors={errors}")
    print(f"[refiner.py] output -> {args.output_jsonl}")
    if new_processed == 0 and errors > 0:
        print("[refiner.py] WARNING: no outputs generated. See the first printed errors above.")
