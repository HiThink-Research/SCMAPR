from __future__ import annotations
from dataclasses import dataclass
from typing import List, Tuple, Dict, Callable, Optional
import os, re, json
from pathlib import Path

from refinement.scenarios import get_scenario_labels
from utils.utils import load_deepseek_key_from_config
from langchain_deepseek import ChatDeepSeek

os.environ["TRANSFORMERS_NO_FAST_TOKENIZER"] = "1"   # Force disable all fast tokenizers.
os.environ["TOKENIZERS_PARALLELISM"] = "false"


@dataclass
class ScenarioPrediction:
    label: str
    stats: Dict[str, float] | Dict[str, str] | None = None


# ---------------- Dynamic scenario labels & prompt templates ----------------
NON_DIFFICULT = "Non-Difficult"

# These globals are set by configure_globals(...) at runtime.
SCENARIO_LABELS: List[str] = []
LLM_LABELS_EN: List[str] = []
SYS_PROMPT_TMPL: str = ""


def build_sys_prompt_tmpl(labels: List[str], allow_non_difficult: bool) -> str:
    tag_lines = "\n".join([f"{i+1}) {lab}" for i, lab in enumerate(labels)])

    extra = (
        "Even if a prompt appears relatively simple, you MUST still assign the closest matching tag.\n"
        "Do NOT output \"non-difficult\".\n"
        if not allow_non_difficult
        else "If none of the tags applies, output \"non-difficult\".\n"
    )

    tie_break = [
        "1) Abstract intent dominates -> Abstract Descriptions",
        "2) Explicit spatial constraints dominate -> Complex Spatial Relations",
        "3) Many entities / dense scene dominates -> Multi-Element Scenes",
        "4) Fine-grained/identity/textural constraints dominate -> Fine-Grained Appearance",
        "5) Temporal evolution / continuity dominates -> Temporal Consistency",
        "6) Style blending dominates -> Stylistic Hybrids",
        "7) Cause-effect / physical plausibility dominates -> Causality & Physics",
        "8) Camera trajectory dominates -> Camera Motion",
        "9) Contact-driven interaction dominates -> Object Interaction",
        "10) Multi-shot transitions dominate -> Scene Transitions",
    ]
    if allow_non_difficult:
        tie_break.append("11) Otherwise choose -> non-difficult")
    tie_break_txt = "\n".join(tie_break)

    fewshot = [
        '- "Hope dances in a field of forgotten dreams." -> Abstract Descriptions',
        '- "A cat sits between a dog and a parrot above them in the center of the room." -> Complex Spatial Relations',
        '- "Ten people in different costumes under fireworks." -> Multi-Element Scenes',
        '- "A close-up of a book cover clearly showing tiny embossed letters." -> Fine-Grained Appearance',
        '- "A bud slowly opens into a flower at sunrise." -> Temporal Consistency',
        '- "A medieval castle with neon cyberpunk signs in Van Gogh style." -> Stylistic Hybrids',
        '- "A glass is knocked off the table, falls, and shatters." -> Causality & Physics',
        '- "The camera slowly orbits around a marble statue." -> Camera Motion',
        '- "A person pours water into a cup and places it on the table." -> Object Interaction',
        '- "The scene cuts from a busy street to a quiet room at night." -> Scene Transitions',
    ]
    if allow_non_difficult:
        fewshot.append('- "A child runs across a field." -> non-difficult')
    fewshot_txt = "\n".join(fewshot)

    sys_prompt = f"""
    You are a Scenario Router Agent for Text-to-Video (T2V) prompt refinement.
    
    Return ONLY a valid JSON object of the exact form:
    {{"label": "<one of SCENARIO_TAGS>", "reason": "<short phrase (<= 20 words)>"}}
    
    ## SCENARIO TAGS (choose exactly one)
    {tag_lines}
    
    ## Task
    Given a short English prompt P_in, decide which SINGLE tag best describes the dominant
    difficulty a T2V model would face when generating a video.
    
    {extra}
    
    ## Diagnostic definitions (brief)
    - Abstract Descriptions: metaphorical/symbolic/abstract intent; requires semantic grounding beyond literal objects.
    - Complex Spatial Relations: explicit geometric relations (left/right/between/center/above/behind) that must be satisfied.
    - Multi-Element Scenes: high visual density; many salient entities/objects; preserving completeness and counts.
    - Fine-Grained Appearance: identity/textures/text/small details/materials are essential.
    - Temporal Consistency: time evolution or long-range continuity is central (blooming, melting, state progression).
    - Stylistic Hybrids: multiple distinct styles must co-exist coherently (e.g., oil painting + cyberpunk).
    - Causality & Physics: cause-effect chains or physically plausible dynamics are required (falling, shattering, splashing).
    - Camera Motion: camera trajectory is central (pan/tilt/zoom/orbit/tracking shot).
    - Object Interaction: explicit contact/manipulation between entities (pick up/pour/collide/grasp), interaction-driven motion/occlusion.
    - Scene Transitions: multi-shot structure, cuts, or transitions are essential.
    {"- non-difficult: none of the above applies." if allow_non_difficult else ""}
    
    ## Tie-breaking priority (when multiple apply)
    {tie_break_txt}
    
    ## Few-shot examples (prompt -> label)
    {fewshot_txt}
    
    Classify this prompt:
    P_in: ```{{P_in}}```
    """
    return sys_prompt


def configure_globals(labels: List[str], allow_non_difficult: bool) -> None:
    """
    Configure global templates / label sets used by:
    - LLM label validation
    - system prompt template
    """
    global SCENARIO_LABELS, LLM_LABELS_EN, SYS_PROMPT_TMPL
    SCENARIO_LABELS = labels
    LLM_LABELS_EN = labels
    SYS_PROMPT_TMPL = build_sys_prompt_tmpl(labels, allow_non_difficult=allow_non_difficult)


# ---------- LLM interface ----------
def default_llm_call(sys_prompt: str, user_prompt: str) -> Dict[str, str]:
    if os.environ.get("DEEPSEEK_API_KEY") is None:
        load_deepseek_key_from_config()

    llm = ChatDeepSeek(
        model="deepseek-chat",
        temperature=0,
        max_tokens=None,
        timeout=None,
        max_retries=2,
    )
    query = [
        ("system", sys_prompt),
        ("human", user_prompt),
    ]
    raw = llm.invoke(query)
    raw_text = raw.content.strip()
    match = re.search(r"\{.*\}", raw_text, re.S)
    if not match:
        raise ValueError("No valid JSON object found in the LLM response.")
    return json.loads(match.group(0))


def llm_classify(
    user_prompt: str,
    llm_call: Callable[[str, str], Dict[str, str]] = default_llm_call
) -> Dict[str, str]:
    raw = llm_call(SYS_PROMPT_TMPL, user_prompt)
    lab = str(raw.get("label", "")).strip()
    reason = str(raw.get("reason", "")).strip()

    if lab not in LLM_LABELS_EN:
        # conservative fallback (should be rare if prompt is strict)
        lab = NON_DIFFICULT if NON_DIFFICULT in LLM_LABELS_EN else LLM_LABELS_EN[0]

    return {"label": lab, "reason": reason}


# ---------- Main classifier ----------
class ScenarioClassifier:
    def __init__(
        self,
        cfg=None,
        llm_call: Callable[[str, str], Dict[str, str]] = default_llm_call,
        labels: Optional[List[str]] = None,
        allow_non_difficult: bool = False,
    ):
        # cfg is kept only for backward compatibility with older scripts.
        # The current Router is LLM-only and does not require extra small-model configs.
        self.cfg = cfg
        self.llm_call = llm_call
        self.labels = labels if labels is not None else get_scenario_labels(include_non_difficult=allow_non_difficult)
        # IMPORTANT: initialize global prompt template and label set
        configure_globals(self.labels, allow_non_difficult=allow_non_difficult)

    def predict(self, prompt: str) -> ScenarioPrediction:
        out = llm_classify(prompt, self.llm_call)
        label = out["label"]
        reason = out.get("reason", "")

        # 占位字段：为了兼容你现有的 jsonl schema
        return ScenarioPrediction(
            label=label,
            stats={"reason": reason},   # 如果你不想记录 reason：改成 {}
        )


if __name__ == "__main__":
    import argparse
    from pathlib import Path
    import time

    def read_prompts_from_jsonl(path: str) -> List[str]:
        ps = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                p = obj.get("prompt") or obj.get("text") or obj.get("input")
                if p:
                    ps.append(str(p))
        return ps

    def read_prompts_from_txt(path: str) -> List[str]:
        ps = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    ps.append(line)
        return ps

    def load_done_ids(jsonl_path: "Path") -> set[int]:
        done: set[int] = set()
        if not jsonl_path.exists():
            return done
        try:
            with open(jsonl_path, "r", encoding="utf-8") as rf:
                for line in rf:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except Exception:
                        continue
                    _id = obj.get("id", None)
                    if isinstance(_id, int):
                        done.add(_id)
                    else:
                        try:
                            done.add(int(_id))
                        except Exception:
                            pass
        except Exception:
            return set()
        return done

    def max_contiguous_prefix(done_ids: set[int]) -> int:
        k = -1
        while (k + 1) in done_ids:
            k += 1
        return k

    parser = argparse.ArgumentParser("Scenario classifier (standalone)")
    parser.add_argument("--prompt", type=str, default=None, help="Single prompt string.")
    parser.add_argument("--input_jsonl", type=str, default=None, help="Read prompts from a jsonl file (key: prompt/text/input).")
    parser.add_argument("--input_txt", type=str, default=None, help="Read prompts from a txt file (one prompt per line).")

    parser.add_argument("--output_dir", type=str, required=True, help="Directory to save outputs.")
    parser.add_argument("--output_name", type=str, default="scenario_preds.jsonl", help="Output jsonl filename.")
    parser.add_argument("--append", action="store_true", help="Append to output file instead of overwrite.")

    parser.add_argument(
        "--include_non_difficult",
        action="store_true",
        help="If set, use 11 labels (10 tags + 'non-difficult'). Otherwise enforce 10 tags only."
    )

    parser.add_argument("--max_items", type=int, default=None, help="Optional cap for number of prompts.")
    args = parser.parse_args()

    prompts: List[str] = []
    if args.prompt:
        prompts = [args.prompt]
    elif args.input_jsonl:
        prompts = read_prompts_from_jsonl(args.input_jsonl)
    elif args.input_txt:
        prompts = read_prompts_from_txt(args.input_txt)
    else:
        raise SystemExit("Please provide one of --prompt / --input_jsonl / --input_txt.")

    if args.max_items is not None:
        prompts = prompts[: args.max_items]

    allow_non_difficult = bool(args.include_non_difficult)
    labels = get_scenario_labels(include_non_difficult=allow_non_difficult)
    configure_globals(labels, allow_non_difficult=allow_non_difficult)

    clf = ScenarioClassifier(llm_call=default_llm_call, labels=labels, allow_non_difficult=allow_non_difficult)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / args.output_name

    done_ids: set[int] = set()
    if out_path.exists():
        done_ids = load_done_ids(out_path)
        if not args.append and len(done_ids) > 0:
            print(f"[RESUME] Detected existing output: {out_path} (found {len(done_ids)} ids). Switch to append mode.")
            args.append = True

    mode = "a" if args.append else "w"

    if len(done_ids) > 0:
        k = max_contiguous_prefix(done_ids)
        if k >= 0:
            print(f"[RESUME] Contiguous completed prefix: ids 0..{k}. Next typical start id: {k + 1}.")

    t0 = time.time()
    written = 0
    skipped = 0

    with open(out_path, mode, encoding="utf-8") as f:
        for idx, p in enumerate(prompts):
            if idx in done_ids:
                skipped += 1
                continue

            pred = clf.predict(p)
            rec = {
                "id": idx,
                "prompt": p,
                "label": pred.label,
                "stats": pred.stats or {},
                "include_non_difficult": allow_non_difficult,
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            written += 1

    dt = time.time() - t0
    print(f"[OK] Wrote {written} new predictions to: {out_path} (skipped={skipped}, time={dt:.2f}s)")


