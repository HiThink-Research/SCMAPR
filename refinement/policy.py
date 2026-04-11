from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Any, Set, Tuple

import json
import os
from pathlib import Path
import traceback

from langchain_deepseek import ChatDeepSeek
from refinement.scenarios import SCENARIO_DEFS, Scenario
from utils.utils import load_deepseek_key_from_config



# LLM call helper
def default_llm_call(sys_prompt: str, user_prompt: str) -> Dict[str, object]:
    # Ensure DeepSeek API key loaded
    if os.environ.get("DEEPSEEK_API_KEY") is None:
        load_deepseek_key_from_config()

    llm = ChatDeepSeek(
        model="deepseek-chat",
        temperature=0,
        max_tokens=None,
        timeout=None,
        max_retries=2,
    )

    msg = [("system", sys_prompt), ("human", user_prompt)]
    raw = llm.invoke(msg)
    text = raw.content.strip()

    # Try parse JSON object from response
    import re

    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        return {
            "policy": {"intent": text, "principles": [], "rules": []},
            "checklist": [],
            "forbid": [],
        }

    try:
        return json.loads(m.group(0))
    except Exception:
        return {
            "policy": {"intent": text, "principles": [], "rules": []},
            "checklist": [],
            "forbid": [],
        }


# Data structures
@dataclass
class PolicyOutput:
    scenario: str
    policy: Dict[str, Any]  # structured: intent/principles/rules
    checklist: List[str]
    forbid: List[str]
    raw: Dict[str, object] | None = None


# SYS_PROMPT = (
#     "You are a policy generator for a text-to-video prompt refinement system. "
#     "You must produce a conservative rewriting policy that preserves user intent and forbids adding new facts."
# )

SYS_PROMPT = """You are a policy generator for a text-to-video prompt refinement system. 
Your task is to generate a policy that reshapes user prompts into concise intents, principles and rules for video generation, 
ensuring that no new facts are introduced while maintaining fidelity to the original meaning."""


USER_TMPL = """You will be given:
(1) A user prompt P_user for text-to-video generation
(2) A routed scenario tag y_hat and its definition

This system focuses on scenario-aware prompt rewriting.
The routed tag y_hat may indicate either a non-difficult case or one of the following 10 complex scenario categories including:
Abstract Descriptions; Complex Spatial Relations; Multi-Element Scenes; Fine-Grained Appearance;
Temporal Consistency; Stylistic Hybrids; Causality & Physics; Camera Motion;
Object Interaction; Scene Transitions.

Your task: 
synthesize a prompt-specific rewriting policy pi to guide a downstream Prompt Refiner.
The policy should be conditioned on y_hat and reflect the main challenges described in its definition.
When y_hat corresponds to a non-difficult case, the policy should remain minimal and conservative.

Guidelines:
- Scenario conditioning: Shape the policy with respect to y_hat and its scenario-specific guidance.
- Fidelity: Preserve the intended meaning and stated content of the user.
- Practicality: Express the policy as clear, executable guidance for prompt rewriting.

Scenario-specific guidance (use y_hat to decide emphasis):
- Abstract Descriptions: 
    (1) **Clarify abstract imagery or concept:** Abstract imagery or concept may be concretized through grounded, naturalistic entities, scenes, or atmosphere that express the intended meaning. 
    (2) **Creative instantiation**: Creative instantiation is strongly encouraged if it serves the abstraction and enhances the emotional or conceptual depth of the scene.
    (3) **Avoid ambiguous instances**: Specify characters, entities, objects or scenes clearly and avoid using vague, ambiguous, or unclear terms that may cause confusion or multiple interpretations.
      For example, do not use "human-like" or "human", because they are vague. Instead, use terms like "girl", "boy", "young woman" or "young man" as they are more specific.
    (4) **Ensure adherence to theme**: The generated scene should align with the specified theme, particularly the adjectives used in the description. Avoid introducing unrelated elements that deviate from the intended atmosphere or message of the scene.

- Complex Spatial Relations: 
    (1) **Emphasize spatial clarity:** Explicitly describe positions, distances, and relative orientations of elements in the scene.
    (2) **Position characters by relationship:** Place adversarial characters on opposite sides. Place non-adversarial characters between the adversarial characters.
    (3) **Assign appropriate actions**: Define suitable and clear movements or actions for each character.
    (4) **Maintain key details:** Preserve all essential objects, actions, characters, and environments.
    
- Multi-Element Scenes:
    (1) **Preserve all key elements**: Keep essential characters, objects, settings, and relationships.
    (2) **Simplify structure**: Avoid unnecessary adjectives or complex phrasing.
    (3) **Ensure temporal and spatial clarity**: Present events in a logical and visually coherent order.

- Fine-Grained Appearance: 
    (1) **Preserve Fine-Grained Details**: Keep all essential visual attributes (colors, textures, facial expressions, clothing, environmental elements, etc.) while removing irrelevant or repetitive details.
    (2) **Enhance Visual Clarity**: Use precise and descriptive language to clearly define characters, objects, actions, and spatial relationships, making the scene easy for the model to interpret.
    (3) **Add Cinematic Guidance**: Optionally introduce cinematic elements like lighting, camera movement, focus depth, or shot composition to improve video realism.
    (4) **Maintain Logical Structure**: Ensure actions and events are described in chronological order with clear transitions, avoiding ambiguity or contradictions.
    (5) **Optimize for Video Generation**: Emphasize motion cues, scene continuity, and environmental context so the model can generate smooth, coherent multi-frame sequences.

- Temporal Consistency:
    (1) **Be Clear and Explicit:** Turn ambiguous or compressed descriptions into precise phrases.
    (2) **Be Scene-Oriented:** Clearly separate and describe characters, objects, locations, and actions.
    (3) **Follow Logical Order:** Present elements in a clear sequence (foreground -> background; primary -> secondary; chronological actions).
    (4) **Preserve All Key Details:** Keep every important visual detail while removing redundancies.
    (5) **Include Style and Lighting:** Explicitly state any implied visual style, palette, or lighting.
    
- Stylistic Hybrids:
    (1) **Scene Composition:** Specify key subjects, actions, and environments in short, direct phrases.
    (2) **Visual Consistency:** Resolve ambiguity about style blending or scene layout.
    (3) **Compactness:** Use minimal yet descriptive language; no filler words.
    
- Causality & Physics:
    (1) **Preserve Meaning:** Retain all key entities, actions, and causal relationships.
    (2) **Physics Clarity:** Clearly state motion, timing, and forces.
    (3) **Morphological Changes:** Emphasize transformations in object shape, size, or state over time.
    (4) **Logical Flow:** Present actions in chronological order.

- Camera Motion:
    (1) Be Clear on Movement: Specify camera movement only when stated or clearly implied by the user prompt (e.g., "slowly pans across the marketplace").
    (2) Smooth Transitions: Use smooth and continuous camera movement unless abrupt motion is specified.
    (3) Follow the Action: Ensure camera movements follow the flow of action or emphasize key moments in the scene.
    (4) Maintain Stability when No Movement is Implied: If no camera movement is suggested, keep the camera fixed to avoid distracting the viewer.
    (5) Enhance Mood and Emphasis: Camera movements should reinforce the emotional tone and emphasis of the scene (e.g., zooming in for a close-up or panning for a panoramic view).
    
- Object Interaction:
    (1) Define Clear Interactions: Ensure interactions between objects or characters are depicted clearly, specifying actions (e.g., "pours water into a cup").
    (2) Respect Cause and Effect: Ensure that the actions and reactions between objects or characters are logically consistent (e.g., "pushed off the table and shattered").
    (3) Focus on Interaction Dynamics: Show the dynamics of the interaction, such as force, direction, and timing (e.g., the glass breaking upon impact).
    (4) Keep Spatial Consistency: Ensure that interactions respect the spatial relationships described in the prompt (e.g., cup placed on the table, liquid spilling, etc.).
    (5) Avoid Over-complication: Keep interactions simple and avoid introducing unnecessary complexity unless explicitly required.

- Scene Transitions:
    (1) Ensure Smooth Transitions: Ensure that transitions between scenes are seamless, with clear visual cues or shifts in time, space, or mood.
    (2) Clarify Context Shifts: If transitioning from one location to another (e.g., city street to bedroom), ensure the viewer understands the change through visual cues like lighting, architecture, or props.
    (3) Maintain Continuity: Ensure that essential elements from the previous scene are carried over or referenced in the transition to maintain continuity (e.g., a person leaving a room and entering a new one).
    (4) Emphasize Emotional Shift: Use transitions to underline the emotional shift, if any, between scenes (e.g., a sudden contrast from a bustling street to a calm, quiet bedroom).
    (5) Use Cinematic Techniques: If applicable, use cinematic techniques like fades, dissolves, or cuts to highlight the transition without disrupting the flow of the story.
    
- Non-Difficulty:
    (1) **Improve Clarity:** Rewrite in clear, simple language to eliminate ambiguity or vagueness.
    (2) **Model-Friendly Syntax:** Ensure the prompt is straightforward for machine interpretation and avoid figurative language or unnecessary modifiers.
    (3) **Direct Scene Description:** Describe the scene plainly, focusing only on necessary visual elements.

Return STRICT JSON with keys:
- "policy": an OBJECT with keys:
    - "intent": 1-2 sentences describing the intent of user query according to user prompt.
    - "principles": 1-3 sentences encouraging prompt refiner to rewrite detailed prompts.
    - "rules": 2-6 sentence describing executable Scenario-specific guidelines.
No other keys.

P_user:
{p_user}

y_hat:
{y_hat}

Definition:
{y_def}
"""




# Policy Generator
class PolicyGenerator:
    def __init__(
        self,
        llm_call: Callable[[str, str], Dict[str, object]] = default_llm_call,
    ):
        self.llm_call = llm_call

    @staticmethod
    def _normalize_policy_struct(x: object) -> Dict[str, Any]:
        """
        Normalize model output into:
        {
          "intent": str,
          "principles": List[str],
          "rules": List[str]
        }
        """
        out = {"intent": "", "principles": [], "rules": []}

        if isinstance(x, str):
            out["intent"] = x.strip()
            return out

        if isinstance(x, list):
            out["rules"] = [str(i).strip() for i in x if str(i).strip()]
            return out

        if isinstance(x, dict):
            intent = x.get("intent", "")
            principles = x.get("principles", [])
            rules = x.get("rules", [])

            if isinstance(intent, list):
                intent = " ".join([str(i).strip() for i in intent if str(i).strip()])
            if not isinstance(intent, str):
                intent = str(intent)

            if isinstance(principles, list):
                principles = " ".join([str(i).strip() for i in principles if str(i).strip()])
            if not isinstance(principles, str):
                principles = str(principles)

            if isinstance(rules, list):
                rules = " ".join([str(i).strip() for i in rules if str(i).strip()])
            if not isinstance(rules, str):
                rules = str(rules)

            out["intent"] = intent.strip()
            out["principles"] = principles.strip()
            out["rules"] = rules.strip()
            return out

        out["intent"] = str(x).strip()
        return out

    def generate(
        self,
        scenario: Scenario,
        user_prompt: str,
    ) -> PolicyOutput:
        y_hat = scenario.value if isinstance(scenario, Scenario) else str(scenario)
        y_def = SCENARIO_DEFS.get(y_hat, "")

        payload = self.llm_call(
            SYS_PROMPT,
            USER_TMPL.format(
                p_user=user_prompt,
                y_hat=y_hat,
                y_def=y_def,
            ),
        )

        policy_struct = self._normalize_policy_struct(payload.get("policy", {}))

        checklist = payload.get("checklist", []) or []
        forbid = payload.get("forbid", []) or []

        if isinstance(checklist, str):
            checklist = [checklist]
        if isinstance(forbid, str):
            forbid = [forbid]

        return PolicyOutput(
            scenario=y_hat,
            policy=policy_struct,
            checklist=[str(x).strip() for x in checklist if str(x).strip()],
            forbid=[str(x).strip() for x in forbid if str(x).strip()],
            raw=payload,
        )


# ==========================
# Helpers for streaming + resume
# ==========================
def _normalize_json_line(line: str) -> str:
    """
    Make input line tolerant:
    - strip whitespace and BOM
    - skip '[' and ']'
    - remove trailing comma '},'
    """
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
    """
    Support id stored as:
    - int: 1382
    - str digit: "1382"
    - alternative keys: index / idx
    """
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


def _safe_scenario_from_label(label: str) -> Scenario:
    label = (label or "").strip()
    for s in Scenario:
        if s.value == label:
            return s
    return Scenario.NORMAL


def _load_resume_state(output_jsonl: str, mode: str = "set") -> Tuple[Optional[int], Set[int]]:
    """
    Returns:
      - last_id (for mode=max): max processed id, else None
      - done_ids (for mode=set): a set of processed ids, else empty set
    """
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


def _manifest_path(output_jsonl: str) -> str:
    return output_jsonl + ".manifest.json"


def _fingerprint_input(path: str) -> dict:
    p = Path(path)
    st = p.stat()
    return {
        "input_path": str(p.resolve()),
        "size": st.st_size,
        "mtime": int(st.st_mtime),
    }


def _load_manifest(output_jsonl: str) -> Optional[dict]:
    mp = _manifest_path(output_jsonl)
    if not os.path.exists(mp):
        return None
    try:
        with open(mp, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def _write_manifest(output_jsonl: str, manifest: dict) -> None:
    mp = _manifest_path(output_jsonl)
    with open(mp, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)


# CLI
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Stream-generate scenario-aware policies from a scenario-labeled jsonl (auto-resume by default)."
    )
    parser.add_argument("--input_jsonl", type=str, required=True, help="Input jsonl path (each line contains id,prompt,label,...)")
    parser.add_argument("--output_jsonl", type=str, required=True, help="Output jsonl path (each line: id,prompt,scenario,policy)")

    # Keep only the truly useful knobs
    parser.add_argument("--resume_mode", type=str, default="set", choices=["set", "max"],
                        help="'set' (default): skip ids already in output (robust). 'max': skip id<=max_id_in_output (fast).")
    parser.add_argument("--force_overwrite", action="store_true",
                        help="If output exists but input jsonl changed, overwrite output and start fresh.")
    parser.add_argument("--fallback_on_error", action="store_true",
                        help="If policy generation fails, write a fallback structured policy (pipeline won't stall).")

    parser.add_argument("--max_records", type=int, default=None, help="Max NEW records to process in this run.")
    parser.add_argument("--log_every", type=int, default=20, help="Log progress every N newly written records.")

    args = parser.parse_args()

    # Ensure key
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
            # Backward compatible: allow resume and create manifest
            print("[policy.py] No manifest found for existing output; will resume and write a new manifest.")
            auto_resume = True
        else:
            old_fp = manifest.get("input_fingerprint", {})
            if old_fp == input_fp:
                auto_resume = True
            else:
                if args.force_overwrite:
                    print("[policy.py] Input jsonl changed (fingerprint mismatch). force_overwrite=True -> start fresh.")
                    auto_resume = False
                else:
                    raise RuntimeError(
                        "[policy.py] Detected input_jsonl changed since the output was created.\n"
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
            print(f"[policy.py] auto-resume enabled, mode=max, detected last_id={last_id}")
        else:
            print(f"[policy.py] auto-resume enabled, mode=set, detected done_ids={len(done_ids)}")
    else:
        out_mode = "w"
        # starting fresh; if previous output existed, it will be overwritten

    # Write/overwrite manifest for this run
    _write_manifest(args.output_jsonl, {"input_fingerprint": input_fp})

    generator = PolicyGenerator()

    new_processed = 0
    seen = 0
    skipped = 0
    errors = 0

    with open(args.input_jsonl, "r", encoding="utf-8") as fin, open(args.output_jsonl, out_mode, encoding="utf-8") as fout:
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
                    print(f"[policy.py] JSON parse error: {repr(e)} | line preview: {preview}")
                continue

            _id = _parse_id(obj)
            if _id is None:
                errors += 1
                if errors <= 3:
                    print(f"[policy.py] Bad id field. keys={list(obj.keys())} id={obj.get('id')} index={obj.get('index')} idx={obj.get('idx')}")
                continue

            prompt = obj.get("prompt", "")
            label = (obj.get("label") or obj.get("category") or "")
            # print('='*100, label, '='*100)

            # resume skip
            if auto_resume:
                if args.resume_mode == "max" and last_id is not None and _id <= last_id:
                    skipped += 1
                    print(f"Skipping ID={_id}, already processed.")
                    continue
                if args.resume_mode == "set" and _id in done_ids:
                    skipped += 1
                    continue

            scenario_enum = _safe_scenario_from_label(label)

            # generate policy
            policy_out = generator.generate(
                scenario=scenario_enum,
                user_prompt=prompt,
            )
            scenario_text = policy_out.scenario
            policy_obj = policy_out.policy


            out_rec = {
                "id": _id,
                "prompt": prompt,
                "scenario": scenario_text,
                "policy": policy_obj,  # structured dict
            }

            fout.write(json.dumps(out_rec, ensure_ascii=False) + "\n")
            fout.flush()

            new_processed += 1
            if args.resume_mode == "set":
                done_ids.add(_id)

            if new_processed % max(1, args.log_every) == 0:
                print(f"[policy.py] seen={seen} new={new_processed} skipped={skipped} errors={errors}")

            if args.max_records is not None and new_processed >= args.max_records:
                break

    print(f"[policy.py] DONE: seen={seen} new={new_processed} skipped={skipped} errors={errors}")
    print(f"[policy.py] output -> {args.output_jsonl}")
    if new_processed == 0 and errors > 0:
        print("[policy.py] WARNING: no outputs generated. See the first printed errors above.")

