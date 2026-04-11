# -*- coding: utf-8 -*-
"""
Text-to-Video Key Elements Extractor
Outputs:
- characters: People/characters
- objects:    Objects/items
- actions:    Actions/verbs
- locations:  Locations
- scenery:    Scene/environment/style
"""

import re
from typing import Dict, List
from langchain_deepseek import ChatDeepSeek
import os, json
from utils.utils import load_deepseek_key_from_config


def _project_root_from_this_file() -> str:
    """
    atomize.py 位于 Code/verification/atomize.py
    所以项目根目录（Code）是它的上两级：Code/verification -> Code
    """
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.abspath(os.path.join(here, "..", ".."))

def load_config_json() -> dict:
    """
    从 Code/config/config.json 读取配置。
    """
    code_root = _project_root_from_this_file()
    cfg_path = os.path.join(code_root, "config", "config.json")
    if not os.path.exists(cfg_path):
        raise FileNotFoundError(f"config.json not found: {cfg_path}")

    with open(cfg_path, "r", encoding="utf-8") as f:
        return json.load(f)


# ----------------------------
# Optional: LLM integration
# ----------------------------
def extract_with_llm(prompt: str) -> Dict[str, List[str]]:
    """
    Use a custom LLM call to extract structured key elements.
    The llm_call function should return JSON:
    {
      "characters": [],
      "objects": [],
      "actions": [],
      "locations": [],
      "scenery": []
    }
    """
    if os.environ.get("DEEPSEEK_API_KEY") is None:
        load_deepseek_key_from_config()

    llm = ChatDeepSeek(
        model="deepseek-chat",
        temperature=0,
        max_tokens=None,
        timeout=None,
        max_retries=2,
    )

    sys_prompt = sys_prompt = """
    You are an information extractor.
    
    STRICT CONSTRAINTS (must follow):
    1) Only output atoms that appear verbatim in the given prompt (exact surface spans).
    2) Do NOT paraphrase, generalize, translate, lemmatize, or infer missing items.
    3) Each atom must be a substring of the prompt. If you cannot find it exactly, do NOT output it.
    4) Keep the original casing and wording as in the prompt.
    5) Output ONLY valid JSON with keys: characters, objects, actions, locations, scenery.
    6) If an abstract concept is explicitly used as an entity/actor in the prompt (e.g., "Hope", "Time", "Love"), it is allowed to be included in atoms list (see example 2).
    7) Each list item is 1-4 words copied from the prompt (no extra punctuation).
    
    EXAMPLE 1
    User prompt:
    A cat plays chess with a dog while a parrot referees in a steampunk library.

    Output:
    {
      "characters": ["cat", "dog", "parrot"],
      "objects": ["chess"],
      "actions": ["plays", "referees"],
      "locations": ["library"],
      "scenery": ["steampunk"]
    }
    
    EXAMPLE 2
    User prompt:
    Hope drifting somewhere far away.
    
    Output:
    {
      "characters": ["Hope"],
      "objects": [],
      "actions": ["drifting"],
      "locations": ["somewhere far away"],
      "scenery": []
    }
    
    Now extract from the user prompt.
    Return JSON only. No commentary.
    """

    query = [
        ("system", sys_prompt),
        ("human", prompt),
    ]

    raw = llm.invoke(query)
    raw_text = raw.content.strip()
    match = re.search(r'\{.*\}', raw_text, re.S)
    if not match:
        raise ValueError("No valid JSON object found in the LLM response.")

    data = json.loads(match.group(0))

    data = _filter_atoms_must_appear(prompt, data)
    return data

def _filter_atoms_must_appear(prompt: str, data: Dict[str, List[str]]) -> Dict[str, List[str]]:
    """
    Keep only atoms that appear verbatim in prompt.
    - For English: match whole words (case-insensitive) where possible.
    - For Chinese/others: simple substring check.
    """
    p = prompt
    p_lower = prompt.lower()

    def appears_en(atom: str) -> bool:
        a = atom.strip()
        if not a:
            return False
        # whole-word match for each token in multi-word atoms
        # e.g., "traffic cones" must appear as contiguous phrase
        pattern = r"\b" + re.escape(a.lower()) + r"\b"
        return re.search(pattern, p_lower) is not None

    def appears_other(atom: str) -> bool:
        a = atom.strip()
        return bool(a) and (a in p)

    # crude lang check: if it has any CJK char, treat as non-English
    has_cjk = re.search(r"[\u4e00-\u9fff]", prompt) is not None

    out: Dict[str, List[str]] = {}
    for cat in ["characters", "objects", "actions", "locations", "scenery"]:
        items = data.get(cat, []) or []
        kept = []
        for it in items:
            s = (it or "").strip()
            if not s:
                continue
            ok = appears_other(s) if has_cjk else appears_en(s) or (s.lower() in p_lower)
            if ok:
                kept.append(s)
        out[cat] = kept
    return out


def extract_atoms(prompt: str, use_llm: bool = False) -> Dict[str, List[str]]:
    """
    Main API for extracting key elements from prompts.
    - Uses LLM for extraction when `use_llm` is True.
    """
    prompt = prompt.strip()
    if not prompt:
        return {"characters": [], "objects": [], "actions": [], "locations": [], "scenery": []}

    if use_llm:
        res = extract_with_llm(prompt)
    else:
        res = {"characters": [], "objects": [], "actions": [], "locations": [], "scenery": []}

    return res

def _filter_atoms_must_appear(prompt: str, data: Dict[str, List[str]]) -> Dict[str, List[str]]:
    """
    Keep only atoms that appear verbatim in prompt.
    - For English: match whole words (case-insensitive) where possible.
    - For Chinese/others: simple substring check.
    """
    p = prompt
    p_lower = prompt.lower()

    def appears_en(atom: str) -> bool:
        a = atom.strip()
        if not a:
            return False
        # whole-word match for each token in multi-word atoms
        # e.g., "traffic cones" must appear as contiguous phrase
        pattern = r"\b" + re.escape(a.lower()) + r"\b"
        return re.search(pattern, p_lower) is not None

    def appears_other(atom: str) -> bool:
        a = atom.strip()
        return bool(a) and (a in p)

    # crude lang check: if it has any CJK char, treat as non-English
    has_cjk = re.search(r"[\u4e00-\u9fff]", prompt) is not None

    out: Dict[str, List[str]] = {}
    for cat in ["characters", "objects", "actions", "locations", "scenery"]:
        items = data.get(cat, []) or []
        kept = []
        for it in items:
            s = (it or "").strip()
            if not s:
                continue
            ok = appears_other(s) if has_cjk else appears_en(s) or (s.lower() in p_lower)
            if ok:
                kept.append(s)
        out[cat] = kept
    return out



# Quick tests
if __name__ == "__main__":
    samples = [
        # Example sample text
        "An astronaut riding a bicycle on the beach at sunset, with a drone following behind.",
    ]
    for s in samples:
        print("TEXT:", s)
        print(extract_atoms(s, use_llm=True))
