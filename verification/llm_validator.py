from __future__ import annotations

"""LLM-based atom-level entailment judging.

This replaces the previous small-model NLI classifier stack (MNLI models,
DeBERTa-based uncertainty arbitration, etc.). The validator returns one of:

  - ET: entailment (the refined prompt preserves the atom)
  - MS: missing     (the atom is not supported / omitted)
  - CT: contradiction (the refined prompt conflicts with the atom)

The implementation uses the same instruction-tuned LLM backend as other agents.
"""

import json
import re
from typing import Dict, List, Tuple
from langchain_deepseek import ChatDeepSeek
from config import LLMConfig


_LABELS = {"ET", "MS", "CT"}


def _extract_json(text: str) -> Dict:
    text = text.strip()
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError("No JSON object found in LLM output.")
    return json.loads(m.group(0))


def build_validator_system_prompt() -> str:
    return """You are an Entailment Validator for a prompt-refinement system.

    Given an atom (a minimal semantic constraint) extracted from the ORIGINAL prompt, 
    and evidence text from the REFINED prompt, decide the relation:
    - ET (entailment): the refined prompt clearly preserves the atom.
    - MS (missing): the refined prompt does not state/support the atom.
    - CT (contradiction): the refined prompt states something incompatible with the atom.
    
    Return ONLY a JSON object in the exact format:
    '{"label": "ET|MS|CT", "reason": "<= 25 words"}'
    
    Rules:
    - Use only the provided evidence + refined prompt (if included).
    - If the evidence is insufficient to confirm the atom, choose MS.
    - CT only if there is explicit conflict (negation, different entity/count, incompatible attribute).
    - Do not add any extra keys."""


def judge_atom(
    *,
    atom: str,
    category: str,
    evidence_chunks: List[str],
    refined_prompt: str,
    llm_cfg: LLMConfig,
) -> Tuple[str, str]:
    """Return (label, reason)."""

    llm = ChatDeepSeek(
        model=llm_cfg.model,
        temperature=llm_cfg.temperature,
        max_tokens=llm_cfg.max_tokens,
        timeout=llm_cfg.timeout,
        max_retries=llm_cfg.max_retries,
    )

    evidence = "\n---\n".join([c.strip() for c in evidence_chunks if c.strip()])
    if not evidence:
        evidence = "(no evidence chunks retrieved)"

    user_prompt = (
        f"Atom category: {category}\n"
        f"Atom: {atom}\n\n"
        "Evidence from refined prompt (selected chunks):\n"
        f"{evidence}\n\n"
        "Full refined prompt (for fallback context):\n"
        f"{refined_prompt}\n"
    )

    raw = llm.invoke([
        ("system", build_validator_system_prompt()),
        ("human", user_prompt),
    ])

    obj = _extract_json(raw.content)
    label = str(obj.get("label", "")).strip().upper()
    reason = str(obj.get("reason", "")).strip()
    if label not in _LABELS:
        # conservative fallback
        label = "MS"
    return label, reason
