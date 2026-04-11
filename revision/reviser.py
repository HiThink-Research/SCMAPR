# -*- coding: utf-8 -*-
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
import json
import os
import re

try:
    from langchain_deepseek import ChatDeepSeek  
except Exception:
    ChatDeepSeek = None  

from config import CFG_LLM



def _safe_str(x: Any) -> str:
    return "" if x is None else str(x)


def need_revision(verify_result: Dict[str, Any]) -> bool:
    per = verify_result.get("per_atom", []) or []
    for r in per:
        if (r.get("label") or "").strip() in ("MS", "CT"):
            return True
    return False


def split_ms_ct(verify_result: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    per = verify_result.get("per_atom", []) or []
    ms, ct = [], []
    for r in per:
        lab = (r.get("label") or "").strip()
        if lab == "MS":
            ms.append(r)
        elif lab == "CT":
            ct.append(r)
    return ms, ct


def _strip_code_fences(text: str) -> str:
    t = text.strip()
    if t.startswith("```"):
        # remove first fence line and last fence
        t = re.sub(r"^```[a-zA-Z0-9_-]*\n?", "", t)
        t = re.sub(r"\n?```$", "", t)
    return t.strip()


def _try_parse_json(text: str) -> Optional[Dict[str, Any]]:
    t = _strip_code_fences(text)
    try:
        obj = json.loads(t)
        if isinstance(obj, dict):
            return obj
    except Exception:
        return None
    return None




@dataclass
class RevisionOutput:
    revised_prompt: str
    notes: str = ""  




class ConstraintReviser:
    """
    LLM-based revision agent that fixes MS/CT based on verify_result.
    """

    def __init__(
        self,
        llm_cfg=CFG_LLM,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ):
        self.llm_cfg = llm_cfg
        self.temperature = temperature
        self.max_tokens = max_tokens

    # Prompting
    def _build_messages(
        self,
        original_prompt: str,
        refined_prompt: str,
        verify_result: Dict[str, Any],
        policy: Optional[str] = None,
    ) -> List[Dict[str, str]]:
        ms, ct = split_ms_ct(verify_result)

        def pack_atoms(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
            out = []
            for r in rows:
                out.append(
                    {
                        "category": r.get("category", ""),
                        "atom": r.get("atom", ""),
                        "label": r.get("label", ""),
                        "reason": r.get("reason", ""),
                        "evidence": r.get("evidence", []) or [],
                    }
                )
            return out

        payload = {
            "policy": policy or "",
            "missing_atoms": pack_atoms(ms),
            "contradict_atoms": pack_atoms(ct),
        }

        system = """You are a prompt revision agent.
        You will be given:
        - an original prompt (ground-truth intent)
        - a refined prompt (possibly flawed)
        - a verification report listing atomic constraints labeled as:
          ET (entailed), MS (missing), CT (contradiction)
        
        Your task:
        1) Fix ALL MS constraints by making them explicit in the refined prompt.
        2) Fix ALL CT issues by removing or rewriting conflicting statements in the refined prompt.
        3) Preserve everything in the refined prompt that does NOT conflict with the original prompt.
        4) Do NOT add new facts/entities not present in the original prompt.
        5) Apply minimal edits. Prefer adding a compact 'Constraints': block at the end for MS.
        6) For CT, prefer deleting or rewriting the conflicting phrases; the original prompt has priority.
        
        Output rules:
        - Output ONLY the revised prompt text.
        - Do NOT output JSON unless asked.
        - Do NOT add explanations."""

        user = f"""ORIGINAL PROMPT:
        {original_prompt}

        CURRENT REFINED PROMPT:
        {refined_prompt}

        VERIFICATION ISSUES (MS/CT):
        {json.dumps(payload, ensure_ascii=False, indent=2)}
        """

        return [{"role": "system", "content": system}, {"role": "user", "content": user}]
    
    
    def _call_llm(self, messages: List[Dict[str, str]]) -> str:
        """
        Calls the configured LLM and returns raw text.

        This is the ONLY place you should modify if your project uses a different LLM client.
        """
        # ---- Option A: ChatDeepSeek (matches your other modules)
        if ChatDeepSeek is not None:
            model = getattr(self.llm_cfg, "model", None) or getattr(self.llm_cfg, "use_model", None) or None
            temperature = self.temperature if self.temperature is not None else getattr(self.llm_cfg, "temperature", 0.2)
            max_tokens = self.max_tokens if self.max_tokens is not None else getattr(self.llm_cfg, "max_tokens", 1024)

            llm = None
            try:
                llm = ChatDeepSeek(model=model, temperature=temperature, max_tokens=max_tokens)
            except TypeError:
                # fallback constructor variants
                llm = ChatDeepSeek(model=model, temperature=temperature)

            
            try:
                resp = llm.invoke(messages)  # type: ignore
                # resp may be a Message object or string
                if hasattr(resp, "content"):
                    return _safe_str(resp.content)
                return _safe_str(resp)
            except Exception:
                # some clients expect a single string
                joined = "\n\n".join([f"{m['role'].upper()}:\n{m['content']}" for m in messages])
                resp = llm.invoke(joined)  # type: ignore
                if hasattr(resp, "content"):
                    return _safe_str(resp.content)
                return _safe_str(resp)

        # ---- Option B: An OpenAI-compatible endpoint via requests
        base_url = getattr(self.llm_cfg, "base_url", None) or os.environ.get("OPENAI_BASE_URL", "").strip()
        api_key = getattr(self.llm_cfg, "api_key", None) or os.environ.get("OPENAI_API_KEY", "").strip()
        model = getattr(self.llm_cfg, "model", None) or os.environ.get("OPENAI_MODEL", "").strip()
        if base_url and api_key and model:
            import requests  

            temperature = self.temperature if self.temperature is not None else getattr(self.llm_cfg, "temperature", 0.2)
            max_tokens = self.max_tokens if self.max_tokens is not None else getattr(self.llm_cfg, "max_tokens", 1024)

            url = base_url.rstrip("/") + "/chat/completions"
            headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
            payload = {
                "model": model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
            r = requests.post(url, headers=headers, json=payload, timeout=120)
            r.raise_for_status()
            data = r.json()
            return _safe_str(data["choices"][0]["message"]["content"])

        raise RuntimeError(
            "No available LLM client. "
            "Either install/configure langchain_deepseek.ChatDeepSeek or provide an OpenAI-compatible base_url/api_key/model."
        )
    
    def revise(
        self,
        original_prompt: str,
        refined_prompt: str,
        verify_result: Dict[str, Any],
        policy: Optional[str] = None,
    ) -> RevisionOutput:
        """
        If no revision needed, returns the original refined_prompt.
        """
        if not need_revision(verify_result):
            return RevisionOutput(revised_prompt=refined_prompt, notes="no_revision_needed")

        messages = self._build_messages(
            original_prompt=original_prompt,
            refined_prompt=refined_prompt,
            verify_result=verify_result,
            policy=policy,
        )
        print("messages:", messages)
        raw = self._call_llm(messages).strip()

        # If the model accidentally returns JSON, extract revised_prompt if present.
        obj = _try_parse_json(raw)
        if obj and isinstance(obj.get("revised_prompt"), str):
            revised = obj["revised_prompt"].strip()
        else:
            revised = _strip_code_fences(raw)

        
        if not revised:
            revised = refined_prompt

        
        revised = re.sub(r"^\s*(Here(?:'s| is)\b.*\n+)", "", revised, flags=re.IGNORECASE).strip()

        return RevisionOutput(revised_prompt=revised, notes="revised")


def revise_prompt(
    original_prompt: str,
    refined_prompt: str,
    verify_result: Dict[str, Any],
    policy: Optional[str] = None,
    llm_cfg=CFG_LLM,
) -> str:
    reviser = ConstraintReviser(llm_cfg=llm_cfg)
    return reviser.revise(original_prompt, refined_prompt, verify_result, policy=policy).revised_prompt
