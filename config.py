from __future__ import annotations

from pydantic import BaseModel


class LLMConfig(BaseModel):
    """Shared LLM settings for all agents (Router/Policy/Refiner/Validator)."""
    model: str = "deepseek-chat"
    temperature: float = 0.0
    max_tokens: int | None = None
    timeout: float | None = None
    max_retries: int = 2


class PRConfig(BaseModel):
    """Prompt refiner settings."""
    use_refine_llm: bool = True


class VerifyConfig(BaseModel):
    # evidence selection
    topk: int = 1
    emb_model: str = "BAAI/bge-m3"
    device: str = "auto"  # "auto" | "cpu" | "cuda:0"

    # chunking (char-level support when mode != "sentence")
    max_chunk_chars: int = 420
    chunk_overlap: int = 80

    # atomization
    use_atomize_llm: bool = True

    # stage-V stopping / triggering thresholds (used by higher-level pipeline if needed)
    cov_threshold: float = 1.0
    contrad_threshold: float = 0.0
    max_revision_rounds: int = 1


class ChunkConfig(BaseModel):
    mode: str = "sentence"  # "word" | "char" | "sentence"
    lang: str = "auto"      # "auto" | "zh" | "en"

    # for word-level chunking
    max_words: int = 7
    overlap_words: int = 2
    min_words: int = 5


CFG_LLM = LLMConfig()
CFG_PR = PRConfig()
CFG_VERIFY = VerifyConfig()
CFG_CHUNK = ChunkConfig()
