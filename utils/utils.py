# utils.py

import json
import os
from pathlib import Path


def load_deepseek_key_from_config(config_path="utils/config.json") -> None:
    """
    Load DEEPSEEK_API_KEY from config/config.json and set it as an environment variable.

    :param config_path: Path to the DeepSeek configuration file.
    :return: None
    """
    base_dir = Path(__file__).resolve().parents[1]  # refinement/ -> Code/
    config_path = base_dir / config_path

    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    key = cfg.get("DEEPSEEK_API_KEY", None)
    if not key or not isinstance(key, str):
        raise RuntimeError("DEEPSEEK_API_KEY not found in config/config.json")

    # 设置环境变量
    os.environ["DEEPSEEK_API_KEY"] = key
