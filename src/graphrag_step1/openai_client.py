from __future__ import annotations

import os
import re
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI


def _extract_api_key_from_env_file(env_path: Path) -> str | None:
    if not env_path.exists():
        return None
    raw = env_path.read_text(encoding="utf-8", errors="ignore").strip()
    if not raw:
        return None
    for line in raw.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        if "=" in s:
            k, v = s.split("=", 1)
            if k.strip() in {"OPENAI_API_KEY", "OPENAI_APIKEY", "OPENAI_KEY"}:
                v = v.strip().strip('"').strip("'")
                return v or None
        m = re.search(r"(sk-[A-Za-z0-9_\-]{20,})", s)
        if m:
            return m.group(1)
        if s.startswith("sk-") and len(s) > 20:
            return s
    return None


def get_openai_client(env_path: Path | None = None) -> OpenAI:
    if env_path is not None and env_path.exists():
        load_dotenv(env_path, override=False)
        os.environ.setdefault("OPENAI_API_KEY", _extract_api_key_from_env_file(env_path) or "")

    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY not found. Put it in environment or .env.")
    return OpenAI(api_key=api_key)

