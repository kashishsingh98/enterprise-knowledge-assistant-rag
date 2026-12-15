"""Chat-model factory and small helpers shared by every LLM-calling stage."""
from __future__ import annotations

from pydantic import SecretStr

from src.config import Settings, settings as default_settings


def make_chat_model(cfg: Settings | None = None, **overrides):
    """ChatOpenAI at temperature 0. SDK-level retries are disabled: each stage owns its retry policy so the
    number of API calls per question stays exactly what the call budget says."""
    from langchain_openai import ChatOpenAI

    cfg = cfg or default_settings
    kwargs = dict(model=cfg.chat_model, temperature=0, api_key=SecretStr(cfg.require_api_key()),
                  max_retries=0, timeout=40)
    kwargs.update(overrides)
    return ChatOpenAI(**kwargs)


def token_usage(message) -> tuple[int, int]:
    """(input_tokens, output_tokens) from a LangChain AIMessage, or (0, 0) if unavailable."""
    usage = getattr(message, "usage_metadata", None) or {}
    return int(usage.get("input_tokens", 0)), int(usage.get("output_tokens", 0))
