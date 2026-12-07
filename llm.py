"""
llm.py - the one place that talks to Claude.

Each LLM agent calls `ask_claude(...)` with its own system prompt and its own output contract
(a Pydantic model). Structured outputs guarantee the reply matches the contract.
"""
from __future__ import annotations

import os
import time
from typing import Type, TypeVar

import anthropic
from pydantic import BaseModel

try:  # local runs: read ANTHROPIC_API_KEY from a .env file if python-dotenv is installed
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

MODEL = os.environ.get("CLAUDE_MODEL", "claude-opus-5-5")
T = TypeVar("T", bound=BaseModel)

_client: anthropic.Anthropic | None = None
USAGE = {"calls": 0, "input_tokens": 0, "output_tokens": 0}


class AgentError(RuntimeError):
    """Raised when an agent cannot produce a valid handoff."""


def client() -> anthropic.Anthropic:
    global _client
    if _client is None:
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise AgentError("ANTHROPIC_API_KEY is not set. In Colab: add it under Secrets (key icon) "
                             "and re-run the setup cell.")
        _client = anthropic.Anthropic(max_retries=3)
    return _client


def ask_claude(*, system: str, user: str, output: Type[T], effort: str = "medium",
               max_tokens: int = 8000) -> T:
    """Send one request and return a validated instance of `output`."""
    kwargs = dict(model=MODEL, max_tokens=max_tokens, system=system,
                  messages=[{"role": "user", "content": user}],
                  output_format=output, output_config={"effort": effort})
    t0 = time.time()
    try:
        # Server-side fallback: if the request is declined, the API retries it on a fallback model.
        resp = client().beta.messages.parse(**kwargs, betas=["server-side-fallback-2026-07-01"],
                                            fallbacks="default")
    except anthropic.BadRequestError:
        resp = client().messages.parse(**kwargs)
    except anthropic.AuthenticationError as e:
        raise AgentError("The Anthropic API key was rejected. Check the ANTHROPIC_API_KEY secret.") from e
    except anthropic.RateLimitError as e:
        raise AgentError("Claude is rate-limited right now. Wait a minute and try again.") from e
    except anthropic.APIConnectionError as e:
        raise AgentError("Could not reach the Claude API. Check the internet connection.") from e

    USAGE["calls"] += 1
    USAGE["input_tokens"] += resp.usage.input_tokens
    USAGE["output_tokens"] += resp.usage.output_tokens
    if resp.stop_reason == "refusal":
        raise AgentError(f"Claude declined this request ({time.time() - t0:.0f}s).")
    if resp.stop_reason == "max_tokens" or resp.parsed_output is None:
        raise AgentError("Claude's reply did not match the handoff contract.")
    return resp.parsed_output
