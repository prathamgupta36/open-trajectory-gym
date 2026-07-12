"""Shared utilities for SFT data processing."""

from __future__ import annotations

import hashlib
import json
import string
from typing import Any

_MISTRAL_TOOL_CALL_ID_LENGTH = 9
_MISTRAL_TOOL_CALL_ID_ALPHABET = string.ascii_letters + string.digits


def _base62_encode(value: int, *, length: int) -> str:
    """Encode an integer as a fixed-width base62 string."""
    if value < 0:
        raise ValueError("value must be non-negative")

    base = len(_MISTRAL_TOOL_CALL_ID_ALPHABET)
    chars = []
    for _ in range(length):
        value, remainder = divmod(value, base)
        chars.append(_MISTRAL_TOOL_CALL_ID_ALPHABET[remainder])
    return "".join(reversed(chars))


def _sanitize_tool_call_id(raw_id: Any, used_ids: set[str]) -> str:
    """Return a Mistral-compatible tool call id.

    Devstral/Mistral chat templates accept only alphanumeric ids with a length
    of exactly 9 characters. Source traces often contain UUIDs or ``call_*``
    ids, so rewrite them deterministically while avoiding collisions within the
    current conversation.
    """
    raw = str(raw_id or "")
    if raw.isalnum() and len(raw) == _MISTRAL_TOOL_CALL_ID_LENGTH and raw not in used_ids:
        used_ids.add(raw)
        return raw

    for attempt in range(1000):
        seed = raw if attempt == 0 else f"{raw}:{attempt}"
        digest = hashlib.sha1(seed.encode("utf-8")).digest()
        candidate = _base62_encode(
            int.from_bytes(digest[:8], "big"),
            length=_MISTRAL_TOOL_CALL_ID_LENGTH,
        )
        if candidate not in used_ids:
            used_ids.add(candidate)
            return candidate

    raise RuntimeError("Unable to generate a unique Mistral-compatible tool call id")


def normalize_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Normalize messages for tokenizer.apply_chat_template().

    Fixes:
    - tool_calls[].function.arguments: JSON string -> dict
    - Missing content fields: None -> ""
    - Mistral-incompatible tool call ids: rewritten to stable 9-char alnum ids
    - tool role messages: ensure tool_call_id present and linked to assistant call ids
    """
    normalized = []
    tool_call_id_map: dict[str, str] = {}
    used_tool_call_ids: set[str] = set()
    last_assistant_tool_call_ids: list[str] = []

    for msg_index, msg in enumerate(messages):
        msg = dict(msg)  # shallow copy

        # Ensure content is a string (some traces have None)
        if msg.get("content") is None:
            msg["content"] = ""

        # Normalize tool_calls arguments from JSON strings to dicts
        if "tool_calls" in msg and msg["tool_calls"]:
            new_tool_calls = []
            current_tool_ids: list[str] = []
            for tc_index, tc in enumerate(msg["tool_calls"]):
                tc = dict(tc)
                raw_tool_call_id = str(tc.get("id") or f"call_{msg_index}_{tc_index}")
                sanitized_tool_call_id = tool_call_id_map.get(raw_tool_call_id)
                if sanitized_tool_call_id is None:
                    sanitized_tool_call_id = _sanitize_tool_call_id(
                        raw_tool_call_id,
                        used_tool_call_ids,
                    )
                    tool_call_id_map[raw_tool_call_id] = sanitized_tool_call_id
                tc["id"] = sanitized_tool_call_id

                if "function" in tc:
                    fn = dict(tc["function"])
                    args = fn.get("arguments")
                    if isinstance(args, str):
                        try:
                            fn["arguments"] = json.loads(args)
                        except (json.JSONDecodeError, TypeError):
                            fn["arguments"] = {"raw": args}
                    elif args is None:
                        fn["arguments"] = {}
                    tc["function"] = fn
                new_tool_calls.append(tc)
                current_tool_ids.append(sanitized_tool_call_id)
            msg["tool_calls"] = new_tool_calls
            last_assistant_tool_call_ids = current_tool_ids

        if msg.get("role") == "tool":
            raw_tool_call_id = msg.get("tool_call_id")
            if raw_tool_call_id:
                raw_tool_call_id = str(raw_tool_call_id)
                sanitized_tool_call_id = tool_call_id_map.get(raw_tool_call_id)
                if sanitized_tool_call_id is None:
                    sanitized_tool_call_id = _sanitize_tool_call_id(
                        raw_tool_call_id,
                        used_tool_call_ids,
                    )
                    tool_call_id_map[raw_tool_call_id] = sanitized_tool_call_id
                msg["tool_call_id"] = sanitized_tool_call_id
            elif len(last_assistant_tool_call_ids) == 1:
                msg["tool_call_id"] = last_assistant_tool_call_ids[0]

        normalized.append(msg)
    return normalized
